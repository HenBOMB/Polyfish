use super::analysis::{Analysis, MISSING};
use super::{MacroGoal, OrderKind};
use crate::Game;
use crate::moves::Move;
use crate::settings::{get_unit_setting, technology::has_technology};
use crate::states::UnitState;
use crate::types::{AbilityType, MoveType, SkillType, StructureType, TechnologyType, TerrainType};

const UNREACHABLE: u16 = u16::MAX;
const FLY: u8 = 1;
const WATER: u8 = 2;
const NAVIGATE: u8 = 4;
const FLOAT: u8 = 8;
const CLIMB: u8 = 16;

#[derive(Clone, Copy)]
struct Target {
    kind: OrderKind,
    idx: usize,
    radius: u16,
    prepare: bool,
    slots: usize,
}

#[derive(Clone, Copy)]
struct Unit {
    source: usize,
    previous: usize,
    class: u8,
    combat: bool,
    moved: bool,
    worth: i32,
}

#[derive(Clone, Copy)]
struct Action {
    source: usize,
    target: usize,
    kind: MoveType,
    stays: bool,
    survives: bool,
}

#[derive(Default)]
struct Field {
    target: usize,
    class: u8,
    distances: Vec<u16>,
}

struct Assignment {
    source: usize,
    target: usize,
    field: usize,
}

#[derive(Default)]
pub(super) struct Orders {
    targets: Vec<Target>,
    units: Vec<Unit>,
    assignments: Vec<Assignment>,
    assigned: Vec<usize>,
    held: Vec<bool>,
    actions: Vec<Action>,
    starts: Vec<usize>,
    fields: Vec<Field>,
    field_count: usize,
    queue: Vec<usize>,
    direct: Vec<usize>,
    direct_starts: Vec<usize>,
    unit_matches: Vec<usize>,
    target_matches: Vec<usize>,
    seen: Vec<bool>,
}

impl Orders {
    pub(super) fn has_targets(&self) -> bool {
        !self.targets.is_empty()
    }

    pub(super) fn prepare(
        &mut self,
        view: &Game,
        analysis: &Analysis,
        moves: &[Box<dyn Move>],
        goal: &MacroGoal,
    ) {
        self.targets.clear();
        self.units.clear();
        self.assignments.clear();
        self.actions.clear();
        self.field_count = 0;
        self.assigned.clear();
        self.assigned.resize(analysis.cells.len(), MISSING);
        self.held.clear();
        self.held.resize(analysis.cells.len(), false);
        for &(kind, idx) in &goal.orders {
            let Ok(idx) = usize::try_from(idx) else {
                continue;
            };
            if valid_target(analysis, kind, idx)
                && !self
                    .targets
                    .iter()
                    .any(|target| target.kind == kind && target.idx == idx)
            {
                self.targets.push(Target {
                    kind,
                    idx,
                    radius: 0,
                    prepare: false,
                    slots: if kind == OrderKind::Attack { 3 } else { 1 },
                });
            }
        }
        self.targets
            .sort_by_key(|target| (order_rank(target.kind), target.idx));
        let explicit = self.targets.len();
        let preparation = goal
            .prepare
            .filter(|preparation| preparation.deficit > 0)
            .filter(|_| {
                !self
                    .targets
                    .iter()
                    .any(|target| target.kind == OrderKind::Defend)
            });
        let mut deficit = 0;
        if let Some(preparation) = preparation {
            if let Ok(idx) = usize::try_from(preparation.city) {
                if valid_target(analysis, OrderKind::Attack, idx)
                    && !self.targets.iter().any(|target| target.idx == idx)
                {
                    self.targets.push(Target {
                        kind: OrderKind::Attack,
                        idx,
                        radius: 3,
                        prepare: true,
                        slots: 3,
                    });
                    deficit = preparation.deficit;
                }
            }
        }
        if self.targets.is_empty() {
            return;
        }
        for target in &mut self.targets[..explicit] {
            if analysis.cells[target.idx]
                .unit
                .is_some_and(|unit| unit.owner == analysis.player)
            {
                self.held[target.idx] = true;
                target.slots = 0;
                if target.kind == OrderKind::Defend {
                    let threats = analysis
                        .enemies
                        .iter()
                        .filter(|&&enemy| analysis.distance(enemy, target.idx) <= 2)
                        .count();
                    if threats > 0 && analysis.cells[target.idx].support < (threats + 1) as i32 {
                        target.radius = 1;
                        target.slots = 1;
                    }
                }
            }
        }
        let climbing = view
            .state
            .tribes
            .get(&analysis.player)
            .is_some_and(|tribe| {
                let technology = crate::settings::technology::resolve_tech_for_tribe(
                    TechnologyType::Climbing,
                    tribe.tribe_type,
                );
                has_technology(&tribe.tech_vanilla, technology)
            });
        for &source in &analysis.own_units {
            if let Some(unit) = crate::functions::get_unit_at(&view.state, source as i32) {
                let skills = &get_unit_setting(unit.unit_type).skills;
                let class = if skills.contains(&SkillType::Fly) {
                    FLY
                } else if skills.contains(&SkillType::Water) {
                    WATER
                } else if skills.contains(&SkillType::Navigate) {
                    NAVIGATE
                } else {
                    (u8::from(skills.contains(&SkillType::Float)) * FLOAT)
                        | (u8::from(climbing) * CLIMB)
                };
                self.units.push(Unit {
                    source,
                    previous: usize::try_from(unit.prev_coords.idx).unwrap_or(MISSING),
                    class,
                    combat: crate::functions::get_unit_attack(&view.state, unit) > 0.0,
                    moved: unit.moved,
                    worth: unit_worth(unit),
                });
            }
        }
        self.starts.clear();
        self.starts.resize(analysis.cells.len() + 1, 0);
        for mv in moves {
            if !matches!(mv.move_type(), MoveType::Step | MoveType::Attack) {
                continue;
            }
            let (Ok(source), Ok(target)) = (mv.source_idx(), mv.target_idx()) else {
                continue;
            };
            if source >= analysis.cells.len() || target >= analysis.cells.len() {
                continue;
            }
            let mut action = Action {
                source,
                target,
                kind: mv.move_type(),
                stays: false,
                survives: true,
            };
            if action.kind == MoveType::Attack {
                (action.stays, action.survives) = attack_outcome(view, analysis, source, target);
            }
            self.actions.push(action);
            self.starts[source + 1] += 1;
        }
        self.actions
            .sort_unstable_by_key(|action| (action.source, action.target, action.kind as i8));
        for idx in 1..self.starts.len() {
            self.starts[idx] += self.starts[idx - 1];
        }
        self.match_direct(analysis, explicit);
        for target in 0..explicit {
            let source = self.target_matches[target];
            if source != MISSING {
                if let Some(unit) = self
                    .units
                    .iter()
                    .copied()
                    .find(|unit| unit.source == source)
                {
                    let field = self.get_field(view, analysis, unit.class, target);
                    self.assign(source, target, field);
                }
            }
        }
        // Fill each directive before recruiting extra assault units.
        for target in 0..explicit {
            if self.targets[target].slots > 0
                && !self
                    .assignments
                    .iter()
                    .any(|assignment| assignment.target == target)
            {
                self.assign_one(view, analysis, target);
            }
        }
        for target in 0..explicit {
            let slots = self.targets[target].slots;
            for _ in self
                .assignments
                .iter()
                .filter(|assignment| assignment.target == target)
                .count()..slots
            {
                if self.assign_one(view, analysis, target).is_none() {
                    break;
                }
            }
        }
        if deficit > 0 {
            let target = explicit;
            let order = self.targets[target];
            let mut arrivals = 0;
            for unit in &self.units {
                if unit.moved
                    && unit.previous < analysis.cells.len()
                    && analysis.distance(unit.source, order.idx) <= 3
                    && analysis.distance(unit.previous, order.idx) > 3
                {
                    deficit -= unit.worth;
                    arrivals += 1;
                }
            }
            for _ in arrivals..3 {
                if deficit <= 0 {
                    break;
                }
                let Some(source) = self.assign_one(view, analysis, target) else {
                    break;
                };
                deficit -= self
                    .units
                    .iter()
                    .find(|unit| unit.source == source)
                    .map_or(0, |unit| unit.worth);
            }
        }
    }

    fn match_direct(&mut self, analysis: &Analysis, explicit: usize) {
        self.direct.clear();
        self.direct_starts.clear();
        self.direct_starts.resize(explicit + 1, 0);
        for (target, order) in self.targets[..explicit].iter().enumerate() {
            if order.slots == 0 || order.radius > 0 {
                continue;
            }
            for action in &self.actions {
                if action.target == order.idx && !self.held[action.source] && action.survives {
                    self.direct.push(action.source);
                    self.direct_starts[target + 1] += 1;
                }
            }
        }
        for idx in 1..self.direct_starts.len() {
            self.direct_starts[idx] += self.direct_starts[idx - 1];
        }
        self.unit_matches.clear();
        self.unit_matches.resize(analysis.cells.len(), MISSING);
        self.target_matches.clear();
        self.target_matches.resize(explicit, MISSING);
        self.seen.clear();
        self.seen.resize(analysis.cells.len(), false);
        // Reserve a distinct unit for each immediately reachable order where possible.
        for target in 0..explicit {
            self.seen.fill(false);
            augment(
                target,
                &self.direct,
                &self.direct_starts,
                &mut self.unit_matches,
                &mut self.target_matches,
                &mut self.seen,
            );
        }
    }

    fn assign(&mut self, source: usize, target: usize, field: usize) {
        self.assigned[source] = self.assignments.len();
        self.assignments.push(Assignment {
            source,
            target,
            field,
        });
    }

    fn assign_one(&mut self, view: &Game, analysis: &Analysis, target: usize) -> Option<usize> {
        let order = self.targets[target];
        let mut best: Option<((u16, bool, i32, usize), usize)> = None;
        for index in 0..self.units.len() {
            let unit = self.units[index];
            let source = unit.source;
            if self.held[source]
                || self.assigned[source] != MISSING
                || (!unit.combat && !matches!(order.kind, OrderKind::Expand | OrderKind::Reach))
                || (order.prepare && analysis.distance(source, order.idx) <= 3)
            {
                continue;
            }
            let field = self.get_field(view, analysis, unit.class, target);
            let distances = &self.fields[field].distances;
            let from = distances[source];
            if from == UNREACHABLE || from <= order.radius {
                continue;
            }
            let progressed = unit.moved
                && distances
                    .get(unit.previous)
                    .is_some_and(|&previous| from < previous);
            let actionable = self.actions[self.starts[source]..self.starts[source + 1]]
                .iter()
                .any(|action| action.survives && distances[action.target] < from);
            if !actionable && !progressed {
                continue;
            }
            let key = (
                from - order.radius,
                !progressed,
                analysis.cells[source].danger,
                source,
            );
            if best.is_none_or(|current| key < current.0) {
                best = Some((key, field));
            }
        }
        let (key, field) = best?;
        let source = key.3;
        self.assign(source, target, field);
        Some(source)
    }

    fn get_field(&mut self, view: &Game, analysis: &Analysis, class: u8, target: usize) -> usize {
        if let Some(slot) = self.fields[..self.field_count]
            .iter()
            .position(|field| field.target == target && field.class == class)
        {
            return slot;
        }
        let slot = self.field_count;
        self.field_count += 1;
        if slot == self.fields.len() {
            self.fields.push(Field::default());
        }
        let field = &mut self.fields[slot];
        field.target = target;
        field.class = class;
        field.distances.clear();
        field.distances.resize(analysis.cells.len(), UNREACHABLE);
        let destination = self.targets[target].idx;
        field.distances[destination] = 0;
        self.queue.clear();
        self.queue.push(destination);
        let mut head = 0;
        while head < self.queue.len() {
            let current = self.queue[head];
            head += 1;
            let next = field.distances[current] + 1;
            for neighbor in analysis.neighbors[current] {
                if neighbor != MISSING
                    && field.distances[neighbor] == UNREACHABLE
                    && can_enter(view, analysis, class, neighbor)
                {
                    field.distances[neighbor] = next;
                    self.queue.push(neighbor);
                }
            }
        }
        slot
    }

    pub(super) fn priority(&self, analysis: &Analysis, mv: &dyn Move) -> Option<i32> {
        if self.targets.is_empty() {
            return Some(0);
        }
        let kind = mv.move_type();
        if !matches!(
            kind,
            MoveType::Step
                | MoveType::Attack
                | MoveType::Capture
                | MoveType::Summon
                | MoveType::Ability
        ) {
            return Some(0);
        }
        let source = mv.source_idx().ok();
        let target = match kind {
            MoveType::Summon | MoveType::Capture => source,
            MoveType::Step | MoveType::Attack => mv.target_idx().ok(),
            _ => None,
        };
        let action = if matches!(kind, MoveType::Step | MoveType::Attack) {
            source
                .filter(|&source| source < analysis.cells.len())
                .and_then(|source| {
                    self.actions[self.starts[source]..self.starts[source + 1]]
                        .iter()
                        .find(|action| Some(action.target) == target && action.kind == kind)
                })
        } else {
            None
        };
        if source.is_some_and(|source| self.held.get(source) == Some(&true)) {
            let vacates = match kind {
                MoveType::Step => target != source,
                MoveType::Attack => action.is_none_or(|action| !action.stays || !action.survives),
                MoveType::Ability => matches!(
                    mv.ability_type().ok(),
                    Some(AbilityType::Disband | AbilityType::Explode)
                ),
                _ => false,
            };
            if vacates {
                return None;
            }
        }
        let mut priority = 0;
        for order in &self.targets {
            if order.prepare {
                continue;
            }
            if target == Some(order.idx) {
                priority = priority.max(match kind {
                    MoveType::Capture => 100,
                    MoveType::Step => {
                        if order.kind == OrderKind::Defend {
                            100
                        } else {
                            95
                        }
                    }
                    MoveType::Summon
                        if order.kind == OrderKind::Defend
                            && analysis.cells[order.idx].unit.is_none()
                            && !mv.is_upgrade()
                            && mv
                                .unit_type()
                                .ok()
                                .is_some_and(|unit| get_unit_setting(unit).defense > 0.0) =>
                    {
                        98
                    }
                    MoveType::Attack if action.is_some_and(|action| action.survives) => 90,
                    _ => 0,
                });
            }
            if kind == MoveType::Attack && action.is_some_and(|action| action.survives) {
                if let Some(destination) = target {
                    let distance = analysis.distance(destination, order.idx);
                    if order.kind == OrderKind::Defend && distance <= 2 {
                        priority = priority.max(80);
                    } else if order.kind == OrderKind::Attack && distance <= 2 {
                        priority = priority.max(70);
                    }
                }
            }
        }
        let assignment = source
            .and_then(|source| self.assigned.get(source))
            .filter(|&&assignment| assignment != MISSING)
            .map(|&assignment| &self.assignments[assignment]);
        if let Some(assignment) = assignment {
            let order = self.targets[assignment.target];
            let distances = &self.fields[assignment.field].distances;
            let from = distances[assignment.source];
            let advances =
                action.is_some_and(|action| action.survives && distances[action.target] < from);
            if advances {
                priority = priority.max(if order.prepare { 20 } else { 35 });
                if target == Some(order.idx) && !order.prepare {
                    priority += 1;
                }
            } else if priority == 0
                && matches!(kind, MoveType::Step | MoveType::Attack | MoveType::Capture)
            {
                return None;
            }
        }
        Some(priority)
    }
}

fn augment(
    target: usize,
    edges: &[usize],
    starts: &[usize],
    unit_matches: &mut [usize],
    target_matches: &mut [usize],
    seen: &mut [bool],
) -> bool {
    for &source in &edges[starts[target]..starts[target + 1]] {
        if seen[source] {
            continue;
        }
        seen[source] = true;
        let previous = unit_matches[source];
        if previous == MISSING
            || augment(previous, edges, starts, unit_matches, target_matches, seen)
        {
            unit_matches[source] = target;
            target_matches[target] = source;
            return true;
        }
    }
    false
}

fn order_rank(kind: OrderKind) -> i32 {
    match kind {
        OrderKind::Defend => 0,
        OrderKind::Expand | OrderKind::Reach => 1,
        OrderKind::Attack => 2,
    }
}

fn valid_target(analysis: &Analysis, kind: OrderKind, idx: usize) -> bool {
    let Some(cell) = analysis.cells.get(idx) else {
        return false;
    };
    if !cell.known {
        return kind != OrderKind::Defend;
    }
    match kind {
        OrderKind::Reach => true,
        OrderKind::Defend => {
            cell.owner == analysis.player && cell.structure == Some(StructureType::Village)
        }
        OrderKind::Expand => {
            cell.owner == 0
                && matches!(
                    cell.structure,
                    Some(StructureType::Village | StructureType::Ruin)
                )
        }
        OrderKind::Attack => {
            (cell.owner != 0
                && cell.owner != analysis.player
                && cell.structure == Some(StructureType::Village))
                || cell.unit.is_some_and(|unit| unit.owner != analysis.player)
        }
    }
}

fn can_enter(view: &Game, analysis: &Analysis, class: u8, idx: usize) -> bool {
    let cell = analysis.cells[idx];
    if !cell.known || class == FLY {
        return true;
    }
    let Some(tile) = view.state.tiles.get(&(idx as i32)) else {
        return false;
    };
    let water = matches!(cell.terrain, TerrainType::Water | TerrainType::Ocean);
    if class == WATER {
        return water || tile.is_flooded() || tile.is_frozen() || tile.is_algae();
    }
    if class == NAVIGATE {
        return water
            || matches!(
                cell.structure,
                Some(StructureType::Village | StructureType::Ruin)
            );
    }
    if water {
        return class & FLOAT != 0
            || tile.is_frozen()
            || tile.is_algae()
            || cell.structure == Some(StructureType::Bridge)
            || (cell.owner == analysis.player && cell.structure == Some(StructureType::Port));
    }
    cell.terrain != TerrainType::Mountain
        || class & CLIMB != 0
        || tile.is_frozen()
        || tile.is_algae()
}

fn attack_outcome(view: &Game, analysis: &Analysis, source: usize, target: usize) -> (bool, bool) {
    let Some(attacker) = crate::functions::get_unit_at(&view.state, source as i32) else {
        return (false, false);
    };
    let Some(defender) = crate::functions::get_unit_at(&view.state, target as i32) else {
        return (false, false);
    };
    let attacker_settings = get_unit_setting(attacker.unit_type);
    let defender_settings = get_unit_setting(defender.unit_type);
    let result = crate::actions::units::calculate_combat(
        crate::functions::get_unit_attack(&view.state, attacker),
        attacker.health,
        crate::functions::get_unit_max_health(attacker),
        crate::functions::get_unit_defense(defender),
        defender.health,
        crate::functions::get_unit_max_health(defender),
        crate::functions::get_defense_bonus(&view.state, defender),
    );
    let kills = result.attack_damage >= defender.health;
    let retaliates = !defender_settings.skills.contains(&SkillType::Stiff)
        && !attacker_settings.skills.contains(&SkillType::Surprise)
        && analysis.distance(source, target) <= defender_settings.range;
    (
        !kills || attacker_settings.range >= 2,
        kills || !retaliates || result.defense_damage < attacker.health,
    )
}

fn unit_worth(unit: &UnitState) -> i32 {
    if unit.converted {
        0
    } else {
        get_unit_setting(unit.unit_type).cost
            + unit
                .passenger_type
                .map(|kind| get_unit_setting(kind).cost)
                .unwrap_or(0)
    }
}
