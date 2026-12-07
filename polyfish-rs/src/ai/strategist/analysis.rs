use crate::Game;
use crate::moves::Move;
use crate::settings::{get_unit_setting, technology::has_technology};
use crate::states::UnitState;
use crate::types::{
    MoveType, ResourceType, SkillType, StructureType, TechnologyType, TerrainType, UnitType,
};

pub(super) const MISSING: usize = usize::MAX;
const UNREACHABLE: u16 = u16::MAX;

#[derive(Clone, Copy)]
pub(super) struct Cell {
    pub owner: i32,
    pub known: bool,
    pub terrain: TerrainType,
    pub structure: Option<StructureType>,
    pub resource: Option<ResourceType>,
    pub city: usize,
    pub unit: Option<UnitInfo>,
    pub capital: bool,
    pub walls: bool,
    pub danger: i32,
    pub support: i32,
    pub reveal: [u8; 2],
    pub openness: u8,
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            owner: 0,
            known: false,
            terrain: TerrainType::None,
            structure: None,
            resource: None,
            city: MISSING,
            unit: None,
            capital: false,
            walls: false,
            danger: 0,
            support: 0,
            reveal: [0; 2],
            openness: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct UnitInfo {
    pub owner: i32,
    pub kind: UnitType,
    pub health: f32,
    pub veteran: bool,
}

impl From<&UnitState> for UnitInfo {
    fn from(unit: &UnitState) -> Self {
        Self {
            owner: unit.owner,
            kind: unit.unit_type,
            health: unit.health,
            veteran: unit.veteran,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct CityInfo {
    pub idx: usize,
    pub need: i32,
}

#[derive(Default)]
pub(super) struct Analysis {
    pub cells: Vec<Cell>,
    pub cities: Vec<CityInfo>,
    pub own_units: Vec<usize>,
    pub enemies: Vec<usize>,
    pub goals: Vec<usize>,
    pub neighbors: Vec<[usize; 8]>,
    pub claims: Vec<usize>,
    pub size: usize,
    pub player: i32,
    pub stars: i32,
    pub income: i32,
    fields: [Vec<u16>; 4],
    queue: Vec<usize>,
    candidates: Vec<(i32, usize, usize)>,
    selected: Vec<usize>,
    mobile: Vec<bool>,
    fog_prefix: Vec<u32>,
}

impl Analysis {
    pub fn prepare(&mut self, view: &Game, moves: &[Box<dyn Move>]) {
        let size = view.map_size().max(1) as usize;
        if self.size != size {
            self.size = size;
            self.neighbors.clear();
            for idx in 0..size * size {
                let mut adjacent = [MISSING; 8];
                let mut count = 0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let (x, y) = ((idx % size) as i32 + dx, (idx / size) as i32 + dy);
                        if x >= 0 && y >= 0 && x < size as i32 && y < size as i32 {
                            adjacent[count] = y as usize * size + x as usize;
                            count += 1;
                        }
                    }
                }
                self.neighbors.push(adjacent);
            }
        }
        self.cells.clear();
        self.cells.resize(size * size, Cell::default());
        self.claims.clear();
        self.claims.resize(size * size, MISSING);
        self.mobile.clear();
        self.mobile.resize(size * size, false);
        self.player = view.current_player_id();
        self.cities.clear();
        self.own_units.clear();
        self.enemies.clear();
        self.goals.clear();
        self.stars = 0;
        self.income = 0;
        for (&idx, tile) in &view.state.tiles {
            let Some(cell) = self.cells.get_mut(idx as usize) else {
                continue;
            };
            cell.known =
                tile.terrain_type != TerrainType::Fog && tile.terrain_type != TerrainType::None;
            cell.terrain = tile.terrain_type;
            cell.owner = tile.owner;
            cell.capital = tile.capital_of != 0;
            cell.structure = view
                .state
                .structures
                .get(&idx)
                .and_then(|s| s.as_ref())
                .map(|s| s.structure_type);
            cell.resource = view
                .state
                .resources
                .get(&idx)
                .and_then(|r| r.as_ref())
                .map(|r| r.resource_type);
        }
        if let Some(tribe) = view.state.tribes.get(&self.player) {
            self.stars = tribe.stars;
            self.income = crate::functions::get_tribe_spt(&view.state, tribe).max(0);
            self.cities.extend(tribe.cities.iter().map(|city| CityInfo {
                idx: city.idx as usize,
                need: (city.level + 1 - city.progress).max(1),
            }));
            self.cities.sort_by_key(|city| city.idx);
            for (city_index, city) in self.cities.iter().enumerate() {
                // Territory lists may omit the center, which is where recruits spawn.
                self.cells[city.idx].city = city_index;
                if let Some(original) = tribe
                    .cities
                    .iter()
                    .find(|other| other.idx as usize == city.idx)
                {
                    self.cells[city.idx].walls = original.has_walls();
                    for &tile in &original._territory {
                        if let Some(cell) = self.cells.get_mut(tile as usize) {
                            cell.city = city_index;
                        }
                    }
                }
            }
        }
        for tribe in view.state.tribes.values() {
            for unit in &tribe.units {
                let idx = unit.coords.idx as usize;
                let Some(cell) = self.cells.get_mut(idx) else {
                    continue;
                };
                cell.unit = Some(unit.into());
                if tribe.id == self.player {
                    self.own_units.push(idx);
                } else {
                    self.enemies.push(idx);
                }
            }
        }
        self.own_units.sort_unstable();
        self.enemies.sort_unstable();
        for &idx in &self.enemies {
            let unit = self.cells[idx].unit.unwrap();
            let settings = get_unit_setting(unit.kind);
            let reach = (settings.movement + settings.range).clamp(1, 4);
            for y in (idx / size).saturating_sub(reach as usize)
                ..=((idx / size) + reach as usize).min(size - 1)
            {
                for x in (idx % size).saturating_sub(reach as usize)
                    ..=((idx % size) + reach as usize).min(size - 1)
                {
                    self.cells[y * size + x].danger += (settings.attack * 2.0).round() as i32 + 1;
                }
            }
        }
        for &idx in &self.own_units {
            self.cells[idx].support += 1;
            for neighbor in self.neighbors[idx] {
                if neighbor != MISSING {
                    self.cells[neighbor].support += 1;
                }
            }
        }
        for mv in moves {
            if mv.move_type() == MoveType::Step {
                if let Ok(source) = mv.source_idx() {
                    if let Some(mobile) = self.mobile.get_mut(source) {
                        *mobile = true;
                    }
                }
            }
        }
        if self.mobile.iter().any(|mobile| *mobile) {
            self.exploration(view.state.settings._fow);
            self.assign_goals(view);
        }
    }

    fn exploration(&mut self, fog: bool) {
        if !fog {
            return;
        }
        // A summed-area table gives the three vision windows in constant time per cell.
        let stride = self.size + 1;
        self.fog_prefix.clear();
        self.fog_prefix.resize(stride * stride, 0);
        let prefix = &mut self.fog_prefix;
        for y in 0..self.size {
            let mut row = 0;
            for x in 0..self.size {
                row += u32::from(!self.cells[y * self.size + x].known);
                prefix[(y + 1) * stride + x + 1] = prefix[y * stride + x + 1] + row;
            }
        }
        for y in 0..self.size {
            for x in 0..self.size {
                let count = |radius| {
                    let (l, r) = (x.saturating_sub(radius), (x + radius + 1).min(self.size));
                    let (t, b) = (
                        y.saturating_sub(radius) * stride,
                        (y + radius + 1).min(self.size) * stride,
                    );
                    ((prefix[b + r] - prefix[b + l]) - (prefix[t + r] - prefix[t + l])) as u8
                };
                let cell = &mut self.cells[y * self.size + x];
                cell.reveal = [count(1), count(2)];
                cell.openness = count(3) - u8::from(!cell.known);
            }
        }
    }

    fn assign_goals(&mut self, view: &Game) {
        self.selected.clear();
        for idx in 0..self.cells.len() {
            let cell = self.cells[idx];
            if cell.known
                && ((cell.owner == 0
                    && matches!(
                        cell.structure,
                        Some(StructureType::Village | StructureType::Ruin)
                    ))
                    || (cell.owner != 0
                        && cell.owner != self.player
                        && cell.structure == Some(StructureType::Village)))
            {
                self.goals.push(idx);
            }
        }
        let mut ranked: Vec<_> = self
            .goals
            .iter()
            .copied()
            .map(|idx| {
                let distance = self
                    .own_units
                    .iter()
                    .map(|&unit| self.distance(unit, idx))
                    .min()
                    .unwrap_or(i32::MAX);
                let cell = self.cells[idx];
                let priority = if cell.owner != 0 {
                    if cell.capital { 2 } else { 3 }
                } else {
                    i32::from(cell.structure == Some(StructureType::Ruin))
                };
                (priority, distance, idx)
            })
            .collect();
        ranked.sort_unstable();
        self.selected
            .extend(ranked.iter().take(4).map(|entry| entry.2));
        if self.selected.len() < 4 {
            let mut frontiers: Vec<_> = (0..self.cells.len())
                .filter(|&idx| self.cells[idx].known && self.cells[idx].reveal[0] > 0)
                .map(|idx| {
                    (
                        -(self.cells[idx].reveal[1] as i32),
                        self.cells[idx].danger,
                        idx,
                    )
                })
                .collect();
            frontiers.sort_unstable();
            for (_, _, idx) in frontiers {
                if self.selected.len() == 4 {
                    break;
                }
                if self
                    .selected
                    .iter()
                    .all(|&other| self.distance(idx, other) >= 3)
                {
                    self.selected.push(idx);
                }
            }
        }
        let climbing = view
            .state
            .tribes
            .get(&self.player)
            .is_some_and(|tribe| has_technology(&tribe.tech_vanilla, TechnologyType::Climbing));
        for field in 0..self.selected.len() {
            let goal = self.selected[field];
            self.fields[field].clear();
            self.fields[field].resize(self.cells.len(), UNREACHABLE);
            self.fields[field][goal] = 0;
            self.queue.clear();
            self.queue.push(goal);
            let mut head = 0;
            while head < self.queue.len() {
                let current = self.queue[head];
                head += 1;
                let distance = self.fields[field][current] + 1;
                for neighbor in self.neighbors[current] {
                    if neighbor == MISSING || self.fields[field][neighbor] != UNREACHABLE {
                        continue;
                    }
                    let cell = self.cells[neighbor];
                    let passable = cell.known
                        && !matches!(cell.terrain, TerrainType::Water | TerrainType::Ocean)
                        && (climbing || cell.terrain != TerrainType::Mountain)
                        && cell.unit.is_none_or(|unit| unit.owner == self.player);
                    if passable {
                        self.fields[field][neighbor] = distance;
                        self.queue.push(neighbor);
                    }
                }
            }
        }
        self.candidates.clear();
        let mut claimed = [false; 4];
        for &source in &self.own_units {
            for (field, &goal) in self.selected.iter().enumerate() {
                if source == goal {
                    self.claims[source] = field;
                    claimed[field] = true;
                }
            }
            if !self.mobile[source] || self.holds_defense(source) {
                continue;
            }
            let movement = self.cells[source]
                .unit
                .map(|unit| get_unit_setting(unit.kind).movement)
                .unwrap_or(1)
                .max(1);
            for field in 0..self.selected.len() {
                let distance = self.fields[field][source];
                if distance != UNREACHABLE {
                    self.candidates
                        .push(((distance as i32 * 10) / movement, source, field));
                }
            }
        }
        self.candidates.sort_unstable();
        for &(_, source, field) in &self.candidates {
            if self.claims[source] == MISSING && !claimed[field] {
                self.claims[source] = field;
                claimed[field] = true;
            }
        }
    }

    pub fn holds_defense(&self, source: usize) -> bool {
        let cell = self.cells[source];
        cell.owner == self.player
            && cell.structure == Some(StructureType::Village)
            && cell.danger > 0
            && cell.support <= 1
    }

    pub fn distance(&self, a: usize, b: usize) -> i32 {
        (a % self.size)
            .abs_diff(b % self.size)
            .max((a / self.size).abs_diff(b / self.size)) as i32
    }

    pub fn step_score(&self, mv: &dyn Move, allow_stop: bool) -> f32 {
        let (Ok(source), Ok(target)) = (mv.source_idx(), mv.target_idx()) else {
            return -1.0;
        };
        let (Some(src), Some(dst)) = (self.cells.get(source), self.cells.get(target)) else {
            return -1.0;
        };
        if dst.owner != 0
            && dst.owner != self.player
            && dst.structure == Some(StructureType::Village)
        {
            return if dst.capital { 99.0 } else { 96.0 };
        }
        let objective = dst.owner == 0
            && matches!(
                dst.structure,
                Some(StructureType::Village | StructureType::Ruin | StructureType::Lighthouse)
            );
        let scout = src.unit.is_some_and(|unit| {
            get_unit_setting(unit.kind)
                .skills
                .contains(&SkillType::Scout)
        });
        let reveal = dst.reveal[usize::from(scout || dst.terrain == TerrainType::Mountain)] as f32;
        let mut purpose = objective || reveal > 0.0;
        let mut score = 35.0 + if objective { 43.0 } else { 0.0 };
        score += reveal * 4.0 + dst.openness as f32 / 8.0;
        let resource = self.neighbors[target]
            .iter()
            .filter(|&&idx| {
                idx != MISSING && self.cells[idx].owner == 0 && self.cells[idx].resource.is_some()
            })
            .count();
        score += (resource.min(3) * 2) as f32 * dst.openness as f32 / 48.0;
        let field = self.claims[source];
        if field != MISSING {
            let from = self.fields[field][source];
            let to = self.fields[field][target];
            if to < from {
                score += 20.0 + (12.0 - 2.0 * to as f32).max(0.0);
                purpose = true;
            } else if to > from {
                score -= 15.0;
            }
        }
        if field == MISSING {
            // Unassigned units can reinforce an assault or free a safe recruitment tile.
            if src.owner == self.player
                && src.structure == Some(StructureType::Village)
                && src.danger == 0
            {
                purpose = true;
            }
            for (field, &goal) in self.selected.iter().enumerate() {
                if self.cells[goal].owner != 0
                    && self.fields[field][target] < self.fields[field][source]
                {
                    score += 12.0;
                    purpose = true;
                    break;
                }
            }
        }
        let center = self.size / 2 * self.size + self.size / 2;
        score += (6 - self.distance(target, center)).max(0) as f32;
        if self.holds_defense(source) && self.distance(source, target) > 0 {
            score -= 60.0;
        }
        if dst.owner == self.player
            && dst.structure == Some(StructureType::Village)
            && dst.danger > 0
        {
            score += 20.0;
            purpose = true;
        }
        if allow_stop && !purpose {
            -1.0
        } else {
            score.min(94.0)
        }
    }
}

#[test]
fn fog_windows_match_clipped_neighborhoods() {
    let mut analysis = Analysis::default();
    for size in [1, 3, 7, 11, 18] {
        analysis.size = size;
        analysis.cells = (0..size * size)
            .map(|idx| Cell {
                known: idx % 5 < 3,
                ..Default::default()
            })
            .collect();
        analysis.exploration(true);
        for (idx, cell) in analysis.cells.iter().enumerate() {
            let count = |radius| {
                analysis
                    .cells
                    .iter()
                    .enumerate()
                    .filter(|(j, c)| !c.known && analysis.distance(idx, *j) <= radius)
                    .count() as u8
            };
            assert_eq!(cell.reveal, [count(1), count(2)]);
            assert_eq!(cell.openness, count(3) - u8::from(!cell.known));
        }
    }
}
