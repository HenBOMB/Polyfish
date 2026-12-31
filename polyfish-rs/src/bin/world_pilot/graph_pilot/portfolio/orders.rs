use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use polyfish::Game;
use polyfish::ai::strategist::{MacroGoal, Strategist, technology_route};
use polyfish::functions::{
    get_adjacent_indices, get_chebyshev_distance, get_tech_cost, get_unit_at, is_tile_explored,
};
use polyfish::moves::Move;
use polyfish::settings::{get_unit_setting, has_skill};
use polyfish::types::{
    AbilityType, ModeType, MoveType, SkillType, StructureType, TechnologyType, TerrainType,
};
use serde::{Deserialize, Serialize};

pub(super) const CAPTURE: u8 = 0;
const APPROACH: u8 = 1;
pub(super) const EXPLORE: u8 = 2;
const DEFEND: u8 = 3;
pub(super) const SAVE_FOR_TECH: u8 = 4;
pub(super) const ATTACK: u8 = 5;
pub(super) const ORDER_KINDS: usize = 6;
const NO_UNIT: usize = 121;
const MAX_CANDIDATES: usize = 64;
const EXPLORATION_PER_UNIT: usize = 6;
const STEP_PREFERENCE: f32 = 2.0;

pub(super) const MAX_ORDERS: usize = 7;

/// A kind, source tile or no-unit marker, and destination tile or technology ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(super) struct Order(pub u8, pub usize, pub usize);

impl Order {
    pub(super) fn for_technology(tech: TechnologyType) -> Self {
        Self(SAVE_FOR_TECH, NO_UNIT, tech as u8 as usize)
    }

    pub(super) fn technology(self) -> Option<TechnologyType> {
        if self.0 != SAVE_FOR_TECH || self.1 != NO_UNIT {
            return None;
        }
        TechnologyType::from_repr(i8::try_from(self.2).ok()?)
    }

    pub(super) fn compatible(self, other: Self) -> bool {
        match (self.0 == SAVE_FOR_TECH, other.0 == SAVE_FOR_TECH) {
            (true, true) => false,
            (true, false) | (false, true) => true,
            (false, false) => self.1 != other.1 && self.2 != other.2,
        }
    }
}

#[derive(Clone, Serialize)]
pub(super) struct Funding {
    pub(super) remaining_steps: usize,
    remaining_cost: i32,
    stars: i32,
    pub(super) gap: i32,
}

pub(super) fn funding(order: Order, game: &Game, pov: i32) -> Option<Funding> {
    let tribe = game.state.tribes.get(&pov)?;
    let route = technology_route(tribe, order.technology()?)?;
    let cost: i32 = route.iter().map(|&tech| get_tech_cost(tribe, tech)).sum();
    Some(Funding {
        remaining_steps: route.len(),
        remaining_cost: cost,
        stars: tribe.stars,
        gap: (cost - tribe.stars).max(0),
    })
}

pub(super) fn add_funding_candidate(
    candidates: &mut Vec<Order>,
    view: &Game,
    order: Option<Order>,
) {
    if let Some(order) = order
        && funding(order, view, view.current_player_id())
            .is_some_and(|budget| budget.remaining_steps > 0)
        && !candidates.contains(&order)
    {
        candidates.push(order);
    }
}

pub(super) fn neutral_village(view: &Game, tile: usize) -> bool {
    let tile = tile as i32;
    view.state.tiles.get(&tile).is_some_and(|cell| {
        cell.owner == 0
            && !matches!(cell.terrain_type, TerrainType::Fog | TerrainType::None)
            && view.state.structures.get(&tile).is_some_and(|structure| {
                structure
                    .as_ref()
                    .is_some_and(|s| s.structure_type == StructureType::Village)
            })
    })
}

fn exploration_range(view: &Game, source: usize, target: usize) -> i32 {
    let scout = get_unit_at(&view.state, source as i32)
        .is_some_and(|unit| has_skill(unit.unit_type, SkillType::Scout));
    let mountain = view
        .state
        .tiles
        .get(&(target as i32))
        .is_some_and(|tile| tile.terrain_type == TerrainType::Mountain);
    if scout || mountain { 2 } else { 1 }
}

pub(super) fn undiscovered(
    view: &Game,
    pov: i32,
    source: usize,
    target: usize,
) -> impl Iterator<Item = i32> + '_ {
    let range = exploration_range(view, source, target);
    get_adjacent_indices(&view.state, target as i32, range)
        .into_iter()
        .filter(move |&tile| {
            view.state.tiles.contains_key(&tile) && !is_tile_explored(&view.state, tile, pov)
        })
}

fn capturable(view: &Game, moves: &[Box<dyn Move>]) -> BTreeMap<usize, usize> {
    let enemy = 3 - view.current_player_id();
    moves
        .iter()
        .enumerate()
        .filter_map(|(index, mv)| {
            (mv.move_type() == MoveType::Capture)
                .then(|| mv.source_idx().ok())
                .flatten()
                .filter(|&source| {
                    neutral_village(view, source)
                        || (view.state.settings.mode == ModeType::Might
                            && view.state.tiles.get(&(source as i32)).is_some_and(|tile| {
                                tile.owner == enemy
                                    && tile.capital_of == enemy
                                    && tile.explorers.contains(&view.current_player_id())
                            }))
                })
                .map(|source| (source, index))
        })
        .collect()
}

fn threatened(view: &Game, tile: i32) -> bool {
    let pov = view.current_player_id();
    view.state
        .tribes
        .values()
        .filter(|tribe| tribe.id != pov)
        .any(|tribe| {
            tribe.units.iter().any(|unit| {
                let settings = get_unit_setting(unit.unit_type);
                settings.attack > 0.0
                    && get_chebyshev_distance(unit.coords.idx, tile, view.map_size())
                        <= (settings.movement + settings.range).clamp(1, 4)
            })
        })
}

pub(super) fn candidates(view: &Game, moves: &[Box<dyn Move>]) -> Vec<Order> {
    let pov = view.current_player_id();
    let Some(tribe) = view.state.tribes.get(&pov) else {
        return Vec::new();
    };
    let own: BTreeSet<_> = tribe
        .units
        .iter()
        .map(|unit| unit.coords.idx as usize)
        .collect();
    let cities: BTreeSet<_> = tribe
        .cities
        .iter()
        .filter(|city| threatened(view, city.idx))
        .map(|city| city.idx as usize)
        .collect();
    let captures = capturable(view, moves);
    let mut ranked: Vec<_> = captures
        .keys()
        .map(|&tile| (0, Reverse(0), Order(CAPTURE, tile, tile)))
        .collect();
    ranked.extend(
        cities
            .intersection(&own)
            .map(|&tile| (2, Reverse(0), Order(DEFEND, tile, tile))),
    );
    for mv in moves.iter().filter(|mv| mv.move_type() == MoveType::Step) {
        let (Ok(source), Ok(target)) = (mv.source_idx(), mv.target_idx()) else {
            continue;
        };
        if source == target || !own.contains(&source) || captures.contains_key(&source) {
            continue;
        }
        if !view
            .state
            .tiles
            .get(&(target as i32))
            .is_some_and(|tile| !matches!(tile.terrain_type, TerrainType::Fog | TerrainType::None))
            || get_unit_at(&view.state, target as i32).is_some()
        {
            continue;
        }
        if neutral_village(view, target) {
            ranked.push((1, Reverse(0), Order(APPROACH, source, target)));
        }
        if cities.contains(&target) {
            ranked.push((2, Reverse(0), Order(DEFEND, source, target)));
        }
        let reveals = undiscovered(view, pov, source, target).count();
        if reveals > 0 {
            ranked.push((3, Reverse(reveals), Order(EXPLORE, source, target)));
        }
    }
    ranked.sort_unstable_by_key(|&(priority, reveal, Order(kind, source, target))| {
        (priority, reveal, kind, source, target)
    });
    ranked.dedup();
    let mut explored_by_unit = BTreeMap::new();
    ranked
        .into_iter()
        .map(|(_, _, order)| order)
        .filter(|&Order(kind, source, _)| {
            if kind != EXPLORE {
                return true;
            }
            let count = explored_by_unit.entry(source).or_insert(0);
            *count += 1;
            *count <= EXPLORATION_PER_UNIT
        })
        .take(MAX_CANDIDATES)
        .collect()
}

pub(super) fn choose(candidates: &[Order], scores: &[f32], count: usize) -> Vec<usize> {
    let mut ranked: Vec<_> = candidates
        .iter()
        .zip(scores)
        .enumerate()
        .filter_map(|(index, (_, &score))| score.is_finite().then_some(index))
        .collect();
    ranked.sort_unstable_by(|&left, &right| {
        scores[right]
            .total_cmp(&scores[left])
            .then_with(|| left.cmp(&right))
    });
    let mut chosen = Vec::new();
    for index in ranked {
        if chosen.len() == count.min(MAX_ORDERS) {
            break;
        }
        if chosen
            .iter()
            .all(|&prior| candidates[index].compatible(candidates[prior]))
        {
            chosen.push(index);
        }
    }
    chosen
}

pub(super) fn served(Order(kind, source, target): Order, action: &dyn Move) -> bool {
    if action.source_idx() != Ok(source) {
        return false;
    }
    match kind {
        CAPTURE => source == target && action.move_type() == MoveType::Capture,
        DEFEND | APPROACH | EXPLORE => {
            source != target
                && action.move_type() == MoveType::Step
                && action.target_idx() == Ok(target)
        }
        _ => false,
    }
}

pub(super) fn completed(
    Order(kind, source, target): Order,
    before: &Game,
    after: &Game,
    pov: i32,
) -> bool {
    let Some(tribe) = after.state.tribes.get(&pov) else {
        return false;
    };
    let occupies = || {
        tribe
            .units
            .iter()
            .any(|unit| unit.coords.idx == target as i32)
    };
    let owns_city = || tribe.cities.iter().any(|city| city.idx == target as i32);
    match kind {
        CAPTURE => owns_city(),
        APPROACH => occupies(),
        EXPLORE => undiscovered(before, pov, source, target)
            .any(|tile| is_tile_explored(&after.state, tile, pov)),
        DEFEND => owns_city() && occupies(),
        SAVE_FOR_TECH => funding(Order(kind, source, target), after, pov)
            .is_some_and(|budget| budget.remaining_steps == 0),
        ATTACK => owns_city() || occupies(),
        _ => false,
    }
}

pub(super) fn ready(
    order @ Order(kind, source, target): Order,
    view: &Game,
    action: &dyn Move,
) -> bool {
    if let Some(tech) = order.technology() {
        if action.move_type() != MoveType::Research {
            return false;
        }
        return view
            .state
            .tribes
            .get(&view.current_player_id())
            .and_then(|tribe| technology_route(tribe, tech))
            .and_then(|route| route.first().copied())
            .is_some_and(|next| action.tech_type() == Ok(next));
    }
    if kind == ATTACK {
        return action.source_idx() == Ok(source)
            && match action.move_type() {
                MoveType::Attack => action.target_idx() == Ok(target),
                MoveType::Step => {
                    action.target_idx() == Ok(target)
                        || super::planner::sets_up_attack(view, action, target)
                }
                _ => false,
            };
    }
    served(order, action)
        && (kind != EXPLORE
            || undiscovered(view, view.current_player_id(), source, target)
                .next()
                .is_some())
}

pub(super) fn teacher_plan(
    candidates: &[Order],
    moves: &[Box<dyn Move>],
    scores: &[f32],
    funding_goal: Option<Order>,
    limit: usize,
) -> Vec<usize> {
    teacher_plan_with_attacks(candidates, moves, scores, funding_goal, limit, &[])
}

pub(super) fn teacher_plan_with_attacks(
    candidates: &[Order],
    moves: &[Box<dyn Move>],
    scores: &[f32],
    funding_goal: Option<Order>,
    limit: usize,
    attacks: &[super::planner::AttackCandidate],
) -> Vec<usize> {
    let mut best = BTreeMap::<usize, f32>::new();
    for (mv, &score) in moves.iter().zip(scores) {
        if matches!(
            mv.move_type(),
            MoveType::Capture | MoveType::Step | MoveType::Attack
        ) && let Ok(source) = mv.source_idx()
        {
            let value = best.entry(source).or_insert(f32::NEG_INFINITY);
            *value = value.max(score);
        }
    }
    let ranking: Vec<_> = candidates
        .iter()
        .enumerate()
        .map(|(index, &order @ Order(kind, source, target))| {
            if kind == SAVE_FOR_TECH {
                return f32::NEG_INFINITY;
            }
            if kind == ATTACK {
                return attacks
                    .iter()
                    .find(|attack| attack.index == index)
                    .map(|attack| scores[attack.first])
                    .filter(|&score| score > 0.0)
                    .unwrap_or(f32::NEG_INFINITY);
            }
            let best_for_source = *best.get(&source).unwrap_or(&0.0);
            if kind == DEFEND && source == target && best_for_source <= 0.0 {
                return 0.0;
            }
            moves
                .iter()
                .zip(scores)
                .filter_map(|(mv, &score)| {
                    (score > 0.0
                        && score + STEP_PREFERENCE >= best_for_source
                        && served(order, mv.as_ref()))
                    .then_some(score)
                })
                .max_by(f32::total_cmp)
                .unwrap_or(f32::NEG_INFINITY)
        })
        .collect();
    let funding_goal =
        funding_goal.and_then(|order| candidates.iter().position(|&candidate| candidate == order));
    let mut selected = choose(
        candidates,
        &ranking,
        limit - usize::from(funding_goal.is_some()),
    );
    selected.extend(funding_goal);
    selected
}

pub(super) fn teacher_choice(
    baseline: usize,
    view: &Game,
    moves: &[Box<dyn Move>],
    scores: &[f32],
    active: &[Order],
) -> usize {
    let original = moves[baseline].as_ref();
    let score = scores[baseline];
    if original.move_type() != MoveType::Step || score >= 90.0 || score <= 0.0 {
        return baseline;
    }
    moves
        .iter()
        .zip(scores)
        .enumerate()
        .filter(|(_, (action, candidate_score))| {
            **candidate_score > 0.0
                && **candidate_score + STEP_PREFERENCE >= score
                && action.source_idx() == original.source_idx()
                && active
                    .iter()
                    .any(|&order| ready(order, view, action.as_ref()))
        })
        .max_by(|(left_i, (_, left)), (right_i, (_, right))| {
            left.total_cmp(right).then_with(|| right_i.cmp(left_i))
        })
        .map_or(baseline, |(idx, _)| idx)
}

fn keeps_hold(view: &Game, action: &dyn Move, held: &[usize]) -> bool {
    let Ok(source) = action.source_idx() else {
        return true;
    };
    if !held.contains(&source) {
        return true;
    }
    match action.move_type() {
        MoveType::Step => action.target_idx() == Ok(source),
        MoveType::Attack => super::super::fork_panel::preview(view, action).is_some_and(|after| {
            get_unit_at(&after.state, source as i32)
                .is_some_and(|unit| unit.owner == view.current_player_id())
        }),
        MoveType::Ability => !matches!(
            action.ability_type(),
            Ok(AbilityType::Disband | AbilityType::Explode)
        ),
        _ => true,
    }
}

/// Execute explicit bindings before letting Strategist choose among the remaining moves.
pub(super) fn strategist_choice(
    bot: &mut Strategist,
    view: &Game,
    moves: &[Box<dyn Move>],
    assigned: &[Order],
    active: &[bool],
    witnessed: &[bool],
) -> Option<usize> {
    let held: Vec<_> = assigned
        .iter()
        .zip(witnessed)
        .filter_map(|(&Order(kind, source, target), &acted)| {
            ((kind == DEFEND && (source == target || acted))
                || (kind == APPROACH && acted)
                || (kind == ATTACK && source == target))
                .then_some(target)
        })
        .collect();
    let pending: Vec<_> = assigned
        .iter()
        .zip(active)
        .filter_map(|(&order, &active)| active.then_some(order))
        .collect();
    let save = pending
        .iter()
        .find_map(|order| order.technology())
        .map(MacroGoal::save_for_technology);

    let mut best_priority = 0;
    let mut eligible = Vec::new();
    for (index, action) in moves.iter().enumerate() {
        if !keeps_hold(view, action.as_ref(), &held) {
            continue;
        }
        let priority = pending
            .iter()
            .filter(|&&order| ready(order, view, action.as_ref()))
            .map(|&Order(kind, _, _)| match kind {
                SAVE_FOR_TECH => 3,
                CAPTURE | DEFEND => 2,
                _ => 1,
            })
            .max()
            .unwrap_or(0);
        if priority > best_priority {
            best_priority = priority;
            eligible.clear();
        }
        if priority == best_priority {
            eligible.push(index);
        }
    }
    if eligible.len() == moves.len() {
        return bot.choose_with_goal(view, moves, save.as_ref());
    }
    let options: Vec<_> = eligible
        .iter()
        .map(|&i| dyn_clone::clone_box(moves[i].as_ref()))
        .collect();
    bot.choose_with_goal(view, &options, save.as_ref())
        .map(|index| eligible[index])
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyfish::Action;
    use polyfish::ai::strategist::Strategist;
    use polyfish::coords::Coords;
    use polyfish::moves::{CaptureMove, EndTurnMove, StepMove};
    use polyfish::research::{legal_actions, observation};
    use polyfish::states::{StructureState, TileState, TribeState, UnitState};
    use polyfish::types::{TribeType, UnitType};

    #[test]
    fn selection_uses_distinct_units_and_destinations() {
        let orders = [
            Order(CAPTURE, 24, 24),
            Order(EXPLORE, 24, 25),
            Order(EXPLORE, 69, 68),
            Order(APPROACH, 55, 68),
            Order(CAPTURE, 92, 92),
            Order(DEFEND, 38, 38),
        ];
        let scores = [5.0, 4.0, 3.0, 2.0, -1.0, f32::NAN];
        assert_eq!(choose(&orders, &scores, 10), [0, 2, 4]);
        assert!(choose(&orders, &scores, 0).is_empty());
    }

    #[test]
    fn a_technology_and_six_units_fit_without_a_tile_collision() {
        let tech = Order::for_technology(TechnologyType::Chivalry);
        let mut candidates: Vec<_> = (3..=10)
            .map(|tile| Order(APPROACH, tile + 12, tile))
            .collect();
        candidates.insert(0, tech);
        candidates.insert(1, Order::for_technology(TechnologyType::Riding));
        let scores: Vec<_> = (0..candidates.len()).map(|i| -(i as f32)).collect();
        let selected = choose(&candidates, &scores, MAX_ORDERS);
        assert_eq!(selected, [0, 2, 3, 4, 5, 6, 7]);
        assert!(tech.compatible(Order(APPROACH, 20, tech.2)));
        assert!(!tech.compatible(Order::for_technology(TechnologyType::Riding)));
    }

    #[test]
    fn a_prerequisite_advances_the_budget_without_completing_the_goal() {
        use polyfish::moves::ResearchMove;
        use polyfish::states::TechnologyState;

        let mut game = Game::new();
        game.state.settings.current_player_turn_id = 1;
        let learned = |tech_type| TechnologyState {
            tech_type,
            discovered: true,
            discovered_turn: 0,
        };
        game.state.tribes.insert(
            1,
            TribeState {
                id: 1,
                tribe_type: TribeType::Imperius,
                stars: 4,
                tech_vanilla: vec![learned(TechnologyType::Basic)],
                ..TribeState::default()
            },
        );
        let goal = Order::for_technology(TechnologyType::Chivalry);
        let initial = game.clone();
        assert!(ready(
            goal,
            &game,
            &ResearchMove::new(TechnologyType::Riding)
        ));
        assert!(!ready(
            goal,
            &game,
            &ResearchMove::new(TechnologyType::Organization)
        ));
        let before = funding(goal, &game, 1).unwrap();
        game.state
            .tribes
            .get_mut(&1)
            .unwrap()
            .tech_vanilla
            .push(learned(TechnologyType::Riding));
        assert!(!completed(goal, &initial, &game, 1));
        let during = funding(goal, &game, 1).unwrap();
        assert!(during.remaining_steps < before.remaining_steps);
        assert!(ready(
            goal,
            &game,
            &ResearchMove::new(TechnologyType::FreeSpirit)
        ));
        game.state.tribes.get_mut(&1).unwrap().tech_vanilla.extend([
            learned(TechnologyType::FreeSpirit),
            learned(TechnologyType::Chivalry),
        ]);
        assert!(completed(goal, &initial, &game, 1));
    }

    #[test]
    fn ordered_action_matches_the_kind_and_both_tiles() {
        assert!(served(Order(CAPTURE, 24, 24), &CaptureMove::new(24)));
        assert!(!served(Order(CAPTURE, 24, 24), &StepMove::new(24, 25)));
        assert!(served(Order(APPROACH, 19, 20), &StepMove::new(19, 20)));
        assert!(!served(Order(EXPLORE, 69, 68), &StepMove::new(67, 68)));
        assert!(!served(Order(DEFEND, 38, 38), &EndTurnMove));
    }

    #[test]
    fn teacher_respects_the_autonomous_score_gap_and_tactical_choice() {
        let game = Game::new();
        let moves: Vec<Box<dyn Move>> = vec![
            Box::new(StepMove::new(8, 9)),
            Box::new(StepMove::new(8, 10)),
            Box::new(CaptureMove::new(16)),
        ];
        let active = [Order(APPROACH, 8, 10)];
        assert_eq!(
            teacher_choice(0, &game, &moves, &[50., 49., 0.], &active),
            1
        );
        assert_eq!(
            teacher_choice(0, &game, &moves, &[50., 47., 0.], &active),
            0
        );
        assert_eq!(
            teacher_choice(2, &game, &moves, &[51., 50., 60.], &active),
            2
        );
    }

    fn two_village_board() -> Game {
        let mut game = Game::new();
        game.state.settings.size = 7;
        game.state.settings.current_player_turn_id = 1;
        game.state.settings.max_turns = 15;
        game.state.settings._fow = true;
        game.state.tiles = Default::default();
        game.state.structures.clear();
        game.state.tribes.clear();
        for tile in 0..49 {
            game.state.tiles.insert(
                tile,
                TileState {
                    coords: Coords::from_index(tile, 7),
                    terrain_type: TerrainType::Field,
                    explorers: (tile != 48).then_some(1).into_iter().collect(),
                    ..TileState::default()
                },
            );
        }
        for tile in [16, 32] {
            game.state.structures.insert(
                tile,
                Some(StructureState {
                    structure_type: StructureType::Village,
                    ..StructureState::default()
                }),
            );
        }
        game.state.tribes.insert(
            1,
            TribeState {
                id: 1,
                tribe_type: TribeType::Imperius,
                units: [16, 32, 46]
                    .into_iter()
                    .map(|tile| UnitState {
                        owner: 1,
                        unit_type: UnitType::Warrior,
                        coords: Coords::from_index(tile, 7),
                        ..UnitState::default()
                    })
                    .collect(),
                ..TribeState::default()
            },
        );
        game.state.tribes.insert(
            2,
            TribeState {
                id: 2,
                tribe_type: TribeType::Bardur,
                ..TribeState::default()
            },
        );
        game
    }

    #[test]
    fn teacher_captures_two_villages_and_explores_in_one_turn() {
        let mut game = two_village_board();
        let initial_view = observation(&game, 1);
        let active = [
            Order(CAPTURE, 16, 16),
            Order(CAPTURE, 32, 32),
            Order(EXPLORE, 46, 47),
        ];
        let offered = candidates(&initial_view, &legal_actions(&game, &initial_view));
        assert!(
            active.iter().all(|order| offered.contains(order)),
            "{offered:?}"
        );
        let mut teacher = Strategist::new();
        for _ in 0..24 {
            let view = observation(&game, 1);
            let legal = legal_actions(&game, &view);
            let (baseline, scores) = teacher.choose_and_score(&view, &legal);
            let index = teacher_choice(baseline.unwrap(), &view, &legal, &scores, &active);
            let action = legal[index].as_ref();
            if action.move_type() == MoveType::EndTurn {
                break;
            }
            drop(game.play(&Action::from_move(action).unwrap()).unwrap());
        }
        assert_eq!(game.current_player_id(), 1);
        assert!(
            active
                .iter()
                .all(|&order| completed(order, &initial_view, &game, 1))
        );
    }

    #[test]
    fn strategist_executes_the_assigned_units_and_explores() {
        let mut game = two_village_board();
        let initial_view = observation(&game, 1);
        let orders = [
            Order(CAPTURE, 16, 16),
            Order(CAPTURE, 32, 32),
            Order(EXPLORE, 46, 47),
        ];
        let mut bot = Strategist::new();
        let mut witnessed = [false; 3];
        for _ in 0..3 {
            let view = observation(&game, 1);
            let legal = legal_actions(&game, &view);
            let active = witnessed.map(|acted| !acted);
            let choice = strategist_choice(&mut bot, &view, &legal, &orders, &active, &witnessed);
            let action = legal[choice.unwrap()].as_ref();
            let slot = orders
                .iter()
                .zip(active)
                .position(|(&order, active)| active && ready(order, &view, action))
                .expect("each move must serve an exact binding");
            witnessed[slot] = true;
            drop(game.play(&Action::from_move(action).unwrap()).unwrap());
        }
        assert!(witnessed.into_iter().all(|acted| acted));
        assert!(
            orders
                .into_iter()
                .all(|order| completed(order, &initial_view, &game, 1))
        );
    }
}
