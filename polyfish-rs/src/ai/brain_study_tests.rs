use super::{Brain, SearchBackend, make_search_agent};
use crate::ai::eval_server::{DummyEvalHandle, Evaluator};
use crate::coords::Coords;
use crate::research::{MatchConfig, Opponent, new_match};
use crate::states::UnitState;
use crate::{Game, MapSize, MoveType, TerrainType, TribeType, UnitType};

const SOURCE: usize = 24;
const BLOCKED: usize = 26;

const BACKENDS: [SearchBackend; 6] = [
    SearchBackend::Random,
    SearchBackend::Gumbel { k: 4 },
    SearchBackend::Zero,
    SearchBackend::Heuristic,
    SearchBackend::Greedy,
    SearchBackend::StateDiffGreedy,
];

#[test]
fn fixed_study_learners_return_no_action_for_an_empty_live_root() {
    let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
    let mut game = corridor_under_hidden_zone_of_control();
    let view = game.clone_for_mcts(1);
    game.state.settings._game_over = true;
    let decision = game.decision();
    assert!(decision.search_moves().is_empty());
    assert!(!view.legal_moves().is_empty());

    for backend in BACKENDS {
        let mut agent =
            make_search_agent(backend, &evaluator, 8, None, None, None, None).with_search_seed(42);
        assert!(
            agent
                .select_study_move(&mut view.clone(), &decision)
                .is_none(),
            "{backend:?}"
        );
        let mut brain = Brain::with_backend(&evaluator, 8, backend).with_search_seed(42);
        let (choice, visits) = brain.think_study(&decision, 10);
        assert!(choice.is_none(), "{backend:?}");
        assert!(visits.is_empty(), "{backend:?}");
    }
}

fn corridor_under_hidden_zone_of_control() -> Game {
    let mut game = new_match(
        MapSize::Tiny,
        [TribeType::Oumaji, TribeType::Bardur],
        42,
        MatchConfig::new(Opponent::Human, 2),
    );
    let size = game.state.settings.size;
    for (index, tile) in &mut game.state.tiles {
        tile.explorers.remove(&1);
        if (23..=26).contains(index) {
            tile.explorers.insert(1);
            tile.terrain_type = TerrainType::Field;
            tile.has_road = false;
            tile.effects.clear();
            game.state.structures.insert(*index, None);
            game.state.resources.insert(*index, None);
        }
    }
    let rider = UnitState {
        owner: 1,
        health: 10.0,
        unit_type: UnitType::Rider,
        coords: Coords::from_index(SOURCE as i32, size),
        ..Default::default()
    };
    let warrior = UnitState {
        owner: 2,
        health: 10.0,
        unit_type: UnitType::Warrior,
        coords: Coords::from_index(15, size),
        ..Default::default()
    };
    game.state.tribes.get_mut(&1).unwrap().units = vec![rider];
    game.state.tribes.get_mut(&2).unwrap().units = vec![warrior];
    game.state.tribes.get_mut(&1).unwrap().stars = 0;
    game
}

#[test]
fn learners_mask_steps_blocked_on_live_board() {
    let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
    let mut game = corridor_under_hidden_zone_of_control();
    for turn in [0, 2] {
        game.state.settings.turn = turn;
        let decision = game.decision();
        let live_step_targets: Vec<_> = decision
            .search_moves()
            .iter()
            .filter(|m| m.move_type() == MoveType::Step)
            .map(|m| m.target_idx().unwrap())
            .collect();
        assert_eq!(live_step_targets, [23, 25]);
        let view = decision.game().clone_for_mcts(1);
        assert!(
            view.legal_moves().iter().any(|m| {
                m.move_type() == MoveType::Step && m.target_idx().ok() == Some(BLOCKED)
            })
        );

        for backend in BACKENDS {
            let mut agent = make_search_agent(backend, &evaluator, 8, None, None, None, None)
                .with_search_seed(42);
            let arena_move = agent
                .select_study_move(&mut view.clone(), &decision)
                .expect("arena study selects a move");
            let mut brain = Brain::with_backend(&evaluator, 8, backend).with_search_seed(42);
            let (choice, visits) = brain.think_study(&decision, 10);
            let self_play_move = choice.expect("self-play study selects a move");
            let mut ordinary = Brain::with_backend(&evaluator, 8, backend).with_search_seed(42);
            let (regular, targets) = ordinary.think_decomposed_from_decision(&decision, 10);
            let regular = regular.expect("ordinary self-play selects a move");
            for action in [arena_move, self_play_move, regular] {
                assert_eq!(action.move_type(), MoveType::Step, "{backend:?}");
                assert!(
                    live_step_targets.contains(&action.target_idx().unwrap()),
                    "{backend:?}"
                );
            }
            for visit in visits.iter().chain(&targets) {
                assert_eq!(visit.move_type, MoveType::Step, "{backend:?}");
                assert_eq!(visit.source_idx, Some(SOURCE), "{backend:?}");
                assert!(
                    live_step_targets.contains(&visit.target_idx.unwrap()),
                    "{backend:?}"
                );
                assert!(
                    visit.visits.is_finite() && visit.visits >= 0.0,
                    "{backend:?}"
                );
            }
            if backend == SearchBackend::Random {
                let targets: Vec<_> = visits
                    .iter()
                    .map(|visit| visit.target_idx.unwrap())
                    .collect();
                assert_eq!(targets, live_step_targets);
                assert!(visits.iter().all(|visit| visit.visits == 0.5));
            } else if backend != SearchBackend::StateDiffGreedy {
                assert!(visits.iter().map(|visit| visit.visits).sum::<f32>() > 0.0);
            }
        }
    }
}
