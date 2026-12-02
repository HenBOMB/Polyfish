//! Teacher-corpus mode keeps EndTurn as a root candidate, so a root whose other
//! moves are all masked is searched as before and the stop is a policy target.
//! Its own file because the switches it sets are process-wide.

use polyfish::ai::eval_server::{DummyEvalHandle, Evaluator};
use polyfish::ai::gumbel_mcts::GumbelMctsAgent;
use polyfish::ai::heuristic_mcts::GreedyHeuristicAgent;
use polyfish::ai::scoring::score_move;
use polyfish::game::Game;
use polyfish::mapgen::{MapGenSettings, generate};
use polyfish::types::{MapSize, MapType, ModeType, MoveType, TribeType};

fn make_game(seed: i64) -> Game {
    let mut game = Game::new();
    game.state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        tribes: vec![TribeType::Imperius, TribeType::Bardur],
        seed,
        symmetric: true,
        ..Default::default()
    });
    game.state.settings.mode = ModeType::Domination;
    game.post_load();
    game
}

fn only_masked_moves_remain(game: &Game) -> bool {
    let others: Vec<_> = game
        .legal_moves()
        .into_iter()
        .filter(|m| m.move_type() != MoveType::EndTurn)
        .collect();
    !others.is_empty()
        && others
            .iter()
            .all(|m| score_move(game, m.as_ref()) <= -100.0)
}

/// Greedy plays `seed` until the mover has only masked moves beside EndTurn.
fn game_at_a_masked_root(seed: i64) -> Option<Game> {
    let mut game = make_game(seed);
    let greedy = GreedyHeuristicAgent::new();
    for _ in 0..800 {
        if polyfish::functions::is_game_over(&game.state) {
            return None;
        }
        if only_masked_moves_remain(&game) {
            return Some(game);
        }
        let m = greedy.select_move(&mut game)?;
        let action = polyfish::Action::from_move(m.as_ref()).ok()?;
        let _ = game.play(&action).ok()?;
    }
    None
}

#[test]
fn teacher_mode_still_records_the_stop() {
    let roots: Vec<(i64, Game)> = (0..12)
        .filter_map(|seed| game_at_a_masked_root(seed).map(|g| (seed, g)))
        .collect();
    assert!(roots.len() >= 3, "only {} masked roots", roots.len());

    polyfish::game::set_adversarial_search(true);
    polyfish::game::set_teacher_keep_end_turn(true);
    let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
    for (seed, mut game) in roots {
        let mut agent = GumbelMctsAgent::new(&evaluator, 32, 8).with_search_seed(seed as u64);
        agent.prior_heuristic_weight = 0.5;
        let (m, targets) = agent.select_move_with_decomposed_visits(&mut game, usize::MAX);
        assert_eq!(
            m.expect("no move").move_type(),
            MoveType::EndTurn,
            "seed {seed}"
        );
        let stop: f32 = targets
            .iter()
            .filter(|t| t.move_type == MoveType::EndTurn)
            .map(|t| t.visits)
            .sum();
        assert!(
            stop > 0.99,
            "seed {seed}: EndTurn carries {stop} of the target"
        );
    }
}
