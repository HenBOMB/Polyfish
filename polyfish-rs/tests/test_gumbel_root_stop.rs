//! Root EndTurn is stripped whenever another move exists, so a root whose
//! other moves are all masked by the heuristic prior used to be forced to play
//! one of them. It must end the turn, as Greedy does, and record no target.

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

/// Every legal move except EndTurn, and whether the prior masks all of them.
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

fn agent(evaluator: &Evaluator, seed: i64, prior_weight: f32) -> GumbelMctsAgent<'_> {
    let mut agent = GumbelMctsAgent::new(evaluator, 32, 8).with_search_seed(seed as u64);
    agent.prior_heuristic_weight = prior_weight;
    agent
}

#[test]
fn a_root_with_only_masked_moves_ends_the_turn() {
    let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
    let mut found = 0;
    for seed in 0..12 {
        let Some(mut game) = game_at_a_masked_root(seed) else {
            continue;
        };
        found += 1;
        let (m, targets) =
            agent(&evaluator, seed, 0.5).select_move_with_decomposed_visits(&mut game, usize::MAX);
        let m = m.expect("no move");
        assert_eq!(
            m.move_type(),
            MoveType::EndTurn,
            "seed {seed}: played a masked move, {}",
            m.describe(&game.state)
        );
        assert!(
            targets.is_empty(),
            "seed {seed}: a forced stop was recorded as a policy target"
        );

        let m = agent(&evaluator, seed, 0.5)
            .select_move(&mut game)
            .expect("no move");
        assert_eq!(m.move_type(), MoveType::EndTurn, "seed {seed}: select_move");
    }
    assert!(found >= 3, "only {found} masked roots in 12 Greedy games");
}

/// The rule is the prior's: with no heuristic weight nothing is masked.
#[test]
fn without_the_prior_the_same_root_is_searched() {
    let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
    let mut game = (0..12)
        .find_map(game_at_a_masked_root)
        .expect("no masked root in 12 Greedy games");
    let (m, targets) =
        agent(&evaluator, 1, 0.0).select_move_with_decomposed_visits(&mut game, usize::MAX);
    assert_ne!(m.expect("no move").move_type(), MoveType::EndTurn);
    assert!(!targets.is_empty());
}

/// A root with a move the prior still values is searched and that move is played.
#[test]
fn a_root_with_a_valued_move_does_not_stop() {
    let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
    let mut game = make_game(3);
    assert!(!only_masked_moves_remain(&game));
    let (m, targets) =
        agent(&evaluator, 3, 0.5).select_move_with_decomposed_visits(&mut game, usize::MAX);
    let m = m.expect("no move");
    assert_ne!(m.move_type(), MoveType::EndTurn);
    assert!(score_move(&game, m.as_ref()) > -100.0);
    assert!(!targets.is_empty());
}
