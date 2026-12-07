pub mod book;
pub mod brain;
pub mod curriculum;
pub mod decision_trace;
pub mod eval_backend;
pub mod eval_server;
pub mod evaluator;
pub mod features;
pub mod gumbel_mcts;
pub mod gumbel_qtransform;
pub mod heuristic_mcts;
pub mod mapper;
pub mod mcts;
pub mod mcts_common;
pub mod mcts_types;
pub mod mcts_zero;
pub mod network;
#[cfg(feature = "metal-eval")]
pub mod metal_network;
pub mod scoring;
pub mod strategist_input;
pub mod strategist;
pub mod policy_composer;
pub mod reward;
pub use evaluator::evaluate_state;
pub use mcts::{MctsAgent, MctsAnalysis, MoveEvaluation};

#[cfg(frozen_strategist)]
include!(concat!(env!("OUT_DIR"), "/incumbent/include.rs"));
