//! Search: MCTS variants (plain, Gumbel, heuristic, macro-goal) and the
//! opening book / policy assembly / agent wiring around them. Orchestration,
//! not a domain — cuts across combat/movement/economy/belief the same way
//! each of those buckets' own `derived.rs` cuts across complexity.

pub mod book;
pub mod brain;
pub mod goal_aux;
pub mod gumbel_mcts;
pub mod gumbel_qtransform;
pub mod heuristic_mcts;
pub mod lane;
pub mod macro_agent;
pub mod macro_exec;
pub mod macro_mcts;
#[path = "macro_search/belief.rs"]
mod macro_belief;
pub mod mcts;
pub mod mcts_common;
pub mod mcts_types;
pub mod mcts_zero;
pub mod micro_mcts;
pub mod net_root;
pub mod policy_composer;
pub mod unit_goals;
