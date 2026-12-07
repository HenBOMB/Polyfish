#![cfg(feature = "world-pilot")]

use super::*;
use frame::{Encoder, Frame};

mod frame;
mod inference;
#[cfg(feature = "world-pilot")]
pub(crate) mod input;

const SCHEMA: &str = "polyfish-graph-pilot-v2";

#[derive(Serialize)]
struct Ply {
    legal: Vec<[usize; 4]>,
    chosen: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    completion_starts: Vec<usize>,
}

#[derive(Serialize)]
struct Turn {
    states: Vec<Frame>,
    plies: Vec<Ply>,
    pre_end: usize,
    reply: Frame,
    outcomes: Vec<f32>,
    mobility: bool,
}

fn first_goal(goals: &[Goal]) -> usize {
    goals.iter().position(|goal| goal.kind == 0).unwrap_or(0)
}

pub(super) use inference::run;
