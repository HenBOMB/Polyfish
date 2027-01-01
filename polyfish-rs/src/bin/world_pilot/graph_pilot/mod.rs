#![cfg(feature = "world-pilot")]

use trajectory::{TrajectorySink, file_game};
mod trajectory;
use super::*;
use polyfish::ai::strategist::Strategist;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::time::Instant;

use frame::Frame;

mod comparison;
mod frame;
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
mod inference;
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
pub(crate) mod input;
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
#[path = "portfolio/main.rs"]
mod portfolio;
mod ppo;
mod replay;
mod strategist;

const SCHEMA: &str = "polyfish-graph-pilot-v2";

#[derive(Serialize)]
struct Ply {
    legal: Vec<[usize; 4]>,
    chosen: usize,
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

pub(super) fn run(args: &Args) -> Result<(), String> {
    match args.mode {
        Mode::StrategistReplay => replay::strategist_replay(args),
        Mode::GraphReplay => replay::replay(args),
        Mode::PpoCollect => ppo::run(args),
        #[cfg(all(feature = "metal-eval", target_os = "macos"))]
        Mode::GraphPortfolio => portfolio::run(args),
        #[cfg(all(feature = "metal-eval", target_os = "macos"))]
        Mode::GraphMirror | Mode::GraphParity => inference::run(args),
        #[cfg(not(all(feature = "metal-eval", target_os = "macos")))]
        Mode::GraphPortfolio | Mode::GraphMirror | Mode::GraphParity => {
            Err("this mode requires a macOS build with --features world-pilot,metal-eval".into())
        }
    }
}

#[cfg(all(feature = "metal-eval", target_os = "macos"))]
fn pack_base64(frame: &Frame) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::new();
    for f in frame
        .observation
        .iter()
        .chain(frame.nodes.iter().flatten())
        .chain(frame.village.iter())
    {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    let mut result = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        result.push(ALPHABET[((n >> 18) & 63) as usize] as char);
        result.push(ALPHABET[((n >> 12) & 63) as usize] as char);
        result.push(if chunk.len() > 1 {
            ALPHABET[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        result.push(if chunk.len() > 2 {
            ALPHABET[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    result
}

fn graph_output(args: &Args) -> Result<&Path, String> {
    let output = Path::new(args.output.as_deref().ok_or("collection needs --output")?);
    fs::create_dir_all(output).map_err(|e| e.to_string())?;
    Ok(output)
}

fn pool(args: &Args) -> Result<rayon::ThreadPool, String> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.native_workers.max(1))
        .build()
        .map_err(|e| e.to_string())
}
