use crate::metal_pilot::{MetalPilot, SequencePath};
use crate::native::{ActorInput, PlanInput};
use crate::{Args, choice::value_choice};
use serde_json::{Value, json};
use std::collections::VecDeque;

const PLAN_WIDTH: usize = 259;
const IN_FLIGHT: usize = 3;

pub(super) struct NativeEval {
    pilot: MetalPilot,
    batch: usize,
}

impl NativeEval {
    pub(super) fn load(args: &Args) -> Result<Self, String> {
        let weights = args
            .native_model
            .as_deref()
            .ok_or("native arena needs --native-model")?;
        let source = args.model.as_deref().ok_or("native arena needs --model")?;
        Ok(Self {
            pilot: MetalPilot::load(weights, source)?,
            batch: args.native_batch_size,
        })
    }

    pub(super) fn timing_report(&self) -> Value {
        self.pilot.timing_report()
    }

    pub(super) fn plans(&self, inputs: Vec<PlanInput>) -> Result<Vec<(usize, Vec<f32>)>, String> {
        let mut batches = batches(inputs, self.batch);
        let mut pending = VecDeque::new();
        let mut arrays = Vec::new();
        loop {
            for input in batches.by_ref().take(IN_FLIGHT - pending.len()) {
                pending.push_back(self.pilot.submit(input, Vec::new())?);
            }
            let Some(batch) = pending.pop_front() else {
                break;
            };
            arrays.extend(batch.finish_scores()?.0);
        }
        arrays
            .into_iter()
            .map(|scores| {
                let prior: Vec<_> = scores.chunks_exact(PLAN_WIDTH).map(|row| row[0]).collect();
                let value: Vec<_> = scores.chunks_exact(PLAN_WIDTH).map(|row| row[2]).collect();
                if scores.len() % PLAN_WIDTH != 0
                    || prior.iter().chain(&value).any(|x| !x.is_finite())
                {
                    return Err("invalid native plan scores".into());
                }
                let chosen = value_choice(&value, &prior).ok_or("native plan has empty catalog")?;
                let start = chosen * PLAN_WIDTH + 3;
                Ok((chosen, scores[start..(chosen + 1) * PLAN_WIDTH].to_vec()))
            })
            .collect()
    }

    pub(super) fn search(&self, inputs: Vec<ActorInput>) -> Result<Vec<Vec<SequencePath>>, String> {
        let mut batches = batches(inputs, self.batch);
        let mut pending = VecDeque::new();
        let mut result = Vec::new();
        loop {
            for input in batches.by_ref().take(IN_FLIGHT - pending.len()) {
                pending.push_back(self.pilot.submit_sequence(input)?);
            }
            let Some(batch) = pending.pop_front() else {
                break;
            };
            result.extend(batch.finish_sequence()?);
        }
        Ok(result)
    }
}

pub(super) fn paths_json(paths: Vec<SequencePath>) -> Value {
    json!(
        paths
            .into_iter()
            .map(|path| json!({
                "root_index": path.root_index, "moves": path.moves,
                "progress": path.progress, "value": path.value,
            }))
            .collect::<Vec<_>>()
    )
}

fn batches<T>(inputs: Vec<T>, size: usize) -> impl Iterator<Item = Vec<T>> {
    let mut inputs = inputs.into_iter();
    std::iter::from_fn(move || {
        let next: Vec<_> = inputs.by_ref().take(size).collect();
        (!next.is_empty()).then_some(next)
    })
}
