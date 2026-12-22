use crate::metal_pilot::SequencePath;
use crate::native::{ActorInput, PlanInput};
use crate::{Args, Goal};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[path = "native_batch_metal.rs"]
mod metal;

type Reply = Sender<Result<Vec<f32>, String>>;

enum Request {
    Plan {
        input: PlanInput,
        queued: Instant,
        reply: Reply,
    },
    Act {
        input: ActorInput,
        queued: Instant,
        reply: Reply,
    },
    Sequence(SequenceJob),
}

impl Request {
    fn legal_count(&self) -> usize {
        match self {
            Self::Plan { .. } => 0,
            Self::Act { input, .. } => input.legal.len(),
            Self::Sequence(job) => job.input.legal.len(),
        }
    }

    fn can_batch_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Sequence(a), Self::Sequence(b)) => {
                a.sampling.map(|(temperature, _)| temperature)
                    == b.sampling.map(|(temperature, _)| temperature)
            }
            (Self::Sequence(_), _) | (_, Self::Sequence(_)) => false,
            _ => true,
        }
    }
}

pub(crate) struct NativeBatchClient {
    sender: SyncSender<Request>,
}

impl NativeBatchClient {
    pub(crate) fn plan_scores(&self, obs: Vec<f32>, goals: Vec<Goal>) -> Result<Vec<f32>, String> {
        let (reply, receive) = mpsc::channel();
        self.sender
            .send(Request::Plan {
                input: PlanInput { obs, goals },
                queued: Instant::now(),
                reply,
            })
            .map_err(|_| "Metal coalescer stopped".to_string())?;
        receive
            .recv()
            .map_err(|_| "Metal plan response dropped".to_string())?
    }

    pub(crate) fn actor_scores(
        &self,
        obs: Vec<f32>,
        goal: Goal,
        target: Vec<f32>,
        legal: Vec<[usize; 4]>,
    ) -> Result<Vec<f32>, String> {
        let (reply, receive) = mpsc::channel();
        self.sender
            .send(Request::Act {
                input: ActorInput {
                    obs,
                    goal,
                    target,
                    legal,
                    shared_board: None,
                },
                queued: Instant::now(),
                reply,
            })
            .map_err(|_| "Metal coalescer stopped".to_string())?;
        receive
            .recv()
            .map_err(|_| "Metal actor response dropped".to_string())?
    }

    pub(crate) fn sequence(
        &self,
        input: ActorInput,
        sampling: Option<(f32, u64)>,
    ) -> Result<SequencePath, String> {
        let (reply, receive) = mpsc::channel();
        self.sender
            .send(Request::Sequence(SequenceJob {
                input,
                sampling,
                reply,
            }))
            .map_err(|_| "Metal coalescer stopped".to_string())?;
        receive
            .recv()
            .map_err(|_| "Metal sequence response dropped".to_string())?
    }
}

pub(crate) struct NativeBatchPool {
    sender: Option<SyncSender<Request>>,
    dispatcher: JoinHandle<Value>,
}

impl NativeBatchPool {
    pub(crate) fn start(directory: &str, model: &str, args: &Args) -> Result<Self, String> {
        metal::start_metal(directory, model, args)
    }

    pub(crate) fn client(&self) -> NativeBatchClient {
        NativeBatchClient {
            sender: self.sender.as_ref().unwrap().clone(),
        }
    }

    pub(crate) fn finish(mut self) -> Result<Value, String> {
        self.sender.take();
        self.dispatcher
            .join()
            .map_err(|_| "Metal coalescer panicked".into())
    }
}

struct ActorJob {
    input: ActorInput,
    queued: Instant,
    reply: Reply,
}
struct PlanJob {
    input: PlanInput,
    queued: Instant,
    reply: Reply,
}

type SequenceReply = Sender<Result<SequencePath, String>>;

struct SequenceJob {
    input: ActorInput,
    sampling: Option<(f32, u64)>,
    reply: SequenceReply,
}

struct DispatchStats {
    actor_queue_ns: u128,
    plan_queue_ns: u128,
    actor_requests: u64,
    plan_requests: u64,
    mixed_dispatches: u64,
    fused_dispatches: u64,
    actor_batch_histogram: Vec<u64>,
    plan_batch_histogram: Vec<u64>,
    sequence_requests: u64,
    sequence_dispatches: u64,
}

impl DispatchStats {
    fn new(max_batch: usize) -> Self {
        Self {
            actor_queue_ns: 0,
            plan_queue_ns: 0,
            actor_requests: 0,
            plan_requests: 0,
            mixed_dispatches: 0,
            fused_dispatches: 0,
            actor_batch_histogram: vec![0; max_batch + 1],
            plan_batch_histogram: vec![0; max_batch + 1],
            sequence_requests: 0,
            sequence_dispatches: 0,
        }
    }
}
