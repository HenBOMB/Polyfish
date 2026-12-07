use crate::Goal;
use crate::native::{ActorInput, PlanInput};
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
}

pub(crate) struct NativeBatchPool {
    sender: Option<SyncSender<Request>>,
    dispatcher: JoinHandle<Value>,
}

impl NativeBatchPool {
    pub(crate) fn start(
        directory: &str,
        model: &str,
        evaluators: usize,
        max_batch: usize,
        max_work: usize,
        coalesce_us: u64,
    ) -> Result<Self, String> {
        metal::start_metal(
            directory,
            model,
            evaluators,
            max_batch,
            max_work,
            coalesce_us,
        )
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

struct DispatchStats {
    actor_queue_ns: u128,
    plan_queue_ns: u128,
    actor_requests: u64,
    plan_requests: u64,
    mixed_dispatches: u64,
    fused_dispatches: u64,
    actor_batch_histogram: Vec<u64>,
    plan_batch_histogram: Vec<u64>,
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
        }
    }
}
