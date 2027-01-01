use super::*;
use crate::metal_pilot::{MetalPilot, Pending};
use std::sync::mpsc::{TryRecvError, sync_channel};

struct Envelope {
    plans: Vec<PlanJob>,
    actors: Vec<ActorJob>,
}

struct InFlight {
    pending: Pending,
    plans: Vec<Reply>,
    actors: Vec<Reply>,
}

struct Config {
    workers: usize,
    max_batch: usize,
    max_work: usize,
    coalesce: Duration,
}

pub(super) fn start_metal(
    directory: &str,
    model: &str,
    args: &Args,
) -> Result<NativeBatchPool, String> {
    let (sender, receiver) = mpsc::sync_channel(128);
    let (ready, startup) = mpsc::sync_channel(1);
    let directory = directory.to_owned();
    let model = model.to_owned();
    let config = Config {
        workers: args.native_evaluators,
        max_batch: args.native_batch_size,
        max_work: args.native_batch_work,
        coalesce: Duration::from_micros(args.native_coalesce_us),
    };
    let handle = thread::spawn(move || run_coalescer(directory, model, receiver, config, ready));
    let result = startup
        .recv()
        .map_err(|_| "Metal coalescer startup failed".to_string())?;
    result?;
    Ok(NativeBatchPool {
        sender: Some(sender),
        dispatcher: handle,
    })
}

fn run_coalescer(
    directory: String,
    model: String,
    receiver: Receiver<Request>,
    config: Config,
    ready: SyncSender<Result<(), String>>,
) -> Value {
    let Config {
        workers,
        max_batch,
        max_work,
        coalesce,
    } = config;
    let mut senders = Vec::new();
    let mut handles = Vec::new();
    let (started, check) = sync_channel(workers);
    for index in 0..workers {
        let (sender, work) = sync_channel::<Envelope>(2);
        let directory = directory.clone();
        let model = model.clone();
        let started = started.clone();
        handles.push(
            thread::Builder::new()
                .name(format!("pilot-metal-{index}"))
                .spawn(move || {
                    let pilot = MetalPilot::load(&directory, &model);
                    let Ok(pilot) = pilot else {
                        let _ = started.send(Err(pilot.err().unwrap_or_default()));
                        return json!({"error":"Metal pilot load failed"});
                    };
                    let _ = started.send(Ok(()));
                    run_worker(pilot, work)
                })
                .expect("Metal pilot worker spawn"),
        );
        senders.push(sender);
    }
    drop(started);
    for _ in 0..workers {
        match check.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                let _ = ready.send(Err(error));
                return json!({"error":"Metal worker startup"});
            }
            Err(_) => {
                let _ = ready.send(Err("Metal worker startup channel closed".into()));
                return json!({"error":"Metal worker startup channel"});
            }
        }
    }
    let _ = ready.send(Ok(()));
    let mut pending = VecDeque::new();
    let mut stats = DispatchStats::new(max_batch);
    let mut dispatched = 0usize;
    loop {
        let first = if let Some(request) = pending.pop_front() {
            request
        } else if let Ok(request) = receiver.recv() {
            request
        } else {
            break;
        };
        let deadline = Instant::now() + coalesce;
        let mut actor_work = first.legal_count();
        let mut batch = vec![first];
        let mut deferred = VecDeque::new();
        while batch.len() < max_batch && actor_work < max_work {
            let next = if let Some(request) = pending.pop_front() {
                Some(request)
            } else {
                receiver
                    .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    .ok()
            };
            let Some(request) = next else { break };
            if actor_work + request.legal_count() > max_work {
                deferred.push_back(request);
                break;
            }
            actor_work += request.legal_count();
            batch.push(request);
        }
        if !deferred.is_empty() {
            deferred.append(&mut pending);
            pending = deferred;
        }
        let index = dispatched % workers;
        dispatched += 1;
        let mut plans = Vec::new();
        let mut actors = Vec::new();
        for request in batch {
            match request {
                Request::Plan {
                    input,
                    queued,
                    reply,
                } => plans.push(PlanJob {
                    input,
                    queued,
                    reply,
                }),
                Request::Act {
                    input,
                    queued,
                    reply,
                } => actors.push(ActorJob {
                    input,
                    queued,
                    reply,
                }),
            }
        }
        stats.plan_batch_histogram[plans.len()] += (!plans.is_empty()) as u64;
        stats.actor_batch_histogram[actors.len()] += (!actors.is_empty()) as u64;
        stats.plan_requests += plans.len() as u64;
        stats.actor_requests += actors.len() as u64;
        stats.plan_queue_ns += plans
            .iter()
            .map(|job| job.queued.elapsed().as_nanos())
            .sum::<u128>();
        stats.actor_queue_ns += actors
            .iter()
            .map(|job| job.queued.elapsed().as_nanos())
            .sum::<u128>();
        stats.mixed_dispatches += (!plans.is_empty() && !actors.is_empty()) as u64;
        stats.fused_dispatches += (!plans.is_empty() && !actors.is_empty()) as u64;
        let envelope = Envelope { plans, actors };
        if let Err(error) = senders[index].send(envelope) {
            fail(error.0, "Metal pilot worker stopped");
        }
    }
    drop(senders);
    let reports = handles
        .into_iter()
        .map(|handle| {
            handle
                .join()
                .unwrap_or_else(|_| json!({"error":"Metal worker panicked"}))
        })
        .collect::<Vec<_>>();
    let max_actor_batch = stats
        .actor_batch_histogram
        .iter()
        .rposition(|&n| n > 0)
        .unwrap_or(0);
    let max_plan_batch = stats
        .plan_batch_histogram
        .iter()
        .rposition(|&n| n > 0)
        .unwrap_or(0);
    json!({"backend":"metal","actor_requests":stats.actor_requests,
        "plan_requests":stats.plan_requests,
        "actor_queue_seconds":stats.actor_queue_ns as f64/1e9,
        "plan_queue_seconds":stats.plan_queue_ns as f64/1e9,
        "mixed_dispatches":stats.mixed_dispatches,
        "fused_dispatches":stats.fused_dispatches,
        "max_observed_batch":max_actor_batch,"max_plan_batch":max_plan_batch,
        "batch_histogram":stats.actor_batch_histogram,
        "plan_batch_histogram":stats.plan_batch_histogram,
        "worker_reports":reports})
}

fn fail(Envelope { plans, actors }: Envelope, error: &str) {
    for reply in plans
        .into_iter()
        .map(|job| job.reply)
        .chain(actors.into_iter().map(|job| job.reply))
    {
        let _ = reply.send(Err(error.into()));
    }
}

fn submit(pilot: &MetalPilot, Envelope { plans, actors }: Envelope) -> Option<InFlight> {
    let (plans, plan_replies): (Vec<_>, Vec<_>) =
        plans.into_iter().map(|job| (job.input, job.reply)).unzip();
    let (actors, actor_replies): (Vec<_>, Vec<_>) =
        actors.into_iter().map(|job| (job.input, job.reply)).unzip();
    match pilot.submit(plans, actors) {
        Ok(pending) => Some(InFlight {
            pending,
            plans: plan_replies,
            actors: actor_replies,
        }),
        Err(error) => {
            for reply in plan_replies.into_iter().chain(actor_replies) {
                let _ = reply.send(Err(error.clone()));
            }
            None
        }
    }
}

fn finish(
    InFlight {
        pending,
        plans,
        actors,
    }: InFlight,
) {
    match pending.finish_scores() {
        Ok((plan_scores, actor_scores))
            if plan_scores.len() == plans.len() && actor_scores.len() == actors.len() =>
        {
            for (reply, scores) in plans.into_iter().zip(plan_scores) {
                let _ = reply.send(Ok(scores));
            }
            for (reply, scores) in actors.into_iter().zip(actor_scores) {
                let _ = reply.send(Ok(scores));
            }
        }
        result => {
            let error = result
                .err()
                .unwrap_or_else(|| "Metal score batch length mismatch".into());
            for reply in plans.into_iter().chain(actors) {
                let _ = reply.send(Err(error.clone()));
            }
        }
    }
}

fn run_worker(pilot: MetalPilot, receiver: Receiver<Envelope>) -> Value {
    let mut pending: VecDeque<InFlight> = VecDeque::new();
    let mut closed = false;
    let depth = std::env::var("POLYFISH_PILOT_INFLIGHT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| (1..=4).contains(value))
        .unwrap_or(3);
    loop {
        if !closed && pending.len() < depth {
            let next = if pending.is_empty() {
                match receiver.recv() {
                    Ok(job) => Some(job),
                    Err(_) => {
                        closed = true;
                        None
                    }
                }
            } else {
                match receiver.try_recv() {
                    Ok(job) => Some(job),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => {
                        closed = true;
                        None
                    }
                }
            };
            if let Some(envelope) = next {
                if let Some(work) = submit(&pilot, envelope) {
                    pending.push_back(work);
                }
                if pending.len() < depth {
                    continue;
                }
            } else if pending.is_empty() && closed {
                break;
            }
        }
        if let Some(work) = pending.pop_front() {
            finish(work);
        }
    }
    let mut report = pilot.timing_report();
    report["inflight_depth"] = json!(depth);
    report
}
