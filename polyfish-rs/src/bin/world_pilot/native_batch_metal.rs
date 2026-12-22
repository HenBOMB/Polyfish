use super::*;
use crate::metal_pilot::{MetalPilot, Pending};
use std::collections::HashSet;
use std::sync::mpsc::{TryRecvError, sync_channel};

#[path = "native_batch_metal_obs_probe.rs"]
mod obs_probe;
use obs_probe::ObsProbe;

enum Envelope {
    Scores {
        plans: Vec<PlanJob>,
        actors: Vec<ActorJob>,
    },
    Sequences(Vec<SequenceJob>),
}

enum InFlight {
    Scores {
        pending: Pending,
        plans: Vec<Reply>,
        actors: Vec<Reply>,
    },
    Sequences {
        pending: Pending,
        replies: Vec<SequenceReply>,
    },
}

struct Config {
    workers: usize,
    max_batch: usize,
    max_work: usize,
    coalesce: Duration,
    search_shape: Option<(usize, usize)>,
}

#[derive(Default)]
struct BatchWorkProfile {
    envelopes: u64,
    real_states: u64,
    padded_states: u64,
    shared_actor_rows: u64,
    real_actor_states: u64,
    padded_actor_states: u64,
    real_goals: u64,
    padded_goals: u64,
    real_moves: u64,
    padded_moves: u64,
    request_cap: u64,
    work_cap: u64,
    move_rejected: u64,
    deadline_underfull: u64,
    coalesce_ns: u128,
    send_block_ns: u128,
}

impl BatchWorkProfile {
    fn report(&self) -> Value {
        json!({"envelopes":self.envelopes,
            "real_states":self.real_states,"padded_states":self.padded_states,
            "shared_actor_rows":self.shared_actor_rows,
            "real_actor_states":self.real_actor_states,
            "padded_actor_states":self.padded_actor_states,
            "real_goals":self.real_goals,"padded_goals":self.padded_goals,
            "real_moves":self.real_moves,"padded_moves":self.padded_moves,
            "request_cap":self.request_cap,"work_cap":self.work_cap,
            "move_rejected":self.move_rejected,
            "deadline_underfull":self.deadline_underfull,
            "coalesce_seconds":self.coalesce_ns as f64/1e9,
            "send_block_seconds":self.send_block_ns as f64/1e9})
    }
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
        search_shape: (args.goal_executor == crate::GoalExecutor::A1)
            .then_some((args.search_width, args.search_depth)),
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
        search_shape,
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
                    let pilot = match search_shape {
                        Some((width, depth)) => {
                            MetalPilot::load_for_search(&directory, &model, width, depth)
                        }
                        None => MetalPilot::load(&directory, &model),
                    };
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
    let mut work_profile = BatchWorkProfile::default();
    let mut sequence_coalesce_ns = 0u128;
    let mut sequence_send_block_ns = 0u128;
    let mut deferred_requests = 0u64;
    let skip_incompatible = std::env::var("POLYFISH_PILOT_COALESCE_INTERLEAVED").as_deref() == Ok("1");
    let compact_states = std::env::var("POLYFISH_PILOT_COMPACT_STATES")
        .map(|value| value != "0")
        .unwrap_or(true);
    let move_bucket = std::env::var("POLYFISH_PILOT_MOVE_BUCKET")
        .unwrap_or_else(|_| "256".to_owned())
        .parse::<usize>()
        .ok()
        .filter(|value| *value >= 256 && value.is_power_of_two());
    let mut obs_probe = std::env::var_os("POLYFISH_PILOT_OBS_PROBE").map(|_| {
        let capacity = std::env::var("POLYFISH_PILOT_OBS_PROBE_CAP")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(4096);
        ObsProbe::new(capacity)
    });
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
        let coalesce_started = Instant::now();
        let mut move_rejected = false;
        let mut separate_dispatch = false;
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
            if !batch[0].can_batch_with(&request) {
                if skip_incompatible {
                    deferred.push_back(request);
                    deferred_requests += 1;
                    continue;
                }
                pending.push_front(request);
                separate_dispatch = true;
                break;
            }
            if actor_work + request.legal_count() > max_work {
                deferred.push_back(request);
                move_rejected = true;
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
        if matches!(batch[0], Request::Sequence(_)) {
            let jobs = batch
                .into_iter()
                .map(|request| match request {
                    Request::Sequence(job) => job,
                    _ => unreachable!("sequence requests are batched separately"),
                })
                .collect::<Vec<_>>();
            stats.sequence_requests += jobs.len() as u64;
            stats.sequence_dispatches += 1;
            sequence_coalesce_ns += coalesce_started.elapsed().as_nanos();
            let send_started = Instant::now();
            if let Err(error) = senders[index].send(Envelope::Sequences(jobs)) {
                fail(error.0, "Metal pilot worker stopped");
            }
            sequence_send_block_ns += send_started.elapsed().as_nanos();
            continue;
        }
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
                Request::Sequence(_) => unreachable!("sequence requests are batched separately"),
            }
        }
        work_profile.envelopes += 1;
        let mut groups = HashSet::new();
        let shared_rows = actors
            .iter()
            .filter(|job| {
                job.input
                    .shared_board
                    .is_some_and(|board| !groups.insert(board))
            })
            .count();
        work_profile.shared_actor_rows += shared_rows as u64;
        work_profile.real_states += (plans.len() + actors.len() - shared_rows) as u64;
        work_profile.real_actor_states += actors.len() as u64;
        let actor_states = if actors.is_empty() {
            0
        } else {
            actors.len().next_power_of_two()
        };
        let plan_states = if plans.is_empty() {
            0
        } else {
            plans.len().next_power_of_two()
        };
        work_profile.padded_actor_states += actor_states as u64;
        let state_count = if compact_states {
            actors.len() + plans.len() - shared_rows
        } else {
            actor_states + plan_states
        };
        work_profile.padded_states += state_count.next_power_of_two() as u64;
        let goals: usize = plans.iter().map(|job| job.input.goals.len()).sum();
        let moves: usize = actors.iter().map(|job| job.input.legal.len()).sum();
        work_profile.real_goals += goals as u64;
        work_profile.padded_goals += if goals == 0 {
            0
        } else {
            goals.next_power_of_two()
        } as u64;
        work_profile.real_moves += moves as u64;
        work_profile.padded_moves += if moves == 0 {
            0
        } else if let Some(bucket) = move_bucket.filter(|bucket| moves > *bucket) {
            moves.div_ceil(bucket) * bucket
        } else {
            moves.next_power_of_two()
        } as u64;
        work_profile.request_cap += (plans.len() + actors.len() >= max_batch) as u64;
        work_profile.work_cap += (actor_work >= max_work) as u64;
        work_profile.move_rejected += move_rejected as u64;
        work_profile.deadline_underfull += (plans.len() + actors.len() < max_batch
            && actor_work < max_work
            && !move_rejected
            && !separate_dispatch) as u64;
        work_profile.coalesce_ns += coalesce_started.elapsed().as_nanos();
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
        if let Some(probe) = obs_probe.as_mut() {
            probe.record(&plans, &actors, index);
        }
        let envelope = Envelope::Scores { plans, actors };
        let send_started = Instant::now();
        if let Err(error) = senders[index].send(envelope) {
            fail(error.0, "Metal pilot worker stopped");
        }
        work_profile.send_block_ns += send_started.elapsed().as_nanos();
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
        "sequence_requests":stats.sequence_requests,"sequence_dispatches":stats.sequence_dispatches,
        "sequence_coalesce_seconds":sequence_coalesce_ns as f64/1e9,
        "sequence_send_block_seconds":sequence_send_block_ns as f64/1e9,
        "deferred_interleaved_requests":deferred_requests,
        "search_width":search_shape.map(|(width, _)| width),
        "search_depth":search_shape.map(|(_, depth)| depth),
        "actor_queue_seconds":stats.actor_queue_ns as f64/1e9,
        "plan_queue_seconds":stats.plan_queue_ns as f64/1e9,
        "mixed_dispatches":stats.mixed_dispatches,
        "fused_dispatches":stats.fused_dispatches,
        "max_observed_batch":max_actor_batch,"max_plan_batch":max_plan_batch,
        "batch_histogram":stats.actor_batch_histogram,
        "plan_batch_histogram":stats.plan_batch_histogram,
        "batch_work":work_profile.report(),
        "worker_reports":reports,"observation_probe":obs_probe.map(|probe| probe.report())})
}

fn fail(envelope: Envelope, error: &str) {
    match envelope {
        Envelope::Scores { plans, actors } => {
            for reply in plans
                .into_iter()
                .map(|job| job.reply)
                .chain(actors.into_iter().map(|job| job.reply))
            {
                let _ = reply.send(Err(error.into()));
            }
        }
        Envelope::Sequences(jobs) => {
            for job in jobs {
                let _ = job.reply.send(Err(error.into()));
            }
        }
    }
}

fn submit(pilot: &MetalPilot, envelope: Envelope) -> Option<InFlight> {
    match envelope {
        Envelope::Scores { plans, actors } => {
            let (plans, plan_replies): (Vec<_>, Vec<_>) =
                plans.into_iter().map(|job| (job.input, job.reply)).unzip();
            let (actors, actor_replies): (Vec<_>, Vec<_>) =
                actors.into_iter().map(|job| (job.input, job.reply)).unzip();
            match pilot.submit(plans, actors) {
                Ok(pending) => Some(InFlight::Scores {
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
        Envelope::Sequences(jobs) => {
            let temperature = jobs[0].sampling.map(|(temperature, _)| temperature);
            let mut seeds = Vec::new();
            let (inputs, replies): (Vec<_>, Vec<_>) = jobs
                .into_iter()
                .map(|job| {
                    if let Some((_, seed)) = job.sampling {
                        seeds.push(seed);
                    }
                    (job.input, job.reply)
                })
                .unzip();
            let submitted = match temperature {
                Some(temperature) => {
                    pilot.submit_sequence_with_root_sampling(inputs, temperature, &seeds)
                }
                None => pilot.submit_sequence(inputs),
            };
            match submitted {
                Ok(pending) => Some(InFlight::Sequences { pending, replies }),
                Err(error) => {
                    for reply in replies {
                        let _ = reply.send(Err(error.clone()));
                    }
                    None
                }
            }
        }
    }
}

fn finish(pilot: &MetalPilot, work: InFlight) {
    match work {
        InFlight::Scores {
            pending,
            plans,
            actors,
        } => match pending.finish_scores() {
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
        },
        InFlight::Sequences { pending, replies } => match pending.finish_sequence(pilot) {
            Ok(rows) if rows.len() == replies.len() => {
                for (reply, paths) in replies.into_iter().zip(rows) {
                    let winner = paths
                        .into_iter()
                        .next()
                        .ok_or_else(|| "Metal sequence batch returned no legal root".into());
                    let _ = reply.send(winner);
                }
            }
            result => {
                let error = result
                    .err()
                    .unwrap_or_else(|| "Metal sequence batch length mismatch".into());
                for reply in replies {
                    let _ = reply.send(Err(error.clone()));
                }
            }
        },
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
            finish(&pilot, work);
        }
    }
    let mut report = pilot.timing_report();
    report["inflight_depth"] = json!(depth);
    report
}
