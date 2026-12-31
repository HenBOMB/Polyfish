use super::*;

#[path = "comparison.rs"]
mod comparison;

pub(crate) use native::run;

mod native {
    use super::super::input;
    use super::*;
    use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
    use std::time::Duration;
    use tch::{CModule, Device, IValue, Tensor};

    #[derive(Deserialize)]
    struct Manifest {
        schema: String,
        latent: usize,
        packed: Option<usize>,
        input_schema: Option<String>,
        roads: bool,
        villages: bool,
        #[serde(default)]
        compact_base: bool,
        #[serde(default)]
        mixed_dispatch: bool,
        #[serde(default)]
        bucket_shapes: bool,
        #[serde(default)]
        compact_units: bool,
    }

    enum Query {
        Plan(Vec<Goal>),
        Act(Goal, Vec<f32>, Vec<[usize; 4]>),
    }

    type Reply = Result<Vec<f32>, String>;

    #[derive(Default, Serialize)]
    struct DispatchTimes {
        prep_seconds: f64,
        forward_seconds: f64,
        readback_seconds: f64,
        scatter_seconds: f64,
        items: usize,
    }

    enum ModelInput {
        Packed(Vec<f32>),
        Structured(input::Input),
    }

    struct Request {
        input: ModelInput,
        query: Query,
        reply: Sender<Reply>,
    }

    enum Backend {
        Torch(SyncSender<Request>),
        #[cfg(feature = "metal-eval")]
        Metal(crate::native_batch::NativeBatchClient),
    }

    pub(super) struct Client {
        backend: Backend,
        pub(super) latent: usize,
        pub(super) roads: bool,
        structured: bool,
        compact_base: bool,
        compact_units: bool,
    }

    impl Client {
        fn invoke(&self, frame: &Frame, query: Query) -> Reply {
            let send = match &self.backend {
                Backend::Torch(send) => send,
                #[cfg(feature = "metal-eval")]
                Backend::Metal(client) => {
                    let obs = frame.pack_compact();
                    return match query {
                        Query::Plan(goals) => client.plan_scores(obs, goals),
                        Query::Act(goal, target, moves) => {
                            client.actor_scores(obs, goal, target, moves)
                        }
                    };
                }
            };
            let (reply, receive) = mpsc::channel();
            send.send(Request {
                input: if self.compact_base {
                    let mut row = input::Input::from_frame_unpadded(frame);
                    if self.compact_units {
                        row.append_units();
                    }
                    ModelInput::Structured(row)
                } else if self.structured {
                    ModelInput::Structured(input::Input::from_frame(frame))
                } else {
                    ModelInput::Packed(frame.pack())
                },
                query,
                reply,
            })
            .map_err(|_| "graph dispatch stopped")?;
            receive.recv().map_err(|_| "graph inference stopped")?
        }

        pub(super) fn plan(&self, frame: &Frame, goals: &[Goal]) -> Reply {
            self.invoke(frame, Query::Plan(goals.to_vec()))
        }

        pub(super) fn act(
            &self,
            frame: &Frame,
            goal: &Goal,
            target: &[f32],
            moves: &[[usize; 4]],
        ) -> Reply {
            self.invoke(
                frame,
                Query::Act(goal.clone(), target.to_vec(), moves.to_vec()),
            )
        }

        #[cfg(all(feature = "metal-eval", target_os = "macos"))]
        pub(super) fn sequence(
            &self,
            frame: &Frame,
            goal: &Goal,
            target: &[f32],
            legal: &[[usize; 4]],
            sampling: Option<(f32, u64)>,
        ) -> Result<crate::metal_pilot::SequencePath, String> {
            let Backend::Metal(client) = &self.backend else {
                return Err("A1 sequence search requires the Metal backend".into());
            };
            client.sequence(
                crate::native::ActorInput {
                    obs: frame.pack_compact(),
                    goal: goal.clone(),
                    target: target.to_vec(),
                    legal: legal.to_vec(),
                    shared_board: None,
                },
                sampling,
            )
        }
    }

    fn goal_code(g: &Goal) -> [i64; 3] {
        [
            g.kind as i64,
            if g.tile < 0 { 121 } else { g.tile as i64 },
            g.reserve as i64,
        ]
    }

    fn tensor<T: tch::kind::Element>(values: &[T], width: usize, device: Device) -> Tensor {
        Tensor::from_slice(values)
            .reshape([-1, width as i64])
            .to_device(device)
    }

    fn batch_input(batch: &[Request], device: Device, boards: usize) -> IValue {
        match &batch[0].input {
            ModelInput::Packed(first) => {
                let values: Vec<_> = batch
                    .iter()
                    .flat_map(|request| match &request.input {
                        ModelInput::Packed(row) => row.iter().copied(),
                        ModelInput::Structured(_) => unreachable!("one format per model"),
                    })
                    .collect();
                IValue::Tensor(tensor(&values, first.len(), device))
            }
            ModelInput::Structured(_) => {
                let max_nodes = batch
                    .iter()
                    .map(|request| match &request.input {
                        ModelInput::Structured(row) => row.nodes.len(),
                        ModelInput::Packed(_) => unreachable!("one format per model"),
                    })
                    .max()
                    .unwrap();
                let node_count = max_nodes.div_ceil(16) * 16;
                let mut map = Vec::new();
                let mut summary = Vec::new();
                let mut edges = Vec::new();
                let mut nodes = Vec::new();
                let mut unit_indices = Vec::new();
                for request in batch {
                    let ModelInput::Structured(row) = &request.input else {
                        unreachable!("one format per model");
                    };
                    map.extend_from_slice(&row.map);
                    summary.extend_from_slice(&row.summary);
                    edges.extend_from_slice(row.edges.as_flattened());
                    nodes.extend_from_slice(row.nodes.as_flattened());
                    if let Some(indices) = &row.unit_indices {
                        unit_indices.extend_from_slice(indices);
                    }
                    edges.resize(edges.len() + (node_count - row.nodes.len()) * 3, -1);
                    nodes.resize(
                        nodes.len() + (node_count - row.nodes.len()) * input::NODE_FIELDS,
                        0.0,
                    );
                }
                map.resize(boards * input::MAP_CHANNELS * frame::BOARD, 0.0);
                summary.resize(boards * input::SUMMARY_WIDTH, 0.0);
                edges.resize(boards * node_count * 3, -1);
                nodes.resize(boards * node_count * input::NODE_FIELDS, 0.0);
                let mut inputs = vec![
                    IValue::Tensor(
                        Tensor::from_slice(&map)
                            .reshape([-1, input::MAP_CHANNELS as i64, 11, 11])
                            .to_device(device),
                    ),
                    IValue::Tensor(tensor(&summary, input::SUMMARY_WIDTH, device)),
                    IValue::Tuple(vec![
                        IValue::Tensor(
                            Tensor::from_slice(&edges)
                                .reshape([-1, node_count as i64, 3])
                                .to_device(device),
                        ),
                        IValue::Tensor(
                            Tensor::from_slice(&nodes)
                                .reshape([-1, node_count as i64, input::NODE_FIELDS as i64])
                                .to_device(device),
                        ),
                    ]),
                ];
                if !unit_indices.is_empty() {
                    unit_indices.resize(boards * frame::BOARD, -1);
                    inputs.push(IValue::Tensor(tensor(&unit_indices, frame::BOARD, device)));
                }
                IValue::Tuple(inputs)
            }
        }
    }

    fn dispatch(
        model: &CModule,
        batch: &[Request],
        device: Device,
        latent: usize,
        plan: bool,
        timing: &mut DispatchTimes,
    ) -> Reply {
        let started = Instant::now();
        let x = batch_input(batch, device, batch.len());
        let mut goals = Vec::new();
        let mut owners = Vec::new();
        let mut moves = Vec::new();
        let mut targets: Vec<f32> = Vec::new();
        for (index, request) in batch.iter().enumerate() {
            match &request.query {
                Query::Plan(catalog) => {
                    owners.extend(std::iter::repeat_n(index as i64, catalog.len()));
                    for goal in catalog {
                        goals.extend(goal_code(goal));
                    }
                }
                Query::Act(goal, target, legal) => {
                    goals.extend(goal_code(goal));
                    targets.extend(target);
                    owners.extend(std::iter::repeat_n(index as i64, legal.len()));
                    moves.extend(legal.iter().flatten().map(|&v| v as i64));
                }
            }
        }
        let g = IValue::Tensor(tensor(&goals, 3, device));
        let owners = IValue::Tensor(Tensor::from_slice(&owners).to_device(device));
        let actor_args = (!plan).then(|| {
            [
                IValue::Tensor(tensor(&targets, latent, device)),
                IValue::Tensor(tensor(&moves, 4, device)),
            ]
        });
        timing.prep_seconds += started.elapsed().as_secs_f64();
        timing.items += if plan {
            goals.len() / 3
        } else {
            moves.len() / 4
        };
        let forward = Instant::now();
        let values = tch::no_grad(|| {
            if let Some([targets, moves]) = actor_args {
                model.method_is("moves", &[x, g, targets, moves, owners])
            } else {
                model.method_is("plans", &[x, g, owners])
            }
        })
        .map_err(|e| e.to_string())?;
        timing.forward_seconds += forward.elapsed().as_secs_f64();
        let IValue::Tensor(values) = values else {
            return Err("graph output must be a tensor".into());
        };
        let readback = Instant::now();
        let output = Vec::<f32>::try_from(values.to_device(Device::Cpu).flatten(0, -1))
            .map_err(|e| e.to_string());
        timing.readback_seconds += readback.elapsed().as_secs_f64();
        output
    }

    fn dispatch_mixed(
        model: &CModule,
        batch: &[Request],
        device: Device,
        latent: usize,
        timing: &mut DispatchTimes,
        bucket_shapes: bool,
    ) -> Reply {
        let started = Instant::now();
        let boards = if bucket_shapes {
            batch.len().div_ceil(16) * 16
        } else {
            batch.len()
        };
        let input = batch_input(batch, device, boards);
        let method = if matches!(&input, IValue::Tuple(parts) if parts.len() == 4) {
            "compact_mixed"
        } else {
            "mixed"
        };
        let mut plan_goals = Vec::new();
        let mut plan_owners = Vec::new();
        let mut actor_goals = Vec::new();
        let mut targets = Vec::new();
        let mut moves = Vec::new();
        let mut move_owners = Vec::new();
        for (index, request) in batch.iter().enumerate() {
            match &request.query {
                Query::Plan(catalog) => {
                    plan_goals.extend(catalog.iter().flat_map(goal_code));
                    plan_owners.extend(std::iter::repeat_n(index as i64, catalog.len()));
                    actor_goals.extend([0, 0, 0]);
                    targets.resize(targets.len() + latent, 0.0);
                }
                Query::Act(goal, target, legal) => {
                    actor_goals.extend(goal_code(goal));
                    targets.extend_from_slice(target);
                    moves.extend(legal.iter().flatten().map(|&v| v as i64));
                    move_owners.extend(std::iter::repeat_n(index as i64, legal.len()));
                }
            }
        }
        let real_goals = plan_owners.len();
        let real_moves = move_owners.len();
        if bucket_shapes {
            let goal_rows = real_goals.div_ceil(32).max(1) * 32;
            let move_rows = real_moves.div_ceil(128).max(1) * 128;
            plan_goals.resize(goal_rows * 3, 0);
            plan_owners.resize(goal_rows, 0);
            actor_goals.resize(boards * 3, 0);
            targets.resize(boards * latent, 0.0);
            moves.resize(move_rows * 4, 0);
            move_owners.resize(move_rows, 0);
        }
        let actor_start = plan_owners.len() * (latent + 3);
        let inputs = [
            input,
            IValue::Tensor(tensor(&plan_goals, 3, device)),
            IValue::Tensor(Tensor::from_slice(&plan_owners).to_device(device)),
            IValue::Tensor(tensor(&actor_goals, 3, device)),
            IValue::Tensor(tensor(&targets, latent, device)),
            IValue::Tensor(tensor(&moves, 4, device)),
            IValue::Tensor(Tensor::from_slice(&move_owners).to_device(device)),
        ];
        timing.prep_seconds += started.elapsed().as_secs_f64();
        timing.items += real_goals + real_moves;
        let forward = Instant::now();
        let output =
            tch::no_grad(|| model.method_is(method, &inputs)).map_err(|e| e.to_string())?;
        timing.forward_seconds += forward.elapsed().as_secs_f64();
        let IValue::Tensor(values) = output else {
            return Err("mixed graph output must be a tensor".into());
        };
        let readback = Instant::now();
        let mut output =
            Vec::<f32>::try_from(values.to_device(Device::Cpu)).map_err(|e| e.to_string())?;
        timing.readback_seconds += readback.elapsed().as_secs_f64();
        let real_plan_outputs = real_goals * (latent + 3);
        if output.len() < actor_start + real_moves {
            return Err("mixed graph output shape differs".into());
        }
        output.copy_within(actor_start..actor_start + real_moves, real_plan_outputs);
        output.truncate(real_plan_outputs + real_moves);
        Ok(output)
    }

    fn scatter(batch: Vec<Request>, result: Reply, latent: usize, timing: &mut DispatchTimes) {
        let started = Instant::now();
        let mut offset = 0;
        for req in batch {
            let width = match req.query {
                Query::Plan(g) => g.len() * (latent + 3),
                Query::Act(_, _, m) => m.len(),
            };
            let reply = result.as_ref().map_err(Clone::clone).and_then(|values| {
                values
                    .get(offset..offset + width)
                    .map(|slice| slice.to_vec())
                    .ok_or_else(|| "graph output shape differs".into())
            });
            let _ = req.reply.send(reply);
            offset += width;
        }
        timing.scatter_seconds += started.elapsed().as_secs_f64();
    }

    fn eval_queue(
        model: CModule,
        receive: Receiver<Request>,
        device: Device,
        latent: usize,
        max_batch: usize,
        coalesce: Duration,
        mixed_dispatch: bool,
        bucket_shapes: bool,
    ) -> serde_json::Value {
        let mut stats = [0usize; 4];
        let [mut plan_times, mut actor_times] =
            [DispatchTimes::default(), DispatchTimes::default()];
        let mut mixed_times = DispatchTimes::default();
        let mut mixed_batches = 0;
        let mut coalesce_seconds = 0.0;
        while let Ok(first) = receive.recv() {
            let gather = Instant::now();
            let deadline = gather + coalesce;
            let mut batch = vec![first];
            while batch.len() < max_batch {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let next = if remaining.is_zero() {
                    receive.try_recv().ok()
                } else {
                    receive.recv_timeout(remaining).ok()
                };
                match next {
                    Some(req) => batch.push(req),
                    None => break,
                }
            }
            coalesce_seconds += gather.elapsed().as_secs_f64();
            let (mut plans, acts): (Vec<_>, Vec<_>) = batch
                .into_iter()
                .partition(|r| matches!(r.query, Query::Plan(_)));
            if mixed_dispatch && (bucket_shapes || (!plans.is_empty() && !acts.is_empty())) {
                let plan_states = plans.len();
                stats[1] += plan_states;
                stats[3] += acts.len();
                plans.extend(acts);
                mixed_batches += 1;
                let result = dispatch_mixed(
                    &model,
                    &plans,
                    device,
                    latent,
                    &mut mixed_times,
                    bucket_shapes,
                );
                scatter(plans, result, latent, &mut mixed_times);
                continue;
            }
            for (plan, batch) in [(true, plans), (false, acts)] {
                if batch.is_empty() {
                    continue;
                }
                let i = usize::from(!plan);
                stats[2 * i] += 1;
                stats[2 * i + 1] += batch.len();
                let timing = if plan {
                    &mut plan_times
                } else {
                    &mut actor_times
                };
                let result = dispatch(&model, &batch, device, latent, plan, timing);
                scatter(batch, result, latent, timing);
            }
        }
        json!({"plan_dispatches":stats[0],"plan_requests":stats[1],"actor_dispatches":stats[2],
            "actor_requests":stats[3],"coalesce_seconds":coalesce_seconds,
            "plan_timing":plan_times,"actor_timing":actor_times,
            "mixed_dispatches":mixed_batches,"mixed_timing":mixed_times})
    }

    pub(super) fn select(
        args: &Args,
        goals: &[Goal],
        plans: &[f32],
        latent: usize,
    ) -> Result<usize, String> {
        if plans.len() != goals.len() * (latent + 3) || plans.iter().any(|x| !x.is_finite()) {
            return Err("invalid graph plan output".into());
        }
        let rows: Vec<_> = plans.chunks_exact(latent + 3).collect();
        let values: Vec<_> = rows.iter().map(|r| r[2]).collect();
        let proposal: Vec<_> = rows.iter().map(|r| r[0]).collect();
        let chosen = choice::value_choice(&values, &proposal).ok_or("empty graph goal catalog")?;
        let direct: Vec<_> = rows.iter().map(|r| r[1]).collect();
        choice::select(
            goals,
            Some(&json!({"values":values,"proposal":proposal,"direct":direct,"chosen":chosen})),
            args.goal_choice,
            args.goal_margin,
        )
    }

    pub(super) fn best(scores: &[f32]) -> Result<usize, String> {
        if scores.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite graph actor score".into());
        }
        (0..scores.len())
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(b.cmp(&a)))
            .ok_or("empty actor scores".into())
    }

    fn parity(args: &Args, client: &Client) -> Result<(), String> {
        for entry in seeds(args)? {
            let game = seed_game(entry, args.max_turns);
            let pov = game.current_player_id();
            let view = polyfish::research::observation(&game, pov);
            let goals = catalog(&view.state, pov);
            let mut encoder = Encoder::new(client.roads);
            let frame = encoder.observed_frame(&game, &view.state, pov, false)?;
            let plans = client.plan(&frame, &goals)?;
            let chosen = select(args, &goals, &plans, client.latent)?;
            let start = chosen * (client.latent + 3) + 3;
            let target = &plans[start..start + client.latent];
            let codes: Vec<_> = legal_in_view(&game, &view)
                .iter()
                .map(|mv| move_code(mv.as_ref(), 11))
                .collect();
            let scores = client.act(&frame, &goals[chosen], target, &codes)?;
            let picked = best(&scores)?;
            let model_input = client.structured.then(|| input::Input::from_frame(&frame));
            println!(
                "{}",
                json!({"schema":SCHEMA, "seed":entry.seed, "seat":pov,
                "frame":frame, "goals":goals, "goal":chosen, "moves":codes, "plan":plans,
                "actor":scores, "picked":picked, "model_input":model_input})
            );
        }
        Ok(())
    }

    type Finish = Box<dyn FnOnce() -> Result<Value, String>>;

    #[cfg(feature = "metal-eval")]
    fn start_metal(args: &Args) -> Result<(Client, String, Finish), String> {
        if args.goal_executor == GoalExecutor::A1
            && std::env::var_os("POLYFISH_LATENT_PROPOSAL").is_none()
        {
            return Err("A1 self-play requires POLYFISH_LATENT_PROPOSAL".into());
        }
        let directory = args
            .native_model
            .as_deref()
            .ok_or("graph Metal needs --native-model artifact directory")?;
        let model = args
            .model
            .as_deref()
            .ok_or("graph Metal needs --model source checkpoint")?;
        let manifest: Value = serde_json::from_slice(
            &std::fs::read(std::path::Path::new(directory).join("metal_manifest.json"))
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        if manifest["input_schema"] != input::SCHEMA || manifest["architecture"] != "units256" {
            return Err("graph Metal needs a units256 structured artifact".into());
        }
        let pool = crate::native_batch::NativeBatchPool::start(directory, model, args)?;
        let client = Client {
            backend: Backend::Metal(pool.client()),
            latent: 256,
            roads: false,
            structured: true,
            compact_base: false,
            compact_units: false,
        };
        Ok((client, "Metal".into(), Box::new(move || pool.finish())))
    }

    #[cfg(not(feature = "metal-eval"))]
    fn start_metal(_: &Args) -> Result<(Client, String, Finish), String> {
        Err("graph Metal needs --features world-pilot,metal-eval".into())
    }

    fn start_torch(args: &Args) -> Result<(Client, String, Finish), String> {
        let path = std::path::Path::new(
            args.model
                .as_deref()
                .ok_or("graph inference needs --model export.pt")?,
        );
        let manifest: Manifest = serde_json::from_slice(
            &std::fs::read(path.with_extension("json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let valid_input = match manifest.input_schema.as_deref() {
            Some(input::SCHEMA) => manifest.packed.is_none(),
            None => manifest.packed == Some(frame::OBS + frame::NODES * frame::NODE + frame::BOARD),
            _ => false,
        };
        if manifest.schema != SCHEMA
            || manifest.villages
            || !matches!(manifest.latent, 256 | 384)
            || !valid_input
            || ((manifest.compact_base || manifest.mixed_dispatch)
                && manifest.input_schema.is_none())
            || (manifest.bucket_shapes && !manifest.mixed_dispatch)
            || (manifest.compact_units && !(manifest.compact_base && manifest.bucket_shapes))
        {
            return Err("incompatible graph pilot export".into());
        }
        let device = if tch::utils::has_mps() && std::env::var_os("POLYFISH_GRAPH_CPU").is_none() {
            Device::Mps
        } else {
            Device::Cpu
        };
        let mut model = CModule::load_on_device(path, device).map_err(|e| e.to_string())?;
        model.set_eval();
        let (send, receive) = mpsc::sync_channel(args.native_batch_size.max(1) * 4);
        let batch_size = args.native_batch_size.max(1);
        let wait = Duration::from_micros(args.native_coalesce_us);
        let dispatcher = std::thread::spawn(move || {
            eval_queue(
                model,
                receive,
                device,
                manifest.latent,
                batch_size,
                wait,
                manifest.mixed_dispatch,
                manifest.bucket_shapes,
            )
        });
        let client = Client {
            backend: Backend::Torch(send),
            latent: manifest.latent,
            roads: manifest.roads,
            structured: manifest.input_schema.is_some(),
            compact_base: manifest.compact_base,
            compact_units: manifest.compact_units,
        };
        Ok((
            client,
            format!("{device:?}"),
            Box::new(move || {
                dispatcher
                    .join()
                    .map_err(|_| "graph dispatch panicked".into())
            }),
        ))
    }

    pub(crate) fn run(args: &Args) -> Result<(), String> {
        if matches!(args.mode, Mode::GreedyReplay | Mode::StrategistReplay) {
            let policy = if args.mode == Mode::GreedyReplay {
                FixedPolicy::Greedy
            } else {
                FixedPolicy::Strategist
            };
            return comparison::fixed_replay(args, policy);
        }
        if args.mode == Mode::GraphForkPanel {
            return comparison::fork_panel(args);
        }
        if args.mode == Mode::GraphMoveForks {
            return comparison::move_forks::run(args);
        }
        if args.mode == Mode::GraphSequenceCorpus {
            return comparison::sequence_corpus::run(args);
        }
        if args.mode == Mode::GraphActorSearchProbe {
            return comparison::actor_search_probe::run(args);
        }
        if args.mode == Mode::GraphAttackArena {
            return comparison::attack_arena::run(args);
        }
        if args.mode == Mode::GraphPortfolio {
            return comparison::portfolio::run(args);
        }
        if args.mode == Mode::GraphReplay {
            return comparison::replay(args);
        }
        if args.mode == Mode::PpoCollect
            || (args.mode == Mode::ComparisonArena && args.model.is_none())
        {
            return comparison::run(args, None);
        }
        let start = Instant::now();
        let (client, device, finish) = if args.native_backend == NativeBackend::Metal {
            start_metal(args)?
        } else {
            start_torch(args)?
        };
        let result = if args.mode == Mode::GraphParity {
            parity(args, &client)
        } else {
            comparison::run(args, Some(&client))
        };
        drop(client);
        let dispatch = finish()?;
        println!(
            "{}",
            json!({"evaluation":dispatch,"device":device,"seconds":start.elapsed().as_secs_f64()})
        );
        result
    }
}
