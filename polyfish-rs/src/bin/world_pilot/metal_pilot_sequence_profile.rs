// Isolate generation operators on frozen inputs so the fused arena graph stays intact.
use super::*;
use apple_metal::command_buffer_status;
use std::ffi::{CStr, c_char, c_void};
use std::ptr;

const WARMUP: usize = 8;
const SAMPLES: usize = 60;
// The recorded arena averaged 18.95 legal codes per board in sequence dispatches.
const LEGAL: usize = 19;
const ROOT_WIDTH: usize = 128;
const PATHS: usize = DEFAULT_SEARCH_WIDTH;
const DEPTH: usize = DEFAULT_SEARCH_DEPTH;

fn profile_pilot() -> MetalPilot {
    profile_pilot_for_search(PATHS, DEPTH)
}

fn profile_pilot_for_search(width: usize, depth: usize) -> MetalPilot {
    let checkpoint = std::env::var("POLYFISH_LATENT_SEQUENCE_PROFILE_BACKBONE")
        .unwrap_or_else(|_| "diagnostics/slow_joint_sigreg_20261121/run400/ema.pt".into());
    let weights = std::env::var("POLYFISH_LATENT_SEQUENCE_PROFILE_METAL")
        .unwrap_or_else(|_| "diagnostics/latent_only_20261207/metal_base".into());
    MetalPilot::load_for_search(&weights, &checkpoint, width, depth)
        .expect("load frozen sequence checkpoint")
}

struct ProfileGraph {
    executable: Executable,
    inputs: Vec<TensorData>,
    output: TensorData,
    _input_buffers: Vec<MetalBuffer>,
    output_buffer: MetalBuffer,
    marker: MetalBuffer,
}

impl ProfileGraph {
    fn new(
        pilot: &MetalPilot,
        feeds: Vec<(Vec<usize>, Feed)>,
        output_shape: &[usize],
        output_type: u32,
        build: impl FnOnce(&Graph, &[Tensor]) -> Tensor,
    ) -> Self {
        let graph = Graph::new().expect("Metal profile graph");
        let mut shapes = Vec::with_capacity(feeds.len());
        let mut inputs = Vec::with_capacity(feeds.len());
        let mut buffers = Vec::with_capacity(feeds.len());
        for (shape, feed) in feeds {
            let (bytes, dtype): (Vec<_>, _) = match feed {
                Feed::F32(values) => (
                    values.into_iter().flat_map(f32::to_ne_bytes).collect(),
                    data_type::FLOAT32,
                ),
                Feed::I32(values) => (
                    values.into_iter().flat_map(i32::to_ne_bytes).collect(),
                    data_type::INT32,
                ),
            };
            let buffer = pilot.device.new_buffer(bytes.len(), 0).unwrap();
            assert_eq!(buffer.write_bytes(&bytes), bytes.len());
            inputs.push(TensorData::from_buffer(&buffer, &shape, dtype).unwrap());
            buffers.push(buffer);
            shapes.push((shape, dtype));
        }
        let placeholders: Vec<_> = shapes
            .iter()
            .map(|(shape, dtype)| graph.placeholder(Some(shape), *dtype, None).unwrap())
            .collect();
        let target = build(&graph, &placeholders);
        let executable = pilot.compile(&graph, &placeholders, &shapes, &[&target], Instant::now());
        let buffer = pilot
            .device
            .new_buffer(output_shape.iter().product::<usize>() * 4, 0)
            .unwrap();
        let output = TensorData::from_buffer(&buffer, output_shape, output_type).unwrap();
        let marker = pilot.device.new_buffer(4, 0).unwrap();
        Self {
            executable,
            inputs,
            output,
            _input_buffers: buffers,
            output_buffer: buffer,
            marker,
        }
    }

    fn run(&self, queue: &CommandQueue) -> f64 {
        let buffer = queue
            .new_command_buffer()
            .expect("Metal profile command buffer");
        let blit = buffer.new_blit_command_encoder().unwrap();
        assert!(blit.fill_buffer(&self.marker, 0..4, 0));
        blit.end_encoding();
        // SAFETY: All handles are live Metal, MPSGraph or Objective-C objects. An
        // autorelease pool bounds the lifetimes of the native temporary arrays.
        let (start, end) = unsafe {
            let _pool = AutoreleasePool(objc_autoreleasePoolPush());
            let (mps_buffer, last_buffer) = encode(self, &buffer);
            mark_and_wait(mps_buffer, last_buffer, &self.marker);
            assert_eq!(
                buffer.status(),
                command_buffer_status::COMPLETED,
                "{:?}",
                buffer.error()
            );
            let timestamp: unsafe extern "C" fn(Id, Id) -> f64 =
                std::mem::transmute(objc_msgSend as *const ());
            (
                timestamp(buffer.as_ptr(), selector(c"GPUStartTime")),
                timestamp(last_buffer, selector(c"GPUEndTime")),
            )
        };
        assert!(
            start.is_finite() && end.is_finite() && start > 0.0 && end > start,
            "missing Metal GPU timestamps ({start}, {end})"
        );
        (end - start) * 1_000.0
    }

    fn verify(&self, queue: &CommandQueue) {
        let inputs: Vec<_> = self.inputs.iter().collect();
        self.executable
            .run_with_descriptor(queue, &inputs, Some(&[&self.output]), None)
            .unwrap();
        let expected = self.output.read_bytes().unwrap();
        let cleared = vec![0xff; expected.len()];
        assert_ne!(expected, cleared);
        assert_eq!(self.output_buffer.write_bytes(&cleared), cleared.len());
        self.run(queue);
        assert_eq!(self.output.read_bytes().unwrap(), expected);
    }
}

type Id = *mut c_void;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_msgSend();
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Id;
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
}

unsafe fn selector(name: &CStr) -> Id {
    unsafe { sel_registerName(name.as_ptr()) }
}

struct AutoreleasePool(Id);

impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        // SAFETY: This pool was pushed on the current thread.
        unsafe { objc_autoreleasePoolPop(self.0) };
    }
}

unsafe fn encode(graph: &ProfileGraph, buffer: &CommandBuffer) -> (Id, Id) {
    // SAFETY: These public Objective-C selectors are called with their SDK signatures.
    unsafe {
        let wrap: unsafe extern "C" fn(Id, Id, Id) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        let mps_buffer = wrap(
            objc_getClass(c"MPSCommandBuffer".as_ptr()),
            selector(c"commandBufferWithCommandBuffer:"),
            buffer.as_ptr(),
        );
        assert!(!mps_buffer.is_null(), "MPSCommandBuffer unavailable");
        let array: unsafe extern "C" fn(Id, Id, *const Id, usize) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        let nsarray = objc_getClass(c"NSArray".as_ptr());
        let array_selector = selector(c"arrayWithObjects:count:");
        let inputs: Vec<_> = graph.inputs.iter().map(TensorData::as_ptr).collect();
        let input_array = array(nsarray, array_selector, inputs.as_ptr(), inputs.len());
        let outputs = [graph.output.as_ptr()];
        let output_array = array(nsarray, array_selector, outputs.as_ptr(), outputs.len());
        let encode: unsafe extern "C" fn(Id, Id, Id, Id, Id, Id) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        let results = encode(
            graph.executable.as_ptr(),
            selector(c"encodeToCommandBuffer:inputsArray:resultsArray:executionDescriptor:"),
            mps_buffer,
            input_array,
            output_array,
            ptr::null_mut(),
        );
        assert!(!results.is_null(), "Metal profile encoding failed");
        let root: unsafe extern "C" fn(Id, Id) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        (mps_buffer, root(mps_buffer, selector(c"rootCommandBuffer")))
    }
}

#[repr(C)]
struct NSRange {
    location: usize,
    length: usize,
}

unsafe fn mark_and_wait(mps_buffer: Id, last_buffer: Id, marker: &MetalBuffer) {
    // The final Metal buffer can be empty after MPSGraph's commitAndContinue.
    // SAFETY: These public Objective-C selectors are called with their SDK signatures.
    unsafe {
        let get: unsafe extern "C" fn(Id, Id) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        let send: unsafe extern "C" fn(Id, Id) = std::mem::transmute(objc_msgSend as *const ());
        let fill: unsafe extern "C" fn(Id, Id, Id, NSRange, u8) =
            std::mem::transmute(objc_msgSend as *const ());
        let status: unsafe extern "C" fn(Id, Id) -> usize =
            std::mem::transmute(objc_msgSend as *const ());
        let blit = get(last_buffer, selector(c"blitCommandEncoder"));
        assert!(!blit.is_null(), "Metal trailing marker encoder unavailable");
        fill(
            blit,
            selector(c"fillBuffer:range:value:"),
            marker.as_ptr(),
            NSRange {
                location: 0,
                length: 4,
            },
            1,
        );
        send(blit, selector(c"endEncoding"));
        send(mps_buffer, selector(c"commit"));
        send(last_buffer, selector(c"waitUntilCompleted"));
        assert_eq!(
            status(last_buffer, selector(c"status")),
            command_buffer_status::COMPLETED
        );
    }
}

fn floats(shape: &[usize], seed: usize) -> (Vec<usize>, Feed) {
    let values = (0..shape.iter().product())
        .map(|i| ((i * 131 + seed * 977) % 997) as f32 / 997.0 - 0.5)
        .collect();
    (shape.to_vec(), Feed::F32(values))
}

fn root_stage(pilot: &MetalPilot, boards: usize) -> ProfileGraph {
    let moves = boards * LEGAL;
    let padded_moves = moves.next_power_of_two().max(boards * 32);
    let s = Shape {
        states: boards,
        actor_states: boards,
        moves: padded_moves,
        sequence_width: ROOT_WIDTH,
        sequence_paths: PATHS,
        sequence_depth: DEPTH,
        sampled_roots: false,
        goals: 0,
        spatial_moves: 0,
        shared_boards: false,
        graph_nodes: 0,
    };
    let mut feeds: Vec<_> = [LATENT, LATENT, LATENT, 64, 64]
        .into_iter()
        .enumerate()
        .map(|(i, dim)| floats(&[padded_moves, dim], i))
        .collect();
    let mut lookup = vec![0; boards * ROOT_WIDTH];
    let mut allowed = lookup.clone();
    for board in 0..boards {
        for index in 0..LEGAL {
            lookup[board * ROOT_WIDTH + index] = (board * LEGAL + index) as i32;
            allowed[board * ROOT_WIDTH + index] = 1;
        }
    }
    let mask_shape = vec![boards, ROOT_WIDTH];
    feeds.push((mask_shape.clone(), Feed::I32(lookup)));
    feeds.push((mask_shape, Feed::I32(allowed)));
    ProfileGraph::new(pilot, feeds, &[boards * PATHS], data_type::INT32, |g, x| {
        let scores = pilot.search_actor(
            g,
            &[&x[0], &x[1], &x[2], &x[3], &x[4]],
            pilot.root_actor_name(),
        );
        let (roots, valid) = pilot.pick_roots(g, s, &scores, &x[5], &x[6]);
        select(
            g,
            &reshape(g, &valid, &[boards * PATHS]),
            &roots,
            &i32_scalar(g, -1),
        )
    })
}

fn followup_stage(pilot: &MetalPilot, boards: usize) -> ProfileGraph {
    let paths = boards * PATHS;
    let feeds = vec![
        floats(&[paths, BOARD, 32], 1),
        floats(&[paths, LATENT], 2),
        floats(&[paths, BOARD, 3], 3),
        floats(&[paths, 4], 4),
        floats(&[paths, LATENT], 5),
        floats(&[paths, 64], 6),
        // The candidate futures enter at the fast predictor/actor boundary.
        floats(&[paths * CANDIDATES, LATENT], 7),
    ];
    ProfileGraph::new(pilot, feeds, &[paths, 4], data_type::INT32, |g, x| {
        let catalog = pilot.search_proposal(g, pilot.proposal.as_ref().unwrap());
        let (shortlist, _) =
            pilot.propose_followups(g, &x[0], &x[1], &x[2], &x[3], &catalog, paths);
        let moves = rows(g, &catalog.codes, &shortlist);
        let features = rows(g, &catalog.embeddings, &shortlist);
        let owners = followup_owners(g, paths);
        let scores = pilot.search_actor(
            g,
            &[
                &rows(g, &x[1], &owners),
                &x[6],
                &rows(g, &x[4], &owners),
                &rows(g, &x[5], &owners),
                &features,
            ],
            "actor",
        );
        let selected = pick_followups(g, &scores, &followup_selection(g, paths), paths);
        rows(g, &moves, &selected)
    })
}

fn transformer_stage(pilot: &MetalPilot, paths: usize, passes: usize) -> ProfileGraph {
    let mut feeds = vec![
        floats(&[paths, BOARD, 32], 1),
        floats(&[paths, LATENT], 2),
        floats(&[paths, BOARD, 3], 3),
        floats(&[paths, 1], 4),
        (
            vec![paths, 1],
            Feed::I32((0..paths).map(|i| (i % 3) as i32).collect()),
        ),
        (
            vec![paths, 1],
            Feed::I32((0..paths).map(|i| (i % BOARD) as i32).collect()),
        ),
        (
            vec![paths, 4],
            Feed::I32(
                (0..paths)
                    .flat_map(|i| [1, (i % BOARD) as i32, ((i + 1) % BOARD) as i32, 192])
                    .collect(),
            ),
        ),
    ];
    if passes > 0 {
        feeds.push((
            vec![paths, model::SLOTS],
            Feed::I32(
                (0..paths * model::SLOTS)
                    .map(|i| (i % (model::VOCAB - 2)) as i32)
                    .collect(),
            ),
        ));
    }
    ProfileGraph::new(
        pilot,
        feeds,
        &[paths, model::SLOTS],
        data_type::INT32,
        |g, x| {
            let catalog = pilot.search_proposal(g, pilot.proposal.as_ref().unwrap());
            let inputs = SequenceInputs {
                h: &x[0],
                z: &x[1],
                kind: &x[4],
                tile: &x[5],
                reserve: &x[3],
                root: &x[6],
                geometry: &x[2],
            };
            if passes == 0 {
                let generator = Transformer::new(pilot, g, "generator", paths, &inputs);
                let (logits, _) = generator.forward(g, &catalog, None);
                return decode_draft(
                    g,
                    &logits,
                    paths,
                    inputs.root,
                    pilot
                        .sequence_models
                        .as_ref()
                        .is_some_and(|model| model.mask_followup_endturn),
                );
            }
            let refiner = Transformer::new(pilot, g, "refiner", paths, &inputs);
            let mut repaired = None;
            for _ in 0..passes {
                let (logits, _) =
                    refiner.forward(g, &catalog, Some(repaired.as_ref().unwrap_or(&x[7])));
                repaired = Some(decode_draft(g, &logits, paths, inputs.root, false));
            }
            repaired.unwrap()
        },
    )
}

fn rollout_stage(pilot: &MetalPilot, paths: usize, candidates: usize) -> ProfileGraph {
    let proposal = pilot.proposal.as_ref().unwrap();
    let tactical = proposal.codes.len() / 4 - 1;
    let mut feeds = vec![
        floats(&[paths, BOARD, 32], 1),
        floats(&[paths, LATENT], 2),
        (vec![paths, 1], Feed::I32(vec![1; paths])),
    ];
    for step in 0..DEPTH {
        let width = if step == 0 { 1 } else { candidates };
        let indices = (0..paths * width)
            .map(|i| ((step * 7 + i) % tactical) as i32)
            .collect();
        feeds.push((vec![paths * width], Feed::I32(indices)));
        if width > 1 {
            let picked = (0..paths)
                .map(|i| (i * width + (i + step) % width) as i32)
                .collect();
            feeds.push((vec![paths], Feed::I32(picked)));
        }
    }
    ProfileGraph::new(
        pilot,
        feeds,
        &[paths, BOARD * 32 + LATENT],
        data_type::FLOAT32,
        |g, x| {
            let catalog = pilot.search_proposal(g, proposal);
            let pad = g
                .constant_scalar_shaped(0.0, &[paths, 1, 32], data_type::FLOAT32)
                .unwrap();
            let active = binary(g, BinaryArithmeticOp::NotEqual, &x[2], &i32_scalar(g, 0));
            let mut h = None;
            let mut z = None;
            let mut steps = x[3..].iter();
            for step in 0..DEPTH {
                let h0 = h.as_ref().unwrap_or(&x[0]);
                let z0 = z.as_ref().unwrap_or(&x[1]);
                let shortlist = steps.next().unwrap();
                let code = rows(g, &catalog.codes, shortlist);
                let movement = rows(g, &catalog.embeddings, shortlist);
                let width = if step == 0 { 1 } else { candidates };
                let owners: Vec<_> = (0..paths * width).map(|i| (i / width) as i32).collect();
                let owners = integer(g, &owners, &[paths * width]);
                let base = g
                    .multiplication(&owners, &i32_scalar(g, BOARD as i32 + 1), None)
                    .unwrap();
                let flat_h = reshape(g, &pilot.cat(g, &[h0, &pad], 1), &[paths * (BOARD + 1), 32]);
                let location = |field| {
                    let tile = pilot.code_column(g, &code, field, paths * width);
                    rows(g, &flat_h, &g.addition(&base, &tile, None).unwrap())
                };
                let next_z = pilot.advance_search_state(
                    g,
                    &rows(g, z0, &owners),
                    &movement,
                    &location(1),
                    &location(2),
                );
                let (code, movement, next_z) = if width > 1 {
                    let picked = steps.next().unwrap();
                    (
                        rows(g, &code, picked),
                        rows(g, &movement, picked),
                        rows(g, &next_z, picked),
                    )
                } else {
                    (code, movement, next_z)
                };
                h = Some(pilot.advance_search_map(g, h0, &code, &movement, &active, paths));
                z = Some(select(g, &active, &next_z, z0));
            }
            pilot.cat(
                g,
                &[&reshape(g, &h.unwrap(), &[paths, BOARD * 32]), &z.unwrap()],
                1,
            )
        },
    )
}

fn stage_samples(stage: &ProfileGraph, queue: &CommandQueue, repetitions: usize) -> Vec<f64> {
    stage.verify(queue);
    (0..WARMUP + SAMPLES)
        .map(|_| (0..repetitions).map(|_| stage.run(queue)).sum())
        .skip(WARMUP)
        .collect()
}

#[test]
#[ignore = "local Metal smoke with frozen backbone and proposal checkpoints"]
fn sequence_search_dimensions_smoke() {
    for (width, depth) in [(1, 1), (2, 2), (7, 7)] {
        let pilot = profile_pilot_for_search(width, depth);
        let proposal = pilot
            .proposal
            .as_ref()
            .expect("set POLYFISH_LATENT_PROPOSAL");
        let mut legal: Vec<[usize; 4]> = proposal
            .codes
            .chunks_exact(4)
            .take(width.min(3))
            .map(|code| std::array::from_fn(|i| code[i] as usize))
            .collect();
        let distinct = legal.len();
        legal.push(legal[0]);
        let actor = ActorInput {
            obs: vec![0.0; pilot.obs_dim],
            goal: crate::Goal {
                kind: 2,
                tile: -1,
                reserve: 7,
            },
            target: vec![0.0; LATENT],
            legal,
            shared_board: None,
        };
        let result = pilot
            .submit_sequence(vec![actor.clone()])
            .unwrap()
            .finish_sequence(&pilot)
            .unwrap();
        let [paths] = result.as_slice() else {
            panic!("expected one search result");
        };
        assert_eq!(paths.len(), distinct);
        let mut roots = HashSet::new();
        for (index, path) in paths.iter().enumerate() {
            assert!(path.root_index < distinct);
            assert!(roots.insert(path.root_index));
            assert_eq!(path.moves[0], actor.legal[path.root_index]);
            assert!(path.moves.len() <= depth);
            assert_eq!(
                path.ranked.as_ref().map(Vec::len),
                pilot
                    .ranked_followup_width
                    .filter(|_| index == 0)
                    .map(|_| depth - 1),
            );
        }
    }
}

#[test]
#[ignore = "local Metal smoke with frozen backbone and proposal checkpoints"]
fn sequence_root_sampling_smoke() {
    let pilot = profile_pilot();
    let proposal = pilot
        .proposal
        .as_ref()
        .expect("set POLYFISH_LATENT_PROPOSAL");
    let mut legal: Vec<[usize; 4]> = proposal
        .codes
        .chunks_exact(4)
        .take(LEGAL)
        .map(|code| std::array::from_fn(|i| code[i] as usize))
        .collect();
    legal.push(legal[0]);
    let actor = ActorInput {
        obs: vec![0.0; pilot.obs_dim],
        goal: crate::Goal {
            kind: 2,
            tile: -1,
            reserve: 7,
        },
        target: vec![0.0; LATENT],
        legal,
        shared_board: None,
    };
    let paths = |pending: Pending| {
        let paths = pending.finish_sequence(&pilot).unwrap();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].len(), PATHS);
        let mut roots = HashSet::new();
        paths
            .into_iter()
            .next()
            .unwrap()
            .into_iter()
            .map(|path| {
                assert!(path.root_index < LEGAL);
                assert!(roots.insert(path.root_index));
                assert_eq!(path.moves[0], actor.legal[path.root_index]);
                (
                    path.root_index,
                    path.moves,
                    path.progress,
                    path.value.to_bits(),
                )
            })
            .collect::<Vec<_>>()
    };
    let sample = |temperature, seed| {
        paths(
            pilot
                .submit_sequence_with_root_sampling(vec![actor.clone()], temperature, &[seed])
                .unwrap(),
        )
    };
    let baseline = paths(pilot.submit_sequence(vec![actor.clone()]).unwrap());
    let first = sample(10_000.0, 17);
    let second = sample(10_000.0, 29);
    assert_eq!(first, sample(10_000.0, 17));
    let root_set = |paths: &[(usize, Vec<[usize; 4]>, i32, u32)]| {
        paths.iter().map(|path| path.0).collect::<HashSet<_>>()
    };
    assert_ne!(root_set(&first), root_set(&second));
    assert_eq!(baseline, sample(0.0, 11));
    assert_eq!(pilot.executable.borrow().len(), 2);
    println!(
        "root path fingerprint {:x}",
        Sha256::digest(format!("{baseline:?}{first:?}{second:?}"))
    );
}

#[test]
#[ignore = "local MPSGraph timing of isolated generation, refinement and rollout stages"]
fn sequence_stage_gpu_profile() {
    let pilot = profile_pilot();
    let models = pilot.sequence_models.as_ref();
    let passes = models.map_or(0, |models| models.passes);
    for boards in [8, 16, 64] {
        let paths = boards * PATHS;
        let root = root_stage(&pilot, boards);
        let (generation, candidates, repeats) = match models {
            None => (followup_stage(&pilot, boards), CANDIDATES, DEPTH - 1),
            Some(_) => (transformer_stage(&pilot, paths, 0), 1, 1),
        };
        let rollout = rollout_stage(&pilot, paths, candidates);
        let mut root_times = stage_samples(&root, &pilot.queue, 1);
        let mut generation_times = stage_samples(&generation, &pilot.queue, repeats);
        let mut rollout_times = stage_samples(&rollout, &pilot.queue, 1);
        let refinement_gpu_ms = (passes > 0).then(|| {
            let refinement = transformer_stage(&pilot, paths, passes);
            summary(&mut stage_samples(&refinement, &pilot.queue, 1))
        });
        println!(
            "{}",
            json!({
                "method": "isolated_mpsgraph_gpu_timeline_with_blit_markers",
                "fixture": "deterministic_synthetic_frozen_latents",
                "includes_inter_buffer_gaps_and_markers": true,
                "excluded": ["state_encoder", "root_legal_action_embeddings", "endpoint_evaluation", "diagnostic_energy", "host_and_compile"],
                "boards": boards, "paths_per_board": PATHS, "sequence_depth": DEPTH,
                "samples": SAMPLES, "warmup": WARMUP, "refinement_passes": passes,
                "mask_followup_endturn": models.is_some_and(|model| model.mask_followup_endturn),
                "root_selection_gpu_ms": summary(&mut root_times),
                "followup_generation_gpu_ms": summary(&mut generation_times),
                "refinement_gpu_ms": refinement_gpu_ms,
                "rollout_gpu_ms": summary(&mut rollout_times),
            })
        );
    }
}

fn summary(samples: &mut [f64]) -> Value {
    samples.sort_by(f64::total_cmp);
    json!({
        "min": samples[0],
        "median": samples[samples.len() / 2],
        "p90": samples[samples.len() * 9 / 10],
    })
}

#[test]
#[ignore = "local MPSGraph action-generation timing with the frozen checkpoint"]
fn sequence_generation_gpu_profile() {
    let pilot = profile_pilot();
    assert!(
        pilot.proposal.is_some(),
        "set POLYFISH_LATENT_PROPOSAL to the frozen proposal checkpoint"
    );
    for boards in [8, 16, 64] {
        let root = root_stage(&pilot, boards);
        let followup = followup_stage(&pilot, boards);
        root.verify(&pilot.queue);
        followup.verify(&pilot.queue);
        let mut roots = Vec::new();
        let mut followups = Vec::new();
        let mut all_steps = Vec::new();
        for iteration in 0..WARMUP + SAMPLES {
            let first = root.run(&pilot.queue);
            let next: [f64; DEPTH - 1] = std::array::from_fn(|_| followup.run(&pilot.queue));
            if iteration >= WARMUP {
                roots.push(first);
                followups.extend(&next);
                all_steps.push(first + next.iter().sum::<f64>());
            }
        }
        println!(
            "{}",
            json!({
            "method": "isolated_mpsgraph_gpu_timeline_with_blit_markers",
                "fixture": "deterministic_synthetic_frozen_latents",
            "includes_inter_buffer_gaps_and_markers": true,
            "excluded": ["state_encoder", "root_goal_and_move_embeddings", "fast_latent_predictor",
                         "spatial_rollout", "endpoint_evaluation", "host_and_compile"],
                "boards": boards, "paths_per_board": PATHS, "sequence_depth": DEPTH,
                "real_legal_per_board": LEGAL, "root_legal_width": ROOT_WIDTH,
            "padded_root_moves": (boards * LEGAL).next_power_of_two().max(boards * 32),
                "shortlist_per_path": CANDIDATES, "samples": SAMPLES, "warmup": WARMUP,
            "followup_samples": SAMPLES * (DEPTH - 1),
                "root_actor_selection_gpu_ms": summary(&mut roots),
                "followup_proposal_actor_selection_gpu_ms_per_step": summary(&mut followups),
                "root_plus_four_followup_gpu_ms": summary(&mut all_steps),
            })
        );
    }
}

#[test]
#[ignore = "local MPSGraph and PyTorch parity using tests/sequence_model_fixture.py"]
fn sequence_transformer_torch_parity() {
    compare_sequence_fixture("generator");
}

#[test]
#[ignore = "local MPSGraph and PyTorch parity using the autoregressive sequence fixture"]
fn sequence_autoregressive_torch_parity() {
    compare_sequence_fixture("autoregressive");
}

#[test]
#[ignore = "local MPSGraph and PyTorch parity using the masked sequence fixture"]
fn sequence_staged_torch_parity() {
    compare_sequence_fixture("masked");
}

fn autoregressive_reached_slots(fixture: &SafeTensors<'_>) -> Vec<bool> {
    let roots = fixture.tensor("root").unwrap();
    let drafts = fixture.tensor("autoregressive_draft").unwrap();
    roots
        .data()
        .chunks_exact(16)
        .zip(drafts.data().chunks_exact(model::SLOTS * 4))
        .flat_map(|(root, draft)| {
            let mut active = i32::from_le_bytes(root[..4].try_into().unwrap()) != END[0];
            draft.chunks_exact(4).map(move |token| {
                let reached = active;
                active &= i32::from_le_bytes(token.try_into().unwrap()) != model::PAD_TOKEN;
                reached
            })
        })
        .collect()
}

fn compare_sequence_fixture(kind: &str) {
    let autoregressive = kind == "autoregressive";
    let pilot = profile_pilot();
    let proposal = pilot.proposal.as_ref().unwrap();
    let models = pilot.sequence_models.as_ref().unwrap();
    assert_eq!(models.kind, kind);
    if kind == "generator" {
        assert_eq!(models.passes, 1);
    }
    let path = std::env::var_os("POLYFISH_LATENT_SEQUENCE_PARITY_FIXTURE").unwrap();
    let bytes = std::fs::read(path).unwrap();
    let fixture = SafeTensors::deserialize(&bytes).unwrap();
    let paths = fixture.tensor("z").unwrap().shape()[0];
    let input_names = ["h", "z", "goal", "root"];
    let graph = Graph::new().unwrap();
    let mut shapes = Vec::new();
    let mut inputs = Vec::new();
    for name in input_names {
        let tensor = fixture.tensor(name).unwrap();
        let dtype = match tensor.dtype() {
            Dtype::F32 => data_type::FLOAT32,
            Dtype::I32 => data_type::INT32,
            dtype => panic!("unsupported fixture type {dtype:?}"),
        };
        shapes.push((tensor.shape().to_vec(), dtype));
        inputs.push(
            TensorData::from_bytes(&pilot.device, tensor.data(), tensor.shape(), dtype).unwrap(),
        );
    }
    let reserve: Vec<_> = fixture
        .tensor("goal")
        .unwrap()
        .data()
        .chunks_exact(12)
        .map(|row| i32::from_le_bytes(row[8..12].try_into().unwrap()) as f32 / 30.0)
        .collect();
    shapes.push((vec![paths, 1], data_type::FLOAT32));
    inputs.push(TensorData::from_f32_slice(&pilot.device, &reserve, &[paths, 1]).unwrap());
    let x: Vec<_> = shapes
        .iter()
        .map(|(shape, dtype)| graph.placeholder(Some(shape), *dtype, None).unwrap())
        .collect();
    let g = &graph;
    let h = g
        .transpose(&reshape(g, &x[0], &[paths, 32, BOARD]), &[0, 2, 1], None)
        .unwrap();
    let tile = column(g, &x[2], 1, 1, 1);
    let offsets = g
        .constant_f32_slice(&proposal.goal_offsets, &[BOARD + 1, BOARD, 3])
        .unwrap();
    let geometry = rows(g, &offsets, &reshape(g, &tile, &[paths]));
    let context = SequenceInputs {
        h: &h,
        z: &x[1],
        kind: &column(g, &x[2], 1, 0, 1),
        tile: &tile,
        reserve: &x[4],
        root: &x[3],
        geometry: &geometry,
    };
    let catalog = pilot.search_proposal(g, proposal);
    let (expected, tensors) = if autoregressive {
        let actor = Transformer::new(&pilot, g, "autoregressive", paths, &context);
        let (draft, conditionals) = model::autoregressive_decode(&actor, g, &catalog);
        let logits = pilot.cat(g, &conditionals.iter().collect::<Vec<_>>(), 1);
        (
            vec!["autoregressive_draft", "autoregressive_logits"],
            vec![draft, logits],
        )
    } else if kind == "masked" {
        let (draft, energy) = model::staged_decode(&pilot, g, &context, &catalog, paths, models);
        let mut names = vec!["staged_draft"];
        let mut tensors = vec![draft];
        if let Some(energy) = energy {
            names.push("staged_energy");
            tensors.push(reshape(g, &energy, &[paths]));
        }
        (names, tensors)
    } else {
        let generator = Transformer::new(&pilot, g, "generator", paths, &context);
        let (logits, _) = generator.forward(g, &catalog, None);
        let draft = decode_draft(g, &logits, paths, context.root, false);
        let refiner = Transformer::new(&pilot, g, "refiner", paths, &context);
        let (repair_logits, energy) = refiner.forward(g, &catalog, Some(&draft));
        let repaired = decode_draft(g, &repair_logits, paths, context.root, false);
        let energy = reshape(g, &energy.unwrap(), &[paths]);
        (
            vec![
                "generator_logits",
                "draft",
                "refiner_logits",
                "energy",
                "repaired",
            ],
            vec![logits, draft, repair_logits, energy, repaired],
        )
    };
    let targets: Vec<_> = tensors.iter().collect();
    let executable = pilot.compile(g, &x, &shapes, &targets, Instant::now());
    let inputs: Vec<_> = inputs.iter().collect();
    let buffers: Vec<_> = expected
        .iter()
        .map(|name| {
            pilot
                .device
                .new_buffer(fixture.tensor(name).unwrap().data().len(), 0)
                .unwrap()
        })
        .collect();
    let results: Vec<_> = buffers
        .iter()
        .zip(expected.iter().copied())
        .map(|(buffer, name)| {
            let tensor = fixture.tensor(name).unwrap();
            let dtype = if tensor.dtype() == Dtype::I32 {
                data_type::INT32
            } else {
                data_type::FLOAT32
            };
            TensorData::from_buffer(buffer, tensor.shape(), dtype).unwrap()
        })
        .collect();
    let outputs: Vec<_> = results.iter().collect();
    executable
        .run_with_descriptor(&pilot.queue, &inputs, Some(&outputs), None)
        .unwrap();
    let reached = autoregressive.then(|| autoregressive_reached_slots(&fixture));
    for (got, name) in results.iter().zip(expected) {
        let expected = fixture.tensor(name).unwrap();
        match expected.dtype() {
            Dtype::I32 => assert_eq!(got.read_bytes().unwrap(), expected.data(), "{name}"),
            Dtype::F32 => {
                let got = got.read_f32().unwrap();
                assert_eq!(got.len() * 4, expected.data().len(), "{name}");
                let mut max_diff = 0.0f32;
                let mut compared = 0;
                for (i, (got, expected)) in
                    got.iter().zip(expected.data().chunks_exact(4)).enumerate()
                {
                    if reached.as_ref().is_some_and(|reached| {
                        !reached[i / model::VOCAB] || i % model::VOCAB == model::VOCAB - 2
                    }) {
                        continue;
                    }
                    let expected = f32::from_le_bytes(expected.try_into().unwrap());
                    let diff = (got - expected).abs();
                    let tolerance = 2e-5
                        + if autoregressive {
                            1e-6 * expected.abs()
                        } else {
                            0.
                        };
                    assert!(
                        diff < tolerance,
                        "{name}[{i}]: GPU {got} differs from Torch {expected}"
                    );
                    max_diff = max_diff.max(diff);
                    compared += 1;
                }
                assert!(compared > 0, "{name}: no scores compared");
                println!("{name}: maximum absolute error {max_diff} across {compared} scores");
            }
            dtype => panic!("unsupported parity fixture type {dtype:?}"),
        }
    }
}
