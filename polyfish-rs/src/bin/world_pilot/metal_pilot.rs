use super::native::{ActorInput, PlanInput};
use super::{DEFAULT_SEARCH_DEPTH, DEFAULT_SEARCH_WIDTH, MAX_SEARCH_DEPTH, MAX_SEARCH_WIDTH};
use apple_metal::{CommandBuffer, CommandQueue, MetalBuffer, MetalDevice};
use apple_mpsgraph::{
    BinaryArithmeticOp, Convolution2DDescriptor, Convolution2DDescriptorInfo, Executable,
    ExecutableExecutionDescriptor, FeedDescription, Graph, Tensor, TensorData, UnaryArithmeticOp,
    data_type, padding_style, tensor_named_data_layout,
};
use gpu_timing::{GpuTimeline, GpuTimingStats};
use safetensors::tensor::{Dtype, SafeTensors};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

const BOARD: usize = 121;
const SPATIAL_DIM: usize = 8470;
const LATENT: usize = 256;

#[derive(Deserialize)]
struct Manifest {
    schema: String,
    source_sha256: String,
    weights_sha256: String,
    architecture: String,
    obs_dim: usize,
    plan_horizon: String,
    latent_dim: usize,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Shape {
    states: usize,
    goals: usize,
    actor_states: usize,
    moves: usize,
    spatial_moves: usize,
    shared_boards: bool,
    graph_nodes: usize,
    sequence_width: usize,
    sequence_paths: usize,
    sequence_depth: usize,
    sampled_roots: bool,
}

#[derive(Default)]
struct ShapeProfile {
    dispatches: u64,
    real_states: u64,
    padded_states: u64,
    real_actor_states: u64,
    padded_actor_states: u64,
    real_goals: u64,
    padded_goals: u64,
    real_moves: u64,
    padded_moves: u64,
    real_spatial_moves: u64,
    padded_spatial_moves: u64,
    prep_ns: u64,
    submit_ns: u64,
    wait_ns: u64,
    readback_ns: u64,
    gpu_timing: GpuTimingStats,
}

impl Shape {
    fn plan(self) -> bool {
        self.goals > 0
    }
    fn actor(self) -> bool {
        self.moves > 0
    }
}

enum Feed {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

struct Packed {
    shape: Shape,
    real_boards: usize,
    real_spatial_moves: usize,
    feeds: Vec<Feed>,
    plans: Vec<PlanInput>,
    goal_offsets: Vec<usize>,
    move_offsets: Vec<usize>,
}

struct BufferSet {
    inputs: Vec<MetalBuffer>,
    outputs: Vec<MetalBuffer>,
}

pub(super) struct MetalPilot {
    weights: HashMap<String, (Vec<usize>, Vec<f32>)>,
    proposal: Option<sequence::Proposal>,
    sequence_models: Option<sequence::Models>,
    sequence_paths: usize,
    sequence_depth: usize,
    ranked_followup_width: Option<usize>,
    root_ranker: bool,
    obs_dim: usize,
    pub(crate) structured: bool,
    compact_states: bool,
    move_bucket: Option<usize>,
    hoist_fast_conv: bool,
    dedup_spatial: bool,
    fork_spatial: bool,
    feed_embeddings: bool,
    gpu_resident_embeddings: bool,
    encoder_only: bool,
    test_embeddings: RefCell<Option<(Vec<f32>, Vec<f32>)>>,
    device: MetalDevice,
    queue: CommandQueue,
    async_desc: ExecutableExecutionDescriptor,
    executable: RefCell<HashMap<Shape, Executable>>,
    pool: Rc<RefCell<HashMap<Shape, Vec<BufferSet>>>>,
    compiles: Cell<u64>,
    compile_ns: Cell<u64>,
    prep_ns: Cell<u64>,
    submit_ns: Cell<u64>,
    wait_ns: Rc<Cell<u64>>,
    readback_ns: Rc<Cell<u64>>,
    shape_profiles: Rc<RefCell<HashMap<Shape, ShapeProfile>>>,
    dispatches: Cell<u64>,
    gpu_timing_stride: u64,
    gpu_marker: Option<MetalBuffer>,
}

pub(super) struct Pending {
    packed: Packed,
    set: Option<BufferSet>,
    inputs: Vec<TensorData>,
    outputs: Vec<TensorData>,
    completion: Completion,
    pool: Rc<RefCell<HashMap<Shape, Vec<BufferSet>>>>,
    wait_ns: Rc<Cell<u64>>,
    readback_ns: Rc<Cell<u64>>,
    shape_profiles: Rc<RefCell<HashMap<Shape, ShapeProfile>>>,
    encoder_only: bool,
}

enum Completion {
    Barrier(CommandBuffer),
    Timed(GpuTimeline),
}

impl MetalPilot {
    pub(super) fn load(directory: &str, model: &str) -> Result<Self, String> {
        Self::load_for_search(directory, model, DEFAULT_SEARCH_WIDTH, DEFAULT_SEARCH_DEPTH)
    }

    pub(super) fn load_for_search(
        directory: &str,
        model: &str,
        paths: usize,
        depth: usize,
    ) -> Result<Self, String> {
        if !(1..=MAX_SEARCH_WIDTH).contains(&paths) || !(1..=MAX_SEARCH_DEPTH).contains(&depth) {
            return Err(format!(
                "Metal sequence search width must be 1 through {MAX_SEARCH_WIDTH} and depth must be 1 through {MAX_SEARCH_DEPTH}"
            ));
        }
        let root = Path::new(directory);
        let manifest: Manifest = serde_json::from_slice(
            &std::fs::read(root.join("metal_manifest.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let structured = manifest.architecture == "units256";
        if manifest.schema != "world-pilot-metal-v1"
            || !(structured || manifest.architecture == "pooled_geo")
            || manifest.plan_horizon != "own"
            || manifest.latent_dim != LATENT
            || manifest.obs_dim <= SPATIAL_DIM
        {
            return Err("unsupported Metal pilot artifact".into());
        }
        let digest = Sha256::digest(std::fs::read(model).map_err(|e| e.to_string())?);
        if format!("{digest:x}") != manifest.source_sha256 {
            return Err("Metal pilot checkpoint hash mismatch".into());
        }
        let bytes =
            std::fs::read(root.join("metal_weights.safetensors")).map_err(|e| e.to_string())?;
        if format!("{:x}", Sha256::digest(&bytes)) != manifest.weights_sha256 {
            return Err("Metal pilot weight artifact hash mismatch".into());
        }
        let tensors = SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
        let mut weights = HashMap::new();
        for (name, tensor) in tensors.tensors() {
            if tensor.dtype() != Dtype::F32 || tensor.data().len() % 4 != 0 {
                return Err(format!("Metal pilot weight {name} is not F32"));
            }
            let data = tensor
                .data()
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            weights.insert(name, (tensor.shape().to_vec(), data));
        }
        if structured {
            structured::validate_weights(&weights)?;
        } else {
            for (name, shape) in [
                ("mean", vec![manifest.obs_dim]),
                ("scale", vec![manifest.obs_dim]),
                ("stem.weight", vec![32, 70, 3, 3]),
                ("stem_norm.weight", vec![32]),
                ("goal_kind.weight", vec![3, 16]),
                ("goal_tile.weight", vec![122, 32]),
                ("move_type.weight", vec![12, 16]),
                ("move_source.weight", vec![122, 32]),
                ("move_target.weight", vec![122, 32]),
                ("move_option.weight", vec![193, 32]),
                ("actor.0.weight", vec![256, 900]),
            ] {
                if weights.get(name).map(|w| &w.0) != Some(&shape) {
                    return Err(format!("Metal pilot missing or mismatched weight {name}"));
                }
            }
        }
        let proposal = std::env::var_os("POLYFISH_LATENT_PROPOSAL")
            .map(|path| {
                if !structured {
                    return Err("Metal sequence search requires a units256 checkpoint".into());
                }
                sequence::validate_transition(&weights)?;
                sequence::Proposal::load(Path::new(&path), &mut weights)
            })
            .transpose()?;
        let ranked_followup_width = crate::ranked_followup_width()?;
        if proposal.is_none()
            && (paths != DEFAULT_SEARCH_WIDTH
                || depth != DEFAULT_SEARCH_DEPTH
                || ranked_followup_width.is_some())
        {
            return Err("Metal sequence search requires POLYFISH_LATENT_PROPOSAL".into());
        }
        if let Some((width, proposal)) = ranked_followup_width.zip(proposal.as_ref()) {
            proposal.validate_ranked_width(width)?;
        }
        let sequence_models = sequence::Models::load(
            proposal.as_ref(),
            &manifest.source_sha256,
            depth,
            ranked_followup_width,
            &mut weights,
        )?;
        let root_ranker = if let Some(path) = std::env::var_os("POLYFISH_PILOT_ROOT_RANKER") {
            if proposal.is_none() {
                return Err("POLYFISH_PILOT_ROOT_RANKER requires POLYFISH_LATENT_PROPOSAL".into());
            }
            sequence::load_root_ranker(Path::new(&path), &manifest.source_sha256, &mut weights)?;
            true
        } else {
            false
        };
        let device = MetalDevice::system_default().ok_or("Metal device unavailable")?;
        let queue = device
            .new_command_queue()
            .ok_or("Metal command queue unavailable")?;
        let async_desc =
            ExecutableExecutionDescriptor::new().ok_or("Metal execution descriptor unavailable")?;
        async_desc
            .set_wait_until_completed(false)
            .map_err(|e| format!("Metal async: {e:?}"))?;
        let gpu_timing_stride = match std::env::var("POLYFISH_PILOT_GPU_TIMING_STRIDE") {
            Ok(value) => value.parse::<u64>().map_err(|_| {
                "POLYFISH_PILOT_GPU_TIMING_STRIDE must be a nonnegative integer".to_owned()
            })?,
            Err(std::env::VarError::NotPresent) => 0,
            Err(error) => return Err(format!("POLYFISH_PILOT_GPU_TIMING_STRIDE: {error}")),
        };
        let gpu_marker = if gpu_timing_stride > 0 {
            Some(
                device
                    .new_buffer(4, 0)
                    .ok_or("Metal GPU timing marker unavailable")?,
            )
        } else {
            None
        };
        Ok(Self {
            weights,
            proposal,
            sequence_models,
            sequence_paths: paths,
            sequence_depth: depth,
            ranked_followup_width,
            root_ranker,
            obs_dim: manifest.obs_dim,
            structured,
            compact_states: std::env::var("POLYFISH_PILOT_COMPACT_STATES")
                .map(|value| value != "0")
                .unwrap_or(true),
            move_bucket: std::env::var("POLYFISH_PILOT_MOVE_BUCKET")
                .unwrap_or_else(|_| "256".to_owned())
                .parse::<usize>()
                .ok()
                .filter(|value| *value >= 256 && value.is_power_of_two()),
            hoist_fast_conv: std::env::var("POLYFISH_PILOT_HOIST_FAST_CONV")
                .map(|value| value != "0")
                .unwrap_or(true),
            dedup_spatial: std::env::var("POLYFISH_PILOT_DEDUP_SPATIAL")
                .map(|value| value != "0")
                .unwrap_or(false),
            fork_spatial: std::env::var("POLYFISH_PILOT_FORK_SPATIAL")
                .map(|value| value != "0")
                .unwrap_or(false),
            feed_embeddings: cfg!(test)
                && (std::env::var_os("POLYFISH_PILOT_FEED_EMBEDDINGS").is_some()
                    || std::env::var_os("POLYFISH_PILOT_GPU_RESIDENT_EMBEDDINGS").is_some()),
            gpu_resident_embeddings: cfg!(test)
                && std::env::var_os("POLYFISH_PILOT_GPU_RESIDENT_EMBEDDINGS").is_some(),
            encoder_only: cfg!(test) && std::env::var_os("POLYFISH_PILOT_ENCODER_ONLY").is_some(),
            test_embeddings: RefCell::new(None),
            device,
            queue,
            async_desc,
            executable: RefCell::new(HashMap::new()),
            pool: Rc::new(RefCell::new(HashMap::new())),
            compiles: Cell::new(0),
            compile_ns: Cell::new(0),
            prep_ns: Cell::new(0),
            submit_ns: Cell::new(0),
            wait_ns: Rc::new(Cell::new(0)),
            readback_ns: Rc::new(Cell::new(0)),
            shape_profiles: Rc::new(RefCell::new(HashMap::new())),
            dispatches: Cell::new(0),
            gpu_timing_stride,
            gpu_marker,
        })
    }

    pub(super) fn timing_report(&self) -> Value {
        let mut gpu_timing = GpuTimingStats::default();
        let mut shapes = self
            .shape_profiles
            .borrow()
            .iter()
            .map(|(shape, profile)| {
                gpu_timing += &profile.gpu_timing;
                json!({"states":shape.states,"actor_states":shape.actor_states,
                    "goals":shape.goals,"moves":shape.moves,
                    "spatial_moves":shape.spatial_moves,"shared_boards":shape.shared_boards,
                    "graph_nodes":shape.graph_nodes,"sequence_width":shape.sequence_width,
                    "sequence_paths":shape.sequence_paths,"sequence_depth":shape.sequence_depth,
                    "dispatches":profile.dispatches,
                    "real_states":profile.real_states,"padded_states":profile.padded_states,
                    "real_actor_states":profile.real_actor_states,
                    "padded_actor_states":profile.padded_actor_states,
                    "real_goals":profile.real_goals,"padded_goals":profile.padded_goals,
                    "real_moves":profile.real_moves,"padded_moves":profile.padded_moves,
                    "real_spatial_moves":profile.real_spatial_moves,
                    "padded_spatial_moves":profile.padded_spatial_moves,
                    "prep_seconds":profile.prep_ns as f64/1e9,
                    "submit_seconds":profile.submit_ns as f64/1e9,
                    "wait_seconds":profile.wait_ns as f64/1e9,
                    "gpu_timing":profile.gpu_timing.report(self.gpu_timing_stride),
                    "readback_seconds":profile.readback_ns as f64/1e9})
            })
            .collect::<Vec<_>>();
        shapes.sort_by(|a, b| {
            b["wait_seconds"]
                .as_f64()
                .unwrap_or(0.0)
                .total_cmp(&a["wait_seconds"].as_f64().unwrap_or(0.0))
        });
        json!({"backend":"metal", "architecture":if self.structured {"units256"} else {"pooled_geo"},
            "compact_states":self.compact_states,
            "move_bucket":self.move_bucket,
            "hoist_fast_conv":self.hoist_fast_conv,
            "dedup_spatial":self.dedup_spatial,
            "fork_spatial":self.fork_spatial,
            "feed_embeddings":self.feed_embeddings,
            "gpu_resident_embeddings":self.gpu_resident_embeddings,
            "encoder_only":self.encoder_only,
            "sequence_paths":self.proposal.as_ref().map(|_| self.sequence_paths),
            "sequence_depth":self.proposal.as_ref().map(|_| self.sequence_depth),
            "compiles":self.compiles.get(),
            "compile_seconds":self.compile_ns.get() as f64/1e9,
            "prep_seconds":self.prep_ns.get() as f64/1e9,
            "submit_seconds":self.submit_ns.get() as f64/1e9,
            "wait_seconds":self.wait_ns.get() as f64/1e9,
            "gpu_timing":gpu_timing.report(self.gpu_timing_stride),
            "readback_seconds":self.readback_ns.get() as f64/1e9,
            "cached_shapes":self.executable.borrow().len(),
            "shape_profiles":shapes})
    }

    fn weight(&self, name: &str) -> &(Vec<usize>, Vec<f32>) {
        self.weights
            .get(name)
            .unwrap_or_else(|| panic!("missing Metal pilot weight {name}"))
    }

    fn constant(&self, graph: &Graph, name: &str, shape: Option<&[usize]>) -> Tensor {
        let (natural, values) = self.weight(name);
        graph
            .constant_f32_slice(values, shape.unwrap_or(natural))
            .unwrap_or_else(|| panic!("Metal pilot constant {name}"))
    }

    fn linear(&self, graph: &Graph, x: &Tensor, name: &str) -> Tensor {
        let out = self.weight(&format!("{name}.bias")).0[0];
        let w = self.constant(graph, &format!("{name}.weight"), None);
        let wt = graph
            .transpose(&w, &[1, 0], None)
            .expect("linear transpose");
        let b = self.constant(graph, &format!("{name}.bias"), Some(&[out]));
        let mm = graph
            .matrix_multiplication(x, &wt, None)
            .expect("linear matmul");
        graph.addition(&mm, &b, None).expect("linear bias")
    }

    fn mlp(&self, graph: &Graph, x: &Tensor, name: &str) -> Tensor {
        let first = self.linear(graph, x, &format!("{name}.0"));
        let first = graph.relu(&first, None).expect("mlp relu");
        self.linear(graph, &first, &format!("{name}.2"))
    }

    fn conv(&self, graph: &Graph, x: &Tensor, name: &str, padding: usize) -> Tensor {
        let w = self.constant(graph, &format!("{name}.weight"), None);
        let c = self.weight(&format!("{name}.bias")).0[0];
        let b = self.constant(graph, &format!("{name}.bias"), Some(&[1, c, 1, 1]));
        let y = self.conv_raw(graph, x, &w, padding);
        graph.addition(&y, &b, None).expect("pilot conv bias")
    }

    fn conv_raw(&self, graph: &Graph, x: &Tensor, w: &Tensor, padding: usize) -> Tensor {
        let desc = Convolution2DDescriptor::new(Convolution2DDescriptorInfo {
            stride_in_x: 1,
            stride_in_y: 1,
            dilation_rate_in_x: 1,
            dilation_rate_in_y: 1,
            groups: 1,
            padding_left: padding,
            padding_right: padding,
            padding_top: padding,
            padding_bottom: padding,
            padding_style: padding_style::EXPLICIT,
            data_layout: tensor_named_data_layout::NCHW,
            weights_layout: tensor_named_data_layout::OIHW,
        })
        .expect("pilot conv descriptor");
        graph.convolution2d(x, w, &desc, None).expect("pilot conv")
    }

    fn norm(&self, graph: &Graph, x: &Tensor, name: &str, batch: usize) -> Tensor {
        let c = self.weight(&format!("{name}.weight")).0[0];
        let grouped = graph
            .reshape(x, &[batch, 4, c / 4 * BOARD], None)
            .expect("pilot gn reshape");
        let mean = graph.mean(&grouped, &[2], None).expect("pilot gn mean");
        let diff = graph
            .subtraction(&grouped, &mean, None)
            .expect("pilot gn diff");
        let sq = graph
            .multiplication(&diff, &diff, None)
            .expect("pilot gn square");
        let var = graph.mean(&sq, &[2], None).expect("pilot gn var");
        let eps = graph
            .constant_scalar(1e-5, data_type::FLOAT32)
            .expect("pilot gn eps");
        let var = graph.addition(&var, &eps, None).expect("pilot gn var eps");
        let std = graph
            .unary_arithmetic(UnaryArithmeticOp::SquareRoot, &var, None)
            .expect("pilot gn sqrt");
        let normalized = graph.division(&diff, &std, None).expect("pilot gn div");
        let back = graph
            .reshape(&normalized, &[batch, c, 11, 11], None)
            .expect("pilot gn back");
        let gamma = self.constant(graph, &format!("{name}.weight"), Some(&[1, c, 1, 1]));
        let beta = self.constant(graph, &format!("{name}.bias"), Some(&[1, c, 1, 1]));
        let scaled = graph
            .multiplication(&back, &gamma, None)
            .expect("pilot gn gamma");
        graph.addition(&scaled, &beta, None).expect("pilot gn beta")
    }

    fn block(&self, graph: &Graph, x: &Tensor, name: &str, batch: usize) -> Tensor {
        let a = self.conv(graph, x, &format!("{name}.c1"), 1);
        let a = self.norm(graph, &a, &format!("{name}.n1"), batch);
        let a = graph.relu(&a, None).expect("pilot block relu1");
        let a = self.conv(graph, &a, &format!("{name}.c2"), 1);
        let a = self.norm(graph, &a, &format!("{name}.n2"), batch);
        let a = graph.addition(x, &a, None).expect("pilot block skip");
        graph.relu(&a, None).expect("pilot block relu2")
    }

    fn cat(&self, graph: &Graph, xs: &[&Tensor], axis: isize) -> Tensor {
        graph
            .concat_tensors(xs, axis, false, None)
            .expect("pilot concat")
    }

    fn code_column(&self, graph: &Graph, codes: &Tensor, col: usize, rows: usize) -> Tensor {
        let x = graph
            .slice(codes, 1, col as isize, 1, None)
            .expect("pilot code slice");
        graph
            .reshape(&x, &[rows], None)
            .expect("pilot code reshape")
    }

    fn embedding(&self, graph: &Graph, name: &str, indices: &Tensor) -> Tensor {
        let w = self.constant(graph, &format!("{name}.weight"), None);
        graph
            .gather(&w, indices, 0, 0, None)
            .expect("pilot embedding gather")
    }

    fn goal_embedding(
        &self,
        graph: &Graph,
        codes: &Tensor,
        reserve: &Tensor,
        rows: usize,
    ) -> Tensor {
        let kind = self.code_column(graph, codes, 0, rows);
        let tile = self.code_column(graph, codes, 1, rows);
        let kind = self.embedding(graph, "goal_kind", &kind);
        let tile = self.embedding(graph, "goal_tile", &tile);
        self.mlp(
            graph,
            &self.cat(graph, &[&kind, &tile, reserve], 1),
            "goal_fc",
        )
    }

    fn move_embedding(&self, graph: &Graph, moves: &Tensor, rows: usize) -> Tensor {
        let names = ["move_type", "move_source", "move_target", "move_option"];
        let parts: Vec<Tensor> = names
            .iter()
            .enumerate()
            .map(|(col, name)| {
                let index = self.code_column(graph, moves, col, rows);
                self.embedding(graph, name, &index)
            })
            .collect();
        self.mlp(
            graph,
            &self.cat(graph, &parts.iter().collect::<Vec<_>>(), 1),
            "move_fc",
        )
    }

    fn input_shapes(&self, s: Shape) -> Vec<(Vec<usize>, u32)> {
        if self.structured {
            return structured::input_shapes(s);
        }
        let mut out = vec![(vec![s.states, self.obs_dim], data_type::FLOAT32)];
        if self.feed_embeddings {
            out.extend([
                (vec![s.states, 32, 11, 11], data_type::FLOAT32),
                (vec![s.states, LATENT], data_type::FLOAT32),
            ]);
        }
        if s.plan() {
            out.extend([
                (vec![s.goals, 2], data_type::INT32),
                (vec![s.goals, 1], data_type::FLOAT32),
                (vec![s.goals], data_type::INT32),
            ]);
        }
        if s.actor() {
            if s.shared_boards {
                out.push((vec![s.actor_states], data_type::INT32));
            }
            out.extend([
                (vec![s.actor_states, 2], data_type::INT32),
                (vec![s.actor_states, 1], data_type::FLOAT32),
                (vec![s.actor_states, LATENT], data_type::FLOAT32),
                (vec![s.moves, 4], data_type::INT32),
                (vec![s.moves], data_type::INT32),
                (vec![s.moves, 4], data_type::FLOAT32),
            ]);
            if s.spatial_moves > 0 {
                out.extend([
                    (vec![s.spatial_moves, 4], data_type::INT32),
                    (vec![s.spatial_moves], data_type::INT32),
                    (vec![s.moves], data_type::INT32),
                ]);
            }
        }
        out
    }

    fn output_shapes(&self, s: Shape) -> Vec<Vec<usize>> {
        if s.sequence_width > 0 {
            return sequence::output_shapes(
                s,
                self.sequence_models.as_ref(),
                self.ranked_followup_width,
            );
        }
        if self.structured {
            return structured::output_shapes(s);
        }
        if self.encoder_only {
            return vec![vec![s.states, 32, 11, 11], vec![s.states, LATENT]];
        }
        let mut out = Vec::new();
        if !self.encoder_only && s.plan() {
            out.extend([
                vec![s.goals, 1],
                vec![s.goals, 1],
                vec![s.goals, 1],
                vec![s.goals, LATENT],
                vec![s.goals, 12],
            ]);
        }
        if !self.encoder_only && s.actor() {
            out.push(vec![s.moves, 1]);
        }
        out
    }

    fn build(&self, s: Shape) -> Executable {
        let started = Instant::now();
        let graph = Graph::new().expect("pilot graph");
        let shapes = self.input_shapes(s);
        let inputs: Vec<Tensor> = shapes
            .iter()
            .map(|(shape, dtype)| {
                graph
                    .placeholder(Some(shape), *dtype, None)
                    .expect("pilot placeholder")
            })
            .collect();
        if self.structured {
            let outputs = self.graph_outputs(&graph, s, &inputs);
            return self.compile(
                &graph,
                &inputs,
                &shapes,
                &outputs.iter().collect::<Vec<_>>(),
                started,
            );
        }
        let mut next = if self.feed_embeddings { 3 } else { 1 };
        let encoded = if self.feed_embeddings {
            None
        } else {
            let mean = self.constant(&graph, "mean", Some(&[1, self.obs_dim]));
            let scale = self.constant(&graph, "scale", Some(&[1, self.obs_dim]));
            let norm = graph
                .subtraction(&inputs[0], &mean, None)
                .expect("pilot obs subtract");
            let norm = graph
                .division(&norm, &scale, None)
                .expect("pilot obs scale");
            let lo = graph
                .constant_scalar(-10.0, data_type::FLOAT32)
                .expect("pilot clamp low");
            let hi = graph
                .constant_scalar(10.0, data_type::FLOAT32)
                .expect("pilot clamp high");
            let norm = graph
                .binary_arithmetic(BinaryArithmeticOp::Maximum, &norm, &lo, None)
                .expect("pilot clamp low");
            let norm = graph
                .binary_arithmetic(BinaryArithmeticOp::Minimum, &norm, &hi, None)
                .expect("pilot clamp high");
            let board = graph
                .slice(&norm, 1, 0, SPATIAL_DIM as isize, None)
                .expect("pilot board");
            let board = graph
                .reshape(&board, &[s.states, 70, 11, 11], None)
                .expect("pilot board reshape");
            let scalar = graph
                .slice(
                    &norm,
                    1,
                    SPATIAL_DIM as isize,
                    (self.obs_dim - SPATIAL_DIM) as isize,
                    None,
                )
                .expect("pilot scalar");
            let h = self.conv(&graph, &board, "stem", 1);
            let h = self.norm(&graph, &h, "stem_norm", s.states);
            let mut h = graph.relu(&h, None).expect("pilot stem relu");
            for i in 0..2 {
                h = self.block(&graph, &h, &format!("blocks.{i}"), s.states);
            }
            let pooled = graph.mean(&h, &[2, 3], None).expect("pilot pooled spatial");
            let pooled = graph
                .reshape(&pooled, &[s.states, 32], None)
                .expect("pilot pool reshape");
            let scalar = self.mlp(&graph, &scalar, "scalar");
            let scalar = graph.relu(&scalar, None).expect("pilot scalar relu");
            let z = self.linear(
                &graph,
                &self.cat(&graph, &[&pooled, &scalar], 1),
                "global_state",
            );
            let z = graph
                .unary_arithmetic(UnaryArithmeticOp::Tanh, &z, None)
                .expect("pilot state tanh");
            Some((h, z))
        };
        let (h, z) = encoded
            .as_ref()
            .map_or((&inputs[1], &inputs[2]), |(h, z)| (h, z));
        let mut outputs = Vec::new();
        if !self.encoder_only && s.plan() {
            let codes = &inputs[next];
            let reserve = &inputs[next + 1];
            let owners = &inputs[next + 2];
            next += 3;
            let goal = self.goal_embedding(&graph, codes, reserve, s.goals);
            let current = graph
                .gather(&z, owners, 0, 0, None)
                .expect("pilot plan owners");
            let base = self.cat(&graph, &[&current, &goal], 1);
            let prior = self.mlp(&graph, &base, "proposer");
            let direct = self.mlp(&graph, &base, "direct");
            let pre_change = self.mlp(&graph, &base, "slow_pre");
            let pre = graph
                .addition(&current, &pre_change, None)
                .expect("pilot slow pre");
            let reply_input = self.cat(&graph, &[&pre, &goal], 1);
            let reply_change = self.mlp(&graph, &reply_input, "slow_reply");
            let future = graph
                .addition(&pre, &reply_change, None)
                .expect("pilot slow reply");
            let outcome = self.mlp(&graph, &future, "outcome");
            let value = self.mlp(&graph, &pre, "value");
            let value = graph
                .unary_arithmetic(UnaryArithmeticOp::Tanh, &value, None)
                .expect("pilot value tanh");
            outputs.extend([prior, direct, value, pre, outcome]);
        }
        if !self.encoder_only && s.actor() {
            let board_owners = if s.shared_boards {
                let owners = Some(&inputs[next]);
                next += 1;
                owners
            } else {
                None
            };
            let codes = &inputs[next];
            let reserve = &inputs[next + 1];
            let targets = &inputs[next + 2];
            let moves = &inputs[next + 3];
            let owners = &inputs[next + 4];
            let geometry = &inputs[next + 5];
            let spatial_moves = if s.spatial_moves > 0 {
                &inputs[next + 6]
            } else {
                moves
            };
            let spatial_owners = if s.spatial_moves > 0 {
                &inputs[next + 7]
            } else {
                owners
            };
            let spatial_rows = if s.spatial_moves > 0 {
                s.spatial_moves
            } else {
                s.moves
            };
            let actor_z = if let Some(owners) = board_owners {
                graph.gather(&z, owners, 0, 0, None).expect("pilot actor z")
            } else {
                graph
                    .slice(&z, 0, 0, s.actor_states as isize, None)
                    .expect("pilot actor z")
            };
            let actor_h = if let Some(owners) = board_owners {
                graph.gather(&h, owners, 0, 0, None).expect("pilot actor h")
            } else {
                graph
                    .slice(&h, 0, 0, s.actor_states as isize, None)
                    .expect("pilot actor h")
            };
            let goal = self.goal_embedding(&graph, codes, reserve, s.actor_states);
            let move_features = self.move_embedding(&graph, moves, s.moves);
            let current = graph
                .gather(&actor_z, owners, 0, 0, None)
                .expect("pilot actor owners");
            let source = self.code_column(&graph, spatial_moves, 1, spatial_rows);
            let dest = self.code_column(&graph, spatial_moves, 2, spatial_rows);
            let source = graph
                .one_hot(&source, 122, data_type::FLOAT32, None)
                .expect("pilot source onehot");
            let dest = graph
                .one_hot(&dest, 122, data_type::FLOAT32, None)
                .expect("pilot dest onehot");
            let source = graph
                .slice(&source, 1, 0, BOARD as isize, None)
                .expect("pilot source trim");
            let dest = graph
                .slice(&dest, 1, 0, BOARD as isize, None)
                .expect("pilot dest trim");
            let source = graph
                .reshape(&source, &[spatial_rows, 1, 11, 11], None)
                .expect("pilot source map");
            let dest = graph
                .reshape(&dest, &[spatial_rows, 1, 11, 11], None)
                .expect("pilot dest map");
            let spatial_h = if s.spatial_moves > 0 {
                graph
                    .slice(&h, 0, 0, s.actor_states.min(s.states) as isize, None)
                    .expect("pilot spatial board slice")
            } else {
                actor_h
            };
            let current_h = graph
                .gather(&spatial_h, spatial_owners, 0, 0, None)
                .expect("pilot actor spatial owners");
            let change = if self.hoist_fast_conv {
                let (shape, weights) = self.weight("fast_map.0.weight");
                assert_eq!(shape.as_slice(), &[32, 34, 3, 3]);
                let mut board_weights = Vec::with_capacity(32 * 32 * 9);
                let mut move_weights = Vec::with_capacity(32 * 2 * 9);
                for output in 0..32 {
                    let offset = output * 34 * 9;
                    board_weights.extend_from_slice(&weights[offset..offset + 32 * 9]);
                    move_weights.extend_from_slice(&weights[offset + 32 * 9..offset + 34 * 9]);
                }
                let board_weight = graph
                    .constant_f32_slice(&board_weights, &[32, 32, 3, 3])
                    .expect("pilot fast board weight");
                let move_weight = graph
                    .constant_f32_slice(&move_weights, &[32, 2, 3, 3])
                    .expect("pilot fast move weight");
                let board_change = self.conv_raw(&graph, &spatial_h, &board_weight, 1);
                let board_change = graph
                    .gather(&board_change, spatial_owners, 0, 0, None)
                    .expect("pilot fast board gather");
                let maps = self.cat(&graph, &[&source, &dest], 1);
                let move_change = self.conv_raw(&graph, &maps, &move_weight, 1);
                let change = graph
                    .addition(&board_change, &move_change, None)
                    .expect("pilot fast conv sum");
                let bias = self.constant(&graph, "fast_map.0.bias", Some(&[1, 32, 1, 1]));
                graph
                    .addition(&change, &bias, None)
                    .expect("pilot fast conv bias")
            } else {
                let fast_input = self.cat(&graph, &[&current_h, &source, &dest], 1);
                self.conv(&graph, &fast_input, "fast_map.0", 1)
            };
            let change = graph.relu(&change, None).expect("pilot fast map relu");
            let change =
                if cfg!(test) && std::env::var_os("POLYFISH_PILOT_SKIP_FAST_BLOCK").is_some() {
                    change
                } else {
                    self.block(&graph, &change, "fast_map.2", spatial_rows)
                };
            let change = self.conv(&graph, &change, "fast_map.3", 0);
            let change = graph.mean(&change, &[2, 3], None).expect("pilot fast pool");
            let change = graph
                .reshape(&change, &[spatial_rows, 32], None)
                .expect("pilot fast pool reshape");
            let change = if s.spatial_moves > 0 {
                graph
                    .gather(&change, &inputs[next + 8], 0, 0, None)
                    .expect("pilot spatial reuse")
            } else {
                change
            };
            let fast_input = self.cat(&graph, &[&current, &move_features, &change], 1);
            let fast = self.mlp(&graph, &fast_input, "fast");
            let next_z = graph
                .addition(&current, &fast, None)
                .expect("pilot fast residual");
            let target = graph
                .gather(targets, owners, 0, 0, None)
                .expect("pilot actor targets");
            let goal = graph
                .gather(&goal, owners, 0, 0, None)
                .expect("pilot actor goals");
            let actor_input = self.cat(
                &graph,
                &[&current, &next_z, &target, &goal, &move_features, geometry],
                1,
            );
            outputs.push(self.mlp(&graph, &actor_input, "actor"));
        }
        let targets: Vec<&Tensor> = if self.encoder_only {
            vec![h, z]
        } else {
            outputs.iter().collect()
        };
        self.compile(&graph, &inputs, &shapes, &targets, started)
    }

    fn compile(
        &self,
        graph: &Graph,
        inputs: &[Tensor],
        shapes: &[(Vec<usize>, u32)],
        targets: &[&Tensor],
        started: Instant,
    ) -> Executable {
        let descriptions: Vec<FeedDescription<'_>> = inputs
            .iter()
            .zip(shapes.iter())
            .map(|(tensor, (shape, dtype))| FeedDescription {
                tensor,
                shape,
                data_type: *dtype,
            })
            .collect();
        let executable = graph
            .compile(&self.device, &descriptions, targets)
            .expect("pilot graph compile");
        self.compiles.set(self.compiles.get() + 1);
        self.compile_ns
            .set(self.compile_ns.get() + started.elapsed().as_nanos() as u64);
        executable
    }
}

#[cfg(test)]
#[path = "metal_pilot_profile_tests.rs"]
mod profile_tests;

#[path = "metal_pilot_structured.rs"]
mod structured;

#[path = "metal_pilot_io.rs"]
mod io;

#[path = "metal_pilot_gpu_timing.rs"]
mod gpu_timing;

#[path = "metal_pilot_sequence.rs"]
mod sequence;
pub(crate) use sequence::SequencePath;
