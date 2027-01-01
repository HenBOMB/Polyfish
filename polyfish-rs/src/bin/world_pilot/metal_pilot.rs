use super::native::{ActorInput, PlanInput};
use apple_metal::{CommandBuffer, CommandQueue, MetalBuffer, MetalDevice};
use apple_mpsgraph::{
    Convolution2DDescriptor, Convolution2DDescriptorInfo, Executable,
    ExecutableExecutionDescriptor, FeedDescription, Graph, Tensor, TensorData, UnaryArithmeticOp,
    data_type, padding_style, tensor_named_data_layout,
};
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
    graph_nodes: usize,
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
    feeds: Vec<Feed>,
    goal_offsets: Vec<usize>,
    move_offsets: Vec<usize>,
}

struct BufferSet {
    inputs: Vec<MetalBuffer>,
    outputs: Vec<MetalBuffer>,
}

pub(super) struct MetalPilot {
    weights: HashMap<String, (Vec<usize>, Vec<f32>)>,
    move_bucket: Option<usize>,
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
}

pub(super) struct Pending {
    packed: Packed,
    set: Option<BufferSet>,
    inputs: Vec<TensorData>,
    outputs: Vec<TensorData>,
    completion: CommandBuffer,
    pool: Rc<RefCell<HashMap<Shape, Vec<BufferSet>>>>,
    wait_ns: Rc<Cell<u64>>,
    readback_ns: Rc<Cell<u64>>,
}

impl MetalPilot {
    pub(super) fn load(directory: &str, model: &str) -> Result<Self, String> {
        let root = Path::new(directory);
        let manifest: Manifest = serde_json::from_slice(
            &std::fs::read(root.join("metal_manifest.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        if manifest.schema != "world-pilot-metal-v1"
            || manifest.architecture != "units256"
            || manifest.plan_horizon != "own"
            || manifest.latent_dim != LATENT
            || manifest.obs_dim <= 8470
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
        structured::validate_weights(&weights)?;
        let device = MetalDevice::system_default().ok_or("Metal device unavailable")?;
        let queue = device
            .new_command_queue()
            .ok_or("Metal command queue unavailable")?;
        let async_desc =
            ExecutableExecutionDescriptor::new().ok_or("Metal execution descriptor unavailable")?;
        async_desc
            .set_wait_until_completed(false)
            .map_err(|e| format!("Metal async: {e:?}"))?;
        Ok(Self {
            weights,
            move_bucket: std::env::var("POLYFISH_PILOT_MOVE_BUCKET")
                .unwrap_or_else(|_| "256".to_owned())
                .parse::<usize>()
                .ok()
                .filter(|value| *value >= 256 && value.is_power_of_two()),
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
        })
    }

    pub(super) fn timing_report(&self) -> Value {
        json!({"backend":"metal", "architecture":"units256",
            "move_bucket":self.move_bucket,
            "compiles":self.compiles.get(),
            "compile_seconds":self.compile_ns.get() as f64/1e9,
            "prep_seconds":self.prep_ns.get() as f64/1e9,
            "submit_seconds":self.submit_ns.get() as f64/1e9,
            "wait_seconds":self.wait_ns.get() as f64/1e9,
            "readback_seconds":self.readback_ns.get() as f64/1e9,
            "cached_shapes":self.executable.borrow().len()})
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

    fn input_shapes(&self, shape: Shape) -> Vec<(Vec<usize>, u32)> {
        structured::input_shapes(shape)
    }

    fn output_shapes(&self, shape: Shape) -> Vec<Vec<usize>> {
        structured::output_shapes(shape)
    }

    fn build(&self, shape: Shape) -> Executable {
        let started = Instant::now();
        let graph = Graph::new().expect("pilot graph");
        let shapes = self.input_shapes(shape);
        let inputs: Vec<Tensor> = shapes
            .iter()
            .map(|(dims, dtype)| {
                graph
                    .placeholder(Some(dims), *dtype, None)
                    .expect("pilot placeholder")
            })
            .collect();
        let outputs = self.graph_outputs(&graph, shape, &inputs);
        self.compile(
            &graph,
            &inputs,
            &shapes,
            &outputs.iter().collect::<Vec<_>>(),
            started,
        )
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

#[path = "metal_pilot_structured.rs"]
mod structured;

#[path = "metal_pilot_io.rs"]
mod io;
