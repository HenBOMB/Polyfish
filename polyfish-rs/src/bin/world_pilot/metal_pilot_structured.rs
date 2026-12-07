use super::*;
use crate::graph_pilot::input::{Input, SUMMARY_WIDTH};
use apple_mpsgraph::{ReductionAxisOp, scatter_mode};

#[path = "metal_pilot_structured_input.rs"]
mod packing;

const TILE_ROWS: usize = BOARD + 1;
const TILE_CHANNELS: usize = 53;
const NODE_WIDTH: usize = 64;
const CATEGORY_NAMES: [&str; 4] = [
    "terrain_category",
    "resource_category",
    "structure_category",
    "unit_category",
];
const CATEGORY_WIDTHS: [usize; 4] = [4, 4, 6, 8];

pub(super) fn validate_weights(
    weights: &HashMap<String, (Vec<usize>, Vec<f32>)>,
) -> Result<(), String> {
    let expect = |name: &str, shape: &[usize]| {
        if weights.get(name).is_some_and(|(dims, _)| dims == shape) {
            Ok(())
        } else {
            Err(format!("Metal graph missing or mismatched weight {name}"))
        }
    };
    let linear = |name: &str, input, output, bias| {
        expect(&format!("{name}.weight"), &[output, input])?;
        if bias {
            expect(&format!("{name}.bias"), &[output])?;
        }
        Ok::<(), String>(())
    };
    let norm = |name: &str, width| {
        expect(&format!("{name}.weight"), &[width])?;
        expect(&format!("{name}.bias"), &[width])
    };
    let conv = |name: &str, input| {
        expect(&format!("{name}.weight"), &[32, input, 3, 3])?;
        expect(&format!("{name}.bias"), &[32])
    };
    conv("stem", TILE_CHANNELS)?;
    norm("norm", 32)?;
    for block in ["blocks.0", "blocks.1"] {
        for (conv_name, norm_name) in [("c1", "n1"), ("c2", "n2")] {
            conv(&format!("{block}.{conv_name}"), 32)?;
            norm(&format!("{block}.{norm_name}"), 32)?;
        }
    }
    for ((name, width), rows) in CATEGORY_NAMES
        .into_iter()
        .zip(CATEGORY_WIDTHS)
        .zip([9, 10, 64, 64])
    {
        expect(&format!("{name}.weight"), &[rows, width])?;
    }
    for (name, rows, width) in [
        ("kind", 6, 8),
        ("tech", 128, 16),
        ("goal_kind", 3, 16),
        ("goal_tile", TILE_ROWS, 32),
        ("move_type", 12, 16),
        ("move_source", TILE_ROWS, 16),
        ("move_dest", TILE_ROWS, 16),
        ("move_option", 193, 32),
    ] {
        expect(&format!("{name}.weight"), &[rows, width])?;
    }
    linear("node_input", 65, NODE_WIDTH, true)?;
    linear("unit_to_map", NODE_WIDTH, 32, false)?;
    linear("global_state", 160, LATENT, true)?;
    for layer in ["graph_layers.0", "graph_layers.1"] {
        expect(&format!("{layer}.edge_type"), &[3, NODE_WIDTH])?;
        linear(&format!("{layer}.incoming"), NODE_WIDTH, NODE_WIDTH, false)?;
        linear(&format!("{layer}.outgoing"), NODE_WIDTH, NODE_WIDTH, false)?;
        linear(&format!("{layer}.update"), NODE_WIDTH, NODE_WIDTH, true)?;
        norm(&format!("{layer}.norm"), NODE_WIDTH)?;
    }
    for (name, input, hidden, output) in [
        ("flat", SUMMARY_WIDTH, 64, 64),
        ("goal_fc", 49, 64, 64),
        ("move_fc", 80, 64, 64),
        ("pre", LATENT + 96, 256, LATENT),
        ("fast", LATENT + 128, 256, LATENT),
        ("proposer", LATENT + 64, 128, 1),
        ("direct", LATENT + 64, 128, 1),
        ("value", LATENT, 128, 1),
        ("actor", 3 * LATENT + 128, 256, 1),
    ] {
        linear(&format!("{name}.0"), input, hidden, true)?;
        linear(&format!("{name}.2"), hidden, output, true)?;
    }
    Ok(())
}

fn f32_dims(dims: &[usize]) -> (Vec<usize>, u32) {
    (dims.to_vec(), data_type::FLOAT32)
}
fn i32_dims(dims: &[usize]) -> (Vec<usize>, u32) {
    (dims.to_vec(), data_type::INT32)
}

pub(super) fn input_shapes(s: Shape) -> Vec<(Vec<usize>, u32)> {
    let n = s.states * s.graph_nodes;
    let mut dims = vec![
        f32_dims(&[s.states, TILE_CHANNELS, 11, 11]),
        f32_dims(&[s.states, SUMMARY_WIDTH]),
        f32_dims(&[n, 24]),
        f32_dims(&[n, 9]),
        i32_dims(&[n]),
        f32_dims(&[n, 1]),
        i32_dims(&[n * 3]),
        f32_dims(&[n, 3, 1]),
        f32_dims(&[n, 1]),
        f32_dims(&[s.states, 1]),
        i32_dims(&[s.states * BOARD]),
        f32_dims(&[s.states * BOARD, 1]),
    ];
    if s.plan() {
        dims.extend([
            f32_dims(&[s.goals, 49]),
            i32_dims(&[s.goals]),
            i32_dims(&[s.goals]),
        ]);
    }
    if s.actor() {
        dims.extend([
            f32_dims(&[s.actor_states, 49]),
            f32_dims(&[s.actor_states, LATENT]),
            f32_dims(&[s.moves, 80]),
            i32_dims(&[s.moves]),
            i32_dims(&[s.moves]),
            i32_dims(&[s.moves]),
            i32_dims(&[s.moves]),
        ]);
    }
    if s.sequence_width > 0 {
        dims.extend(super::sequence::input_shapes(s));
    }
    dims
}

pub(super) fn output_shapes(s: Shape) -> Vec<Vec<usize>> {
    if s.sequence_width > 0 {
        return super::sequence::output_shapes(s);
    }
    let mut outputs = Vec::new();
    if s.plan() {
        outputs.push(vec![s.goals, LATENT + 3]);
    }
    if s.actor() {
        outputs.push(vec![s.moves, 1]);
    }
    outputs
}

fn scalar(g: &Graph, value: f64) -> Tensor {
    g.constant_scalar(value, data_type::FLOAT32)
        .expect("graph scalar")
}

fn gather(g: &Graph, data: &Tensor, index: &Tensor) -> Tensor {
    g.gather(data, index, 0, 0, None).expect("graph gather")
}

fn sum(g: &Graph, x: &Tensor, axis: isize) -> Tensor {
    g.reduce_axis(ReductionAxisOp::Sum, x, axis, None)
        .expect("graph sum")
}

fn gelu(g: &Graph, x: &Tensor) -> Tensor {
    // Abramowitz and Stegun 7.1.26 bounds the erf approximation error by 1.5e-7.
    let t = g
        .multiplication(x, &scalar(g, std::f64::consts::FRAC_1_SQRT_2), None)
        .unwrap();
    let a = g
        .unary_arithmetic(UnaryArithmeticOp::Absolute, &t, None)
        .unwrap();
    let sign = g
        .unary_arithmetic(UnaryArithmeticOp::Sign, &t, None)
        .unwrap();
    let one = scalar(g, 1.0);
    let ax = g.multiplication(&a, &scalar(g, 0.3275911), None).unwrap();
    let ax = g.addition(&ax, &one, None).unwrap();
    let inv = g.division(&one, &ax, None).unwrap();
    let mut p = scalar(g, 1.061405429);
    for c in [-1.453152027, 1.421413741, -0.284496736, 0.254829592] {
        p = g
            .addition(
                &g.multiplication(&p, &inv, None).unwrap(),
                &scalar(g, c),
                None,
            )
            .unwrap();
    }
    let sq = g
        .unary_arithmetic(UnaryArithmeticOp::Square, &a, None)
        .unwrap();
    let neg = g
        .unary_arithmetic(UnaryArithmeticOp::Negative, &sq, None)
        .unwrap();
    let exp = g
        .unary_arithmetic(UnaryArithmeticOp::Exponent, &neg, None)
        .unwrap();
    let p = g
        .multiplication(&g.multiplication(&p, &inv, None).unwrap(), &exp, None)
        .unwrap();
    let erf = g
        .multiplication(&sign, &g.subtraction(&one, &p, None).unwrap(), None)
        .unwrap();
    let half = g.multiplication(x, &scalar(g, 0.5), None).unwrap();
    g.multiplication(&half, &g.addition(&one, &erf, None).unwrap(), None)
        .unwrap()
}

impl MetalPilot {
    fn without_bias(&self, g: &Graph, x: &Tensor, name: &str) -> Tensor {
        let weight = self.constant(g, &format!("{name}.weight"), None);
        let transposed = g.transpose(&weight, &[1, 0], None).unwrap();
        g.matrix_multiplication(x, &transposed, None).unwrap()
    }

    fn message_layer(
        &self,
        g: &Graph,
        nodes: &Tensor,
        x: &[Tensor],
        n: usize,
        layer: usize,
    ) -> Tensor {
        let name = format!("graph_layers.{layer}");
        let w = self.constant(g, &format!("{name}.edge_type"), Some(&[1, 3, NODE_WIDTH]));
        let edges = g.multiplication(&w, &x[7], None).unwrap();
        let sent = self.without_bias(g, nodes, &format!("{name}.outgoing"));
        let sent = gather(g, &sent, &x[6]);
        let sent = g.reshape(&sent, &[n, 3, NODE_WIDTH], None).unwrap();
        let sent = g.multiplication(&sent, &edges, None).unwrap();
        let sent = g
            .reshape(&sum(g, &sent, 1), &[n, NODE_WIDTH], None)
            .unwrap();

        let received = self.without_bias(g, nodes, &format!("{name}.incoming"));
        let received = g.reshape(&received, &[n, 1, NODE_WIDTH], None).unwrap();
        let received = g.multiplication(&received, &edges, None).unwrap();
        let received = g.reshape(&received, &[n * 3, NODE_WIDTH], None).unwrap();
        let received = g
            .scatter(
                &received,
                &x[6],
                &[n, NODE_WIDTH],
                0,
                scatter_mode::ADD,
                None,
            )
            .unwrap();
        let received = g.division(&received, &x[8], None).unwrap();

        let values = g
            .addition(&g.addition(nodes, &sent, None).unwrap(), &received, None)
            .unwrap();
        let update = self.linear(g, &values, &format!("{name}.update"));
        let nodes = g.addition(nodes, &gelu(g, &update), None).unwrap();
        let mean = g.mean(&nodes, &[1], None).unwrap();
        let centered = g.subtraction(&nodes, &mean, None).unwrap();
        let square = g
            .unary_arithmetic(UnaryArithmeticOp::Square, &centered, None)
            .unwrap();
        let var = g.mean(&square, &[1], None).unwrap();
        let variance = g.addition(&var, &scalar(g, 1e-5), None).unwrap();
        let sd = g
            .unary_arithmetic(UnaryArithmeticOp::SquareRoot, &variance, None)
            .unwrap();
        let normalized = g.division(&centered, &sd, None).unwrap();
        let gamma = self.constant(g, &format!("{name}.norm.weight"), None);
        let beta = self.constant(g, &format!("{name}.norm.bias"), None);
        let affine = g
            .addition(
                &g.multiplication(&normalized, &gamma, None).unwrap(),
                &beta,
                None,
            )
            .unwrap();
        g.multiplication(&affine, &x[5], None).unwrap()
    }

    fn padded_tiles(&self, g: &Graph, tiles: &Tensor, states: usize) -> Tensor {
        let zero = g
            .constant_f32_slice(&vec![0.; states * 32], &[states, 1, 32])
            .unwrap();
        let tiles = self.cat(g, &[tiles, &zero], 1);
        g.reshape(&tiles, &[states * TILE_ROWS, 32], None).unwrap()
    }

    fn encode_structured(&self, g: &Graph, s: Shape, x: &[Tensor]) -> (Tensor, Tensor) {
        let h = self.conv(g, &x[0], "stem", 1);
        let h = self.norm(g, &h, "norm", s.states);
        let h = g.relu(&h, None).unwrap();
        let h = self.block(g, &h, "blocks.0", s.states);
        let h = self.block(g, &h, "blocks.1", s.states);
        let h = g.reshape(&h, &[s.states, 32, BOARD], None).unwrap();
        let h = g.transpose(&h, &[0, 2, 1], None).unwrap();
        let local = gather(g, &self.padded_tiles(g, &h, s.states), &x[4]);
        let node_input = self.cat(g, &[&x[2], &local, &x[3]], 1);
        let nodes = self.linear(g, &node_input, "node_input");
        let nodes = g.multiplication(&nodes, &x[5], None).unwrap();
        let n = s.states * s.graph_nodes;
        let nodes = self.message_layer(g, &nodes, x, n, 0);
        let nodes = self.message_layer(g, &nodes, x, n, 1);

        let spatial_units = gather(g, &nodes, &x[10]);
        let spatial_units = g.multiplication(&spatial_units, &x[11], None).unwrap();
        let units = self.without_bias(g, &spatial_units, "unit_to_map");
        let units = g.reshape(&units, &[s.states, BOARD, 32], None).unwrap();
        let h = g.addition(&h, &units, None).unwrap();
        let pool = g
            .reshape(&g.mean(&h, &[1], None).unwrap(), &[s.states, 32], None)
            .unwrap();

        let nodes = g
            .reshape(&nodes, &[s.states, s.graph_nodes, NODE_WIDTH], None)
            .unwrap();
        let first = g.slice(&nodes, 1, 0, 2, None).unwrap();
        let first = g
            .reshape(
                &g.mean(&first, &[1], None).unwrap(),
                &[s.states, NODE_WIDTH],
                None,
            )
            .unwrap();
        let all = g
            .reshape(&sum(g, &nodes, 1), &[s.states, NODE_WIDTH], None)
            .unwrap();
        let all = g.division(&all, &x[9], None).unwrap();
        let graph = g
            .multiplication(
                &g.addition(&first, &all, None).unwrap(),
                &scalar(g, 0.5),
                None,
            )
            .unwrap();
        let flat = self.mlp(g, &x[1], "flat");
        let z = self.linear(g, &self.cat(g, &[&pool, &flat, &graph], 1), "global_state");
        let z = g
            .unary_arithmetic(UnaryArithmeticOp::Tanh, &z, None)
            .unwrap();
        (self.padded_tiles(g, &h, s.states), z)
    }

    pub(super) fn graph_outputs(&self, g: &Graph, s: Shape, x: &[Tensor]) -> Vec<Tensor> {
        let (tiles, z) = self.encode_structured(g, s, x);
        if s.sequence_width > 0 {
            return self.sequence_outputs(g, s, &tiles, &z, &x[12..]);
        }
        let mut outputs = Vec::new();
        let mut x = &x[12..];
        if s.plan() {
            let goal = self.mlp(g, &x[0], "goal_fc");
            let own = gather(g, &z, &x[1]);
            let local = gather(g, &tiles, &x[2]);
            let pre = self.mlp(g, &self.cat(g, &[&own, &goal, &local], 1), "pre");
            let future = g.addition(&own, &pre, None).unwrap();
            let source = self.cat(g, &[&own, &goal], 1);
            let proposal = self.mlp(g, &source, "proposer");
            let direct = self.mlp(g, &source, "direct");
            let direct = g
                .unary_arithmetic(UnaryArithmeticOp::Tanh, &direct, None)
                .unwrap();
            let value = self.mlp(g, &future, "value");
            let value = g
                .unary_arithmetic(UnaryArithmeticOp::Tanh, &value, None)
                .unwrap();
            outputs.push(self.cat(g, &[&proposal, &direct, &value, &future], 1));
            x = &x[3..];
        }
        if s.actor() {
            let goal = self.mlp(g, &x[0], "goal_fc");
            let goal = gather(g, &goal, &x[3]);
            let target = gather(g, &x[1], &x[3]);
            let moves = self.mlp(g, &x[2], "move_fc");
            let own = gather(g, &z, &x[4]);
            let source = gather(g, &tiles, &x[5]);
            let dest = gather(g, &tiles, &x[6]);
            let change = self.mlp(g, &self.cat(g, &[&own, &moves, &source, &dest], 1), "fast");
            let future = g.addition(&own, &change, None).unwrap();
            let input = self.cat(g, &[&own, &future, &target, &goal, &moves], 1);
            outputs.push(self.mlp(g, &input, "actor"));
        }
        outputs
    }
}
