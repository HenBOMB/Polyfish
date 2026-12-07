use super::*;
use apple_mpsgraph::ReductionAxisOp;
use std::collections::HashSet;

const PATHS: usize = 5;
const DEPTH: usize = 5;
const CANDIDATES: usize = 8;
const END: [i32; 4] = [10, BOARD as i32, BOARD as i32, 192];
const BOARD_CHANNELS: [usize; 9] = [25, 30, 31, 64, 65, 66, 67, 68, 69];

pub(crate) struct SequencePath {
    pub(crate) root_index: usize,
    pub(crate) moves: Vec<[usize; 4]>,
    pub(crate) progress: i32,
    pub(crate) value: f32,
}

pub(super) struct Proposal {
    codes: Vec<i32>,
    source: Vec<i32>,
    destination: Vec<i32>,
    destination_mask: Vec<f32>,
    goal_offsets: Vec<f32>,
}

type WeightMap = HashMap<String, (Vec<usize>, Vec<f32>)>;

impl Proposal {
    pub(super) fn load(path: &Path, weights: &mut WeightMap) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let tensors = SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
        let tensor = |name: &str, shape: &[usize], dtype| {
            let key = format!("proposal.{name}");
            let data = tensors.tensor(&key).map_err(|e| format!("{key}: {e}"))?;
            if data.dtype() != dtype || data.shape() != shape {
                return Err(format!("invalid Metal proposal tensor {key}"));
            }
            Ok(data)
        };
        let read_i32 = |name: &str, shape: &[usize]| {
            let data = tensor(name, shape, Dtype::I32)?;
            Ok::<Vec<i32>, String>(
                data.data()
                    .chunks_exact(4)
                    .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
                    .collect(),
            )
        };
        let read_f32 = |name: &str, shape: &[usize]| {
            let data = tensor(name, shape, Dtype::F32)?;
            let rows: Vec<f32> = data
                .data()
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            if rows.iter().any(|x| !x.is_finite()) {
                return Err(format!("nonfinite Metal proposal tensor {name}"));
            }
            Ok(rows)
        };
        let codes = tensors
            .tensor("proposal.codes")
            .map_err(|e| e.to_string())?;
        let count = *codes.shape().first().unwrap_or(&0);
        if !(CANDIDATES..=BOARD * 73 + 1).contains(&count) {
            return Err("invalid Metal proposal candidate count".into());
        }
        let codes = read_i32("codes", &[count, 4])?;
        let source = read_i32("source_indices", &[count - 1])?;
        let destination = read_i32("destination_indices", &[count - 1])?;
        let destination_mask = read_f32("destination_mask", &[count - 1])?;
        let goal_offsets = read_f32("goal_offsets", &[BOARD + 1, BOARD, 3])?;
        let mut distinct = HashSet::new();
        if codes[codes.len() - 4..] != END
            || codes[..codes.len() - 4].chunks_exact(4).any(|code| {
                !(1..=3).contains(&code[0])
                    || !(0..BOARD as i32).contains(&code[1])
                    || if code[0] == 3 {
                        code[2] != BOARD as i32
                    } else {
                        !(0..BOARD as i32).contains(&code[2])
                    }
                    || code[3] != 192
                    || !distinct.insert(code)
            })
            || source
                .iter()
                .chain(&destination)
                .any(|&i| !(0..(BOARD * 75) as i32).contains(&i))
            || destination_mask.iter().any(|&m| m != 0.0 && m != 1.0)
        {
            return Err("invalid Metal proposal move catalog".into());
        }
        for (layer, output, input) in [
            ("tile", 48, 35),
            ("context", 48, 260),
            ("local", 150, 48),
            ("end", 2, 260),
        ] {
            for (suffix, shape) in [("weight", vec![output, input]), ("bias", vec![output])] {
                let name = format!("{layer}.{suffix}");
                let data = read_f32(&name, &shape)?;
                weights.insert(format!("proposal.{name}"), (shape, data));
            }
        }
        Ok(Self {
            codes,
            source,
            destination,
            destination_mask,
            goal_offsets,
        })
    }
}

pub(super) fn validate_transition(weights: &WeightMap) -> Result<(), String> {
    for (name, shape) in [
        ("fast_map.weight", vec![32, 42, 3, 3]),
        ("fast_map.bias", vec![32]),
        ("move_map.weight", vec![8, 64]),
        ("move_map.bias", vec![8]),
        ("board_decoder.weight", vec![70, 32, 1, 1]),
        ("board_decoder.bias", vec![70]),
        ("economy_decoder.0.weight", vec![128, LATENT]),
        ("economy_decoder.0.bias", vec![128]),
        ("economy_decoder.2.weight", vec![4, 128]),
        ("economy_decoder.2.bias", vec![4]),
    ] {
        if weights.get(name).is_none_or(|(dims, _)| *dims != shape) {
            return Err(format!(
                "Metal sequence missing or mismatched weight {name}"
            ));
        }
    }
    Ok(())
}

pub(super) fn input_shapes(s: Shape) -> Vec<(Vec<usize>, u32)> {
    vec![
        (vec![s.moves, 4], data_type::INT32),
        (vec![s.states, s.sequence_width], data_type::INT32),
        (vec![s.states, s.sequence_width], data_type::INT32),
        (vec![s.states, 2], data_type::INT32),
        (vec![s.states, 1], data_type::FLOAT32),
    ]
}

pub(super) fn output_shapes(s: Shape) -> Vec<Vec<usize>> {
    let paths = s.states * PATHS;
    vec![vec![paths], vec![paths, DEPTH, 4], vec![paths, 2]]
}

impl MetalPilot {
    pub(crate) fn submit_sequence(&self, actors: Vec<ActorInput>) -> Result<Pending, String> {
        if self.proposal.is_none() {
            return Err("Metal sequence search needs POLYFISH_LATENT_PROPOSAL".into());
        }
        let started = Instant::now();
        let width = actors
            .iter()
            .map(|r| r.legal.len())
            .max()
            .ok_or("empty Metal sequence batch")?
            .next_power_of_two()
            .max(128);
        let mut allowed = vec![0; actors.len().next_power_of_two() * width];
        let mut lookup = allowed.clone();
        let mut codes = Vec::new();
        let mut goals = Vec::new();
        let mut reserve = Vec::new();
        for (board, actor) in actors.iter().enumerate() {
            if actor.legal.is_empty()
                || actor.goal.kind > 2
                || !(-1..BOARD as i32).contains(&actor.goal.tile)
            {
                return Err("invalid Metal sequence actor request".into());
            }
            let tile = if actor.goal.tile < 0 {
                BOARD as i32
            } else {
                actor.goal.tile
            };
            goals.extend([actor.goal.kind as i32, tile]);
            reserve.push(actor.goal.reserve as f32 / 30.0);
            let mut distinct = HashSet::new();
            for (slot, code) in actor.legal.iter().enumerate() {
                if code[0] >= 12 || code[1] > BOARD || code[2] > BOARD || code[3] >= 193 {
                    return Err(format!("invalid Metal root move code {code:?}"));
                }
                let idx = board * width + slot;
                lookup[idx] = (codes.len() / 4) as i32;
                allowed[idx] = i32::from(distinct.insert(code));
                codes.extend(code.map(|part| part as i32));
            }
        }
        let mut packed = self.pack_structured_with_sequence(Vec::new(), actors, width)?;
        lookup.resize(packed.shape.states * width, 0);
        allowed.resize(packed.shape.states * width, 0);
        codes.resize(packed.shape.moves * 4, 0);
        goals.resize(packed.shape.states * 2, 0);
        reserve.resize(packed.shape.states, 0.0);
        packed.feeds.extend([
            Feed::I32(codes),
            Feed::I32(lookup),
            Feed::I32(allowed),
            Feed::I32(goals),
            Feed::F32(reserve),
        ]);
        self.submit_packed(packed, started)
    }
}

impl Pending {
    pub(crate) fn finish_sequence(mut self) -> Result<Vec<Vec<SequencePath>>, String> {
        if self.packed.shape.sequence_width == 0 {
            return Err("Metal inference did not submit a sequence search".into());
        }
        self.wait();
        let started = Instant::now();
        let read_i32 = |tensor: &TensorData| {
            tensor
                .read_bytes()
                .map(|bytes| {
                    bytes
                        .chunks_exact(4)
                        .map(|chunk| i32::from_ne_bytes(chunk.try_into().unwrap()))
                        .collect::<Vec<_>>()
                })
                .map_err(|e| format!("Metal sequence readback: {e:?}"))
        };
        let roots = read_i32(&self.outputs[0])?;
        let moves = read_i32(&self.outputs[1])?;
        let scores = self.outputs[2]
            .read_f32()
            .map_err(|e| format!("Metal sequence score readback: {e:?}"))?;
        let result = self
            .packed
            .move_offsets
            .windows(2)
            .enumerate()
            .map(|(board, range)| {
                let mut paths = Vec::with_capacity(PATHS);
                for path in board * PATHS..(board + 1) * PATHS {
                    if roots[path] < 0 {
                        continue;
                    }
                    let root = roots[path] as usize;
                    if !(range[0]..range[1]).contains(&root)
                        || !scores[path * 2].is_finite()
                        || !scores[path * 2 + 1].is_finite()
                    {
                        return Err("Metal sequence returned invalid search results".into());
                    }
                    let mut sequence = Vec::with_capacity(DEPTH);
                    for step in moves[path * DEPTH * 4..(path + 1) * DEPTH * 4].chunks_exact(4) {
                        sequence.push(std::array::from_fn(|i| step[i] as usize));
                        if step[0] == END[0] {
                            break;
                        }
                    }
                    paths.push(SequencePath {
                        root_index: root - range[0],
                        moves: sequence,
                        progress: scores[path * 2] as i32,
                        value: scores[path * 2 + 1],
                    });
                }
                if paths.is_empty() {
                    return Err("Metal sequence did not find a finite legal root action".into());
                }
                Ok(paths)
            })
            .collect();
        self.release(started);
        result
    }
}

fn integer(g: &Graph, data: &[i32], shape: &[usize]) -> Tensor {
    let bytes: Vec<_> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
    g.constant_bytes(&bytes, shape, data_type::INT32).unwrap()
}

fn i32_scalar(g: &Graph, value: i32) -> Tensor {
    g.constant_scalar(f64::from(value), data_type::INT32)
        .unwrap()
}

fn f32_scalar(g: &Graph, value: f64) -> Tensor {
    g.constant_scalar(value, data_type::FLOAT32).unwrap()
}

fn rows(g: &Graph, x: &Tensor, indices: &Tensor) -> Tensor {
    g.gather(x, indices, 0, 0, None).unwrap()
}

fn column(g: &Graph, x: &Tensor, axis: usize, position: isize, width: isize) -> Tensor {
    g.slice(x, axis, position, width, None).unwrap()
}

fn reshape(g: &Graph, x: &Tensor, shape: &[usize]) -> Tensor {
    g.reshape(x, shape, None).unwrap()
}

fn binary(g: &Graph, op: BinaryArithmeticOp, x: &Tensor, y: &Tensor) -> Tensor {
    g.binary_arithmetic(op, x, y, None).unwrap()
}

fn unary(g: &Graph, op: UnaryArithmeticOp, x: &Tensor) -> Tensor {
    g.unary_arithmetic(op, x, None).unwrap()
}

fn reduce(g: &Graph, op: ReductionAxisOp, x: &Tensor, axis: isize) -> Tensor {
    g.reduce_axis(op, x, axis, None).unwrap()
}

fn select(g: &Graph, predicate: &Tensor, yes: &Tensor, no: &Tensor) -> Tensor {
    g.select(predicate, yes, no, None).unwrap()
}

fn axis_gather(g: &Graph, x: &Tensor, indices: &Tensor) -> Tensor {
    g.gather_along_axis(1, x, indices, None).unwrap()
}

fn position_rows(g: &Graph, rows: usize, width: usize) -> Tensor {
    let values: Vec<_> = (0..rows).map(|row| (row * width) as i32).collect();
    integer(g, &values, &[rows, 1])
}

fn stable_pick(
    g: &Graph,
    scores: &Tensor,
    allowed: &Tensor,
    positions: &Tensor,
    width: usize,
) -> Tensor {
    use BinaryArithmeticOp::{Equal, LogicalAnd, Minimum};
    let scores = select(g, allowed, scores, &f32_scalar(g, f64::NEG_INFINITY));
    let best = reduce(g, ReductionAxisOp::Maximum, &scores, 1);
    let tied = binary(g, LogicalAnd, &binary(g, Equal, &scores, &best), allowed);
    let sentinel = i32_scalar(g, width as i32);
    let rank = select(g, &tied, positions, &sentinel);
    let picked = reduce(g, ReductionAxisOp::Minimum, &rank, 1);
    binary(g, Minimum, &picked, &i32_scalar(g, width as i32 - 1))
}

fn finite(g: &Graph, score: &Tensor) -> Tensor {
    use BinaryArithmeticOp::{Equal, LessThan, LogicalAnd};
    let number = binary(g, Equal, score, score);
    let magnitude = unary(g, UnaryArithmeticOp::Absolute, score);
    binary(
        g,
        LogicalAnd,
        &number,
        &binary(g, LessThan, &magnitude, &f32_scalar(g, f64::INFINITY)),
    )
}

struct MoveScoring<'a> {
    state: &'a Tensor,
    target: &'a Tensor,
    goal: &'a Tensor,
    movement: &'a Tensor,
    source: &'a Tensor,
    destination: &'a Tensor,
}

struct ProposalGraph {
    codes: Tensor,
    embeddings: Tensor,
    source: Tensor,
    destination: Tensor,
    mask: Tensor,
    count: usize,
}

impl MetalPilot {
    fn score_search_moves(&self, g: &Graph, x: MoveScoring<'_>) -> (Tensor, Tensor) {
        let change = self.mlp(
            g,
            &self.cat(g, &[x.state, x.movement, x.source, x.destination], 1),
            "fast",
        );
        let future = g.addition(x.state, &change, None).unwrap();
        let input = self.cat(g, &[x.state, &future, x.target, x.goal, x.movement], 1);
        (self.mlp(g, &input, "actor"), future)
    }

    fn search_proposal(&self, g: &Graph, proposal: &Proposal) -> ProposalGraph {
        let count = proposal.codes.len() / 4;
        let codes = integer(g, &proposal.codes, &[count, 4]);
        let fields: Vec<_> = ["move_type", "move_source", "move_dest", "move_option"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| self.embedding(g, name, &self.code_column(g, &codes, i, count)))
            .collect();
        let features = self.cat(g, &fields.iter().collect::<Vec<_>>(), 1);
        ProposalGraph {
            embeddings: self.mlp(g, &features, "move_fc"),
            source: integer(g, &proposal.source, &[count - 1]),
            destination: integer(g, &proposal.destination, &[count - 1]),
            mask: g
                .constant_f32_slice(&proposal.destination_mask, &[1, count - 1])
                .unwrap(),
            codes,
            count,
        }
    }

    fn propose_followups(
        &self,
        g: &Graph,
        h: &Tensor,
        z: &Tensor,
        geometry: &Tensor,
        context: &Tensor,
        catalog: &ProposalGraph,
        paths: usize,
    ) -> Tensor {
        let n = paths * BOARD;
        let tiles = reshape(g, &self.cat(g, &[h, geometry], 2), &[n, 35]);
        let tiles = self.linear(g, &tiles, "proposal.tile");
        let tiles = reshape(g, &tiles, &[paths, BOARD, 48]);
        let context = reshape(
            g,
            &self.linear(g, &self.cat(g, &[z, context], 1), "proposal.context"),
            &[paths, 1, 48],
        );
        let hidden = g
            .relu(&g.addition(&tiles, &context, None).unwrap(), None)
            .unwrap();
        let local = reshape(
            g,
            &self.linear(g, &reshape(g, &hidden, &[n, 48]), "proposal.local"),
            &[paths, BOARD, 150],
        );
        let availability = column(g, &local, 2, 0, 75);
        let preference = column(g, &local, 2, 75, 75);
        let local = reshape(
            g,
            &g.addition(&availability, &preference, None).unwrap(),
            &[paths, BOARD * 75],
        );
        let source = g.gather(&local, &catalog.source, 1, 0, None).unwrap();
        let destination = g.gather(&local, &catalog.destination, 1, 0, None).unwrap();
        let destination = g.multiplication(&destination, &catalog.mask, None).unwrap();
        let scores = g.addition(&source, &destination, None).unwrap();
        let (_, picked) = g.top_k(&scores, CANDIDATES - 1, None).unwrap();
        let end = g
            .constant_scalar_shaped((catalog.count - 1) as f64, &[paths, 1], data_type::INT32)
            .unwrap();
        reshape(g, &self.cat(g, &[&picked, &end], 1), &[paths * CANDIDATES])
    }

    fn advance_search_map(
        &self,
        g: &Graph,
        h: &Tensor,
        code: &Tensor,
        movement: &Tensor,
        active: &Tensor,
        paths: usize,
    ) -> Tensor {
        let plane = |field| {
            let tile = self.code_column(g, code, field, paths);
            let full = g
                .one_hot(&tile, BOARD + 1, data_type::FLOAT32, None)
                .unwrap();
            reshape(
                g,
                &column(g, &full, 1, 0, BOARD as isize),
                &[paths, 1, 11, 11],
            )
        };
        let movement = reshape(g, &self.linear(g, movement, "move_map"), &[paths, 8, 1, 1]);
        let movement = g.broadcast(&movement, &[paths, 8, 11, 11], None).unwrap();
        let image = g.transpose(h, &[0, 2, 1], None).unwrap();
        let image = reshape(g, &image, &[paths, 32, 11, 11]);
        let input = self.cat(g, &[&image, &plane(1), &plane(2), &movement], 1);
        let change = reshape(g, &self.conv(g, &input, "fast_map", 1), &[paths, 32, BOARD]);
        let change = g.transpose(&change, &[0, 2, 1], None).unwrap();
        let future = g.addition(h, &change, None).unwrap();
        select(g, &reshape(g, active, &[paths, 1, 1]), &future, h)
    }

    fn endpoint_progress(
        &self,
        g: &Graph,
        h: &Tensor,
        z: &Tensor,
        geometry: &Tensor,
        kind: &Tensor,
        tile: &Tensor,
        reserve: &Tensor,
        paths: usize,
    ) -> Tensor {
        use BinaryArithmeticOp::{Equal, GreaterThan, LogicalAnd, Minimum};
        let (_, weights) = self.weight("board_decoder.weight");
        let (_, biases) = self.weight("board_decoder.bias");
        let decoder: Vec<f32> = BOARD_CHANNELS
            .iter()
            .flat_map(|&c| weights[c * 32..(c + 1) * 32].iter().copied())
            .collect();
        let bias: Vec<_> = BOARD_CHANNELS.iter().map(|&c| biases[c]).collect();
        let decoder = g
            .constant_f32_slice(&decoder, &[BOARD_CHANNELS.len(), 32])
            .unwrap();
        let decoder = g.transpose(&decoder, &[1, 0], None).unwrap();
        let bias = g
            .constant_f32_slice(&bias, &[1, BOARD_CHANNELS.len()])
            .unwrap();
        let tiles = reshape(g, h, &[paths * BOARD, 32]);
        let raw = g.matrix_multiplication(&tiles, &decoder, None).unwrap();
        let raw = reshape(
            g,
            &g.addition(&raw, &bias, None).unwrap(),
            &[paths, BOARD, BOARD_CHANNELS.len()],
        );
        let plane = |i| reshape(g, &column(g, &raw, 2, i, 1), &[paths, BOARD]);
        let zero = f32_scalar(g, 0.0);
        let half = f32_scalar(g, 0.5);
        let present = binary(
            g,
            GreaterThan,
            &reduce(g, ReductionAxisOp::Maximum, &column(g, &raw, 2, 3, 6), 2),
            &zero,
        );
        let present = reshape(g, &present, &[paths, BOARD]);
        let friendly = binary(
            g,
            LogicalAnd,
            &binary(g, GreaterThan, &plane(0), &half),
            &present,
        );
        let distance = reshape(g, &column(g, geometry, 2, 2, 1), &[paths, BOARD]);
        let distance = g
            .multiplication(&distance, &f32_scalar(g, 10.0), None)
            .unwrap();
        let distance = unary(g, UnaryArithmeticOp::Round, &distance);
        let distance = select(g, &friendly, &distance, &f32_scalar(g, 11.0));
        let distance = reduce(g, ReductionAxisOp::Minimum, &distance, 1);
        let reach = unary(g, UnaryArithmeticOp::Negative, &distance);
        let city = binary(
            g,
            LogicalAnd,
            &binary(g, GreaterThan, &plane(1), &zero),
            &binary(g, GreaterThan, &plane(2), &half),
        );
        let tile = binary(g, Minimum, tile, &i32_scalar(g, BOARD as i32 - 1));
        let own = axis_gather(g, &city, &tile);
        let garrison = binary(g, Equal, &distance, &zero);
        let defend = select(g, &garrison, &f32_scalar(g, 2.0), &f32_scalar(g, 1.0));
        let defend = select(g, &own, &defend, &zero);
        let economy = column(g, &self.mlp(g, z, "economy_decoder"), 1, 0, 1);
        let thirty = f32_scalar(g, 30.0);
        let stars = unary(
            g,
            UnaryArithmeticOp::Rint,
            &g.multiplication(&economy, &thirty, None).unwrap(),
        );
        let reserve = unary(
            g,
            UnaryArithmeticOp::Round,
            &g.multiplication(reserve, &thirty, None).unwrap(),
        );
        let bank = binary(
            g,
            Minimum,
            &g.subtraction(&stars, &reserve, None).unwrap(),
            &zero,
        );
        let defend_or_bank = select(
            g,
            &binary(g, Equal, kind, &i32_scalar(g, 1)),
            &defend,
            &bank,
        );
        select(
            g,
            &binary(g, Equal, kind, &i32_scalar(g, 0)),
            &reach,
            &defend_or_bank,
        )
    }

    pub(super) fn sequence_outputs(
        &self,
        g: &Graph,
        s: Shape,
        tiles: &Tensor,
        z: &Tensor,
        x: &[Tensor],
    ) -> Vec<Tensor> {
        use BinaryArithmeticOp::{Equal, GreaterThan, LogicalAnd, NotEqual};
        let proposal = self.proposal.as_ref().unwrap();
        let catalog = self.search_proposal(g, proposal);
        let paths = s.states * PATHS;
        let width = s.sequence_width;
        let path_owners: Vec<_> = (0..paths).map(|i| (i / PATHS) as i32).collect();
        let path_owners = integer(g, &path_owners, &[paths]);
        let end = integer(g, &END, &[1, 4]);
        let goal = self.mlp(g, &x[0], "goal_fc");
        let movement = self.mlp(g, &x[2], "move_fc");
        let (root_scores, root_future) = self.score_search_moves(
            g,
            MoveScoring {
                state: &rows(g, z, &x[4]),
                target: &rows(g, &x[1], &x[3]),
                goal: &rows(g, &goal, &x[3]),
                movement: &movement,
                source: &rows(g, tiles, &x[5]),
                destination: &rows(g, tiles, &x[6]),
            },
        );
        let matrix = reshape(g, &rows(g, &root_scores, &x[8]), &[s.states, width]);
        let positions: Vec<_> = (0..width as i32).collect();
        let positions = integer(g, &positions, &[1, width]);
        let mut remaining = binary(
            g,
            LogicalAnd,
            &finite(g, &matrix),
            &binary(g, GreaterThan, &x[9], &i32_scalar(g, 0)),
        );
        let mut roots = Vec::with_capacity(PATHS);
        let mut root_validity = Vec::with_capacity(PATHS);
        for _ in 0..PATHS {
            let picked = stable_pick(g, &matrix, &remaining, &positions, width);
            roots.push(axis_gather(g, &x[8], &picked));
            root_validity.push(axis_gather(g, &remaining, &picked));
            remaining = binary(
                g,
                LogicalAnd,
                &remaining,
                &binary(g, NotEqual, &positions, &picked),
            );
        }
        let root_rows = reshape(
            g,
            &self.cat(g, &roots.iter().collect::<Vec<_>>(), 1),
            &[paths],
        );
        let valid = reshape(
            g,
            &self.cat(g, &root_validity.iter().collect::<Vec<_>>(), 1),
            &[paths, 1],
        );
        let mut active = reshape(g, &valid, &[paths, 1]);
        let mut code = rows(g, &x[7], &root_rows);
        let mut move_features = rows(g, &movement, &root_rows);
        let mut future = rows(g, &root_future, &root_rows);
        let mut h = rows(
            g,
            &reshape(g, tiles, &[s.states, BOARD + 1, 32]),
            &path_owners,
        );
        h = column(g, &h, 1, 0, BOARD as isize);
        let mut z = rows(g, z, &path_owners);
        let target = rows(g, &x[1], &path_owners);
        let goal = rows(g, &goal, &path_owners);
        let goals = rows(g, &x[10], &path_owners);
        let kind = column(g, &goals, 1, 0, 1);
        let tile = column(g, &goals, 1, 1, 1);
        let reserve = rows(g, &x[11], &path_owners);
        let kind_features = g
            .one_hot(&reshape(g, &kind, &[paths]), 3, data_type::FLOAT32, None)
            .unwrap();
        let context = self.cat(g, &[&kind_features, &reserve], 1);
        let offsets = g
            .constant_f32_slice(&proposal.goal_offsets, &[BOARD + 1, BOARD, 3])
            .unwrap();
        let geometry = rows(g, &offsets, &reshape(g, &tile, &[paths]));
        let candidate_owners: Vec<_> = (0..paths * CANDIDATES)
            .map(|i| (i / CANDIDATES) as i32)
            .collect();
        let candidate_owners = integer(g, &candidate_owners, &[paths * CANDIDATES]);
        let candidate_tiles = g
            .multiplication(&candidate_owners, &i32_scalar(g, BOARD as i32 + 1), None)
            .unwrap();
        let candidate_positions: Vec<_> = (0..CANDIDATES as i32).collect();
        let candidate_positions = integer(g, &candidate_positions, &[1, CANDIDATES]);
        let path_candidate_base = position_rows(g, paths, CANDIDATES);
        let padded_tile = g
            .constant_scalar_shaped(0.0, &[paths, 1, 32], data_type::FLOAT32)
            .unwrap();
        let candidate_target = rows(g, &target, &candidate_owners);
        let candidate_goal = rows(g, &goal, &candidate_owners);
        let mut moves = Vec::with_capacity(DEPTH);
        for step in 0..DEPTH {
            code = select(g, &active, &code, &end);
            moves.push(reshape(g, &code, &[paths, 1, 4]));
            let is_move = binary(
                g,
                NotEqual,
                &column(g, &code, 1, 0, 1),
                &i32_scalar(g, END[0]),
            );
            active = binary(g, LogicalAnd, &active, &is_move);
            h = self.advance_search_map(g, &h, &code, &move_features, &active, paths);
            z = select(g, &active, &future, &z);
            if step + 1 == DEPTH {
                break;
            }
            let shortlist = self.propose_followups(g, &h, &z, &geometry, &context, &catalog, paths);
            let codes = rows(g, &catalog.codes, &shortlist);
            let features = rows(g, &catalog.embeddings, &shortlist);
            let flat_tiles = reshape(
                g,
                &self.cat(g, &[&h, &padded_tile], 1),
                &[paths * (BOARD + 1), 32],
            );
            let location = |field| {
                let field = self.code_column(g, &codes, field, paths * CANDIDATES);
                rows(
                    g,
                    &flat_tiles,
                    &g.addition(&field, &candidate_tiles, None).unwrap(),
                )
            };
            let (scores, states) = self.score_search_moves(
                g,
                MoveScoring {
                    state: &rows(g, &z, &candidate_owners),
                    target: &candidate_target,
                    goal: &candidate_goal,
                    movement: &features,
                    source: &location(1),
                    destination: &location(2),
                },
            );
            let scores = reshape(g, &scores, &[paths, CANDIDATES]);
            let choice = stable_pick(
                g,
                &scores,
                &finite(g, &scores),
                &candidate_positions,
                CANDIDATES,
            );
            let selected = reshape(
                g,
                &g.addition(&choice, &path_candidate_base, None).unwrap(),
                &[paths],
            );
            code = rows(g, &codes, &selected);
            move_features = rows(g, &features, &selected);
            future = rows(g, &states, &selected);
        }
        let progress = self.endpoint_progress(g, &h, &z, &geometry, &kind, &tile, &reserve, paths);
        let value = unary(g, UnaryArithmeticOp::Tanh, &self.mlp(g, &z, "value"));
        let progress_matrix = reshape(g, &progress, &[s.states, PATHS]);
        let value_matrix = reshape(g, &value, &[s.states, PATHS]);
        let mut remaining = reshape(g, &valid, &[s.states, PATHS]);
        remaining = binary(g, LogicalAnd, &remaining, &finite(g, &value_matrix));
        remaining = binary(g, LogicalAnd, &remaining, &finite(g, &progress_matrix));
        let path_positions: Vec<_> = (0..PATHS as i32).collect();
        let path_positions = integer(g, &path_positions, &[1, PATHS]);
        let mut order = Vec::with_capacity(PATHS);
        let mut validity = Vec::with_capacity(PATHS);
        for _ in 0..PATHS {
            let masked = select(
                g,
                &remaining,
                &progress_matrix,
                &f32_scalar(g, f64::NEG_INFINITY),
            );
            let best = reduce(g, ReductionAxisOp::Maximum, &masked, 1);
            let tied = binary(
                g,
                LogicalAnd,
                &remaining,
                &binary(g, Equal, &progress_matrix, &best),
            );
            let selected = stable_pick(g, &value_matrix, &tied, &path_positions, PATHS);
            validity.push(axis_gather(g, &remaining, &selected));
            remaining = binary(
                g,
                LogicalAnd,
                &remaining,
                &binary(g, NotEqual, &path_positions, &selected),
            );
            order.push(selected);
        }
        let order = self.cat(g, &order.iter().collect::<Vec<_>>(), 1);
        let order = reshape(
            g,
            &g.addition(&order, &position_rows(g, s.states, PATHS), None)
                .unwrap(),
            &[paths],
        );
        let valid = reshape(
            g,
            &self.cat(g, &validity.iter().collect::<Vec<_>>(), 1),
            &[paths],
        );
        let roots = select(g, &valid, &rows(g, &root_rows, &order), &i32_scalar(g, -1));
        let moves = rows(
            g,
            &self.cat(g, &moves.iter().collect::<Vec<_>>(), 1),
            &order,
        );
        let scores = rows(g, &self.cat(g, &[&progress, &value], 1), &order);
        vec![roots, moves, scores]
    }
}
