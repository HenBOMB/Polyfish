use super::*;
use apple_mpsgraph::ReductionAxisOp;
use rand::{Rng, SeedableRng, distr::Open01, rngs::StdRng};
use std::collections::HashSet;

const CANDIDATES: usize = 8;
const END: [i32; 4] = [10, BOARD as i32, BOARD as i32, 192];
const PAD: [i32; 4] = [12, BOARD as i32, BOARD as i32, 192];
const BOARD_CHANNELS: [usize; 9] = [25, 30, 31, 64, 65, 66, 67, 68, 69];

pub(crate) struct SequencePath {
    pub(crate) root_index: usize,
    pub(crate) moves: Vec<[usize; 4]>,
    pub(crate) progress: i32,
    pub(crate) value: f32,
    pub(crate) draft_energy: Option<f32>,
    pub(crate) ranked: Option<Vec<Vec<[usize; 4]>>>,
}

pub(super) struct Proposal {
    codes: Vec<i32>,
    source: Vec<i32>,
    destination: Vec<i32>,
    destination_mask: Vec<f32>,
    goal_offsets: Vec<f32>,
}

type WeightMap = HashMap<String, (Vec<usize>, Vec<f32>)>;

pub(super) fn tight_shapes() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("POLYFISH_PILOT_TIGHT_SEQUENCE").as_deref() == Ok("1"))
}

impl Proposal {
    pub(super) fn validate_ranked_width(&self, width: usize) -> Result<(), String> {
        let count = self.codes.len() / 4;
        if width > count {
            return Err(format!(
                "Metal follow-up rank width {width} exceeds {count} catalog entries"
            ));
        }
        Ok(())
    }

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

pub(super) fn load_root_ranker(
    path: &Path,
    backbone_sha256: &str,
    weights: &mut WeightMap,
) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (_, header) =
        SafeTensors::read_metadata(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let metadata = header
        .metadata()
        .as_ref()
        .ok_or("missing Metal root ranker metadata")?;
    let value = |name| metadata.get(name).map(String::as_str);
    if value("schema") != Some("polyfish-root-ranker-v1")
        || value("backbone_sha256") != Some(backbone_sha256)
    {
        return Err("incompatible Metal root ranker checkpoint metadata".into());
    }
    let tensors =
        SafeTensors::deserialize(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    for (name, shape) in [
        ("root_actor.0.weight", vec![256, 3 * LATENT + 128]),
        ("root_actor.0.bias", vec![256]),
        ("root_actor.2.weight", vec![1, 256]),
        ("root_actor.2.bias", vec![1]),
    ] {
        let tensor = tensors.tensor(name).map_err(|e| format!("{name}: {e}"))?;
        if tensor.dtype() != Dtype::F32 || tensor.shape() != shape {
            return Err(format!("invalid Metal root ranker tensor {name}"));
        }
        let data: Vec<f32> = tensor
            .data()
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        if data.iter().any(|value| !value.is_finite()) {
            return Err(format!("nonfinite Metal root ranker tensor {name}"));
        }
        weights.insert(name.to_owned(), (shape, data));
    }
    Ok(())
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
    let mut shapes = vec![
        (vec![s.moves, 4], data_type::INT32),
        (vec![s.states, s.sequence_width], data_type::INT32),
        (vec![s.states, s.sequence_width], data_type::INT32),
        (vec![s.states, 2], data_type::INT32),
        (vec![s.states, 1], data_type::FLOAT32),
    ];
    if s.sampled_roots {
        shapes.extend([
            (vec![1], data_type::FLOAT32),
            (vec![s.moves, 1], data_type::FLOAT32),
        ]);
    }
    shapes
}

pub(super) fn output_shapes(
    s: Shape,
    models: Option<&Models>,
    ranked_width: Option<usize>,
) -> Vec<Vec<usize>> {
    let paths = s.states * s.sequence_paths;
    let mut shapes = vec![
        vec![paths],
        vec![paths, s.sequence_depth, 4],
        vec![paths, 2],
    ];
    if has_energy_output(models) {
        shapes.push(vec![paths, 1]);
    }
    if let Some(width) = ranked_width.filter(|_| s.sequence_depth > 1) {
        shapes.push(vec![s.states, s.sequence_depth - 1, width]);
    }
    shapes
}

fn has_energy_output(models: Option<&Models>) -> bool {
    models.is_some_and(|model| model.passes > 0 || model.scorer)
}

pub(super) fn output_dtype(index: usize, models: Option<&Models>) -> u32 {
    if index < 2 || index == 3 + usize::from(has_energy_output(models)) {
        data_type::INT32
    } else {
        data_type::FLOAT32
    }
}

impl MetalPilot {
    pub(crate) fn submit_sequence(&self, actors: Vec<ActorInput>) -> Result<Pending, String> {
        self.submit_sequence_inner(actors, None)
    }

    pub(crate) fn submit_sequence_with_root_sampling(
        &self,
        actors: Vec<ActorInput>,
        temperature: f32,
        seeds: &[u64],
    ) -> Result<Pending, String> {
        if temperature == 0.0 {
            return self.submit_sequence(actors);
        }
        if !temperature.is_finite() || temperature < 0.0 || seeds.len() != actors.len() {
            return Err("Metal root sampling requires a finite positive temperature and one seed per decision".into());
        }
        self.submit_sequence_inner(actors, Some((temperature, seeds)))
    }

    fn submit_sequence_inner(
        &self,
        actors: Vec<ActorInput>,
        sampling: Option<(f32, &[u64])>,
    ) -> Result<Pending, String> {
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
        let perturbations = sampling.map(|(temperature, seeds)| {
            // Scale both terms together to avoid overflow at high temperatures.
            let scale = temperature.max(1.0);
            let noise_scale = temperature / scale;
            let noise = actors
                .iter()
                .zip(seeds)
                .flat_map(|(actor, &seed)| {
                    let mut rng = StdRng::seed_from_u64(seed);
                    (0..actor.legal.len()).map(move |_| {
                        let uniform: f32 = rng.sample(Open01);
                        -noise_scale * (-uniform.ln()).ln()
                    })
                })
                .collect::<Vec<_>>();
            (scale.recip(), noise)
        });
        let mut packed =
            self.pack_structured_with_sequence(Vec::new(), actors, width, sampling.is_some())?;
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
        if let Some((score_scale, mut noise)) = perturbations {
            noise.resize(packed.shape.moves, 0.0);
            packed
                .feeds
                .extend([Feed::F32(vec![score_scale]), Feed::F32(noise)]);
        }
        self.submit_packed(packed, started)
    }
}

impl Pending {
    pub(crate) fn finish_sequence(
        mut self,
        pilot: &MetalPilot,
    ) -> Result<Vec<Vec<SequencePath>>, String> {
        let shape = self.packed.shape;
        let width = shape.sequence_paths;
        let depth = shape.sequence_depth;
        if width == 0 {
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
        let models = pilot.sequence_models.as_ref();
        let ranked_width = pilot.ranked_followup_width;
        let has_energy = has_energy_output(models);
        let draft_energy = if has_energy {
            Some(
                self.outputs[3]
                    .read_f32()
                    .map_err(|e| format!("Metal sequence energy readback: {e:?}"))?,
            )
        } else {
            None
        };
        let ranked_ids = ranked_width
            .filter(|_| depth > 1)
            .map(|rank_width| {
                let ids = read_i32(
                    self.outputs
                        .get(3 + usize::from(has_energy))
                        .ok_or("missing ranked follow-up output")?,
                )?;
                if ids.len() != shape.states * (depth - 1) * rank_width {
                    return Err("invalid ranked follow-up output length".to_owned());
                }
                Ok((rank_width, ids))
            })
            .transpose()?;
        let mapped_ranks = |board: usize| -> Result<Option<Vec<Vec<[usize; 4]>>>, String> {
            let Some((rank_width, ids)) = &ranked_ids else {
                return Ok(ranked_width.map(|_| Vec::new()));
            };
            let proposal = pilot
                .proposal
                .as_ref()
                .ok_or("missing ranked follow-up catalog")?;
            let tactical = proposal.codes.len() / 4 - 1;
            let mut rows = vec![Vec::new(); depth - 1];
            for (slot, ranks) in rows.iter_mut().enumerate() {
                let offset = (board * (depth - 1) + slot) * rank_width;
                for &id in &ids[offset..offset + rank_width] {
                    if id == tactical as i32 {
                        ranks.push(PAD.map(|value| value as usize));
                        break;
                    }
                    if !(0..tactical as i32).contains(&id) {
                        return Err("Metal follow-up rank is outside the tactical catalog".into());
                    }
                    let code = &proposal.codes[id as usize * 4..(id as usize + 1) * 4];
                    ranks.push(std::array::from_fn(|i| code[i] as usize));
                }
            }
            Ok(Some(rows))
        };
        let result = self
            .packed
            .move_offsets
            .windows(2)
            .enumerate()
            .map(|(board, range)| {
                let mut paths = Vec::with_capacity(width);
                for path in board * width..(board + 1) * width {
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
                    let mut sequence = Vec::with_capacity(depth);
                    for step in moves[path * depth * 4..(path + 1) * depth * 4].chunks_exact(4) {
                        if step == PAD {
                            break;
                        }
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
                        draft_energy: draft_energy
                            .as_ref()
                            .map(|energies| energies[path])
                            .filter(|energy| energy.is_finite()),
                        ranked: if path == board * width {
                            mapped_ranks(board)?
                        } else {
                            None
                        },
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

fn followup_owners(g: &Graph, paths: usize) -> Tensor {
    let owners: Vec<_> = (0..paths * CANDIDATES)
        .map(|i| (i / CANDIDATES) as i32)
        .collect();
    integer(g, &owners, &[paths * CANDIDATES])
}

fn followup_selection(g: &Graph, paths: usize) -> (Tensor, Tensor) {
    let positions: Vec<_> = (0..CANDIDATES as i32).collect();
    (
        integer(g, &positions, &[1, CANDIDATES]),
        position_rows(g, paths, CANDIDATES),
    )
}

fn pick_followups(
    g: &Graph,
    scores: &Tensor,
    selection: &(Tensor, Tensor),
    paths: usize,
) -> Tensor {
    let (positions, candidate_base) = selection;
    let scores = reshape(g, scores, &[paths, CANDIDATES]);
    let choice = stable_pick(g, &scores, &finite(g, &scores), positions, CANDIDATES);
    let indices = g.addition(&choice, candidate_base, None).unwrap();
    reshape(g, &indices, &[paths])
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

#[path = "metal_pilot_sequence_model.rs"]
mod model;
pub(super) use model::Models;
use model::{SequenceInputs, Transformer, decode_draft};

impl MetalPilot {
    fn root_actor_name(&self) -> &'static str {
        if self.root_ranker {
            "root_actor"
        } else {
            "actor"
        }
    }

    fn score_search_moves(&self, g: &Graph, x: MoveScoring<'_>, actor: &str) -> (Tensor, Tensor) {
        let future = self.advance_search_state(g, x.state, x.movement, x.source, x.destination);
        (
            self.search_actor(g, &[x.state, &future, x.target, x.goal, x.movement], actor),
            future,
        )
    }

    fn advance_search_state(
        &self,
        g: &Graph,
        state: &Tensor,
        movement: &Tensor,
        source: &Tensor,
        destination: &Tensor,
    ) -> Tensor {
        let change = self.mlp(
            g,
            &self.cat(g, &[state, movement, source, destination], 1),
            "fast",
        );
        g.addition(state, &change, None).unwrap()
    }

    fn generate_sequence(
        &self,
        g: &Graph,
        inputs: &SequenceInputs<'_>,
        catalog: &ProposalGraph,
        paths: usize,
        models: &Models,
    ) -> (Tensor, Option<Tensor>, Option<Tensor>) {
        if models.kind != "generator" {
            let (draft, energy) = model::staged_decode(self, g, inputs, catalog, paths, models);
            return (draft, energy, None);
        }
        let generator = Transformer::new(self, g, "generator", paths, inputs);
        let (logits, _) = generator.forward(g, catalog, None);
        let mut draft = decode_draft(g, &logits, paths, inputs.root, models.mask_followup_endturn);
        let mut draft_energy = None;
        if models.passes > 0 {
            let refiner = Transformer::new(self, g, "refiner", paths, inputs);
            for pass in 0..models.passes {
                let (logits, energy) = refiner.forward(g, catalog, Some(&draft));
                if pass == 0 {
                    draft_energy = energy;
                }
                draft = decode_draft(g, &logits, paths, inputs.root, false);
            }
        }
        (
            draft,
            draft_energy,
            self.ranked_followup_width.map(|_| logits),
        )
    }

    fn search_actor(&self, g: &Graph, features: &[&Tensor; 5], actor: &str) -> Tensor {
        self.mlp(g, &self.cat(g, features, 1), actor)
    }

    fn pick_roots(
        &self,
        g: &Graph,
        s: Shape,
        scores: &Tensor,
        lookup: &Tensor,
        allowed: &Tensor,
    ) -> (Tensor, Tensor) {
        use BinaryArithmeticOp::{GreaterThan, LogicalAnd, NotEqual};
        let paths = s.states * s.sequence_paths;
        let width = s.sequence_width;
        let matrix = reshape(g, &rows(g, scores, lookup), &[s.states, width]);
        let positions: Vec<_> = (0..width as i32).collect();
        let positions = integer(g, &positions, &[1, width]);
        let mut remaining = binary(
            g,
            LogicalAnd,
            &finite(g, &matrix),
            &binary(g, GreaterThan, allowed, &i32_scalar(g, 0)),
        );
        let mut roots = Vec::with_capacity(s.sequence_paths);
        let mut root_validity = Vec::with_capacity(s.sequence_paths);
        for _ in 0..s.sequence_paths {
            let picked = stable_pick(g, &matrix, &remaining, &positions, width);
            roots.push(axis_gather(g, lookup, &picked));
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
        (root_rows, valid)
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
    ) -> (Tensor, Tensor) {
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
        (
            reshape(g, &self.cat(g, &[&picked, &end], 1), &[paths * CANDIDATES]),
            scores,
        )
    }

    fn ranked_a1_slot(
        &self,
        g: &Graph,
        scores: &Tensor,
        selected: &Tensor,
        paths: usize,
        catalog: &ProposalGraph,
    ) -> Tensor {
        let ids: Vec<_> = (0..catalog.count as i32).collect();
        let ids = integer(g, &ids, &[1, catalog.count]);
        let preferred = binary(
            g,
            BinaryArithmeticOp::Equal,
            &ids,
            &reshape(g, selected, &[paths, 1]),
        );
        let unavailable = g
            .constant_scalar_shaped(-1e9, &[paths, 1], data_type::FLOAT32)
            .unwrap();
        let scores = self.cat(g, &[scores, &unavailable], 1);
        let scores = select(g, &preferred, &f32_scalar(g, 1e9), &scores);
        let tactical = column(g, &scores, 1, 0, (catalog.count - 1) as isize);
        let stop = column(g, &scores, 1, (catalog.count - 1) as isize, 1);
        reshape(
            g,
            &self.cat(g, &[&tactical, &unavailable, &stop], 1),
            &[paths, 1, catalog.count + 1],
        )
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
        use BinaryArithmeticOp::{Equal, LogicalAnd, Minimum, NotEqual};
        let proposal = self.proposal.as_ref().unwrap();
        let catalog = self.search_proposal(g, proposal);
        let width = s.sequence_paths;
        let depth = s.sequence_depth;
        let ranked_width = self.ranked_followup_width.filter(|_| depth > 1);
        let paths = s.states * width;
        let path_owners: Vec<_> = (0..paths).map(|i| (i / width) as i32).collect();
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
            self.root_actor_name(),
        );
        let root_scores = if s.sampled_roots {
            // Gumbel top-k samples roots without replacement from the legal logits.
            let scaled = g.multiplication(&root_scores, &x[12], None).unwrap();
            g.addition(&scaled, &x[13], None).unwrap()
        } else {
            root_scores
        };
        let (root_rows, valid) = self.pick_roots(g, s, &root_scores, &x[8], &x[9]);
        let root_code = rows(g, &x[7], &root_rows);
        let h = rows(
            g,
            &reshape(g, tiles, &[s.states, BOARD + 1, 32]),
            &path_owners,
        );
        let h = column(g, &h, 1, 0, BOARD as isize);
        let z = rows(g, z, &path_owners);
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
        let inputs = SequenceInputs {
            h: &h,
            z: &z,
            kind: &kind,
            tile: &tile,
            reserve: &reserve,
            root: &root_code,
            geometry: &geometry,
        };
        let rollout = |draft: Option<&Tensor>, capture_ids: bool, rank: bool| {
            let mut active = reshape(g, &valid, &[paths, 1]);
            let mut code = reshape(g, &root_code, &[paths, 4]);
            let mut move_features = rows(g, &movement, &root_rows);
            let mut future = rows(g, &root_future, &root_rows);
            let mut h = reshape(g, &h, &[paths, BOARD, 32]);
            let mut z = reshape(g, &z, &[paths, LATENT]);
            let candidates = if draft.is_some() { 1 } else { CANDIDATES };
            let candidate_owners = if draft.is_some() {
                let owners: Vec<_> = (0..paths as i32).collect();
                integer(g, &owners, &[paths])
            } else {
                followup_owners(g, paths)
            };
            let candidate_tiles = binary(
                g,
                BinaryArithmeticOp::Multiplication,
                &candidate_owners,
                &i32_scalar(g, BOARD as i32 + 1),
            );
            let padded_tile = g
                .constant_scalar_shaped(0.0, &[paths, 1, 32], data_type::FLOAT32)
                .unwrap();
            let selection = followup_selection(g, paths);
            let candidate_target = rows(g, &target, &candidate_owners);
            let candidate_goal = rows(g, &goal, &candidate_owners);
            let pad = integer(g, &PAD, &[1, 4]);
            let mut padding = None;
            let mut moves = Vec::with_capacity(depth);
            let mut draft_ids = Vec::with_capacity(depth - 1);
            let mut ranked = Vec::with_capacity(depth - 1);
            for step in 0..depth {
                code = select(g, &active, &code, &end);
                let output = padding.as_ref().map(|mask| select(g, mask, &pad, &code));
                moves.push(reshape(g, output.as_ref().unwrap_or(&code), &[paths, 1, 4]));
                let is_move = binary(
                    g,
                    NotEqual,
                    &column(g, &code, 1, 0, 1),
                    &i32_scalar(g, END[0]),
                );
                active = binary(g, LogicalAnd, &active, &is_move);
                h = self.advance_search_map(g, &h, &code, &move_features, &active, paths);
                z = select(g, &active, &future, &z);
                if step + 1 == depth {
                    break;
                }
                let (shortlist, a1_scores) = match draft {
                    Some(draft) => {
                        let token = column(g, draft, 1, step as isize, 1);
                        // Keep PAD for readback while using EndTurn's inert transition.
                        padding = Some(binary(g, Equal, &token, &i32_scalar(g, model::PAD_TOKEN)));
                        let token =
                            binary(g, Minimum, &token, &i32_scalar(g, catalog.count as i32 - 1));
                        let scores = rank.then(|| {
                            self.propose_followups(g, &h, &z, &geometry, &context, &catalog, paths)
                                .1
                        });
                        (reshape(g, &token, &[paths]), scores)
                    }
                    None => {
                        let (ids, scores) =
                            self.propose_followups(g, &h, &z, &geometry, &context, &catalog, paths);
                        (ids, rank.then_some(scores))
                    }
                };
                let codes = rows(g, &catalog.codes, &shortlist);
                let features = rows(g, &catalog.embeddings, &shortlist);
                let flat_tiles = reshape(
                    g,
                    &self.cat(g, &[&h, &padded_tile], 1),
                    &[paths * (BOARD + 1), 32],
                );
                let location = |field| {
                    let field = self.code_column(g, &codes, field, paths * candidates);
                    rows(
                        g,
                        &flat_tiles,
                        &g.addition(&field, &candidate_tiles, None).unwrap(),
                    )
                };
                if draft.is_some() {
                    if let Some(scores) = a1_scores {
                        ranked.push(self.ranked_a1_slot(g, &scores, &shortlist, paths, &catalog));
                    }
                    future =
                        self.advance_search_state(g, &z, &features, &location(1), &location(2));
                    code = codes;
                    move_features = features;
                } else {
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
                        "actor",
                    );
                    let selected = pick_followups(g, &scores, &selection, paths);
                    if capture_ids || rank {
                        let ids = rows(g, &shortlist, &selected);
                        if capture_ids {
                            draft_ids.push(reshape(g, &ids, &[paths, 1]));
                        }
                        if let Some(scores) = a1_scores {
                            ranked.push(self.ranked_a1_slot(g, &scores, &ids, paths, &catalog));
                        }
                    }
                    code = rows(g, &codes, &selected);
                    move_features = rows(g, &features, &selected);
                    future = rows(g, &states, &selected);
                }
            }
            let moves = self.cat(g, &moves.iter().collect::<Vec<_>>(), 1);
            let ranked = rank.then(|| self.cat(g, &ranked.iter().collect::<Vec<_>>(), 1));
            (moves, h, z, draft_ids, ranked)
        };
        let ((moves, h, z, _, a1_ranks), draft_energy, transformer_ranks) =
            match &self.sequence_models {
                Some(models) if models.a1_draft => {
                    let repair = models.staged_passes > 0;
                    let rank = ranked_width.is_some();
                    let raw = rollout(None, models.scorer, rank && !repair);
                    if models.scorer {
                        let draft = self.cat(g, &raw.3.iter().collect::<Vec<_>>(), 1);
                        let (refined, energy) =
                            model::refine_a1(self, g, &inputs, &catalog, &draft, paths, models);
                        // Endpoint scores describe the edited action sequence.
                        (
                            if repair {
                                rollout(Some(&refined), false, rank)
                            } else {
                                raw
                            },
                            energy,
                            None,
                        )
                    } else {
                        (raw, None, None)
                    }
                }
                Some(models) => {
                    let (draft, energy, logits) =
                        self.generate_sequence(g, &inputs, &catalog, paths, models);
                    (rollout(Some(&draft), false, false), energy, logits)
                }
                None => (rollout(None, false, ranked_width.is_some()), None, None),
            };
        let progress = self.endpoint_progress(g, &h, &z, &geometry, &kind, &tile, &reserve, paths);
        let value = unary(g, UnaryArithmeticOp::Tanh, &self.mlp(g, &z, "value"));
        let progress_matrix = reshape(g, &progress, &[s.states, width]);
        let value_matrix = reshape(g, &value, &[s.states, width]);
        let mut remaining = reshape(g, &valid, &[s.states, width]);
        remaining = binary(g, LogicalAnd, &remaining, &finite(g, &value_matrix));
        remaining = binary(g, LogicalAnd, &remaining, &finite(g, &progress_matrix));
        let path_positions: Vec<_> = (0..width as i32).collect();
        let path_positions = integer(g, &path_positions, &[1, width]);
        let mut order = Vec::with_capacity(width);
        let mut validity = Vec::with_capacity(width);
        for _ in 0..width {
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
            let selected = stable_pick(g, &value_matrix, &tied, &path_positions, width);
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
            &g.addition(&order, &position_rows(g, s.states, width), None)
                .unwrap(),
            &[paths],
        );
        let valid = reshape(
            g,
            &self.cat(g, &validity.iter().collect::<Vec<_>>(), 1),
            &[paths],
        );
        let roots = select(g, &valid, &rows(g, &root_rows, &order), &i32_scalar(g, -1));
        let moves = rows(g, &moves, &order);
        let scores = rows(g, &self.cat(g, &[&progress, &value], 1), &order);
        let mut output = vec![roots, moves, scores];
        if let Some(energy) = draft_energy {
            output.push(rows(g, &energy, &order));
        }
        if let Some(logits) = a1_ranks.or(transformer_ranks) {
            let first = column(g, &reshape(g, &order, &[s.states, width]), 1, 0, 1);
            let first = reshape(g, &first, &[s.states]);
            let chosen = rows(g, &logits, &first);
            let tactical = column(g, &chosen, 2, 0, (catalog.count - 1) as isize);
            let stop = column(g, &chosen, 2, catalog.count as isize, 1);
            let ranked = self.cat(g, &[&tactical, &stop], 2);
            let valid = select(
                g,
                &finite(g, &ranked),
                &ranked,
                &f32_scalar(g, f32::NEG_INFINITY as f64),
            );
            let (_, indices) = g.top_k(&valid, ranked_width.unwrap(), None).unwrap();
            output.push(indices);
        }
        output
    }
}

#[cfg(test)]
#[path = "metal_pilot_sequence_profile.rs"]
mod profile;
