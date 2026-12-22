use super::*;
use BinaryArithmeticOp::{Equal, LessThan, LogicalAnd, LogicalOr, Maximum, Minimum};

const WIDTH: usize = 128;
const BLOCKS: usize = 3;
const HEADS: usize = 4;
const HEAD_WIDTH: usize = WIDTH / HEADS;
const MEMORY: usize = BOARD + 3;
pub(super) const SLOTS: usize = 4;
const TACTICAL: usize = 6505;
const END_TOKEN: i32 = TACTICAL as i32;
pub(super) const PAD_TOKEN: i32 = END_TOKEN + 1;
pub(super) const VOCAB: usize = TACTICAL + 2;
const INACTIVE_TOKEN: i32 = VOCAB as i32;
const MASK_TOKEN: i32 = VOCAB as i32 + 1;
const MASK_FOLLOWUP_ENDTURN: &str = "POLYFISH_LATENT_SEQUENCE_MASK_FOLLOWUP_ENDTURN";
const ACTION_FIELDS: usize = 25;
const ACTION_INPUT: usize = ACTION_FIELDS + 64;

pub(in crate::metal_pilot) struct Models {
    pub(super) passes: usize,
    pub(super) mask_followup_endturn: bool,
    pub(super) kind: &'static str,
    pub(super) staged_passes: usize,
    pub(super) scorer: bool,
    pub(super) unguided: bool,
    pub(super) a1_draft: bool,
    calibration: Option<Calibration>,
}

#[derive(Deserialize)]
struct Calibration {
    local: [f32; 7],
    energy: [f32; 3],
    bias: f32,
}

impl Models {
    pub(in crate::metal_pilot) fn load(
        proposal: Option<&Proposal>,
        backbone_sha256: &str,
        depth: usize,
        ranked_width: Option<usize>,
        weights: &mut WeightMap,
    ) -> Result<Option<Self>, String> {
        let generator = std::env::var_os("POLYFISH_LATENT_SEQUENCE_GENERATOR");
        let refiner = std::env::var_os("POLYFISH_LATENT_SEQUENCE_REFINER");
        let passes = std::env::var_os("POLYFISH_LATENT_SEQUENCE_REFINEMENT_PASSES");
        let a1_draft = match std::env::var("POLYFISH_PILOT_A1_DRAFT").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => false,
            Ok("1") => true,
            _ => return Err("POLYFISH_PILOT_A1_DRAFT must be 0 or 1".into()),
        };
        let mask_followup_endturn = match std::env::var(MASK_FOLLOWUP_ENDTURN).as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => false,
            Ok("1") => true,
            _ => return Err(format!("{MASK_FOLLOWUP_ENDTURN} must be 0 or 1")),
        };
        if generator.is_some() && ranked_width.is_some() && !mask_followup_endturn && !a1_draft {
            return Err(format!(
                "{} requires {MASK_FOLLOWUP_ENDTURN}=1",
                crate::RANKED_FOLLOWUPS_ENV
            ));
        }
        if mask_followup_endturn && (generator.is_none() || refiner.is_some() || passes.is_some()) {
            return Err(format!(
                "{MASK_FOLLOWUP_ENDTURN} requires the Metal sequence generator without refinement"
            ));
        }
        let Some(generator) = generator else {
            if a1_draft {
                return Err("A1 draft mode requires a masked sequence repair checkpoint".into());
            }
            if refiner.is_some() || passes.is_some() {
                return Err(
                    "Metal sequence refinement requires POLYFISH_LATENT_SEQUENCE_GENERATOR".into(),
                );
            }
            return Ok(None);
        };
        let proposal =
            proposal.ok_or("Metal sequence generator requires POLYFISH_LATENT_PROPOSAL")?;
        let path = Path::new(&generator);
        let contents = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (_, header) = SafeTensors::read_metadata(&contents).map_err(|e| e.to_string())?;
        let kind = match header
            .metadata()
            .as_ref()
            .and_then(|m| m.get("kind"))
            .map(String::as_str)
        {
            Some("generator") => "generator",
            Some("masked") => "masked",
            Some("autoregressive") => "autoregressive",
            _ => return Err("unsupported native sequence generator kind".into()),
        };
        let staged_passes = match std::env::var("POLYFISH_PILOT_STAGED_SEQUENCE_PASSES").as_deref()
        {
            Err(std::env::VarError::NotPresent) | Ok("0") => 0,
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("4") => 4,
            _ => return Err("staged sequence decoding supports 0, 1, 2 or 4 passes".into()),
        };
        let scorer = std::env::var_os("POLYFISH_PILOT_SEQUENCE_SCORER");
        if depth != SLOTS + 1 && (!a1_draft || staged_passes > 0 || scorer.is_some()) {
            return Err(format!(
                "Metal sequence generators, scorers and repair require search depth {}",
                SLOTS + 1
            ));
        }
        let a1_diagnostic =
            a1_draft && std::env::var("POLYFISH_PILOT_A1_REPAIR_DIAGNOSTIC").as_deref() == Ok("1");
        let calibration = std::env::var_os("POLYFISH_PILOT_SEQUENCE_CALIBRATION")
            .map(|path| {
                #[derive(Deserialize)]
                struct File {
                    weights: Calibration,
                    gate: bool,
                }
                let path = Path::new(&path);
                let file = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
                let file: File = serde_json::from_slice(&file).map_err(|e| e.to_string())?;
                if (!file.gate && !a1_diagnostic)
                    || !file.weights.bias.is_finite()
                    || file
                        .weights
                        .local
                        .iter()
                        .chain(&file.weights.energy)
                        .any(|x| !x.is_finite())
                {
                    return Err("staged calibration did not pass its validation gate".to_owned());
                }
                Ok(file.weights)
            })
            .transpose()?;
        if calibration.is_some() && scorer.is_none() {
            return Err("staged calibration requires a sequence scorer".into());
        }
        let unguided = std::env::var("POLYFISH_PILOT_UNGUIDED_REPAIR").as_deref() == Ok("1");
        if a1_draft {
            if kind != "masked" || mask_followup_endturn || refiner.is_some() || passes.is_some() {
                return Err(
                    "A1 draft mode requires the masked repair checkpoint and native A1 EndTurn"
                        .into(),
                );
            }
            if staged_passes > 0 && (scorer.is_none() || calibration.is_none()) {
                return Err("A1 repair requires a calibrated sequence scorer".into());
            }
        } else if (staged_passes > 0 || scorer.is_some()) && kind != "masked"
            || kind != "generator"
                && (!mask_followup_endturn || refiner.is_some() || ranked_width.is_some())
        {
            return Err("staged repair requires the masked generator and root-only EndTurn".into());
        }
        let generator_sha256 = load_model(path, kind, proposal, backbone_sha256, None, weights)?;
        if let Some(path) = scorer.as_deref() {
            load_model(
                Path::new(path),
                "sequence_scorer",
                proposal,
                backbone_sha256,
                None,
                weights,
            )?;
        }
        let passes = match (refiner, passes) {
            (Some(refiner), passes) => {
                let passes = match passes.as_deref().and_then(|value| value.to_str()) {
                    None if passes.is_none() => 1,
                    Some("1") => 1,
                    Some("2") => 2,
                    Some("4") => 4,
                    _ => return Err("Metal sequence refinement supports 1, 2 or 4 passes".into()),
                };
                load_model(
                    Path::new(&refiner),
                    "refiner",
                    proposal,
                    backbone_sha256,
                    Some(&generator_sha256),
                    weights,
                )?;
                passes
            }
            (None, None) => 0,
            (None, Some(_)) => {
                return Err(
                    "Metal sequence passes require POLYFISH_LATENT_SEQUENCE_REFINER".into(),
                );
            }
        };
        Ok(Some(Self {
            passes,
            mask_followup_endturn,
            kind,
            staged_passes,
            scorer: scorer.is_some(),
            unguided,
            a1_draft,
            calibration,
        }))
    }
}

fn load_model(
    path: &Path,
    prefix: &str,
    proposal: &Proposal,
    backbone_sha256: &str,
    generator_sha256: Option<&str>,
    weights: &mut WeightMap,
) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (_, header) =
        SafeTensors::read_metadata(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let metadata = header
        .metadata()
        .as_ref()
        .ok_or_else(|| format!("missing Metal {prefix} metadata"))?;
    let value = |name| metadata.get(name).map(String::as_str);
    if value("schema") != Some("polyfish-latent-sequence-v1")
        || value("kind") != Some(prefix)
        || value("backbone_sha256") != Some(backbone_sha256)
        || value("generator_sha256") != generator_sha256
    {
        return Err(format!("incompatible Metal {prefix} checkpoint metadata"));
    }
    let tensors =
        SafeTensors::deserialize(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let tensor = |name: &str, shape: &[usize], dtype| {
        let key = format!("{prefix}.{name}");
        let data = tensors.tensor(&key).map_err(|e| format!("{key}: {e}"))?;
        if data.dtype() != dtype || data.shape() != shape {
            return Err(format!("invalid Metal sequence tensor {key}"));
        }
        Ok(data)
    };
    let codes = tensor("codes", &[TACTICAL + 1, 4], Dtype::I32)?;
    let codes_sha256 = format!("{:x}", Sha256::digest(codes.data()));
    if value("tactical_codes_sha256") != Some(codes_sha256.as_str()) {
        return Err(format!("Metal {prefix} tactical codes hash mismatch"));
    }
    for (name, shape, expected) in [
        ("codes", vec![TACTICAL + 1, 4], &proposal.codes),
        ("source_indices", vec![TACTICAL], &proposal.source),
        ("destination_indices", vec![TACTICAL], &proposal.destination),
    ] {
        let data = tensor(name, &shape, Dtype::I32)?;
        if data
            .data()
            .chunks_exact(4)
            .map(|x| i32::from_le_bytes(x.try_into().unwrap()))
            .ne(expected.iter().copied())
        {
            return Err(format!(
                "Metal {prefix} {name} differs from the proposal catalog"
            ));
        }
    }
    for (name, shape, expected) in [
        (
            "destination_mask",
            vec![TACTICAL],
            &proposal.destination_mask,
        ),
        (
            "goal_offsets",
            vec![BOARD + 1, BOARD, 3],
            &proposal.goal_offsets,
        ),
    ] {
        let data = tensor(name, &shape, Dtype::F32)?;
        if data
            .data()
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .ne(expected.iter().copied())
        {
            return Err(format!(
                "Metal {prefix} {name} differs from the proposal catalog"
            ));
        }
    }
    let mut layers = vec![
        ("tile".to_owned(), WIDTH, 37),
        ("state".to_owned(), WIDTH, LATENT),
        ("goal".to_owned(), WIDTH, 49),
        ("root".to_owned(), WIDTH, 80),
        ("norm".to_owned(), WIDTH, 0),
        ("local_tile".to_owned(), 48, WIDTH),
        ("local_query".to_owned(), 48, WIDTH),
        ("local".to_owned(), 75, 48),
        ("stop".to_owned(), 2, WIDTH),
    ];
    for i in 0..BLOCKS {
        for norm in ["norm1", "norm2", "norm3"] {
            layers.push((format!("blocks.{i}.{norm}"), WIDTH, 0));
        }
        for attn in ["self_attn", "cross_attn"] {
            for projection in ["q", "k", "v", "out"] {
                layers.push((format!("blocks.{i}.{attn}.{projection}"), WIDTH, WIDTH));
            }
        }
        layers.push((format!("blocks.{i}.ff1"), WIDTH * 2, WIDTH));
        layers.push((format!("blocks.{i}.ff2"), WIDTH, WIDTH * 2));
    }
    if generator_sha256.is_some() {
        layers.push(("energy".to_owned(), 1, WIDTH));
    }
    if prefix == "sequence_scorer" {
        layers.push(("local_error".to_owned(), 1, WIDTH + 1));
        layers.push(("energy".to_owned(), 1, WIDTH));
    }
    let mut insert = |name: &str, shape: Vec<usize>| {
        let data = tensor(name, &shape, Dtype::F32)?;
        let values: Vec<_> = data
            .data()
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!("nonfinite Metal sequence tensor {prefix}.{name}"));
        }
        weights.insert(format!("{prefix}.{name}"), (shape, values));
        Ok(())
    };
    for (name, output, input) in layers {
        let shape = if input == 0 {
            vec![output]
        } else {
            vec![output, input]
        };
        insert(&format!("{name}.weight"), shape)?;
        insert(&format!("{name}.bias"), vec![output])?;
    }
    insert("position", vec![SLOTS, WIDTH])?;
    for (name, count, channels) in [
        ("goal_kind", 3, 16),
        ("goal_tile", BOARD + 1, 32),
        ("move_type", 12, 16),
        ("move_source", BOARD + 1, 16),
        ("move_dest", BOARD + 1, 16),
        ("move_option", 193, 32),
    ] {
        insert(&format!("{name}.weight"), vec![count, channels])?;
    }
    if generator_sha256.is_some() {
        insert("draft.weight", vec![VOCAB, WIDTH])?;
    } else if matches!(prefix, "masked" | "sequence_scorer") {
        match value("action_representation") {
            None | Some("id") => insert("draft.weight", vec![VOCAB + 2, WIDTH])?,
            Some("structured_v1") => {
                insert("action_input.weight", vec![WIDTH, ACTION_INPUT])?;
                insert("action_input.bias", vec![WIDTH])?;
            }
            _ => return Err(format!("invalid Metal {prefix} action representation")),
        }
    }
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

pub(super) struct SequenceInputs<'a> {
    pub(super) h: &'a Tensor,
    pub(super) z: &'a Tensor,
    pub(super) kind: &'a Tensor,
    pub(super) tile: &'a Tensor,
    pub(super) reserve: &'a Tensor,
    pub(super) root: &'a Tensor,
    pub(super) geometry: &'a Tensor,
}

pub(super) struct Transformer<'a> {
    pilot: &'a MetalPilot,
    prefix: &'static str,
    paths: usize,
    tile: Tensor,
    memory: Tensor,
    query: Tensor,
    root: &'a Tensor,
    start_spatial: &'a Tensor,
}

fn structured_action_fields(token: usize, code: &[i32]) -> ([f32; ACTION_FIELDS], [i32; 2]) {
    let mut fields = [0.; ACTION_FIELDS];
    let mut tiles = [BOARD as i32; 2];
    if token >= TACTICAL {
        fields[match token as i32 {
            MASK_TOKEN => 22,
            INACTIVE_TOKEN => 24,
            _ => 23,
        }] = 1.;
        return (fields, tiles);
    }
    let [family, src, dst, option]: [i32; 4] = code.try_into().expect("action code");
    fields[family as usize] = 1.;
    tiles = [src, dst];
    let coord = |tile| [(tile % 11) as f32 / 10., (tile / 11) as f32 / 10.];
    let src_present = src < BOARD as i32;
    let dst_present = dst < BOARD as i32;
    if src_present {
        fields[12..14].copy_from_slice(&coord(src));
        fields[20] = 1.;
    }
    if dst_present {
        fields[14..16].copy_from_slice(&coord(dst));
        fields[21] = 1.;
    }
    if src_present && dst_present {
        fields[16] = (dst % 11 - src % 11) as f32 / 10.;
        fields[17] = (dst / 11 - src / 11) as f32 / 10.;
    }
    if option < 192 {
        fields[18] = option as f32 / 192.;
        fields[19] = 1.;
    }
    (fields, tiles)
}

impl<'a> Transformer<'a> {
    pub(super) fn new(
        pilot: &'a MetalPilot,
        g: &Graph,
        prefix: &'static str,
        paths: usize,
        x: &SequenceInputs<'a>,
    ) -> Self {
        let flag = |i| {
            let field = pilot.code_column(g, x.root, i, paths);
            let one_hot = g
                .one_hot(&field, BOARD + 1, data_type::FLOAT32, None)
                .unwrap();
            reshape(
                g,
                &column(g, &one_hot, 1, 0, BOARD as isize),
                &[paths, BOARD, 1],
            )
        };
        let board = pilot.cat(g, &[x.h, x.geometry, &flag(1), &flag(2)], 2);
        let project = |v: &Tensor, layer: &str| pilot.linear(g, v, &format!("{prefix}.{layer}"));
        let tile = project(&board, "tile");
        let embed = |name: &str, ids: &Tensor| pilot.embedding(g, &format!("{prefix}.{name}"), ids);
        let goal_kind = embed("goal_kind", &reshape(g, x.kind, &[paths]));
        let goal_tile = embed("goal_tile", &reshape(g, x.tile, &[paths]));
        let goal = pilot.cat(g, &[&goal_kind, &goal_tile, x.reserve], 1);
        let root: Vec<_> = ["move_type", "move_source", "move_dest", "move_option"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| embed(name, &pilot.code_column(g, x.root, i, paths)))
            .collect();
        let root = pilot.cat(g, &root.iter().collect::<Vec<_>>(), 1);
        let token = |v: &Tensor, layer: &str| reshape(g, &project(v, layer), &[paths, 1, WIDTH]);
        let state = token(x.z, "state");
        let goal = token(&goal, "goal");
        let root = token(&root, "root");
        let memory = pilot.cat(g, &[&tile, &state, &goal, &root], 1);
        let position = pilot.constant(g, &format!("{prefix}.position"), Some(&[1, SLOTS, WIDTH]));
        let query = g.addition(&position, &root, None).unwrap();
        let query = g.addition(&query, &goal, None).unwrap();
        let query = g.addition(&query, &state, None).unwrap();
        Self {
            pilot,
            prefix,
            paths,
            tile,
            memory,
            query,
            root: x.root,
            start_spatial: x.h,
        }
    }

    fn linear(&self, g: &Graph, x: &Tensor, name: &str) -> Tensor {
        self.pilot.linear(g, x, &format!("{}.{name}", self.prefix))
    }

    fn norm(&self, g: &Graph, x: &Tensor, name: &str) -> Tensor {
        let mean = g.mean(x, &[2], None).unwrap();
        let centered = g.subtraction(x, &mean, None).unwrap();
        let square = g.multiplication(&centered, &centered, None).unwrap();
        let variance = g.mean(&square, &[2], None).unwrap();
        let variance = g.addition(&variance, &f32_scalar(g, 1e-5), None).unwrap();
        let std = unary(g, UnaryArithmeticOp::SquareRoot, &variance);
        let normalized = g.division(&centered, &std, None).unwrap();
        let weight = self
            .pilot
            .constant(g, &format!("{}.{name}.weight", self.prefix), None);
        let bias = self
            .pilot
            .constant(g, &format!("{}.{name}.bias", self.prefix), None);
        let scaled = g.multiplication(&normalized, &weight, None).unwrap();
        g.addition(&scaled, &bias, None).unwrap()
    }

    fn attention(
        &self,
        g: &Graph,
        query: &Tensor,
        memory: &Tensor,
        memory_length: usize,
        name: &str,
        causal: bool,
    ) -> Tensor {
        let project = |input, length, layer, axes| {
            let x = self.linear(g, input, &format!("{name}.{layer}"));
            let x = reshape(g, &x, &[self.paths, length, HEADS, HEAD_WIDTH]);
            g.transpose(&x, axes, None).unwrap()
        };
        let q = project(query, SLOTS, "q", &[0, 2, 1, 3]);
        let k = project(memory, memory_length, "k", &[0, 2, 3, 1]);
        let v = project(memory, memory_length, "v", &[0, 2, 1, 3]);
        let dot = g.matrix_multiplication(&q, &k, None).unwrap();
        let scale = f32_scalar(g, 1.0 / (HEAD_WIDTH as f64).sqrt());
        let dot = g.multiplication(&dot, &scale, None).unwrap();
        let dot = if causal {
            let mask: Vec<_> = (0..SLOTS)
                .flat_map(|i| (0..SLOTS).map(move |j| if j > i { -1e4 } else { 0. }))
                .collect();
            let mask = g.constant_f32_slice(&mask, &[1, 1, SLOTS, SLOTS]).unwrap();
            g.addition(&dot, &mask, None).unwrap()
        } else {
            dot
        };
        let attention = g.softmax(&dot, 3, None).unwrap();
        let values = g.matrix_multiplication(&attention, &v, None).unwrap();
        let values = g.transpose(&values, &[0, 2, 1, 3], None).unwrap();
        let values = reshape(g, &values, &[self.paths, SLOTS, WIDTH]);
        self.linear(g, &values, &format!("{name}.out"))
    }

    fn structured_actions(&self, g: &Graph, ids: &Tensor) -> Tensor {
        let codes = &self.pilot.proposal.as_ref().unwrap().codes;
        let mut fields = Vec::with_capacity((VOCAB + 2) * ACTION_FIELDS);
        let mut locations = Vec::with_capacity((VOCAB + 2) * 2);
        for token in 0..VOCAB + 2 {
            let code = codes.get(token * 4..token * 4 + 4).unwrap_or_default();
            let (action, tiles) = structured_action_fields(token, code);
            fields.extend(action);
            locations.extend(tiles);
        }
        let count = self.paths * SLOTS;
        let tokens = reshape(g, ids, &[count]);
        let fields = g
            .constant_f32_slice(&fields, &[VOCAB + 2, ACTION_FIELDS])
            .unwrap();
        let fields = rows(g, &fields, &tokens);
        let locations = rows(g, &integer(g, &locations, &[VOCAB + 2, 2]), &tokens);
        let offset: Vec<_> = (0..count)
            .map(|row| (row / SLOTS * (BOARD + 1)) as i32)
            .collect();
        let offset = integer(g, &offset, &[count, 1]);
        let locations = g.addition(&locations, &offset, None).unwrap();
        let missing = g
            .constant_scalar_shaped(0., &[self.paths, 1, 32], data_type::FLOAT32)
            .unwrap();
        let spatial = self.pilot.cat(g, &[self.start_spatial, &missing], 1);
        let spatial = reshape(g, &spatial, &[self.paths * (BOARD + 1), 32]);
        let spatial = rows(g, &spatial, &reshape(g, &locations, &[count * 2]));
        let input = self
            .pilot
            .cat(g, &[&fields, &reshape(g, &spatial, &[count, 64])], 1);
        reshape(
            g,
            &self.linear(g, &input, "action_input"),
            &[self.paths, SLOTS, WIDTH],
        )
    }

    fn hidden(&self, g: &Graph, catalog: &ProposalGraph, draft: Option<&Tensor>) -> Tensor {
        let causal = self.prefix == "autoregressive";
        let mut output = draft.map(|ids| {
            if causal {
                let active = binary(g, LessThan, ids, &i32_scalar(g, END_TOKEN));
                let safe = binary(g, Minimum, ids, &i32_scalar(g, END_TOKEN - 1));
                let entries = rows(g, &catalog.codes, &reshape(g, &safe, &[self.paths * SLOTS]));
                let parts: Vec<_> = ["move_type", "move_source", "move_dest", "move_option"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, name)| {
                        let field = self.pilot.code_column(g, &entries, i, self.paths * SLOTS);
                        self.pilot
                            .embedding(g, &format!("{}.{name}", self.prefix), &field)
                    })
                    .collect();
                let input = self.pilot.cat(g, &parts.iter().collect::<Vec<_>>(), 1);
                let shift = reshape(
                    g,
                    &self.linear(g, &input, "root"),
                    &[self.paths, SLOTS, WIDTH],
                );
                let active = reshape(g, &active, &[self.paths, SLOTS, 1]);
                let shift = select(g, &active, &shift, &f32_scalar(g, 0.));
                return g.addition(&self.query, &shift, None).unwrap();
            }
            let draft = if self
                .pilot
                .weights
                .contains_key(&format!("{}.action_input.weight", self.prefix))
            {
                self.structured_actions(g, ids)
            } else {
                self.pilot
                    .embedding(g, &format!("{}.draft", self.prefix), ids)
            };
            g.addition(&self.query, &draft, None).unwrap()
        });
        for i in 0..BLOCKS {
            let base = format!("blocks.{i}");
            let x = output.as_ref().unwrap_or(&self.query);
            let y = self.norm(g, x, &format!("{base}.norm1"));
            let y = self.attention(g, &y, &y, SLOTS, &format!("{base}.self_attn"), causal);
            let x = g.addition(x, &y, None).unwrap();
            let y = self.norm(g, &x, &format!("{base}.norm2"));
            let y = self.attention(
                g,
                &y,
                &self.memory,
                MEMORY,
                &format!("{base}.cross_attn"),
                false,
            );
            let x = g.addition(&x, &y, None).unwrap();
            let y = self.norm(g, &x, &format!("{base}.norm3"));
            let y = self.linear(g, &y, &format!("{base}.ff1"));
            let y = g.relu(&y, None).unwrap();
            let y = self.linear(g, &y, &format!("{base}.ff2"));
            output = Some(g.addition(&x, &y, None).unwrap());
        }
        self.norm(g, &output.unwrap(), "norm")
    }

    pub(super) fn forward(
        &self,
        g: &Graph,
        catalog: &ProposalGraph,
        draft: Option<&Tensor>,
    ) -> (Tensor, Option<Tensor>) {
        let x = self.hidden(g, catalog, draft);
        let tile = reshape(
            g,
            &self.linear(g, &self.tile, "local_tile"),
            &[self.paths, 1, BOARD, 48],
        );
        let query = reshape(
            g,
            &self.linear(g, &x, "local_query"),
            &[self.paths, SLOTS, 1, 48],
        );
        let combined = g.addition(&tile, &query, None).unwrap();
        let combined = g.relu(&combined, None).unwrap();
        let local = reshape(g, &combined, &[self.paths * SLOTS * BOARD, 48]);
        let local = self.linear(g, &local, "local");
        let local = reshape(g, &local, &[self.paths * SLOTS, BOARD * 75]);
        let source = g.gather(&local, &catalog.source, 1, 0, None).unwrap();
        let destination = g.gather(&local, &catalog.destination, 1, 0, None).unwrap();
        let destination = g.multiplication(&destination, &catalog.mask, None).unwrap();
        let tactical = g.addition(&source, &destination, None).unwrap();
        let tactical = reshape(g, &tactical, &[self.paths, SLOTS, TACTICAL]);
        let stops = self.linear(g, &x, "stop");
        let logits = self.pilot.cat(g, &[&tactical, &stops], 2);
        let energy = (self.prefix == "refiner").then(|| {
            let mean = reshape(g, &g.mean(&x, &[1], None).unwrap(), &[self.paths, WIDTH]);
            self.linear(g, &mean, "energy")
        });
        (logits, energy)
    }

    fn repeats(&self, g: &Graph, catalog: &ProposalGraph, draft: &Tensor) -> Tensor {
        let active = binary(g, LessThan, draft, &i32_scalar(g, END_TOKEN));
        let safe = binary(g, Minimum, draft, &i32_scalar(g, END_TOKEN));
        let entries = rows(g, &catalog.codes, &reshape(g, &safe, &[self.paths * SLOTS]));
        let entries = reshape(g, &entries, &[self.paths, SLOTS, 4]);
        let root = reshape(g, &self.root, &[self.paths, 1, 4]);
        let equal_root = binary(g, Equal, &entries, &root);
        let equal_root = select(g, &equal_root, &i32_scalar(g, 1), &i32_scalar(g, 0));
        let equal_root = reduce(g, ReductionAxisOp::Minimum, &equal_root, 2);
        let equal_root = reshape(
            g,
            &binary(g, Equal, &equal_root, &i32_scalar(g, 1)),
            &[self.paths, SLOTS],
        );
        let left = reshape(g, draft, &[self.paths, SLOTS, 1]);
        let right = reshape(g, draft, &[self.paths, 1, SLOTS]);
        let equal = binary(g, Equal, &left, &right);
        let lower: Vec<i32> = (0..SLOTS)
            .flat_map(|i| (0..SLOTS).map(move |j| i32::from(i > j)))
            .collect();
        let lower = binary(
            g,
            Equal,
            &integer(g, &lower, &[1, SLOTS, SLOTS]),
            &i32_scalar(g, 1),
        );
        let pairs = binary(g, LogicalAnd, &equal, &lower);
        let pairs = select(g, &pairs, &i32_scalar(g, 1), &i32_scalar(g, 0));
        let same = reduce(g, ReductionAxisOp::Maximum, &pairs, 2);
        let same = reshape(
            g,
            &binary(g, Equal, &same, &i32_scalar(g, 1)),
            &[self.paths, SLOTS],
        );
        binary(
            g,
            LogicalAnd,
            &active,
            &binary(g, LogicalOr, &same, &equal_root),
        )
    }

    fn score(
        &self,
        g: &Graph,
        catalog: &ProposalGraph,
        draft: &Tensor,
        calibration: Option<&Calibration>,
    ) -> (Tensor, Tensor) {
        let x = self.hidden(g, catalog, Some(draft));
        let repeated = self.repeats(g, catalog, draft);
        let repeated_f = select(g, &repeated, &f32_scalar(g, 1.), &f32_scalar(g, 0.));
        let repeat = reshape(g, &repeated_f, &[self.paths, SLOTS, 1]);
        let local = self.linear(g, &self.pilot.cat(g, &[&x, &repeat], 2), "local_error");
        let local = reshape(g, &local, &[self.paths, SLOTS]);
        let active = binary(g, LessThan, draft, &i32_scalar(g, END_TOKEN));
        let weight = select(g, &active, &f32_scalar(g, 1.), &f32_scalar(g, 0.));
        let weight = reshape(g, &weight, &[self.paths, SLOTS, 1]);
        let summed = reduce(
            g,
            ReductionAxisOp::Sum,
            &g.multiplication(&x, &weight, None).unwrap(),
            1,
        );
        let count = reduce(g, ReductionAxisOp::Sum, &weight, 1);
        let count = binary(g, Maximum, &count, &f32_scalar(g, 1.));
        let pool = reshape(
            g,
            &g.division(&summed, &count, None).unwrap(),
            &[self.paths, WIDTH],
        );
        let global = self.linear(g, &pool, "energy");
        let local_active = select(g, &active, &local, &f32_scalar(g, -1e4));
        let largest = reshape(
            g,
            &reduce(g, ReductionAxisOp::Maximum, &local_active, 1),
            &[self.paths, 1],
        );
        let abs = unary(g, UnaryArithmeticOp::Absolute, &largest);
        let exp = unary(
            g,
            UnaryArithmeticOp::Exponent,
            &unary(g, UnaryArithmeticOp::Negative, &abs),
        );
        let log = unary(
            g,
            UnaryArithmeticOp::Logarithm,
            &g.addition(&f32_scalar(g, 1.), &exp, None).unwrap(),
        );
        let softplus = g
            .addition(
                &binary(g, Maximum, &largest, &f32_scalar(g, 0.)),
                &log,
                None,
            )
            .unwrap();
        let energy = g.addition(&global, &softplus, None).unwrap();
        let Some(calibration) = calibration else {
            return (local_active, energy);
        };
        let scale =
            |x: &Tensor, w: f32| g.multiplication(x, &f32_scalar(g, w as f64), None).unwrap();
        let add = |a: &Tensor, b: &Tensor| g.addition(a, b, None).unwrap();
        let positions = integer(g, &[0, 1, 2, 3], &[1, SLOTS]);
        let first = reduce(
            g,
            ReductionAxisOp::Minimum,
            &select(g, &repeated, &positions, &i32_scalar(g, SLOTS as i32)),
            1,
        );
        let first = binary(g, Equal, &positions, &reshape(g, &first, &[self.paths, 1]));
        let first = select(g, &first, &f32_scalar(g, 1.), &f32_scalar(g, 0.));
        let bias = g
            .constant_f32_slice(&calibration.local[3..], &[1, SLOTS])
            .unwrap();
        let local = add(
            &scale(&local_active, calibration.local[0]),
            &scale(&repeated_f, calibration.local[1]),
        );
        let local = add(&local, &scale(&first, calibration.local[2]));
        let local = add(&add(&local, &bias), &f32_scalar(g, calibration.bias as f64));
        let count = reshape(
            g,
            &reduce(g, ReductionAxisOp::Sum, &repeated_f, 1),
            &[self.paths, 1],
        );
        let any = binary(g, Minimum, &count, &f32_scalar(g, 1.));
        let energy = add(
            &scale(&energy, calibration.energy[0]),
            &scale(&count, calibration.energy[1]),
        );
        let energy = add(&energy, &scale(&any, calibration.energy[2]));
        (select(g, &active, &local, &f32_scalar(g, -1e4)), energy)
    }
}

fn staged_tokens(g: &Graph, draft: &Tensor, root: &Tensor, paths: usize) -> Tensor {
    let legacy = canonical_draft(g, draft, root);
    let slot = (0..SLOTS)
        .map(|i| {
            let token = column(g, &legacy, 1, i as isize, 1);
            let inactive = if i == 0 {
                binary(g, Equal, &column(g, root, 1, 0, 1), &i32_scalar(g, END[0]))
            } else {
                binary(
                    g,
                    Equal,
                    &column(g, &legacy, 1, i as isize - 1, 1),
                    &i32_scalar(g, PAD_TOKEN),
                )
            };
            select(g, &inactive, &i32_scalar(g, INACTIVE_TOKEN), &token)
        })
        .collect::<Vec<_>>();
    let joined = g
        .concat_tensors(&slot.iter().collect::<Vec<_>>(), 1, false, None)
        .unwrap();
    reshape(g, &joined, &[paths, SLOTS])
}

fn token_row(g: &Graph, token: i32, paths: usize, slots: usize) -> Tensor {
    g.constant_scalar_shaped(token as f64, &[paths, slots], data_type::INT32)
        .unwrap()
}

pub(super) fn autoregressive_decode(
    actor: &Transformer<'_>,
    g: &Graph,
    catalog: &ProposalGraph,
) -> (Tensor, Vec<Tensor>) {
    let paths = actor.paths;
    let mut previous = vec![token_row(g, INACTIVE_TOKEN, paths, 1)];
    let mut conditionals = Vec::new();
    for step in 0..SLOTS {
        let mut history: Vec<_> = previous.iter().collect();
        let suffix =
            (step + 1 < SLOTS).then(|| token_row(g, INACTIVE_TOKEN, paths, SLOTS - step - 1));
        history.extend(suffix.as_ref());
        let history = actor.pilot.cat(g, &history, 1);
        let (logits, _) = actor.forward(g, catalog, Some(&history));
        let selected = choose_tokens(g, &logits, paths, true);
        previous.push(column(g, &selected, 1, step as isize, 1));
        conditionals.push(column(g, &logits, 1, step as isize, 1));
    }
    let draft = actor
        .pilot
        .cat(g, &previous[1..].iter().collect::<Vec<_>>(), 1);
    (canonical_draft(g, &draft, &actor.root), conditionals)
}

fn best_revision(
    pilot: &MetalPilot,
    g: &Graph,
    inputs: &SequenceInputs<'_>,
    catalog: &ProposalGraph,
    paths: usize,
    choices: &[Tensor],
    calibration: Option<&Calibration>,
) -> (Tensor, Tensor) {
    let width = choices.len();
    let total = paths * width;
    let owners: Vec<i32> = (0..paths)
        .flat_map(|i| std::iter::repeat_n(i as i32, width))
        .collect();
    let owners = integer(g, &owners, &[total]);
    let expand = |tensor| rows(g, tensor, &owners);
    let inputs = SequenceInputs {
        h: &expand(inputs.h),
        z: &expand(inputs.z),
        kind: &expand(inputs.kind),
        tile: &expand(inputs.tile),
        reserve: &expand(inputs.reserve),
        root: &expand(inputs.root),
        geometry: &expand(inputs.geometry),
    };
    let columns: Vec<_> = choices
        .iter()
        .map(|value| reshape(g, value, &[paths, 1, SLOTS]))
        .collect();
    let stack = reshape(
        g,
        &pilot.cat(g, &columns.iter().collect::<Vec<_>>(), 1),
        &[total, SLOTS],
    );
    let scorer = Transformer::new(pilot, g, "sequence_scorer", total, &inputs);
    let energy = reshape(
        g,
        &scorer.score(g, catalog, &stack, calibration).1,
        &[paths, width],
    );
    let positions: Vec<_> = (0..width as i32).collect();
    let positions = integer(g, &positions, &[1, width]);
    let idx = stable_pick(
        g,
        &unary(g, UnaryArithmeticOp::Negative, &energy),
        &finite(g, &energy),
        &positions,
        width,
    );
    let selected = reshape(
        g,
        &g.addition(&idx, &position_rows(g, paths, width), None)
            .unwrap(),
        &[paths],
    );
    (rows(g, &stack, &selected), axis_gather(g, &energy, &idx))
}

pub(super) fn staged_decode(
    pilot: &MetalPilot,
    g: &Graph,
    inputs: &SequenceInputs<'_>,
    catalog: &ProposalGraph,
    paths: usize,
    models: &Models,
) -> (Tensor, Option<Tensor>) {
    let actor = Transformer::new(pilot, g, models.kind, paths, inputs);
    if models.kind == "autoregressive" {
        return (autoregressive_decode(&actor, g, catalog).0, None);
    }
    let mask_all = token_row(g, MASK_TOKEN, paths, SLOTS);
    let (logits, _) = actor.forward(g, catalog, Some(&mask_all));
    let draft = choose_tokens(g, &logits, paths, true);
    refine_draft(pilot, g, inputs, catalog, &draft, &actor, models)
}

pub(super) fn refine_a1(
    pilot: &MetalPilot,
    g: &Graph,
    inputs: &SequenceInputs<'_>,
    catalog: &ProposalGraph,
    draft: &Tensor,
    paths: usize,
    models: &Models,
) -> (Tensor, Option<Tensor>) {
    let actor = Transformer::new(pilot, g, "masked", paths, inputs);
    refine_draft(pilot, g, inputs, catalog, draft, &actor, models)
}

fn refine_draft(
    pilot: &MetalPilot,
    g: &Graph,
    inputs: &SequenceInputs<'_>,
    catalog: &ProposalGraph,
    draft: &Tensor,
    actor: &Transformer<'_>,
    models: &Models,
) -> (Tensor, Option<Tensor>) {
    let paths = actor.paths;
    let mut draft = staged_tokens(g, draft, inputs.root, paths);
    let scorer = models
        .scorer
        .then(|| Transformer::new(pilot, g, "sequence_scorer", paths, inputs));
    let mut final_energy = None;
    for _ in 0..models.staged_passes {
        let active = binary(g, LessThan, &draft, &i32_scalar(g, END_TOKEN));
        let scored = scorer
            .as_ref()
            .map(|scorer| scorer.score(g, catalog, &draft, models.calibration.as_ref()));
        let repeats;
        let scores = if let Some((local, _)) = &scored {
            local
        } else {
            let repeated = actor.repeats(g, catalog, &draft);
            repeats = select(g, &repeated, &f32_scalar(g, 1.), &f32_scalar(g, -1.));
            &repeats
        };
        let suspicious = binary(
            g,
            LogicalAnd,
            &active,
            &binary(
                g,
                BinaryArithmeticOp::GreaterThan,
                scores,
                &f32_scalar(g, 0.),
            ),
        );
        let input = select(g, &suspicious, &i32_scalar(g, MASK_TOKEN), &draft);
        let (logits, _) = actor.forward(g, catalog, Some(&input));
        let tactical = column(g, &logits, 2, 0, TACTICAL as isize);
        let (_, ranked) = g.top_k(&tactical, 3, None).unwrap();
        let mut choices = Vec::new();
        for i in 0..3 {
            let tokens = reshape(g, &column(g, &ranked, 2, i, 1), &[paths, SLOTS]);
            choices.push(select(g, &suspicious, &tokens, &draft));
        }
        if let Some((_, energy)) = scored.filter(|_| !models.unguided) {
            let (candidate, revised) = best_revision(
                pilot,
                g,
                inputs,
                catalog,
                paths,
                &choices,
                models.calibration.as_ref(),
            );
            let better = binary(g, LessThan, &revised, &energy);
            draft = select(g, &better, &candidate, &draft);
            final_energy = Some(select(g, &better, &revised, &energy));
        } else {
            draft = choices.remove(0);
        }
    }
    let energy = final_energy.or_else(|| {
        scorer.map(|value| {
            value
                .score(g, catalog, &draft, models.calibration.as_ref())
                .1
        })
    });
    (
        binary(g, Minimum, &draft, &i32_scalar(g, PAD_TOKEN)),
        energy,
    )
}

pub(super) fn decode_draft(
    g: &Graph,
    logits: &Tensor,
    paths: usize,
    root: &Tensor,
    mask_followup_endturn: bool,
) -> Tensor {
    let tokens = choose_tokens(g, logits, paths, mask_followup_endturn);
    canonical_draft(g, &tokens, root)
}

fn choose_tokens(g: &Graph, logits: &Tensor, paths: usize, mask_followup_endturn: bool) -> Tensor {
    use BinaryArithmeticOp::{LogicalAnd, NotEqual};
    let logits = reshape(g, logits, &[paths * SLOTS, VOCAB]);
    let positions: Vec<_> = (0..VOCAB as i32).collect();
    let positions = integer(g, &positions, &[1, VOCAB]);
    let mut allowed = finite(g, &logits);
    if mask_followup_endturn {
        let not_end = binary(g, NotEqual, &positions, &i32_scalar(g, END_TOKEN));
        allowed = binary(g, LogicalAnd, &allowed, &not_end);
    }
    let choices = stable_pick(g, &logits, &allowed, &positions, VOCAB);
    reshape(g, &choices, &[paths, SLOTS])
}

fn canonical_draft(g: &Graph, draft: &Tensor, root: &Tensor) -> Tensor {
    use BinaryArithmeticOp::{LessThan, LogicalAnd, NotEqual};
    let mut active = binary(
        g,
        NotEqual,
        &column(g, root, 1, 0, 1),
        &i32_scalar(g, END[0]),
    );
    let pad = i32_scalar(g, PAD_TOKEN);
    let end = i32_scalar(g, END_TOKEN);
    let mut tokens = Vec::with_capacity(SLOTS);
    for slot in 0..SLOTS as isize {
        let token = column(g, draft, 1, slot, 1);
        tokens.push(select(g, &active, &token, &pad));
        active = binary(g, LogicalAnd, &active, &binary(g, LessThan, &token, &end));
    }
    g.concat_tensors(&tokens.iter().collect::<Vec<_>>(), 1, false, None)
        .expect("pilot concat")
}

#[cfg(test)]
#[test]
fn structured_followups_keep_coordinates_and_special_tokens_distinct() {
    let (shift, tiles) = structured_action_fields(0, &[2, 54, 53, 192]);
    assert_eq!(tiles, [54, 53]);
    assert_eq!(shift[2], 1.);
    assert_eq!(
        &shift[12..22],
        &[1., 0.4, 0.9, 0.4, -0.1, 0., 0., 0., 1., 1.]
    );
    let (capture, tiles) = structured_action_fields(0, &[3, 54, 121, 192]);
    assert_eq!(tiles, [54, 121]);
    assert_eq!(&capture[14..18], &[0.; 4]);
    for (token, flag) in [(MASK_TOKEN, 22), (PAD_TOKEN, 23), (INACTIVE_TOKEN, 24)] {
        let (fields, tiles) = structured_action_fields(token as usize, &[]);
        assert_eq!(tiles, [121; 2]);
        assert_eq!(fields.iter().sum::<f32>(), 1.);
        assert_eq!(fields[flag], 1.);
    }
}

#[cfg(test)]
#[test]
fn ranked_repair_readback_keeps_energy_float_and_ranks_integer() {
    let mut models = Models {
        passes: 0,
        mask_followup_endturn: false,
        kind: "masked",
        staged_passes: 1,
        scorer: true,
        unguided: false,
        a1_draft: true,
        calibration: None,
    };
    assert_eq!(output_dtype(3, Some(&models)), data_type::FLOAT32);
    assert_eq!(output_dtype(4, Some(&models)), data_type::INT32);
    models.scorer = false;
    assert_eq!(output_dtype(3, Some(&models)), data_type::INT32);
}

#[cfg(test)]
#[test]
#[ignore = "requires a local Metal GPU"]
fn sequence_endturn_mask_selects_before_truncation() {
    let ranked_followups = [
        [10, 20, 30, 40],
        [50, PAD_TOKEN, 60, 70],
        [80, 90, 100, 110],
    ];
    let paths = ranked_followups.len();
    let shape = [paths, SLOTS, VOCAB];
    let mut logits = vec![f32::NEG_INFINITY; paths * SLOTS * VOCAB];
    for (row, runner_up) in logits
        .chunks_exact_mut(VOCAB)
        .zip(ranked_followups.concat())
    {
        row[END_TOKEN as usize] = 99.0;
        row[runner_up as usize] = -5.0;
        row[0] = -6.0;
    }
    let device = MetalDevice::system_default().expect("Metal device");
    let queue = device.new_command_queue().expect("Metal command queue");
    let feed = TensorData::from_f32_slice(&device, &logits, &shape).unwrap();
    let g = Graph::new().unwrap();
    let logits = g
        .placeholder(Some(&shape), data_type::FLOAT32, None)
        .unwrap();
    let tactical = [1, 0, 1, 192];
    let roots = integer(&g, &[tactical, tactical, END].concat(), &[paths, 4]);
    let selected = choose_tokens(&g, &logits, paths, true);
    let masked = decode_draft(&g, &logits, paths, &roots, true);
    let control = decode_draft(&g, &logits, paths, &roots, false);
    let executable = g
        .compile(
            &device,
            &[FeedDescription {
                tensor: &logits,
                shape: &shape,
                data_type: data_type::FLOAT32,
            }],
            &[&selected, &masked, &control],
        )
        .unwrap();
    let outputs = executable.run(&queue, &[&feed]).unwrap();
    let read_tokens = |index: usize| {
        outputs[index]
            .read_bytes()
            .unwrap()
            .chunks_exact(4)
            .map(|bytes| i32::from_ne_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let pad = PAD_TOKEN;
    let end = END_TOKEN;
    assert_eq!(read_tokens(0), ranked_followups.concat());
    assert_eq!(
        read_tokens(1),
        [[10, 20, 30, 40], [50, pad, pad, pad], [pad; SLOTS]].concat()
    );
    assert_eq!(
        read_tokens(2),
        [[end, pad, pad, pad], [end, pad, pad, pad], [pad; SLOTS]].concat()
    );
}
