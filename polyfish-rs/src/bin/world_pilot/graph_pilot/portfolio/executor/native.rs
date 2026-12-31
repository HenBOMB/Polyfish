use super::*;
use apple_metal::{CommandQueue, ComputePipelineState, MetalBuffer, MetalDevice};
use catalog::Input;

#[path = "reveal.rs"]
mod reveal;

#[path = "explore_stages.rs"]
mod explore_stages;
pub(super) use explore_stages::stages;

pub fn weights(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path.join("actor.f32")).map_err(|e| e.to_string())?;
    if bytes.len() != 106059 * 4 {
        return Err(format!("wrong weight file length {}", bytes.len()));
    }
    let weights: Vec<_> = bytes
        .chunks_exact(4)
        .map(|a| f32::from_le_bytes(a.try_into().unwrap()))
        .collect();
    if weights.iter().any(|a| !a.is_finite()) {
        return Err("nonfinite model weights".into());
    }
    Ok(weights)
}

pub struct Line {
    pub ids: Vec<usize>,
    pub key: u32,
    pub total: f32,
    pub prefix: usize,
    pub partial: f32,
}

pub struct Metal {
    device: MetalDevice,
    queue: CommandQueue,
    pipelines: [ComputePipelineState; 6],
    pub observations: Vec<Vec<u32>>,
    pub layers: Vec<Vec<u32>>,
    slots: usize,
    children: usize,
    reveals: reveal::Stats,
    buffers: Vec<MetalBuffer>,
}

fn floats(a: &[f32]) -> &[u8] {
    // All four bytes of each input are initialized and the buffer copies them immediately.
    unsafe { std::slice::from_raw_parts(a.as_ptr().cast(), std::mem::size_of_val(a)) }
}

impl Metal {
    #[cfg(test)]
    pub fn new(w: &[f32]) -> Result<Self, String> {
        Self::configured(w, None)
    }

    pub fn configured(w: &[f32], pruning: Option<Pruning>) -> Result<Self, String> {
        if pruning.is_some_and(|s| !s.valid()) {
            return Err("unsupported Metal pruning limits".into());
        }
        let slots = pruning.map_or(12, |s| s.beam);
        let children = pruning.map_or(4, |s| s.children);
        let device = MetalDevice::system_default().ok_or("no Metal GPU")?;
        let queue = device.new_command_queue().ok_or("no GPU queue")?;
        let capacity = children.max(4);
        let source = format!(
            "#define BEAM_SLOTS {slots}\n#define CHILDREN {capacity}\n{}\n{}",
            include_str!("search.metal"),
            include_str!("generator.metal")
        );
        let lib = device.new_library_with_source(&source)?;
        let pipeline = |name: &str| -> Result<ComputePipelineState, String> {
            let p = device
                .new_compute_pipeline_state(&lib.new_function(name).ok_or("missing kernel")?)?;
            if p.thread_execution_width() != 32 || p.max_total_threads_per_threadgroup() < 192 {
                return Err("unsupported Metal SIMD width or threadgroup size".into());
            }
            Ok(p)
        };
        let pipelines = [
            pipeline("embed")?,
            pipeline("battle")?,
            pipeline("propose")?,
            pipeline("prune")?,
            pipeline("trace_layer")?,
            pipeline("generate_options")?,
        ];
        let buffers = (0..15)
            .map(|_| device.new_buffer(4, 0).ok_or("Metal allocation failed"))
            .collect::<Result<Vec<_>, _>>()?;
        let mut gpu = Self {
            device,
            queue,
            slots,
            children,
            pipelines,
            reveals: reveal::Stats::default(),
            buffers,
            layers: Vec::new(),
            observations: Vec::new(),
        };
        gpu.upload(0, floats(w))?;
        let mut levels = [0.; 640];
        for i in 0..10 {
            levels[64 * i] = f32::from_bits(i as u32);
        }
        gpu.upload(1, floats(&levels))?;
        Ok(gpu)
    }

    pub fn load_generator(&mut self, path: &Path) -> Result<(), String> {
        let bytes = fs::read(path).map_err(|e| e.to_string())?;
        if bytes.len() != 4101 * 16
            || bytes
                .chunks_exact(4)
                .any(|s| !f32::from_le_bytes(s.try_into().unwrap()).is_finite())
        {
            return Err("invalid generator table".into());
        }
        self.upload(12, &bytes)
    }

    pub fn name(&self) -> String {
        self.device.name()
    }

    fn reserve(&mut self, i: usize, bytes: usize) -> Result<(), String> {
        if self.buffers[i].length() < bytes {
            self.buffers[i] = self
                .device
                .new_buffer(bytes.next_power_of_two(), 0)
                .ok_or("GPU out of memory")?;
        }
        Ok(())
    }
    fn upload(&mut self, i: usize, bytes: &[u8]) -> Result<(), String> {
        self.reserve(i, bytes.len())?;
        if self.buffers[i].write_bytes(bytes) != bytes.len() {
            return Err("incomplete GPU upload".into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn submit(&mut self, inputs: &[Input], cfg: &Config) -> Result<Vec<Vec<usize>>, String> {
        Ok(self
            .finalists(inputs, cfg)?
            .into_iter()
            .map(|mut lines| lines.remove(0).ids)
            .collect())
    }

    pub fn reveal_stats(&self) -> Value {
        self.reveals.report()
    }

    pub fn finalists(&mut self, inputs: &[Input], cfg: &Config) -> Result<Vec<Vec<Line>>, String> {
        self.run_layers(inputs, cfg, 0)
    }

    // A continuation keeps the preceding beam buffers on device. Board order and width stay fixed.
    pub fn run_layers(
        &mut self,
        inputs: &[Input],
        cfg: &Config,
        first: usize,
    ) -> Result<Vec<Vec<Line>>, String> {
        let b = inputs.len();
        if b == 0 {
            return Ok(vec![]);
        }
        let policy = cfg.kind == "policy";
        let (depth, width) = if policy {
            (1, 1)
        } else {
            (cfg.depth, cfg.width)
        };
        let slots = self.slots;
        if width > slots
            || (cfg.refresh > 0 && slots != 12)
            || cfg
                .pruning
                .is_some_and(|s| s.beam != slots || s.children != self.children)
        {
            return Err("Metal beam layout mismatch".into());
        }
        let mut meta = Vec::with_capacity(b * 23);
        let mut answers = b * slots;
        let mut scopes = vec![0u32];
        let mut pairs = Vec::new();
        let mut rows = Vec::new();
        let mut facts = Vec::new();
        for input in inputs {
            let start = rows.len() / 64;
            let [initial, protect, budget, stars] = input.goals;
            if start + input.rows.len() >= 1 << 24
                || input.real == 0
                || input.rows.iter().any(|r| !(0.0..=192.0).contains(&r[51]))
            {
                return Err("bad GPU index or option".into());
            }
            let pruning = cfg.pruning.filter(|s| !s.after_goals || !input.unfinished);
            let explore = input.reveal.as_ref().map_or(0, |r| r.explore);
            let count = if explore == 0 { 0 } else { cfg.reveal_budget };
            if count > 4 || (count > 0 && (count >= width || first != 0)) {
                return Err("invalid reveal archive limits".into());
            }
            meta.extend(
                [
                    start as u32,
                    input.rows.len() as u32,
                    input.real as u32,
                    initial,
                    protect,
                    budget,
                    stars,
                    depth as u32,
                    pruning.map_or(width, |s| s.beam) as u32,
                    policy as u32 | ((cfg.open_margin as u32) << 1) | ((cfg.diverse as u32) << 2),
                    cfg.margin.unwrap_or(0.75).to_bits(),
                    input.branches.pack(&mut scopes, input.rows.len()),
                    input.original as u32,
                    cfg.generator.is_some() as u32 | ((cfg.transitions as u32) << 1),
                    width as u32,
                    pruning.map_or(0, |s| s.through as u32),
                    pruning.map_or(0., |s| s.prior).to_bits(),
                    pruning.map_or(0., |s| s.reorder).to_bits(),
                    pruning.map_or(0., |s| s.margin).to_bits(),
                    pruning.map_or(4, |s| s.children as u32),
                    answers as u32,
                    count as u32,
                    explore,
                ]
                .map(f32::from_bits),
            );
            answers += depth * count;
            for f in &input.fights {
                pairs.extend_from_slice(&f[..183]);
                pairs.push(start as f32 + f[183]);
            }
            if cfg.transitions {
                facts.extend(input.facts.iter().copied().map(f32::from_bits));
                facts.resize(start + input.rows.len(), 0.);
            }
            rows.extend_from_slice(input.rows.as_flattened());
        }
        let edges = rows.len() / 64;
        if scopes.len() > 1 {
            self.upload(
                11,
                floats(&scopes.into_iter().map(f32::from_bits).collect::<Vec<_>>()),
            )?;
        }
        if !facts.is_empty() {
            self.upload(14, floats(&facts))?;
        }
        self.upload(2, floats(&meta))?;
        self.upload(3, floats(&rows))?;
        if !pairs.is_empty() {
            self.upload(4, floats(&pairs))?;
        }
        let teach = cfg.teach.is_some() && depth <= cfg.refresh;
        if teach {
            self.upload(13, floats(&vec![0.; edges * slots]))?;
        } else if cfg.generator.is_some() {
            self.reserve(13, edges * slots * 4)?;
        }
        self.reserve(5, edges * 144)?;
        self.reserve(6, b * slots * 256)?;
        self.reserve(7, b * slots * 256)?;
        self.reserve(8, b * slots * self.children.max(4) * 32)?;
        self.upload(9, floats(&vec![0.; answers * 24]))?;

        let trace_words = depth * slots * (edges + 11 * b);
        if cfg.panel.is_some() {
            self.upload(10, floats(&vec![0.; trace_words]))?;
        }
        let cmd = self
            .queue
            .new_command_buffer()
            .ok_or("GPU command buffer")?;
        let dispatch = |kernel: usize,
                        slots: &[usize],
                        level: usize,
                        n: usize,
                        threads: usize|
         -> Result<(), String> {
            let enc = cmd.new_compute_command_encoder().ok_or("GPU encoder")?;
            enc.set_compute_pipeline_state(&self.pipelines[kernel]);
            for (index, &slot) in slots.iter().enumerate() {
                enc.set_buffer(
                    &self.buffers[slot],
                    if slot == 1 { level * 256 } else { 0 },
                    index,
                );
            }
            enc.dispatch_threadgroups((n, 1, 1), (threads, 1, 1));
            enc.end_encoding();
            Ok(())
        };
        dispatch(0, &[3, 0, 5], 0, edges, 32)?;
        if !pairs.is_empty() {
            dispatch(1, &[4, 0, 5], 0, pairs.len() / 184, 192)?;
        }
        for t in first..depth {
            let (read, write) = if t % 2 == 0 { (6, 7) } else { (7, 6) };
            if cfg.generator.is_some() && t > cfg.refresh {
                dispatch(5, &[2, 3, 5, read, 12, 13, 14], t, b * slots, 32)?;
            }
            dispatch(2, &[2, 3, 0, 5, read, 8, 1, 11, 13], t, b * slots, 32)?;
            dispatch(3, &[2, 3, 0, 5, read, 8, 1, write, 9], t, b, 32)?;
            if cfg.panel.is_some() {
                dispatch(4, &[2, 3, 5, read, 8, 1, write, 10, 11, 13], t, b, 32)?;
            }
        }
        if teach {
            let beam = if depth % 2 == 1 { 7 } else { 6 };
            dispatch(5, &[2, 3, 5, beam, 12, 13, 14], depth - 1, b * slots, 32)?;
        }
        cmd.commit();
        cmd.wait_until_completed();
        if let Some(e) = cmd.error() {
            return Err(e);
        }
        self.observations.clear();
        if teach {
            let ptr = self.buffers[13]
                .contents()
                .ok_or("GPU features inaccessible")?;
            // Unused slots were zeroed before dispatch. The command has completed.
            let mut offset = 0;
            for input in inputs {
                let len = slots * input.rows.len();
                let mut words = vec![0u32; len];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ptr.cast::<u32>().add(offset),
                        words.as_mut_ptr(),
                        len,
                    );
                }
                self.observations.push(words);
                offset += len;
            }
        }
        self.layers.clear();
        if cfg.panel.is_some() {
            let ptr = self.buffers[10]
                .contents()
                .ok_or("GPU trace inaccessible")?;
            // Initialized on upload and read only after the command buffer completes.
            let mut trace = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), trace_words) };
            for input in inputs {
                let (layer, rest) = trace.split_at(depth * slots * (input.rows.len() + 11));
                self.layers.push(layer.to_vec());
                trace = rest;
            }
        }
        let ptr = self.buffers[9]
            .contents()
            .ok_or("GPU results inaccessible")?;
        // Each allocated slot has 24 initialized answer words.
        let result = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), answers * 24) };
        let (normal, mut archive) = result.split_at(b * slots * 24);
        let mut batch = Vec::with_capacity(b);
        for (input, slots) in inputs.iter().zip(normal.chunks_exact(slots * 24)) {
            let mut lines = vec![];
            let mut saved = Vec::new();
            let active = cfg.reveal_budget > 0 && input.reveal.is_some();
            let extra = if active && input.reveal.as_ref().is_some_and(|r| r.explore != 0) {
                depth * cfg.reveal_budget * 24
            } else {
                0
            };
            let (protected, rest) = archive.split_at(extra);
            archive = rest;
            let records = slots
                .chunks_exact(24)
                .take(width)
                .chain(protected.chunks_exact(24));
            for (i, a) in records.enumerate() {
                let n = a[0] as usize;
                if n == 0 {
                    continue;
                }
                let total = f32::from_bits(a[3]);
                if n > depth
                    || a[4] as usize >= input.real
                    || !total.is_finite()
                    || f32::from_bits(a[13 + n]) != total
                {
                    return Err(format!("invalid GPU sequence {a:?}"));
                }
                let ids: Vec<_> = a[4..4 + n].iter().map(|&i| i as usize).collect();
                for (j, &i) in ids.iter().enumerate() {
                    if i >= input.rows.len() || (j + 1 < n && input.code(i)[0] == 10) {
                        return Err("invalid or cross-turn action".into());
                    }
                }
                let prefix = ids
                    .iter()
                    .take_while(|&&i| matches!(input.code(i)[0], 1..=8) && input.rows[i][62] == 0.)
                    .count();
                let partial = if prefix > 0 {
                    f32::from_bits(a[13 + prefix])
                } else {
                    0.
                };
                if !partial.is_finite() {
                    return Err("nonfinite prefix score".into());
                }
                let line = Line {
                    ids,
                    key: a[2] - 1,
                    total,
                    prefix,
                    partial,
                };
                if i >= width {
                    saved.push((line, a[1]));
                } else {
                    lines.push(line);
                }
                if !active && !cfg.rerank && !cfg.reference && cfg.panel.is_none() {
                    break;
                }
            }
            if lines.is_empty() {
                return Err("missing GPU plan".into());
            }
            if cfg.reveal_budget > 0 {
                self.reveals
                    .merge(input, &mut lines, saved, cfg.reveal_budget, width);
            }
            batch.push(lines);
        }
        Ok(batch)
    }
}
