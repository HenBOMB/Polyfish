//! MPSGraph inference path for PolyZeroNet (behind the `metal-eval` feature).
//!
//! libtorch's MPS backend funnels every op through one serial C++
//! `dispatch_queue`, so two eval-server shards on `tch-eval` HALVE
//! throughput instead of doubling it (measured: 156.6 moves/s @ 1 shard vs
//! 83.3 moves/s @ 2 shards). This module bypasses libtorch for inference
//! entirely by composing the forward pass directly as an `MPSGraph` — the
//! same tuned, MLIR-fused graph executor libtorch-MPS itself lowers onto —
//! driven straight from Rust so we own the command queue instead of going
//! through libtorch's serial dispatch.
//!
//! This is a byte-for-byte op mirror of `tch_network.rs`'s
//! `TchPolyZeroNet::forward_batch` (same op order, same `nn.MultiheadAttention`
//! semantics), so weights stay compatible with `model.safetensors`.
//!
//! `forward_batch` compiles the graph once per distinct batch size and
//! caches the resulting `Executable`, replaying it on every subsequent call
//! at that batch size (see [`MetalPolyZeroNet::build_and_compile`]). A
//! single graph can't cover every batch size here: this crate's `reshape`
//! takes a literal `&[usize]` target shape with no `-1`/inferred-dim
//! sentinel, and the batch size is baked into several reshapes (token
//! flattening, attention head splitting, etc.), so each batch size needs
//! its own compiled `Executable`. Because the cache never evicts, a compile
//! is a one-time cost per distinct size per worker: measured 69 distinct
//! sizes (smeared 5–61, not clustered) at ~1.5s total warmup across 4
//! workers, then 100% hits. See `expert_boost_throughput.md` (recompile
//! investigation) for why bucketing/padding those sizes is net-negative.

use crate::ai::features::{RawFeatures, MAP_SIZE, NUM_CHANNELS};
use crate::ai::mapper::NUM_MOVE_OPTIONS;
use crate::ai::network::{RawPolicyOutput, NUM_ACTION_TYPES};
use apple_metal::{CommandBuffer, CommandQueue, MetalBuffer, MetalDevice};
use apple_mpsgraph::{
    data_type, padding_style, tensor_named_data_layout, Convolution2DDescriptor,
    Convolution2DDescriptorInfo, Executable, ExecutableExecutionDescriptor, FeedDescription,
    Graph, Tensor, TensorData, UnaryArithmeticOp,
};
use safetensors::tensor::{Dtype, SafeTensors};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Instant;

const FILTERS: usize = 64;
const NHEAD: usize = 4;
const HEAD_DIM: usize = FILTERS / NHEAD; // 16
const PLAYER_DIM: usize = 16;
const SPATIAL: usize = MAP_SIZE * MAP_SIZE; // 121
const GN_EPS: f64 = 1e-5;
const LN_EPS: f64 = 1e-5;
const NUM_RES_BLOCKS: usize = 6;
const GN_GROUPS: usize = 8;

// Output head widths (rows are [win 1, action 11, source 121, target 121, option 192]).
const ACTION_DIM: usize = 11;
const OPTION_DIM: usize = 192;
// EXP_ELO_061: macro-mcts root prior widths (both optional, gated by has_macro_policy).
const MACRO_STANCE_DIM: usize = 4;
const MACRO_ORDER_DIM: usize = 3 * SPATIAL;

/// Smallest pooled-buffer capacity, in rows. Capacities are
/// `batch.next_power_of_two().max(MIN_POOL_ROWS)`, so a worker ends up with a
/// handful of size classes instead of one set per distinct batch size.
const MIN_POOL_ROWS: usize = 64;

/// Decode an IEEE 754 binary16 (half-precision) bit pattern to f32. Standard
/// bit-manipulation conversion (e.g. Fabian Giesen's `half_to_float`); no
/// external `half` crate dependency needed for this one-shot load-time use.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from(bits >> 10) & 0x1f;
    let mut mantissa = u32::from(bits) & 0x3ff;

    let bits32 = if exp == 0 {
        if mantissa == 0 {
            sign
        } else {
            // Subnormal half -> normalize into a single-precision exponent.
            let mut out_exp: i32 = 127 - 15 + 1;
            while mantissa & 0x400 == 0 {
                mantissa <<= 1;
                out_exp -= 1;
            }
            mantissa &= 0x3ff;
            sign | ((out_exp as u32) << 23) | (mantissa << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mantissa << 13) // Inf (mantissa=0) or NaN
    } else {
        let out_exp = exp + (127 - 15);
        sign | (out_exp << 23) | (mantissa << 13)
    };

    f32::from_bits(bits32)
}

#[cfg(test)]
mod tests {
    use super::f16_to_f32;

    /// The async submit/wait/readback path must produce byte-identical
    /// outputs to the synchronous `forward_batch` — including with two
    /// forwards in flight on the same queue, which is exactly the depth-2
    /// pipeline shape the eval workers run. Uses the same compiled
    /// executable for both paths, so any divergence is an execution-path
    /// bug (e.g. the completion barrier not actually covering the forward).
    #[test]
    fn async_submit_matches_sync_forward() {
        let path = "model.safetensors";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipping async parity test: {path} not present");
            return;
        }
        // Also skips BN-era checkpoints rejected by the GroupNorm guard —
        // this test is about async-vs-sync execution parity, not model compat.
        let net = match super::MetalPolyZeroNet::load(path) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("skipping async parity test: {e}");
                return;
            }
        };

        // xorshift-based deterministic pseudo-random features in [0, 1).
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };

        // Three rounds so later rounds run through *recycled* pool buffers —
        // catches stale-data / aliasing bugs, not just first-use correctness.
        for round in 0..3 {
            for &batch in &[1_usize, 3, 24, 57] {
                let spatial: Vec<f32> = (0..batch * super::NUM_CHANNELS * super::SPATIAL)
                    .map(|_| next())
                    .collect();
                let player: Vec<f32> = (0..batch * super::PLAYER_DIM).map(|_| next()).collect();
                let feats: Vec<crate::ai::features::RawFeatures> = (0..batch)
                    .map(|i| crate::ai::features::RawFeatures {
                        spatial: spatial[i * super::NUM_CHANNELS * super::SPATIAL
                            ..(i + 1) * super::NUM_CHANNELS * super::SPATIAL]
                            .to_vec(),
                        player: player[i * super::PLAYER_DIM..(i + 1) * super::PLAYER_DIM]
                            .to_vec(),
                    })
                    .collect();

                let (sync_v, sync_p) = net.forward_batch(&spatial, &player, batch);

                // Two in flight at once (the depth-2 pipeline shape), via the
                // two entry points the production paths use.
                let f1 = net.submit_batch(&spatial, &player, batch);
                let f2 = net.submit_features(&feats);
                f1.wait();
                let (v1, p1) = f1.readback();
                f2.wait();
                let (v2, p2) = f2.readback();

                assert_eq!(sync_v, v1, "round {round} batch {batch}: submit_batch differs");
                assert_eq!(sync_v, v2, "round {round} batch {batch}: submit_features differs");
                for i in 0..batch {
                    assert_eq!(sync_p[i].action_type, p1[i].action_type);
                    assert_eq!(sync_p[i].source_spatial, p1[i].source_spatial);
                    assert_eq!(sync_p[i].target_spatial, p1[i].target_spatial);
                    assert_eq!(sync_p[i].move_option, p1[i].move_option);
                    assert_eq!(p1[i].action_type, p2[i].action_type);
                    assert_eq!(p1[i].source_spatial, p2[i].source_spatial);
                    assert_eq!(p1[i].target_spatial, p2[i].target_spatial);
                    assert_eq!(p1[i].move_option, p2[i].move_option);
                }
            }
        }
    }

    #[test]
    fn f16_to_f32_known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0x3555), 0.33325195);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    /// v9: the fog head must agree across the three backends that can produce
    /// it. Mirroring a head is only useful if the mirror is faithful — a
    /// silent divergence here would feed the risk term a different signal in
    /// self-play (Metal/tch) than the one train.py supervised.
    #[test]
    fn fog_head_agrees_across_backends() {
        let path = "model.safetensors";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        let batch = 2usize;
        let spatial: Vec<f32> = (0..batch * super::NUM_CHANNELS * super::SPATIAL)
            .map(|_| next())
            .collect();
        let player: Vec<f32> = (0..batch * super::PLAYER_DIM).map(|_| next()).collect();

        let metal = match super::MetalPolyZeroNet::load(path) {
            Ok(n) => n,
            Err(_) => return,
        };
        let (_, metal_rows) = metal.forward_batch(&spatial, &player, batch);
        let Some(metal_fog) = metal_rows[0].fog.clone() else {
            panic!("live model carries aux_fog; the Metal graph must emit it");
        };
        assert_eq!(metal_fog.len(), super::SPATIAL);
        assert!(metal_fog.iter().all(|p| (0.0..=1.0).contains(p)));

        // candle reference on CPU
        use candle_core::{DType, Device, Tensor as CTensor};
        let vb = unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(
                &[std::path::Path::new(path)],
                DType::F32,
                &Device::Cpu,
            )
        };
        let Ok(vb) = vb else { return };
        let Ok(cnet) = crate::ai::network::PolyZeroNet::new(vb) else { return };
        let cmap = CTensor::from_vec(
            spatial.clone(),
            (batch, super::NUM_CHANNELS, super::MAP_SIZE, super::MAP_SIZE),
            &Device::Cpu,
        )
        .unwrap();
        let cplayer =
            CTensor::from_vec(player.clone(), (batch, super::PLAYER_DIM), &Device::Cpu).unwrap();
        let (_, cval) = cnet.forward(&cmap, &cplayer).unwrap();
        let cfog = cval.fog_probs.expect("candle must emit fog");
        let cfog0 = cfog.get(0).unwrap().to_vec1::<f32>().unwrap();

        let max_d = metal_fog
            .iter()
            .zip(cfog0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_d < 2e-3,
            "Metal and candle fog disagree by {max_d} (first few: metal {:?} candle {:?})",
            &metal_fog[..4],
            &cfog0[..4]
        );
    }

    /// EXP_ELO_061: same discipline as `fog_head_agrees_across_backends`,
    /// for the macro policy head. Uses `checkpoints/macro_policy_head_ref.
    /// safetensors` (gitignored like every other checkpoint fixture — see
    /// `ai::network::macro_policy_head_tests` for how to regenerate it) since
    /// no checkpoint that reaches `model.safetensors` carries this head yet.
    /// That fixture also happens to carry aux_fog (a full Python
    /// PolyZeroNet's state_dict, saved whole), so this run exercises the
    /// "both optional heads present" positional-index case in
    /// `slice_outputs` for free — not just "macro alone".
    #[test]
    fn macro_policy_head_agrees_across_backends() {
        let path = "checkpoints/macro_policy_head_ref.safetensors";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        let batch = 2usize;
        let spatial: Vec<f32> = (0..batch * super::NUM_CHANNELS * super::SPATIAL)
            .map(|_| next())
            .collect();
        let player: Vec<f32> = (0..batch * super::PLAYER_DIM).map(|_| next()).collect();

        let metal = match super::MetalPolyZeroNet::load(path) {
            Ok(n) => n,
            Err(_) => return,
        };
        let (_, metal_rows) = metal.forward_batch(&spatial, &player, batch);
        let Some(metal_stance) = metal_rows[0].macro_stance.clone() else {
            panic!("fixture carries pi_macro_stance; the Metal graph must emit it");
        };
        let Some(metal_order) = metal_rows[0].macro_order.clone() else {
            panic!("fixture carries pi_macro_order; the Metal graph must emit it");
        };
        assert_eq!(metal_stance.len(), super::MACRO_STANCE_DIM);
        assert_eq!(metal_order.len(), super::MACRO_ORDER_DIM);
        let stance_sum: f32 = metal_stance.iter().sum();
        assert!((stance_sum - 1.0).abs() < 1e-4, "stance softmax must sum to 1, got {stance_sum}");
        assert!(metal_order.iter().all(|p| (0.0..=1.0).contains(p)));
        // Also confirm fog (this fixture's other optional head) still reads
        // sane — the real regression this test guards against is the two
        // optional heads' positional indices colliding.
        assert!(metal_rows[0].fog.is_some(), "fixture also carries aux_fog");

        use candle_core::{DType, Device, Tensor as CTensor};
        let vb = unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(
                &[std::path::Path::new(path)],
                DType::F32,
                &Device::Cpu,
            )
        };
        let Ok(vb) = vb else { return };
        let Ok(cnet) = crate::ai::network::PolyZeroNet::new(vb) else { return };
        let cmap = CTensor::from_vec(
            spatial.clone(),
            (batch, super::NUM_CHANNELS, super::MAP_SIZE, super::MAP_SIZE),
            &Device::Cpu,
        )
        .unwrap();
        let cplayer =
            CTensor::from_vec(player.clone(), (batch, super::PLAYER_DIM), &Device::Cpu).unwrap();
        let (_, cval) = cnet.forward(&cmap, &cplayer).unwrap();
        let cstance = cval.macro_stance_probs.expect("candle must emit macro_stance");
        let corder = cval.macro_order_maps.expect("candle must emit macro_order");
        let cstance0 = cstance.get(0).unwrap().to_vec1::<f32>().unwrap();
        let corder0 = corder.get(0).unwrap().to_vec1::<f32>().unwrap();

        let stance_d = metal_stance
            .iter()
            .zip(cstance0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            stance_d < 2e-3,
            "Metal and candle macro_stance disagree by {stance_d} (metal {metal_stance:?} candle {cstance0:?})"
        );
        let order_d = metal_order
            .iter()
            .zip(corder0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            order_d < 2e-3,
            "Metal and candle macro_order disagree by {order_d} (first few: metal {:?} candle {:?})",
            &metal_order[..4],
            &corder0[..4]
        );
    }

    /// EXP_ELO_125 (piece 4): same discipline as
    /// `macro_policy_head_agrees_across_backends`, for the rollout-value
    /// head. Uses `checkpoints/rollout_value_head_ref.safetensors`
    /// (gitignored, generate once piece 4's own validation training
    /// produces a real checkpoint carrying `pi_rollout_value` -- until then
    /// this returns early, same as the fog/macro-policy tests did before
    /// their own fixtures existed).
    #[test]
    fn rollout_value_head_agrees_across_backends() {
        let path = "checkpoints/rollout_value_head_ref.safetensors";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        let batch = 2usize;
        let spatial: Vec<f32> = (0..batch * super::NUM_CHANNELS * super::SPATIAL)
            .map(|_| next())
            .collect();
        let player: Vec<f32> = (0..batch * super::PLAYER_DIM).map(|_| next()).collect();

        let metal = match super::MetalPolyZeroNet::load(path) {
            Ok(n) => n,
            Err(_) => return,
        };
        let (_, metal_rows) = metal.forward_batch(&spatial, &player, batch);
        let Some(metal_rv) = metal_rows[0].rollout_value else {
            panic!("fixture carries pi_rollout_value; the Metal graph must emit it");
        };
        assert!((-1.0..=1.0).contains(&metal_rv), "rollout_value must be tanh-bounded, got {metal_rv}");

        use candle_core::{DType, Device, Tensor as CTensor};
        let vb = unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(
                &[std::path::Path::new(path)],
                DType::F32,
                &Device::Cpu,
            )
        };
        let Ok(vb) = vb else { return };
        let Ok(cnet) = crate::ai::network::PolyZeroNet::new(vb) else { return };
        let cmap = CTensor::from_vec(
            spatial.clone(),
            (batch, super::NUM_CHANNELS, super::MAP_SIZE, super::MAP_SIZE),
            &Device::Cpu,
        )
        .unwrap();
        let cplayer =
            CTensor::from_vec(player.clone(), (batch, super::PLAYER_DIM), &Device::Cpu).unwrap();
        let (_, cval) = cnet.forward(&cmap, &cplayer).unwrap();
        let crv = cval.rollout_value.expect("candle must emit rollout_value");
        let crv0 = crv.get(0).unwrap().to_vec1::<f32>().unwrap()[0];

        let d = (metal_rv - crv0).abs();
        assert!(d < 2e-3, "Metal and candle rollout_value disagree by {d} (metal {metal_rv} candle {crv0})");
    }

}

/// PolyZeroNet inference via a hand-composed MPSGraph. Holds the raw weight
/// bytes (loaded once from `model.safetensors`), the Metal device + a single
/// reused `CommandQueue`, and a cache of compiled `Executable`s keyed by
/// batch size (see module docs). Not `Send`/`Sync`-safe to *use*
/// concurrently, same invariant as the tch and candle nets: lives on a
/// single eval-server thread (the `RefCell` cache assumes single-threaded
/// access).
pub struct MetalPolyZeroNet {
    weights: HashMap<String, (Vec<usize>, Vec<f32>)>,
    /// v9: whether this checkpoint carries the mirrored `aux_fog` head. Fixed
    /// at load, so the compiled graph shape is stable across batch sizes.
    has_fog: bool,
    /// EXP_ELO_061: whether this checkpoint carries the mirrored macro
    /// policy head (both pi_macro_stance and pi_macro_order always land
    /// together — one flag, not two, matching how they're always
    /// trained/saved as a pair).
    has_macro_policy: bool,
    /// EXP_ELO_125 (piece 4): whether this checkpoint carries the mirrored
    /// rollout-value head. Same fixed-at-load rationale as `has_macro_policy`.
    has_rollout_value: bool,
    device: MetalDevice,
    queue: CommandQueue,
    /// Shared descriptor for async submission (`waitUntilCompleted = false`);
    /// completion is signaled per-forward by a queue-order barrier instead
    /// (see [`InFlightForward`]).
    async_desc: ExecutableExecutionDescriptor,
    /// Compiled forward graphs, one per batch size seen so far. Built
    /// lazily on first use of a given size, then replayed.
    executables: RefCell<HashMap<usize, Executable>>,
    /// Free device-buffer sets, reused across forwards. Per-forward MTLBuffer
    /// allocation measured ~1ms/forward — the dominant eval-thread CPU cost
    /// (`prep_s` in EVAL_SERVER_STATS_AGG) before pooling.
    pool: Rc<RefCell<Vec<BufferSet>>>,
    /// Diagnostic counters (single-threaded, per-net): how many distinct-size
    /// graph compiles this net has paid, and their cumulative wall time. Used
    /// to measure whether executable recompiles are a real per-process cost.
    compile_count: Cell<u64>,
    compile_us: Cell<u64>,
}

impl MetalPolyZeroNet {
    /// Load `model.safetensors` (a PyTorch state_dict) into host memory.
    ///
    /// The checkpoint stores every tensor as F16 (`model.half()` at save
    /// time; even `num_batches_tracked`, which is unused here). Decode to
    /// f32 on load — mirrors `TchPolyZeroNet::load`'s
    /// `.to_kind(Kind::Float)`, just done on the CPU host side instead of by
    /// libtorch.
    pub fn load(path: &str) -> anyhow::Result<Self> {
        if !std::path::Path::new(path).exists() {
            anyhow::bail!("Model file {path} not found (run init_model.py first)");
        }
        let bytes = std::fs::read(path)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let mut weights = HashMap::with_capacity(tensors.len());
        for (name, view) in tensors.tensors() {
            let shape = view.shape().to_vec();
            let data = view.data();
            let floats: Vec<f32> = match view.dtype() {
                Dtype::F32 => {
                    anyhow::ensure!(
                        data.len() % 4 == 0,
                        "weight {name} byte length {} not a multiple of 4",
                        data.len()
                    );
                    data.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                }
                Dtype::F16 => {
                    anyhow::ensure!(
                        data.len() % 2 == 0,
                        "weight {name} byte length {} not a multiple of 2",
                        data.len()
                    );
                    data.chunks_exact(2)
                        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect()
                }
                // Non-float tensors (e.g. BatchNorm's I64 `num_batches_tracked`,
                // which train.py sometimes writes as I64 instead of F16) are
                // training bookkeeping, never used in the forward pass — skip
                // them. If a *needed* weight were somehow non-float, `get()`
                // panics loudly at graph-build time, so this can't mask a
                // real mismatch.
                _ => continue,
            };
            weights.insert(name, (shape, floats));
        }
        if weights.contains_key("bn1.running_mean") {
            anyhow::bail!(
                "model file is a BatchNorm-era checkpoint (has bn1.running_mean); \
                 this build uses GroupNorm — regenerate the model (init_model.py + retrain)"
            );
        }
        // The output buffers are sized from ACTION_DIM, so a narrower stored
        // head would silently misalign every readback.
        let action_rows = weights
            .get("pi_action.weight")
            .and_then(|(shape, _)| shape.first().copied())
            .ok_or_else(|| anyhow::anyhow!("model file has no usable pi_action.weight"))?;
        anyhow::ensure!(
            action_rows == ACTION_DIM,
            "checkpoint pi_action head is {action_rows} wide, expected {ACTION_DIM} \
             (load it once through train.py to migrate the head)"
        );
        let device = MetalDevice::system_default()
            .ok_or_else(|| anyhow::anyhow!("no Metal device available"))?;
        let queue = device
            .new_command_queue()
            .ok_or_else(|| anyhow::anyhow!("failed to create Metal command queue"))?;
        let async_desc = ExecutableExecutionDescriptor::new()
            .ok_or_else(|| anyhow::anyhow!("failed to create execution descriptor"))?;
        async_desc
            .set_wait_until_completed(false)
            .map_err(|e| anyhow::anyhow!("failed to configure async descriptor: {e:?}"))?;
        Ok(Self {
            has_fog: weights.contains_key("aux_fog.weight"),
            has_macro_policy: weights.contains_key("pi_macro_stance.weight"),
            has_rollout_value: weights.contains_key("pi_rollout_value.weight"),
            weights,
            device,
            queue,
            async_desc,
            executables: RefCell::new(HashMap::new()),
            pool: Rc::new(RefCell::new(Vec::new())),
            compile_count: Cell::new(0),
            compile_us: Cell::new(0),
        })
    }

    fn get(&self, name: &str) -> &(Vec<usize>, Vec<f32>) {
        self.weights
            .get(name)
            .unwrap_or_else(|| panic!("BUG: missing weight {name} in model.safetensors"))
    }

    /// Create a graph constant with the tensor's natural (stored) shape.
    fn const_natural(&self, graph: &Graph, name: &str) -> Tensor {
        let (shape, data) = self.get(name);
        graph
            .constant_f32_slice(data, shape)
            .unwrap_or_else(|| panic!("failed to create constant {name}"))
    }

    /// Create a graph constant reshaped to `shape` (must have the same
    /// element count as the tensor's natural stored shape).
    fn const_shape(&self, graph: &Graph, name: &str, shape: &[usize]) -> Tensor {
        let (_, data) = self.get(name);
        graph
            .constant_f32_slice(data, shape)
            .unwrap_or_else(|| panic!("failed to create constant {name} with shape {shape:?}"))
    }

    /// PyTorch `nn.Linear`: `y = x @ W^T + b`, W is `[out, in]`. Broadcasts
    /// over any leading batch dims of `x`.
    fn linear(&self, graph: &Graph, x: &Tensor, prefix: &str) -> Tensor {
        let (wshape, _) = self.get(&format!("{prefix}.weight"));
        let out_dim = wshape[0];
        let w = self.const_natural(graph, &format!("{prefix}.weight"));
        let wt = graph
            .transpose(&w, &[1, 0], None)
            .expect("linear: transpose weight");
        let b = self.const_shape(graph, &format!("{prefix}.bias"), &[out_dim]);
        let mm = graph
            .matrix_multiplication(x, &wt, None)
            .expect("linear: matmul");
        graph.addition(&mm, &b, None).expect("linear: bias add")
    }

    fn conv2d(&self, graph: &Graph, x: &Tensor, prefix: &str, padding: usize) -> Tensor {
        let w = self.const_natural(graph, &format!("{prefix}.weight")); // [out, in, kh, kw]
        let (bshape, _) = self.get(&format!("{prefix}.bias"));
        let c = bshape[0];
        let b = self.const_shape(graph, &format!("{prefix}.bias"), &[1, c, 1, 1]);
        let descriptor = Convolution2DDescriptor::new(Convolution2DDescriptorInfo {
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
        .expect("conv2d: descriptor");
        let conv = graph
            .convolution2d(x, &w, &descriptor, None)
            .expect("conv2d: op");
        graph.addition(&conv, &b, None).expect("conv2d: bias add")
    }

    /// GroupNorm on a [B, C, H, W] tensor (mirror of train.py's
    /// `nn.GroupNorm(GN_GROUPS, C)`): reshape to [B, G, (C/G)*H*W], normalize
    /// each group by its own mean/variance (runtime reductions, same pattern
    /// as the cross-attention LayerNorm), reshape back, per-channel affine.
    /// Identical function in train and eval — no running stats.
    fn group_norm(&self, graph: &Graph, x: &Tensor, prefix: &str, batch: usize) -> Tensor {
        let (wshape, _) = self.get(&format!("{prefix}.weight"));
        let c = wshape[0];
        let group_elems = (c / GN_GROUPS) * SPATIAL;

        let xg = graph
            .reshape(x, &[batch, GN_GROUPS, group_elems], None)
            .expect("gn: reshape to groups");
        let mean = graph.mean(&xg, &[2], None).expect("gn: mean");
        let diff = graph.subtraction(&xg, &mean, None).expect("gn: diff");
        let sq = graph.multiplication(&diff, &diff, None).expect("gn: sq");
        let var = graph.mean(&sq, &[2], None).expect("gn: var");
        let eps = graph
            .constant_scalar(GN_EPS, data_type::FLOAT32)
            .expect("gn: eps constant");
        let var_eps = graph.addition(&var, &eps, None).expect("gn: var+eps");
        let std = graph
            .unary_arithmetic(UnaryArithmeticOp::SquareRoot, &var_eps, None)
            .expect("gn: sqrt");
        let normed = graph.division(&diff, &std, None).expect("gn: normed");
        let back = graph
            .reshape(&normed, &[batch, c, MAP_SIZE, MAP_SIZE], None)
            .expect("gn: reshape back");

        let gamma = self.const_shape(graph, &format!("{prefix}.weight"), &[1, c, 1, 1]);
        let beta = self.const_shape(graph, &format!("{prefix}.bias"), &[1, c, 1, 1]);
        let scaled = graph
            .multiplication(&back, &gamma, None)
            .expect("gn: *gamma");
        graph.addition(&scaled, &beta, None).expect("gn: +beta")
    }

    fn res_block(&self, graph: &Graph, x: &Tensor, i: usize, batch: usize) -> Tensor {
        let p = format!("res_blocks.{i}");
        let out = self.conv2d(graph, x, &format!("{p}.c1"), 1);
        let out_gn = self.group_norm(graph, &out, &format!("{p}.gn1"), batch);
        let out = graph.relu(&out_gn, None).expect("res_block: relu1");
        let out = self.conv2d(graph, &out, &format!("{p}.c2"), 1);
        let out = self.group_norm(graph, &out, &format!("{p}.gn2"), batch);
        let summed = graph.addition(&out, x, None).expect("res_block: residual add");
        graph.relu(&summed, None).expect("res_block: relu2")
    }

    /// Mirrors `tch_network.rs::cross_attention`: `nn.MultiheadAttention`
    /// (batch_first=True) — q attends to kv, then `LayerNorm(q + attn_out)`.
    /// `q`: [B, Lq, D], `kv`: [B, Lkv, D].
    fn cross_attention(
        &self,
        graph: &Graph,
        q: &Tensor,
        kv: &Tensor,
        b: usize,
        lq: usize,
        lkv: usize,
    ) -> Tensor {
        // nn.MultiheadAttention packs [Wq; Wk; Wv] into in_proj_weight [3D, D].
        let in_w = self.const_natural(graph, "cross_attention.attn.in_proj_weight");
        let in_b = self.const_natural(graph, "cross_attention.attn.in_proj_bias");
        let f = FILTERS as isize;

        let wq = graph.slice(&in_w, 0, 0, f, None).expect("attn: slice wq");
        let wk = graph.slice(&in_w, 0, f, f, None).expect("attn: slice wk");
        let wv = graph.slice(&in_w, 0, 2 * f, f, None).expect("attn: slice wv");
        let bq = graph.slice(&in_b, 0, 0, f, None).expect("attn: slice bq");
        let bk = graph.slice(&in_b, 0, f, f, None).expect("attn: slice bk");
        let bv = graph.slice(&in_b, 0, 2 * f, f, None).expect("attn: slice bv");

        let wqt = graph.transpose(&wq, &[1, 0], None).expect("attn: wq^T");
        let wkt = graph.transpose(&wk, &[1, 0], None).expect("attn: wk^T");
        let wvt = graph.transpose(&wv, &[1, 0], None).expect("attn: wv^T");

        let qp = {
            let mm = graph.matrix_multiplication(q, &wqt, None).expect("attn: q proj mm");
            graph.addition(&mm, &bq, None).expect("attn: q proj +b")
        };
        let kp = {
            let mm = graph.matrix_multiplication(kv, &wkt, None).expect("attn: k proj mm");
            graph.addition(&mm, &bk, None).expect("attn: k proj +b")
        };
        let vp = {
            let mm = graph.matrix_multiplication(kv, &wvt, None).expect("attn: v proj mm");
            graph.addition(&mm, &bv, None).expect("attn: v proj +b")
        };

        // [B, L, D] -> [B, nhead, L, head_dim]
        let to_heads = |t: &Tensor, l: usize| -> Tensor {
            let r = graph
                .reshape(t, &[b, l, NHEAD, HEAD_DIM], None)
                .expect("attn: reshape to heads");
            graph
                .transpose(&r, &[0, 2, 1, 3], None)
                .expect("attn: transpose to heads")
        };
        let qh = to_heads(&qp, lq);
        let kh = to_heads(&kp, lkv);
        let vh = to_heads(&vp, lkv);

        let kht = graph
            .transpose(&kh, &[0, 1, 3, 2], None)
            .expect("attn: k^T");
        let scale = 1.0_f64 / (HEAD_DIM as f64).sqrt();
        let scale_t = graph
            .constant_scalar(scale, data_type::FLOAT32)
            .expect("attn: scale constant");
        let raw_scores = graph
            .matrix_multiplication(&qh, &kht, None)
            .expect("attn: qk^T");
        let scores = graph
            .multiplication(&raw_scores, &scale_t, None)
            .expect("attn: scale scores");
        let attn = graph.softmax(&scores, -1, None).expect("attn: softmax");
        let ctx = graph
            .matrix_multiplication(&attn, &vh, None)
            .expect("attn: attn@v"); // [B, nhead, Lq, head_dim]

        // merge heads -> [B, Lq, D]
        let ctx = graph
            .transpose(&ctx, &[0, 2, 1, 3], None)
            .expect("attn: merge heads transpose");
        let ctx = graph
            .reshape(&ctx, &[b, lq, FILTERS], None)
            .expect("attn: merge heads reshape");
        let attn_out = self.linear(graph, &ctx, "cross_attention.attn.out_proj");

        // CrossAttention: LayerNorm(q + attn_out), eps=1e-5, over last axis D.
        let summed = graph.addition(q, &attn_out, None).expect("attn: q+attn_out");

        let mean = graph
            .mean(&summed, &[2], None)
            .expect("attn: layernorm mean");
        let diff = graph
            .subtraction(&summed, &mean, None)
            .expect("attn: layernorm diff");
        let sq = graph
            .multiplication(&diff, &diff, None)
            .expect("attn: layernorm sq");
        let var = graph.mean(&sq, &[2], None).expect("attn: layernorm var");
        let eps = graph
            .constant_scalar(LN_EPS, data_type::FLOAT32)
            .expect("attn: layernorm eps");
        let var_eps = graph.addition(&var, &eps, None).expect("attn: var+eps");
        let std = graph
            .unary_arithmetic(UnaryArithmeticOp::SquareRoot, &var_eps, None)
            .expect("attn: layernorm sqrt");
        let normed = graph
            .division(&diff, &std, None)
            .expect("attn: layernorm normed");

        let gamma = self.const_shape(graph, "cross_attention.norm.weight", &[1, 1, FILTERS]);
        let beta = self.const_shape(graph, "cross_attention.norm.bias", &[1, 1, FILTERS]);
        let scaled = graph
            .multiplication(&normed, &gamma, None)
            .expect("attn: layernorm *gamma");
        graph
            .addition(&scaled, &beta, None)
            .expect("attn: layernorm +beta")
    }

    /// Create an input `TensorData` on this net's device. Public only so
    /// benchmarks (`examples/metal_bench.rs`) can measure the upload phase
    /// in isolation; not part of the inference API.
    pub fn make_tensor_data(&self, data: &[f32], shape: &[usize]) -> TensorData {
        TensorData::from_f32_slice(&self.device, data, shape)
            .expect("make_tensor_data: TensorData::from_f32_slice")
    }

    /// Trace the full forward pass for a fixed `batch` size and compile it to
    /// an `Executable`. Called once per distinct batch size (see module
    /// docs); the `Graph` and its intermediate `Tensor`s are dropped after
    /// `compile` returns — the compiled `Executable` is a self-contained
    /// artifact and doesn't need the tracing graph to stay alive.
    fn build_and_compile(&self, batch: usize) -> Executable {
        let b = batch;
        let h = MAP_SIZE;
        let w = MAP_SIZE;
        // Time the whole build: graph tracing (op construction) + compile. Both
        // are paid once per distinct batch size and are what a prewarm/bucketing
        // change would eliminate — `compile()` alone understates the warmup cost.
        let started = Instant::now();
        let graph = Graph::new().expect("mpsgraph: Graph::new");

        let spatial_ph = graph
            .placeholder(Some(&[b, NUM_CHANNELS, h, w]), data_type::FLOAT32, Some("spatial"))
            .expect("mpsgraph: spatial placeholder");
        let player_ph = graph
            .placeholder(Some(&[b, PLAYER_DIM]), data_type::FLOAT32, Some("player"))
            .expect("mpsgraph: player placeholder");

        // 1. Spatial backbone
        let mut x = self.conv2d(&graph, &spatial_ph, "conv1", 1);
        let x_gn = self.group_norm(&graph, &x, "gn1", b);
        x = graph.relu(&x_gn, None).expect("forward: relu gn1");
        for i in 0..NUM_RES_BLOCKS {
            x = self.res_block(&graph, &x, i, b);
        }

        // 2. Cross-attention inputs
        // spatial tokens: [B, D, H, W] -> [B, D, H*W] -> [B, H*W, D]
        let spatial_dhw = graph
            .reshape(&x, &[b, FILTERS, h * w], None)
            .expect("forward: reshape spatial tokens");
        let spatial_tokens = graph
            .transpose(&spatial_dhw, &[0, 2, 1], None)
            .expect("forward: transpose spatial tokens");

        // player tokens: player[B,PLAYER_DIM,1] * embeddings[1,PLAYER_DIM,D] -> [B,PLAYER_DIM,D]
        let emb = self.const_shape(
            &graph,
            "player_feature_embeddings",
            &[1, PLAYER_DIM, FILTERS],
        );
        let pos_emb = self.const_shape(
            &graph,
            "player_pos_embeddings",
            &[1, PLAYER_DIM, FILTERS],
        );
        let player_r = graph
            .reshape(&player_ph, &[b, PLAYER_DIM, 1], None)
            .expect("forward: reshape player");
        let player_tokens_mul = graph
            .multiplication(&player_r, &emb, None)
            .expect("forward: player * embeddings");
        let player_tokens_raw = graph
            .addition(&player_tokens_mul, &pos_emb, None)
            .expect("forward: add pos embeddings");
        let player_tokens_lin = self.linear(&graph, &player_tokens_raw, "player_fc");
        let player_tokens = graph
            .relu(&player_tokens_lin, None)
            .expect("forward: relu player_fc");

        // 3. Cross-attention, back to [B, D, H, W]
        let attended = self.cross_attention(&graph, &spatial_tokens, &player_tokens, b, h * w, PLAYER_DIM);
        let attended_dhw = graph
            .transpose(&attended, &[0, 2, 1], None)
            .expect("forward: transpose attended");
        let x2 = graph
            .reshape(&attended_dhw, &[b, FILTERS, h, w], None)
            .expect("forward: reshape attended to spatial");

        // Policy heads (linear 1-channel pool: no norm, no activation — see train.py)
        let p_pooled_conv = self.conv2d(&graph, &x2, "p_pool_conv", 0);
        let (p_pool_w_shape, _) = self.get("p_pool_conv.weight");
        let cp = p_pool_w_shape[0];
        let p_pooled = graph
            .reshape(&p_pooled_conv, &[b, cp * h * w], None)
            .expect("forward: flatten p_pooled");
        let p_latent_lin = self.linear(&graph, &p_pooled, "p_fc_shared");
        let p_latent = graph.relu(&p_latent_lin, None).expect("forward: relu p_fc_shared");
        let action_type = self.linear(&graph, &p_latent, "pi_action"); // [B, ACTION_DIM]
        let move_option = self.linear(&graph, &p_latent, "pi_option"); // [B, OPTION_DIM]

        let source_conv = self.conv2d(&graph, &x2, "pi_source", 0);
        let (source_w_shape, _) = self.get("pi_source.weight");
        let source_c = source_w_shape[0];
        let source_spatial = graph
            .reshape(&source_conv, &[b, source_c * h * w], None)
            .expect("forward: flatten pi_source"); // [B, 121]

        let target_conv = self.conv2d(&graph, &x2, "pi_target", 0);
        let (target_w_shape, _) = self.get("pi_target.weight");
        let target_c = target_w_shape[0];
        let target_spatial = graph
            .reshape(&target_conv, &[b, target_c * h * w], None)
            .expect("forward: flatten pi_target"); // [B, 121]

        // v9: mirrored aux head — per-tile enemy-under-fog LOGITS off the same
        // post-attention `x2` the policy spatial heads use. The bindings expose
        // no sigmoid op, so the squash happens on the CPU in `slice_outputs`;
        // every backend's `RawPolicyOutput.fog` is a probability.
        let fog_spatial = self.has_fog.then(|| {
            let fog_conv = self.conv2d(&graph, &x2, "aux_fog", 0);
            let (fog_w_shape, _) = self.get("aux_fog.weight");
            let fog_c = fog_w_shape[0];
            graph
                .reshape(&fog_conv, &[b, fog_c * h * w], None)
                .expect("forward: flatten aux_fog")
        });

        // Value head (linear 1-channel pool: no norm, no activation — see train.py)
        let v_pooled_conv = self.conv2d(&graph, &x2, "v_pool_conv", 0);
        let (v_pool_w_shape, _) = self.get("v_pool_conv.weight");
        let vp = v_pool_w_shape[0];
        let v_pooled = graph
            .reshape(&v_pooled_conv, &[b, vp * h * w], None)
            .expect("forward: flatten v_pooled");
        let v_latent_lin = self.linear(&graph, &v_pooled, "v_fc_shared");
        let v_latent = graph.relu(&v_latent_lin, None).expect("forward: relu v_fc_shared");
        let win_raw = self.linear(&graph, &v_latent, "v_win");
        let win = graph
            .unary_arithmetic(UnaryArithmeticOp::Tanh, &win_raw, None)
            .expect("forward: tanh win"); // [B, 1]

        // EXP_ELO_061: macro-mcts root prior. Stance off v_latent (same
        // trunk tensor as candle/train.py); order off x2 like aux_fog. The
        // bindings expose neither softmax nor sigmoid, so both activations
        // apply on the CPU in slice_outputs, same reasoning as fog.
        let macro_stance_raw = self
            .has_macro_policy
            .then(|| self.linear(&graph, &v_latent, "pi_macro_stance")); // [B, 4]
        let macro_order_spatial = self.has_macro_policy.then(|| {
            let order_conv = self.conv2d(&graph, &x2, "pi_macro_order", 0);
            let (order_w_shape, _) = self.get("pi_macro_order.weight");
            let order_c = order_w_shape[0];
            graph
                .reshape(&order_conv, &[b, order_c * h * w], None)
                .expect("forward: flatten pi_macro_order")
        });

        // EXP_ELO_125 (piece 4): cheap rollout-value estimator, off v_latent
        // like win. Tanh IS available in the Metal bindings (unlike
        // softmax/sigmoid), so this applies the activation in-graph, same as
        // `win`, rather than deferring to `slice_outputs`.
        let rollout_value_raw = self.has_rollout_value.then(|| {
            let lin = self.linear(&graph, &v_latent, "pi_rollout_value");
            graph
                .unary_arithmetic(UnaryArithmeticOp::Tanh, &lin, None)
                .expect("forward: tanh rollout_value")
        });

        // Compile for this fixed batch size. The `Executable` is
        // self-contained; `graph` and its intermediate `Tensor`s (including
        // the placeholders) are dropped when this function returns.
        let feed_descs = [
            FeedDescription {
                tensor: &spatial_ph,
                shape: &[b, NUM_CHANNELS, h, w],
                data_type: data_type::FLOAT32,
            },
            FeedDescription {
                tensor: &player_ph,
                shape: &[b, PLAYER_DIM],
                data_type: data_type::FLOAT32,
            },
        ];
        // Output order is a fixed convention shared by build_and_compile,
        // submit_set, and slice_outputs: win, action, source, target,
        // option, [fog], [macro_stance], [macro_order], [rollout_value] —
        // each optional slot present iff its has_X flag is true. The three
        // sites MUST check in this same order or the positional indices in
        // slice_outputs drift out of sync with what was actually compiled.
        let mut targets: Vec<&Tensor> =
            vec![&win, &action_type, &source_spatial, &target_spatial, &move_option];
        if let Some(f) = fog_spatial.as_ref() {
            targets.push(f);
        }
        if let Some(s) = macro_stance_raw.as_ref() {
            targets.push(s);
        }
        if let Some(o) = macro_order_spatial.as_ref() {
            targets.push(o);
        }
        if let Some(r) = rollout_value_raw.as_ref() {
            targets.push(r);
        }
        let executable = graph
            .compile(&self.device, &feed_descs, &targets)
            .expect("mpsgraph: graph.compile failed");
        let elapsed_us = started.elapsed().as_micros() as u64;
        self.compile_count.set(self.compile_count.get() + 1);
        self.compile_us.set(self.compile_us.get() + elapsed_us);
        executable
    }

    /// Cumulative graph builds paid by this net (one per distinct batch size).
    pub fn compiles(&self) -> u64 {
        self.compile_count.get()
    }

    /// Cumulative wall time (µs) this net spent tracing + compiling graphs.
    pub fn compile_us(&self) -> u64 {
        self.compile_us.get()
    }

    /// Forward a coalesced batch. `spatial_flat` is
    /// `batch * NUM_CHANNELS * MAP_SIZE * MAP_SIZE` row-major, `player_flat` is
    /// `batch * PLAYER_DIM`. Returns per-row `(value, policy)` as CPU floats.
    ///
    /// Compiles once per distinct `batch` size (cached in `self.executables`)
    /// and replays the compiled `Executable` on every call — see module docs.
    pub fn forward_batch(
        &self,
        spatial_flat: &[f32],
        player_flat: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<RawPolicyOutput>) {
        let h = MAP_SIZE;
        let w = MAP_SIZE;

        let spatial_data =
            TensorData::from_f32_slice(&self.device, spatial_flat, &[batch, NUM_CHANNELS, h, w])
                .expect("forward: spatial tensor data");
        let player_data = TensorData::from_f32_slice(&self.device, player_flat, &[batch, PLAYER_DIM])
            .expect("forward: player tensor data");

        let mut executables = self.executables.borrow_mut();
        let executable = executables
            .entry(batch)
            .or_insert_with(|| self.build_and_compile(batch));
        let results = executable
            .run(&self.queue, &[&spatial_data, &player_data])
            .expect("mpsgraph: executable.run failed");

        slice_outputs(&results, batch, self.has_fog, self.has_macro_policy, self.has_rollout_value)
    }

    /// Allocate a fresh buffer set sized for `capacity_rows` rows.
    fn new_set(&self, capacity_rows: usize) -> BufferSet {
        let f32_buf = |elems: usize| -> MetalBuffer {
            self.device
                .new_buffer(elems * 4, 0) // 0 = shared storage (unified memory)
                .expect("pool: MTLBuffer allocation failed")
        };
        BufferSet {
            capacity_rows,
            spatial: f32_buf(capacity_rows * NUM_CHANNELS * SPATIAL),
            player: f32_buf(capacity_rows * PLAYER_DIM),
            win: f32_buf(capacity_rows),
            action: f32_buf(capacity_rows * ACTION_DIM),
            source: f32_buf(capacity_rows * SPATIAL),
            target: f32_buf(capacity_rows * SPATIAL),
            option: f32_buf(capacity_rows * OPTION_DIM),
            fog: f32_buf(capacity_rows * SPATIAL),
            macro_stance: f32_buf(capacity_rows * MACRO_STANCE_DIM),
            macro_order: f32_buf(capacity_rows * MACRO_ORDER_DIM),
            rollout_value: f32_buf(capacity_rows),
        }
    }

    /// Take the smallest free set that fits `batch` rows, or allocate one.
    fn acquire_set(&self, batch: usize) -> BufferSet {
        let mut pool = self.pool.borrow_mut();
        let best = pool
            .iter()
            .enumerate()
            .filter(|(_, s)| s.capacity_rows >= batch)
            .min_by_key(|(_, s)| s.capacity_rows)
            .map(|(i, _)| i);
        match best {
            Some(i) => pool.swap_remove(i),
            None => self.new_set(batch.next_power_of_two().max(MIN_POOL_ROWS)),
        }
    }

    /// Wrap a filled buffer set in exact-shape `TensorData` views, async-run
    /// the executable for `batch`, and commit the completion barrier.
    fn submit_set(&self, set: BufferSet, batch: usize) -> InFlightForward {
        let td = |buf: &MetalBuffer, shape: &[usize]| -> TensorData {
            TensorData::from_buffer(buf, shape, data_type::FLOAT32)
                .expect("pool: TensorData::from_buffer failed")
        };
        let spatial_td = td(&set.spatial, &[batch, NUM_CHANNELS, MAP_SIZE, MAP_SIZE]);
        let player_td = td(&set.player, &[batch, PLAYER_DIM]);
        // The async entry point requires caller-allocated result buffers
        // (passing none reaches MPSGraph as an empty — not nil — results
        // array, which the framework rejects). Order matches the compile
        // targets: win, action, source, target, option. No zero-fill: the
        // executable overwrites every element of each output.
        let mut outputs = vec![
            td(&set.win, &[batch, 1]),
            td(&set.action, &[batch, ACTION_DIM]),
            td(&set.source, &[batch, SPATIAL]),
            td(&set.target, &[batch, SPATIAL]),
            td(&set.option, &[batch, OPTION_DIM]),
        ];
        if self.has_fog {
            outputs.push(td(&set.fog, &[batch, SPATIAL]));
        }
        if self.has_macro_policy {
            outputs.push(td(&set.macro_stance, &[batch, MACRO_STANCE_DIM]));
            outputs.push(td(&set.macro_order, &[batch, MACRO_ORDER_DIM]));
        }
        if self.has_rollout_value {
            outputs.push(td(&set.rollout_value, &[batch, 1]));
        }
        let output_refs: Vec<&TensorData> = outputs.iter().collect();

        let mut executables = self.executables.borrow_mut();
        let executable = executables
            .entry(batch)
            .or_insert_with(|| self.build_and_compile(batch));
        executable
            .run_async_with_descriptor(
                &self.queue,
                &[&spatial_td, &player_td],
                Some(&output_refs),
                Some(&self.async_desc),
            )
            .expect("mpsgraph: executable.run_async failed");

        let barrier = self
            .queue
            .new_command_buffer()
            .expect("submit: barrier command buffer");
        barrier.commit();

        InFlightForward {
            batch,
            set: Some(set),
            _inputs: (spatial_td, player_td),
            outputs,
            barrier,
            pool: Rc::clone(&self.pool),
            has_fog: self.has_fog,
            has_macro_policy: self.has_macro_policy,
            has_rollout_value: self.has_rollout_value,
        }
    }

    /// Submit a forward pass to the GPU without waiting for it. The returned
    /// [`InFlightForward`] must be completed with [`InFlightForward::wait`] +
    /// [`InFlightForward::readback`]; until then this thread is free to prep
    /// and submit the next batch (the GPU executes queue submissions in
    /// order, so per-forward completion is signaled by an empty barrier
    /// command buffer committed immediately after the async run — it can
    /// only complete once this forward has).
    pub fn submit_batch(
        &self,
        spatial_flat: &[f32],
        player_flat: &[f32],
        batch: usize,
    ) -> InFlightForward {
        let set = self.acquire_set(batch);
        write_f32(&set.spatial, spatial_flat);
        write_f32(&set.player, player_flat);
        self.submit_set(set, batch)
    }

    /// Like [`submit_batch`](Self::submit_batch), but copies each row's
    /// features straight into the pooled device buffer — no intermediate
    /// flattened `Vec` (unified memory makes the buffer CPU-writable).
    pub fn submit_features(&self, feats: &[RawFeatures]) -> InFlightForward {
        let batch = feats.len();
        let set = self.acquire_set(batch);
        let sp = set.spatial.contents().expect("pool: spatial contents") as *mut f32;
        let pl = set.player.contents().expect("pool: player contents") as *mut f32;
        let (mut so, mut po) = (0_usize, 0_usize);
        for f in feats {
            // SAFETY: the set was acquired free (no GPU work references it),
            // capacity_rows >= batch, and rows are packed contiguously.
            unsafe {
                std::ptr::copy_nonoverlapping(f.spatial.as_ptr(), sp.add(so), f.spatial.len());
                std::ptr::copy_nonoverlapping(f.player.as_ptr(), pl.add(po), f.player.len());
            }
            so += f.spatial.len();
            po += f.player.len();
        }
        self.submit_set(set, batch)
    }
}

/// One pooled set of device buffers, big enough for `capacity_rows` rows:
/// two inputs plus the five output heads. Acquired per forward, returned to
/// the pool on readback.
struct BufferSet {
    capacity_rows: usize,
    spatial: MetalBuffer,
    player: MetalBuffer,
    win: MetalBuffer,
    action: MetalBuffer,
    source: MetalBuffer,
    target: MetalBuffer,
    option: MetalBuffer,
    fog: MetalBuffer,
    macro_stance: MetalBuffer,
    macro_order: MetalBuffer,
    rollout_value: MetalBuffer,
}

/// Copy an f32 slice into a shared-storage Metal buffer.
fn write_f32(buf: &MetalBuffer, src: &[f32]) {
    // SAFETY: reinterpreting &[f32] as bytes for a memcpy.
    let bytes =
        unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), src.len() * 4) };
    let written = buf.write_bytes(bytes);
    debug_assert_eq!(written, bytes.len(), "pool: short write into Metal buffer");
}

/// A forward pass submitted via [`MetalPolyZeroNet::submit_batch`] /
/// [`MetalPolyZeroNet::submit_features`] whose GPU execution may still be
/// running. Owns its buffer set until [`readback`](Self::readback) returns
/// it to the net's pool (a dropped-unread forward simply frees its buffers).
/// Not `Send`: lives and dies on the submitting worker thread.
pub struct InFlightForward {
    batch: usize,
    set: Option<BufferSet>,
    _inputs: (TensorData, TensorData),
    outputs: Vec<TensorData>,
    barrier: CommandBuffer,
    pool: Rc<RefCell<Vec<BufferSet>>>,
    /// Captured at submit time (not read off `self.outputs`' length at
    /// readback) — see `slice_outputs`' doc comment on why presence must be
    /// explicit rather than inferred from array length once there are two
    /// independent optional heads.
    has_fog: bool,
    has_macro_policy: bool,
    has_rollout_value: bool,
}

impl InFlightForward {
    /// Block until the GPU has finished this forward (barrier command buffer
    /// completes only after all earlier work on the queue, including this
    /// forward's dispatches).
    pub fn wait(&self) {
        self.barrier.wait_until_completed();
    }

    /// Read the outputs back to CPU floats and return the buffer set to the
    /// pool. Only valid after [`wait`](Self::wait).
    pub fn readback(mut self) -> (Vec<f32>, Vec<RawPolicyOutput>) {
        let out = slice_outputs(&self.outputs, self.batch, self.has_fog, self.has_macro_policy, self.has_rollout_value);
        if let Some(set) = self.set.take() {
            self.pool.borrow_mut().push(set);
        }
        out
    }
}

/// Slice the fixed five output tensors (win, action, source, target,
/// option) plus whichever optional heads are present into per-row
/// `(value, RawPolicyOutput)` CPU data. Shared by the sync and async paths
/// so both produce byte-identical results.
///
/// `has_fog`/`has_macro_policy`/`has_rollout_value` MUST match what
/// `build_and_compile` actually compiled into the executable that produced
/// `results` — passed explicitly (not inferred from `results.len()`)
/// because independent optional heads make length ambiguous on its own
/// (fog contributes 1 slot, macro_policy contributes 2, rollout_value
/// contributes 1 — several combinations are still uniquely decodable by
/// length, but inferring that silently is exactly the kind of positional
/// bug this comment exists to prevent). The read order below — fog, then
/// macro_stance, then macro_order, then rollout_value — MUST match the
/// push order in `build_and_compile`'s `targets` and `submit_set`'s
/// `outputs`.
fn slice_outputs(
    results: &[TensorData],
    batch: usize,
    has_fog: bool,
    has_macro_policy: bool,
    has_rollout_value: bool,
) -> (Vec<f32>, Vec<RawPolicyOutput>) {
    let win_v = results[0].read_f32().expect("forward: read win");
    let action_v = results[1].read_f32().expect("forward: read action");
    let source_v = results[2].read_f32().expect("forward: read source");
    let target_v = results[3].read_f32().expect("forward: read target");
    let option_v = results[4].read_f32().expect("forward: read option");

    let mut next = 5;
    let fog_v = has_fog.then(|| {
        let v = results[next].read_f32().expect("forward: read fog");
        next += 1;
        v
    });
    let stance_v = has_macro_policy.then(|| {
        let v = results[next].read_f32().expect("forward: read macro_stance");
        next += 1;
        v
    });
    let order_v = has_macro_policy.then(|| {
        let v = results[next].read_f32().expect("forward: read macro_order");
        next += 1;
        v
    });
    let rollout_value_v = has_rollout_value.then(|| {
        let v = results[next].read_f32().expect("forward: read rollout_value");
        next += 1;
        v
    });

    const AT: usize = 11;
    const SS: usize = SPATIAL; // 121
    const TS: usize = SPATIAL; // 121
    const MO: usize = OPTION_DIM;

    let mut values = Vec::with_capacity(batch);
    let mut policy = Vec::with_capacity(batch);
    for i in 0..batch {
        values.push(win_v[i]);
        policy.push(RawPolicyOutput {
            action_type: action_v[i * AT..(i + 1) * AT].to_vec(),
            source_spatial: source_v[i * SS..(i + 1) * SS].to_vec(),
            target_spatial: target_v[i * TS..(i + 1) * TS].to_vec(),
            move_option: option_v[i * MO..(i + 1) * MO].to_vec(),
            // Logits -> probabilities here: MPSGraph's bindings expose no
            // sigmoid, and 121 CPU exps per row is noise next to the forward.
            fog: fog_v.as_ref().map(|f| {
                f[i * SPATIAL..(i + 1) * SPATIAL]
                    .iter()
                    .map(|z| 1.0 / (1.0 + (-z).exp()))
                    .collect()
            }),
            // EXP_ELO_061: softmax on the CPU — same reasoning as fog's
            // sigmoid, and 4 elements/row is free next to the forward.
            macro_stance: stance_v.as_ref().map(|f| {
                let row = &f[i * MACRO_STANCE_DIM..(i + 1) * MACRO_STANCE_DIM];
                let max = row.iter().cloned().fold(f32::MIN, f32::max);
                let exps: Vec<f32> = row.iter().map(|z| (z - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                exps.iter().map(|e| e / sum).collect()
            }),
            macro_order: order_v.as_ref().map(|f| {
                f[i * MACRO_ORDER_DIM..(i + 1) * MACRO_ORDER_DIM]
                    .iter()
                    .map(|z| 1.0 / (1.0 + (-z).exp()))
                    .collect()
            }),
            // Already tanh'd in-graph (see build_and_compile) -- no CPU
            // activation needed, unlike fog/macro_stance/macro_order.
            rollout_value: rollout_value_v.as_ref().map(|f| f[i]),
        });
    }
    (values, policy)
}
