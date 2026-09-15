import torch
import torch.nn as nn
import torch.optim as optim
from safetensors.torch import load_file, save_file
import glob
import hashlib
import json
import math
import os
import random
import gc
import time
import argparse

# Disable advanced SDP backends that may lack kernel images on older Kaggle GPUs (e.g. P100/T4)
if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
    torch.backends.cuda.enable_flash_sdp(False)
if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
    torch.backends.cuda.enable_mem_efficient_sdp(False)

OPTIMIZER_STATE_PATH = "optimizer_state.pt"

# --- Configuration ---
# Larger batches amortize MPS/CUDA per-op dispatch overhead (fixed cost per
# kernel launch regardless of tensor size) over more samples — measured Jul
# 2026: this net is small enough (64 filters) that dispatch overhead, not
# compute, dominates batch time on Apple Silicon. Default kept at 256 for
# reproducibility; try TRAIN_BATCH_SIZE=1024+ and retune TRAIN_LR (Adam
# responds closer to sqrt-scaling than linear) as a deliberate experiment.
BATCH_SIZE = int(os.environ.get("TRAIN_BATCH_SIZE", "256"))
EPOCHS = int(os.environ.get("TRAIN_EPOCHS", "2"))
# sqrt-scaled with the 64->256 batch bump (Adam responds closer to sqrt than
# linear scaling; 0.004 linear would risk instability on a small net).
# This is the peak of a cosine decay that spans the whole RUN (see
# TRAIN_TOTAL_ITERS), not a per-invocation restart.
LEARNING_RATE = float(os.environ.get("TRAIN_LR", "0.002"))
# Run identity and length, used to span the LR schedule and the Adam moments
# across the loop's per-iteration invocations. Exported by run_training_loop.sh;
# absent (a bare `python train.py`) the schedule falls back to these defaults
# and the sidecar is still honoured.
RUN_ID = os.environ.get("TRAIN_RUN_ID", "")
TOTAL_ITERS = max(1, int(os.environ.get("TRAIN_TOTAL_ITERS", "500")))
# Fraction of training FILES permanently held out from fitting so value_r2 can
# be read out-of-sample. 0 disables the holdout entirely.
HOLDOUT_FRAC = float(os.environ.get("TRAIN_HOLDOUT_FRAC", "0.15"))
# Weight on the value loss's contribution to the shared trunk's gradient.
# Default 3.0: with TD labels (Jul 2026) the value target carries real per-move
# signal, and at 1.0 its gradient (~0.02) is invisible next to policy (~2.0) —
# the trunk barely learns value-relevant features. Set to 0 to isolate whether
# value-gradient trunk interference corrodes the policy (bisect Arm C) —
# total_loss/policy_loss are unaffected either way.
VALUE_LOSS_WEIGHT = float(os.environ.get("VALUE_LOSS_WEIGHT", "3.0"))
# Detach the value head's input from the shared trunk (bisect Arm D). Unlike
# VALUE_LOSS_WEIGHT=0, the value head's own layers (v_pool_conv/v_fc_shared/
# v_win) still get full-strength gradient — only the trunk is shielded.
# Forward-pass values are identical either way, so this is training-only and
# needs no change on the Rust/candle inference side.
DETACH_VALUE_TRUNK = os.environ.get("DETACH_VALUE_TRUNK", "0") == "1"
# EXP_ELO_072: cut macro_stance/macro_order's gradient from reshaping the
# value head's OWN feature-extraction layers. pi_macro_stance reads
# v_latent -- the same tensor v_win/v_progress branch from -- and
# pi_macro_order reads x, the shared trunk v_pool_conv also consumes.
# Neither path is touched by DETACH_VALUE_TRUNK (that only cuts the value
# head's own input, not the macro heads' consumption of value-relevant
# tensors). Since EXP_ELO_066's goal-blind fix, both heads are read off a
# SECOND, full, gradient-carrying forward pass per batch (not wrapped in
# torch.no_grad(), confirmed) -- so every step already sends two different
# gradient signals into these shared layers before this flag exists.
# Detach only blocks backward; forward values are identical either way, so
# network.rs needs zero changes, exactly the DETACH_VALUE_TRUNK precedent.
DETACH_MACRO_HEADS = os.environ.get("DETACH_MACRO_HEADS", "0") == "1"
# Random rot90/flip per batch (D4 dihedral): 8x effective spatial data.
# Geometrically valid (no feature plane, player scalar, or rule is
# orientation-dependent). Default ON as of Sep 15 2026 (EXP_ELO_161: isolated
# matched-pair ablation, held-out policy_loss -8%/value_loss -10%, the first
# thing in a long campaign to move held-out value_loss at all) — Verdi's
# explicit "make it a default" call.
# ⚠️ Known failure mode, still real: enabling it MID-RUN on an already-trained
# (non-from-scratch) net once collapsed play for ~8 iterations (run
# 1783556259 — policy lost its orientation-specific fit it had learned
# without augmentation, degraded games fed back through self-play). EXP_ELO_161
# only validated a frozen-dataset loss comparison, NOT a live generate-and-
# retrain cycle, so it does not clear this specific risk. Resuming an existing
# (non-from-scratch) run with this default requires a deliberate check first
# (e.g. a short live-loop cycle) — do not assume it's safe just because it's
# now the default.
AUGMENT_D4 = os.environ.get("AUGMENT_D4", "1") == "1"
# Mix teachers/ into every iteration (see the teacher-anchor note in train()).
# Set 0 to train on self-play data only — matters most right after an archive
# clear, where the teachers would otherwise dominate the first few iterations.
USE_TEACHERS_DS = os.environ.get("USE_TEACHERS_DS", "1") == "1"
# Auxiliary training-only heads (end-game ownership / fog occupancy / SPT+5 /
# opponent tech). Rust inference loads model.safetensors by name and never
# reads these. Targets ship in games files from Jul 2026; files without them
# (old archives, teachers) are masked out per sample, never zero-filled.
AUX_DIMS = {'aux_ownership': 121, 'aux_fog_units': 121, 'aux_spt': 2, 'aux_opp_tech': 42, 'aux_pursuit': 1,
            'aux_city_spt': 121, 'aux_territory5': 2, 'aux_eco_ceiling': 4, 'aux_pressure': 1,
            'aux_army5': 2, 'aux_territory1': 2}
# EXP_ELO_061 (Stage 3b): macro policy head. NOT in AUX_DIMS/AUX_WEIGHTS --
# unlike the aux_* heads this one IS mirrored into Rust (network.rs) and
# consumed at inference, and its targets are masked per-ROW (macro_mask),
# not per-file. Both default to 0.0: existing training is bit-for-bit
# unaffected until explicitly turned on.
MACRO_STANCE_W = float(os.environ.get("MACRO_STANCE_W", "0.0"))
MACRO_ORDER_W = float(os.environ.get("MACRO_ORDER_W", "0.0"))
# EXP_ELO_125 (piece 4): cheap rollout-value estimator. Same treatment as
# the macro policy head above -- mirrored into Rust (network.rs's
# pi_rollout_value), consumed at inference (macro-mcts's depth-gated
# frozen-edge shortcut), row-masked (aux_rollout_value_mask), not in
# AUX_DIMS. Default 0.0: existing training unaffected until turned on.
ROLLOUT_VALUE_W = float(os.environ.get("ROLLOUT_VALUE_W", "0.0"))
# EXP_ELO_139: POV-consistency loss. `NetAsym` (macro_mcts.rs) evaluates
# net(mover, state) AND net(opponent, state) on the same shared state to
# force root_value zero-sum by construction -- but only the mover's call is
# ever a real decision point, so only it ever receives a label. The
# opponent's counterfactual call is asked constantly at inference and never
# graded once. This penalizes v_win(mover) + v_win(opponent) for the SAME
# state deviating from 0, directly supervising the previously-ungraded
# call for the first time. Intended as a COMPLEMENT to LABEL_ABS_DEBIAS,
# not a replacement -- see EXP_ELO_138's addendum. Default 0.0: existing
# training unaffected until turned on, same convention as ROLLOUT_VALUE_W.
POV_CONSISTENCY_W = float(os.environ.get("POV_CONSISTENCY_W", "0.0"))
# EXP_ELO_141: weight (0.0-1.0) blending loss_win from plain MSE toward a
# proper scoring rule (binary cross-entropy on win-probability, KataGo-
# style). MSE under-penalizes confident-wrong: predicting 0.7 when the
# truth is 0.1 costs 0.36, predicting 0.9 costs 0.64 -- barely more, so
# there's little pressure to actually say "0.1" at a low-information early
# turn even when that's the right answer. v_win is already tanh-bounded in
# [-1,1]; both prediction and target are mapped to [0,1] via (x+1)/2 and
# scored with BCE, no new network head (orthogonal to BOOTSTRAP_OWN_W --
# that fixes the TARGET's self-reference, this fixes what the LOSS
# rewards). Default 0.0: existing training unaffected until turned on.
CALIB_LOSS_W = float(os.environ.get("CALIB_LOSS_W", "0.0"))
# EXP_ELO_066: every macro_stance/macro_order training row's spatial input
# is painted with the search's own COMMITTED (already-chosen) goal -- the
# label is that same search's visit-mass marginalization, so the head could
# partly learn to echo its own input rather than predict blind. Invisible
# in training loss; it broke root-prior inference, where no committed goal
# exists yet by definition. Fix: forward a goal-blind copy (order+stance
# channels zeroed) through the trunk and read macro_stance/macro_order off
# THAT forward instead -- policy/value/aux stay on the normal, unmodified
# batch. CH_ORDER_START..CH_STANCE_END are the last CH_ORDER_COUNT(3) +
# CH_STANCE_COUNT(4) = 7 channels (features.rs asserts CH_STANCE_END ==
# NUM_CHANNELS), so slicing to SPATIAL_CHANNELS covers both planes.
GOAL_CHANNEL_START = 162
AUX_WEIGHTS = {
    'aux_ownership': float(os.environ.get("AUX_OWN_W", "0.3")),
    'aux_fog_units': float(os.environ.get("AUX_FOG_W", "0.2")),
    'aux_spt': float(os.environ.get("AUX_SPT_W", "0.1")),
    'aux_opp_tech': float(os.environ.get("AUX_TECH_W", "0.1")),
    'aux_pursuit': float(os.environ.get("AUX_PURSUIT_W", "0.1")),
    # Per-city SPT five turns out, on that city's tile. The question behind it
    # is what a city's growth is worth -- whether unlocking its outer ring pays
    # -- which nothing in the input says. Level and progress tell the net which
    # city is near a threshold; this asks it to learn what crossing one buys.
    'aux_city_spt': float(os.environ.get("AUX_CITY_SPT_W", "0.1")),
    # Horizon-compression Stage 1b (EXP_ELO_120): territory tile count now vs.
    # turn+5, monotone "reached" not "held" -- a captured-then-recaptured
    # city just stops contributing, it isn't penalized. Default 0.0: inert
    # until explicitly turned on, same convention as every other AUX_*_W.
    'aux_territory5': float(os.environ.get("AUX_TERR5_W", "0.0")),
    # Phase-2 spike (EXP_ELO_120): territory tile count now vs. turn+1 --
    # the turn-atomic horizon a chainable transition prediction would need,
    # vs. territory5's representation-shaping turn+5. Same normalization,
    # same monotone-reached semantics. Its only point of comparison is
    # aux_territory_now (also in every shard but NOT a trained head --
    # it's the naive "predict no change" baseline, read directly from the
    # shard files by the standalone Phase-2 analysis script instead).
    'aux_territory1': float(os.environ.get("AUX_TERR1_W", "0.0")),
    # Horizon-compression Stage 1a (EXP_ELO_120): eco_plan's Balanced-goal
    # ceiling from this state -- [spt, pop, giants, monuments_used]. Unlike
    # every other aux head, its per-sample mask is NOT the per-file AUX_DIMS
    # convention -- see the loading-side comment ("aux_eco_ceiling row mask
    # override") -- because presence varies per-row within a file (once per
    # (turn, pov), same shape as macro_ballot).
    'aux_eco_ceiling': float(os.environ.get("AUX_ECO_CEIL_W", "0.0")),
    # Horizon-compression Stage 2 (EXP_ELO_120): "does a siege open on the
    # opponent within the next 5 turns" -- binary, plain per-file AUX_DIMS
    # convention (unlike aux_eco_ceiling, always computable post-game).
    # This is the head EXP_ELO_120's momentum-vs-possession diagnostic
    # promoted: 91.3% of forced-expansion wins involved sieging the
    # opponent, including in the lost-a-city-but-won subset.
    'aux_pressure': float(os.environ.get("AUX_PRESSURE_W", "0.0")),
    # Horizon-compression Stage 3 (EXP_ELO_120): army value differential.
    # Weakest a-priori case of the three heads (closest to what the value
    # head should already partially capture) -- Tier A only by default, see
    # the plan's own scoping.
    'aux_army5': float(os.environ.get("AUX_ARMY5_W", "0.0")),
}
# EXP_ELO_013: persistent KL-anchor to a frozen reference policy (AlphaStar-
# style — pulls the live policy toward a known-good checkpoint throughout RL,
# rather than only at init). KL_REF_MODEL is a path to the frozen checkpoint;
# unset/empty disables the feature entirely (zero cost — no ref model is
# loaded). KL(ref || policy) w.r.t. the trainable policy reduces to plain
# cross-entropy against the ref's (fixed) distribution, so this reuses the
# same soft_cross_entropy already used for the main policy loss.
KL_REF_MODEL = os.environ.get("KL_REF_MODEL", "")
KL_REF_WEIGHT = float(os.environ.get("KL_REF_WEIGHT", "0.0"))

# Device selection: CUDA (NVIDIA) > MPS (Apple Silicon) > CPU
# Each backend gets its own try/except so a probe failure in one
# doesn't skip the other (e.g. MPS raising on Linux kills the CUDA path).
DEVICE = "cpu"
try:
    if torch.cuda.is_available():
        t = torch.tensor([1.0], device="cuda")
        DEVICE = "cuda"
except Exception as e:
    print(f"Warning: CUDA available but failed to initialize ({e}).")

if DEVICE == "cpu":
    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            t = torch.tensor([1.0], device="mps")
            DEVICE = "mps"
    except Exception as e:
        print(f"Warning: MPS available but failed to initialize ({e}).")

print(f"Device: {DEVICE}  |  torch {torch.__version__}  |  CUDA build: {torch.version.cuda}  |  cuda.is_available(): {torch.cuda.is_available()}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
elif DEVICE == "cpu":
    print("WARNING: Running on CPU! Training will be extremely slow.")
    
# Architecture matching Rust `network.rs` (decomposed policy + auxiliary values)
# Width of the action_type head. Mirrors NUM_ACTION_TYPES in src/ai/network.rs:
# MoveType has 12 variants (Resign = 11) and both sides read the same
# model.safetensors, so a drift here is a silent load failure or garbage.
NUM_ACTION_TYPES = 12

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, channels)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.gn1(self.c1(x)))
        out = self.gn2(self.c2(out))
        out += residual
        out = self.relu(out)
        return out

class CrossAttention(nn.Module):
    def __init__(self, d_model, nhead=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.relu = nn.ReLU()
        
    def forward(self, q, kv):
        # q: (B, Nq, D) - spatial tokens
        # kv: (B, Nkv, D) - player state tokens
        attn_out, _ = self.attn(q, kv, kv)
        return self.norm(q + attn_out)

class PolyZeroNet(nn.Module):
    """
    Enhanced architecture with:
    - Player state embedding (global context)
    - 20 ResBlocks (increased capacity for A40)
    - 7 decomposed policy heads
    - 1 value head (win)
    """
    def __init__(self, spatial_channels, player_state_dim, map_height, map_width):
        super().__init__()
        self.map_height = map_height
        self.map_width = map_width
        self.filters = 64
        
        # Player state tokens: Project each of the 10 features into 64-dim embeddings
        # We learn a base embedding for each feature index and scale it by the value
        self.player_feature_embeddings = nn.Parameter(torch.randn(player_state_dim, self.filters))
        self.player_pos_embeddings = nn.Parameter(torch.randn(player_state_dim, self.filters))
        self.player_fc = nn.Linear(self.filters, self.filters)
        self.player_relu = nn.ReLU()
        
        # Initial conv on spatial features
        self.conv1 = nn.Conv2d(spatial_channels, self.filters, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, self.filters)
        self.relu = nn.ReLU()
        
        # ResBlocks (Match Rust config)
        self.res_blocks = nn.ModuleList([ResBlock(self.filters) for _ in range(6)])
        
        # --- Cross Attention Layer ---
        # Allow each spatial tile (Q) to attend to global player features (K,V)
        self.cross_attention = CrossAttention(self.filters, nhead=4)
        
        # --- Decomposed Policy Heads ---
        # 1. Action Type (Attack, Step, Build, etc.)
        self.p_pool_conv = nn.Conv2d(self.filters, 1, 1)
        self.p_fc_shared = nn.Linear(map_height * map_width, self.filters)
        self.pi_action = nn.Linear(self.filters, NUM_ACTION_TYPES)
        
        # 2. Unified Options (192 categories: Structures, Units, Techs, Abilities, Rewards)
        self.pi_option = nn.Linear(self.filters, 192)
        
        # 3. Spatial Heads (Source and Target tile selection)
        self.pi_source = nn.Conv2d(self.filters, 1, 1)
        self.pi_target = nn.Conv2d(self.filters, 1, 1)
        
        # --- Value Heads ---
        # v_pool_conv widened 1->8 channels (Jul 2026): removes the 1-channel
        # value bottleneck. v_fc_shared in_features track it (8 * H * W).
        self.v_pool_conv = nn.Conv2d(self.filters, 8, 1)
        self.v_fc_shared = nn.Linear(8 * map_height * map_width, self.filters)
        self.v_win = nn.Linear(self.filters, 1)
        self.v_progress = nn.Linear(self.filters, 1)

        # --- Aux Heads (training-only; Rust inference ignores these keys) ---
        # Spatial pair reads the trunk directly; scalar pair reads a global
        # average pool — deliberately not v_latent, whose 1-channel pool is a
        # known bottleneck.
        self.aux_own = nn.Conv2d(self.filters, 1, 1)
        self.aux_fog = nn.Conv2d(self.filters, 1, 1)
        self.aux_spt = nn.Linear(self.filters, 2)
        self.aux_opp_tech = nn.Linear(self.filters, 42)
        self.aux_pursuit = nn.Linear(self.filters, 1)
        self.aux_city_spt = nn.Conv2d(self.filters, 1, 1)
        # Horizon-compression Stage 1b (EXP_ELO_120): territory tile count
        # now vs. turn+5, scalar pair off the same global-average-pool input
        # as aux_spt (not v_latent -- see the comment above).
        self.aux_territory5 = nn.Linear(self.filters, 2)
        # Phase-2 spike (EXP_ELO_120): same input, turn+1 horizon instead of
        # turn+5 -- a second head, not a reuse of aux_territory5, since the
        # two are trained/read independently for the horizon comparison.
        self.aux_territory1 = nn.Linear(self.filters, 2)
        # Horizon-compression Stage 1a (EXP_ELO_120): eco_plan ceiling,
        # [spt, pop, giants, monuments_used], same gap-pooled input.
        self.aux_eco_ceiling = nn.Linear(self.filters, 4)
        # Horizon-compression Stage 2 (EXP_ELO_120): siege-on-opponent
        # pressure, binary, same gap-pooled input as the other scalar heads.
        self.aux_pressure_head = nn.Linear(self.filters, 1)
        # Horizon-compression Stage 3 (EXP_ELO_120): army value
        # differential, same gap-pooled input, already [0,1]-clamped.
        self.aux_army5 = nn.Linear(self.filters, 2)

        # --- Macro policy head (EXP_ELO_061, Stage 3b) ---
        # Unlike the aux_* heads above, this one IS mirrored into Rust
        # (macro-mcts root prior at inference, like aux_fog) -- see
        # network.rs's pi_macro_stance/pi_macro_order for the Rust side,
        # which this must match exactly: same shapes, same trunk source,
        # same activation APPLIED HERE (not left as loss-friendly logits
        # the way the aux dict is) so `values`-style consumers on both
        # sides read the same probabilities. Stance: mutually exclusive
        # over Stance (Grow/Arm/Unlock/Save), off v_latent, softmax. Order:
        # one per-tile intensity plane per OrderKind (3), off the trunk
        # directly like aux_fog, sigmoid -- non-exclusive across kinds and
        # across same-kind targets (a goal routinely carries more than one
        # order), so per-tile independent probabilities, not a spatial
        # softmax. When the training loss for this head is wired, it reads
        # these post-activation values with BCE/NLL rather than the raw
        # logits (a deliberate divergence from the aux_fog convention,
        # noted so it isn't "fixed" to match aux_fog by mistake later).
        self.pi_macro_stance = nn.Linear(self.filters, 4)
        self.pi_macro_order = nn.Conv2d(self.filters, 3, 1)

        # --- Rollout-value head (EXP_ELO_125, piece 4) ---
        # Same mirrored-into-Rust treatment as the macro policy head above
        # (network.rs's pi_rollout_value) -- off v_latent like pi_macro_stance
        # (this is semantically a value prediction, not a policy one), a
        # single tanh-bounded scalar. Unlike macro_stance/order, its training
        # rows are NOT root-uncommitted (see labels.rs's
        # rollout_value_for_history_step doc) -- painted with the goal that
        # ply's search actually ran under, matching the head's own inference-
        # time painting convention, so this does NOT need the blind_spatial
        # goal-blind forward macro_stance/order requires.
        self.pi_rollout_value = nn.Linear(self.filters, 1)

    def forward(self, spatial_map, player_state):
        batch_size = spatial_map.size(0)
        
        # 1. Spatial Backbone
        x = self.relu(self.gn1(self.conv1(spatial_map)))
        for res_block in self.res_blocks:
            x = res_block(x)
        
        # 2. Prepare Cross-Attention Inputs
        spatial_tokens = x.flatten(2).transpose(1, 2)
        player_tokens = player_state.unsqueeze(-1) * self.player_feature_embeddings.unsqueeze(0)
        player_tokens = player_tokens + self.player_pos_embeddings.unsqueeze(0)
        player_tokens = self.player_relu(self.player_fc(player_tokens))
        
        # 3. Apply Cross-Attention
        x_attended = self.cross_attention(spatial_tokens, player_tokens)
        x = x_attended.transpose(1, 2).view(batch_size, self.filters, self.map_height, self.map_width)
        
        # --- Policy Heads ---
        p_pooled = self.p_pool_conv(x)
        p_pooled = p_pooled.flatten(1)
        p_latent = self.relu(self.p_fc_shared(p_pooled))
        
        policy = {}
        policy['action_type'] = self.pi_action(p_latent)
        policy['move_option'] = self.pi_option(p_latent)
        policy['source_spatial'] = self.pi_source(x).flatten(1)
        policy['target_spatial'] = self.pi_target(x).flatten(1)
        
        # --- Aux Heads (off x, before any value-trunk detach) ---
        aux = {}
        aux['aux_ownership'] = torch.tanh(self.aux_own(x)).flatten(1)
        aux['aux_fog_units'] = self.aux_fog(x).flatten(1)  # logits
        gap = x.mean(dim=[2, 3])
        aux['aux_spt'] = self.aux_spt(gap)
        aux['aux_opp_tech'] = self.aux_opp_tech(gap)
        aux['aux_pursuit'] = self.aux_pursuit(gap)
        aux['aux_city_spt'] = self.aux_city_spt(x).flatten(1)
        aux['aux_territory5'] = self.aux_territory5(gap)
        aux['aux_territory1'] = self.aux_territory1(gap)
        aux['aux_eco_ceiling'] = self.aux_eco_ceiling(gap)
        aux['aux_pressure'] = self.aux_pressure_head(gap)  # logits, BCE loss
        aux['aux_army5'] = self.aux_army5(gap)

        # --- Value Heads ---
        v_input = x.detach() if DETACH_VALUE_TRUNK else x
        v_mean = v_input.mean(dim=(2, 3))          # [B, filters]
        v_max = v_input.amax(dim=(2, 3))           # [B, filters]
        v_feat = torch.cat([v_mean, v_max], dim=1)  # [B, 2*filters]
        v_latent = self.relu(self.v_fc2(self.relu(self.v_fc1(v_feat))))
        
        values = {}
        values['win'] = self.v_win(v_latent)
        values['progress'] = self.v_progress(v_latent)
        values['ownership'] = self.v_ownership(x).flatten(1)

        # EXP_ELO_061: reads v_latent (stance) / x (order) -- the SAME
        # trunk tensors network.rs's mirror reads (v_latent there too,
        # `shared` there == x here), post cross-attention either way.
        # EXP_ELO_072: optionally detached (see DETACH_MACRO_HEADS above) so
        # these heads' loss can't reshape the tensors the value head reads.
        stance_input = v_latent.detach() if DETACH_MACRO_HEADS else v_latent
        order_input = x.detach() if DETACH_MACRO_HEADS else x
        values['macro_stance'] = torch.softmax(self.pi_macro_stance(stance_input), dim=1)
        values['macro_order'] = torch.sigmoid(self.pi_macro_order(order_input).flatten(1))

        # EXP_ELO_125 (piece 4): same detach gate as macro_stance/order --
        # shares the capacity-competition risk DETACH_MACRO_HEADS exists for.
        rollout_value_input = v_latent.detach() if DETACH_MACRO_HEADS else v_latent
        values['rollout_value'] = torch.tanh(self.pi_rollout_value(rollout_value_input))

        return policy, values, aux

def city_masked_mse(pred, target):
    """MSE over the city tiles only, not all 121.

    98% of every aux_city_spt row is empty board, so an unmasked mean makes
    "output zero everywhere" overwhelmingly the cheapest answer: after ten
    iterations the head had learned WHERE cities are (it separates city from
    empty by +0.054) but not what they are worth — predicting mean 0.057
    against a target mean of 0.187, for an R^2 of -1.73 on the cells that
    actually carry the signal. Masking removes the 98% that was drowning it.

    The mask is `target != 0`, so a city with zero production — under siege,
    per get_city_production — is skipped rather than taught. Rare, and the
    alternative is shipping a separate presence plane in the games file.

    Scale note: this reads ~10x higher than the unmasked version did. It is a
    different quantity, not a regression; readings before Aug 9 2026 are NOT
    comparable.
    """
    m = (target != 0).float()
    n = m.sum(dim=1).clamp(min=1.0)
    return (((pred - target) ** 2) * m).sum(dim=1) / n


def compute_loss(policy_pred, values_pred, policy_targets, value_target,
                 aux_pred=None, aux_targets=None, aux_mask=None,
                 ref_policy_pred=None, kl_ref_weight=0.0,
                 macro_stance_target=None, macro_order_target=None, macro_mask=None,
                 rollout_value_target=None, rollout_value_mask=None,
                 opp_win_pred=None, pov_mask=None):
    """
    Compute multi-head loss using decomposed targets.
    policy_targets is a dict containing the 7 target tensors.
    ref_policy_pred/kl_ref_weight (EXP_ELO_013): if given, adds
    kl_ref_weight * KL(ref || policy) per head, anchoring the live policy to
    a frozen reference so RL fine-tuning can't drift arbitrarily far from it.
    """
    total_policy_loss = 0.0
    
    # Loss weights for each head (tune as needed)
    weights = {
        'action_type': 1.0,
        'source_spatial': 1.0,
        'target_spatial': 1.0,
        # 'structure_option': 0.2,
        # 'unit_option': 0.2,
        # 'tech_option': 0.2,
        # 'ability_option': 0.2,
        # 'reward_choice': 0.1
        'move_option': 1.0,
    }
    
    # Helper for cross entropy with soft targets (probabilities)
    def soft_cross_entropy(logits, targets):
        log_probs = torch.nn.functional.log_softmax(logits, dim=1)
        return -(targets * log_probs).sum(dim=1).mean()

    for head_name, target in policy_targets.items():
        if head_name in policy_pred:
            # self_play normalizes action/source/target by total visits but
            # leaves move_option as raw visit COUNTS, which scales that head's
            # loss by N. Rows already summing to <=1 (and all-zero rows, which
            # correctly contribute nothing) pass through untouched.
            target = target / target.sum(dim=1, keepdim=True).clamp(min=1.0)
            pred = policy_pred[head_name]
            head_loss = soft_cross_entropy(pred, target)
            total_policy_loss += head_loss * weights.get(head_name, 1.0)

    # KL-anchor (EXP_ELO_013): KL(ref || policy) w.r.t. the trainable policy
    # is, up to an additive constant independent of policy params, the same
    # as cross-entropy against the ref's (fixed, no-grad) distribution — so
    # this reuses soft_cross_entropy rather than a separate KL formula.
    kl_losses = {}
    if ref_policy_pred is not None and kl_ref_weight > 0.0:
        for head_name in policy_targets:
            if head_name in policy_pred and head_name in ref_policy_pred:
                ref_probs = torch.nn.functional.softmax(ref_policy_pred[head_name], dim=1)
                kl_losses[head_name] = soft_cross_entropy(policy_pred[head_name], ref_probs)

    loss_win = nn.MSELoss()(values_pred['win'], value_target['win'])
    if CALIB_LOSS_W > 0.0:
        # (x+1)/2 maps the tanh-bounded [-1,1] value onto [0,1]; pred is
        # clamped away from the boundary (BCE's log(p)/log(1-p) blows up
        # exactly there), target is not (soft targets, e.g. 0 or 1 in
        # wl-labels mode, are valid BCE targets as-is).
        pred_prob = ((values_pred['win'] + 1.0) / 2.0).clamp(1e-6, 1.0 - 1e-6)
        target_prob = ((value_target['win'] + 1.0) / 2.0).clamp(0.0, 1.0)
        loss_win_bce = nn.functional.binary_cross_entropy(pred_prob, target_prob)
        loss_win = (1.0 - CALIB_LOSS_W) * loss_win + CALIB_LOSS_W * loss_win_bce

    loss_progress = 0.0
    if 'progress' in value_target and 'progress' in values_pred:
        loss_progress = nn.MSELoss()(values_pred['progress'], value_target['progress'])

    # Prioritize winning/losing.
    value_loss = VALUE_LOSS_WEIGHT * loss_win + loss_progress

    # Aux ownership loss, masked per sample so pre-ownership game files
    # (mask=0) contribute nothing. Reported separately from value_loss to
    # keep the value_loss series and value_r2 comparable across runs.
    ownership_loss = torch.tensor(0.0, device=values_pred['win'].device)
    if OWNERSHIP_LOSS_WEIGHT > 0 and 'ownership' in value_target and 'ownership' in values_pred:
        mask = value_target['ownership_mask']  # [B, 1]
        n_valid = mask.sum()
        if n_valid > 0:
            per_sample = ((values_pred['ownership'] - value_target['ownership']) ** 2).mean(dim=1, keepdim=True)
            ownership_loss = OWNERSHIP_LOSS_WEIGHT * (per_sample * mask).sum() / n_valid

    # Total loss
    total_loss = total_policy_loss + value_loss + ownership_loss

    for head_name, l in kl_losses.items():
        total_loss = total_loss + kl_ref_weight * l * weights.get(head_name, 1.0)

    # Aux heads: per-sample loss, masked to samples whose file carried aux
    # targets (old archives/teachers never do). Raw values are returned for
    # metrics; only the weighted sum joins total_loss — value_loss/loss_win
    # semantics stay untouched.
    aux_losses = {}
    if aux_pred is not None and aux_targets and aux_mask is not None:
        bce = nn.functional.binary_cross_entropy_with_logits
        per_sample = {
            'aux_ownership': lambda p, t: ((p - t) ** 2).mean(dim=1),
            'aux_fog_units': lambda p, t: bce(p, t, reduction='none').mean(dim=1),
            'aux_spt': lambda p, t: ((p - t) ** 2).mean(dim=1),
            'aux_opp_tech': lambda p, t: bce(p, t, reduction='none').mean(dim=1),
            'aux_pursuit': lambda p, t: ((p - t) ** 2).mean(dim=1),
            'aux_city_spt': city_masked_mse,
            'aux_territory5': lambda p, t: ((p - t) ** 2).mean(dim=1),
            'aux_territory1': lambda p, t: ((p - t) ** 2).mean(dim=1),
            'aux_eco_ceiling': lambda p, t: ((p - t) ** 2).mean(dim=1),
            'aux_pressure': lambda p, t: bce(p, t, reduction='none').mean(dim=1),
            'aux_army5': lambda p, t: ((p - t) ** 2).mean(dim=1),
        }
        for k, fn in per_sample.items():
            if AUX_WEIGHTS[k] == 0.0 or k not in aux_targets:
                continue
            mask_k = aux_mask[k]
            denom = mask_k.sum().clamp(min=1.0)
            l = (fn(aux_pred[k], aux_targets[k]) * mask_k).sum() / denom
            aux_losses[k] = l
            total_loss = total_loss + AUX_WEIGHTS[k] * l

    # EXP_ELO_061: macro policy head, masked per-row via macro_mask (not the
    # aux heads' per-file convention -- see the loading-side comment).
    # values_pred['macro_stance']/['macro_order'] are ALREADY through
    # softmax/sigmoid (unlike the with-logits aux heads), so this compares
    # probabilities directly rather than using a from-logits loss.
    macro_losses = {}
    if (
        macro_stance_target is not None
        and macro_order_target is not None
        and macro_mask is not None
        and 'macro_stance' in values_pred
        and 'macro_order' in values_pred
    ):
        mask = macro_mask.squeeze(-1) if macro_mask.dim() > 1 else macro_mask
        denom = mask.sum().clamp(min=1.0)
        if MACRO_STANCE_W > 0.0:
            p = values_pred['macro_stance'].clamp(min=1e-8)
            per_sample = -(macro_stance_target * torch.log(p)).sum(dim=1)
            l = (per_sample * mask).sum() / denom
            macro_losses['macro_stance'] = l
            total_loss = total_loss + MACRO_STANCE_W * l
        if MACRO_ORDER_W > 0.0:
            per_sample = nn.functional.binary_cross_entropy(
                values_pred['macro_order'], macro_order_target, reduction='none'
            ).mean(dim=1)
            l = (per_sample * mask).sum() / denom
            macro_losses['macro_order'] = l
            total_loss = total_loss + MACRO_ORDER_W * l

    # EXP_ELO_125 (piece 4): rollout-value head, same per-row-mask shape as
    # macro_stance/order (not the aux heads' per-file convention) -- see
    # labels.rs's rollout_value_for_history_step doc. Already tanh-bounded
    # like values_pred['win'], so plain MSE, not a from-logits loss.
    if (
        ROLLOUT_VALUE_W > 0.0
        and rollout_value_target is not None
        and rollout_value_mask is not None
        and 'rollout_value' in values_pred
    ):
        mask = rollout_value_mask.squeeze(-1) if rollout_value_mask.dim() > 1 else rollout_value_mask
        denom = mask.sum().clamp(min=1.0)
        per_sample = ((values_pred['rollout_value'] - rollout_value_target) ** 2).mean(dim=1)
        l = (per_sample * mask).sum() / denom
        macro_losses['rollout_value'] = l
        total_loss = total_loss + ROLLOUT_VALUE_W * l

    # EXP_ELO_139: POV-consistency. `net(mover)` is densely supervised (every
    # real decision point); `net(opponent)` on the SAME state -- the
    # counterfactual NetAsym evaluates at inference -- never otherwise
    # receives a label. Penalizes their sum for deviating from the zero-sum
    # identity NetAsym's (a-b)/2 assumes but doesn't itself enforce on the
    # raw single-POV outputs. Same per-file mask shape as the AUX_DIMS heads.
    if (
        POV_CONSISTENCY_W > 0.0
        and opp_win_pred is not None
        and pov_mask is not None
    ):
        mask = pov_mask.squeeze(-1) if pov_mask.dim() > 1 else pov_mask
        denom = mask.sum().clamp(min=1.0)
        per_sample = ((values_pred['win'] + opp_win_pred) ** 2).squeeze(-1)
        l = (per_sample * mask).sum() / denom
        macro_losses['pov_consistency'] = l
        total_loss = total_loss + POV_CONSISTENCY_W * l

    # loss_win returned raw (unweighted, no aux terms) — value_r2 needs it;
    # value_loss alone can't be unweighted once loss_progress is mixed in.
    return total_loss, total_policy_loss, value_loss, loss_win, aux_losses, kl_losses, macro_losses

def hash_state_dict(state_dict):
    """Fingerprint of a model's weights, used to verify optimizer_state.pt was
    saved against the exact model.safetensors currently on disk — this
    campaign restores model.safetensors from checkpoints constantly, and
    replaying Adam's momentum against a different set of weights than the
    ones it was tracking would corrupt the step, not just waste it.
    """
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode())
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()

def batch_report_indices(total_batches, max_reports=10):
    """Pick up to `max_reports` evenly spaced batch numbers to log."""
    if total_batches <= 0:
        return set()
    if total_batches <= max_reports:
        return set(range(1, total_batches + 1))
    indices = set()
    for i in range(max_reports):
        batch_num = 1 + i * (total_batches - 1) // (max_reports - 1)
        indices.add(batch_num)
    return indices

def _migrate_checkpoint(state_dict, model, player_state_dim):
    """Transform a legacy state_dict to match the current model architecture.

    Returns (state_dict, migrations) where *migrations* is a list of
    human-readable strings describing what was changed.  An empty list means
    the checkpoint was already up-to-date.
    """
    migrations = []
    filters = state_dict['v_win.weight'].shape[1]  # always 64

    # ------------------------------------------------------------------
    # 1. Value-head swap: v_pool_conv / v_fc_shared  →  v_fc1 / v_fc2
    #    The old head collapsed the trunk to 1 channel then ran a single
    #    linear; the new head uses global mean+max pool → 2-layer MLP.
    #    Weights are not transferable, so we initialise from the model's
    #    freshly-created parameters and delete the stale keys.
    # ------------------------------------------------------------------
    stale_value_prefixes = ("v_pool_conv.", "v_fc_shared.")
    stale_keys = [k for k in state_dict if k.startswith(stale_value_prefixes)]
    new_value_prefixes = ("v_fc1.", "v_fc2.")
    new_keys_missing = any(
        k.startswith(new_value_prefixes)
        for k in model.state_dict()
    ) and not any(
        k.startswith(new_value_prefixes)
        for k in state_dict
    )
    if stale_keys or new_keys_missing:
        for k in stale_keys:
            del state_dict[k]
        # Seed v_fc1/v_fc2 from model's random init so load_state_dict
        # won't report them as missing.
        for k, v in model.state_dict().items():
            if k.startswith(new_value_prefixes):
                state_dict[k] = v.clone()
        dropped = ", ".join(sorted(stale_keys)) if stale_keys else "(none)"
        migrations.append(
            f"value-head: dropped [{dropped}], initialised v_fc1/v_fc2 fresh"
        )

    # ------------------------------------------------------------------
    # 2. Player embeddings: resize (old_dim, filters) → (player_state_dim, filters)
    #    Preserve existing rows and pad new rows with the model's fresh init.
    # ------------------------------------------------------------------
    for name in ("player_pos_embeddings", "player_feature_embeddings"):
        if name not in state_dict:
            # Very old checkpoint; take the model's full init.
            state_dict[name] = model.state_dict()[name].clone()
            migrations.append(f"{name}: created ({player_state_dim}, {filters})")
            continue
        old = state_dict[name]
        if old.shape[0] != player_state_dim:
            new = model.state_dict()[name].clone()  # (player_state_dim, filters)
            keep = min(old.shape[0], player_state_dim)
            new[:keep] = old[:keep]
            state_dict[name] = new
            migrations.append(
                f"{name}: resized ({old.shape[0]}, {filters}) → ({player_state_dim}, {filters})"
            )

    # ------------------------------------------------------------------
    # 3. v_progress head (added after initial arch)
    # ------------------------------------------------------------------
    if "v_progress.weight" not in state_dict:
        state_dict["v_progress.weight"] = torch.randn(1, filters) * 0.01
        state_dict["v_progress.bias"] = torch.zeros(1)
        migrations.append("v_progress: initialised fresh")

    # ------------------------------------------------------------------
    # 4. Fog-memory: zero-pad conv1 input channels 136 → 142
    # ------------------------------------------------------------------
    conv1 = state_dict.get("conv1.weight")
    if conv1 is not None and conv1.shape[1] < 142:
        old_ch = conv1.shape[1]
        pad = torch.zeros(conv1.shape[0], 142 - old_ch, conv1.shape[2], conv1.shape[3])
        state_dict["conv1.weight"] = torch.cat([conv1, pad], dim=1)
        migrations.append(f"conv1.weight: padded input channels {old_ch} → 142")

    # ------------------------------------------------------------------
    # 5. action_type head widened to NUM_ACTION_TYPES (Resign = 11 was one
    #    past the old 11-wide head). Pad with a zero row/bias so the existing
    #    11 categories keep their learned weights.
    # ------------------------------------------------------------------
    pi_w = state_dict.get("pi_action.weight")
    if pi_w is not None and pi_w.shape[0] < NUM_ACTION_TYPES:
        old_n = pi_w.shape[0]
        state_dict["pi_action.weight"] = torch.cat(
            [pi_w, torch.zeros(NUM_ACTION_TYPES - old_n, pi_w.shape[1], dtype=pi_w.dtype)], dim=0
        )
        pi_b = state_dict.get("pi_action.bias")
        if pi_b is not None:
            state_dict["pi_action.bias"] = torch.cat(
                [pi_b, torch.zeros(NUM_ACTION_TYPES - old_n, dtype=pi_b.dtype)], dim=0
            )
        migrations.append(f"pi_action: padded {old_n} → {NUM_ACTION_TYPES} action types")

    return state_dict, migrations


MODEL_PATH = "model.safetensors"
# Overridable so diagnostic arms (bisect_arm.sh) neither resume nor overwrite
# the production sidecar.
OPTIMIZER_STATE_PATH = os.environ.get("TRAIN_OPTIMIZER_STATE", "optimizer_state.pt")
METRICS_PATH = ".last_train_metrics.json"


def atomic_write(path, write_fn):
    """Write through `path`.tmp + os.replace so a crash can't leave a torn file."""
    tmp = path + ".tmp"
    write_fn(tmp)
    os.replace(tmp, path)


def load_optimizer_state(optimizer, model, run_id):
    """Restore Adam moments and the schedule position from the sidecar.

    Returns the schedule step to resume at (0 when nothing usable was found).
    Every failure path degrades to a fresh optimizer with a loud warning.
    """
    if not os.path.exists(OPTIMIZER_STATE_PATH):
        return 0
    try:
        blob = torch.load(OPTIMIZER_STATE_PATH, map_location="cpu", weights_only=True)
    except Exception as e:
        print(f"WARNING: {OPTIMIZER_STATE_PATH} unreadable ({e}); Adam moments reset.")
        return 0

    saved_run = blob.get("run_id", "")
    if run_id and saved_run and saved_run != run_id:
        print(f"WARNING: optimizer state is from run {saved_run}, not {run_id}; Adam moments reset.")
        return 0

    shapes = [list(p.shape) for p in model.parameters()]
    if blob.get("param_shapes") != shapes:
        print("WARNING: model architecture changed since the optimizer state was written; "
              "Adam moments reset (this is expected on the iteration a head is resized).")
        return 0

    try:
        optimizer.load_state_dict(blob["optimizer"])
    except Exception as e:
        print(f"WARNING: optimizer state incompatible ({e}); Adam moments reset.")
        return 0

    step = int(blob.get("sched_step", 0))
    print(f"Resumed optimizer state at schedule step {step}.")
    return step


def save_optimizer_state(optimizer, model, run_id, sched_step):
    blob = {
        "optimizer": optimizer.state_dict(),
        "param_shapes": [list(p.shape) for p in model.parameters()],
        "run_id": run_id,
        "sched_step": sched_step,
    }
    atomic_write(OPTIMIZER_STATE_PATH, lambda p: torch.save(blob, p))


def cosine_lr(base_lr, step, total, eta_min=1e-5):
    """Closed-form cosine decay spanning the whole run, not one invocation."""
    t = min(max(step, 0), total) / float(total)
    return eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * t))


def is_holdout_file(path, frac):
    """Membership is a function of the basename alone, so a file stays on the
    same side for its whole life in the buffer (a per-iteration reshuffle would
    train on last iteration's holdout and inflate the reading)."""
    if frac <= 0:
        return False
    h = int(hashlib.sha1(os.path.basename(path).encode()).hexdigest()[:8], 16)
    return (h % 10000) < frac * 10000


def split_holdout(files, frac):
    """Split the buffer into (train, holdout) by FILE, returning both lists.

    Not by position: games_*.safetensors records no game boundaries, so a
    position-level split would put positions from the same game on both sides
    and report a falsely good holdout. Files never split a game, so this leaks
    nothing — it is just coarser than a per-game split, and with a stable
    per-file rule the holdout can come out empty on a small buffer.
    """
    held = [f for f in files if is_holdout_file(f, frac)]
    kept = [f for f in files if not is_holdout_file(f, frac)]
    if not kept:
        return list(files), []
    return kept, held


def partition_buffer(self_play_files, teacher_files, frac):
    """(train, holdout) for one iteration's buffer. Teachers always train.

    They are kept out of the split entirely, not just off the holdout side:
    membership is a stable function of the basename and teachers never rotate
    out of the buffer, so a teacher that hashed in would be withheld from
    fitting for the whole campaign — and its static known-good positions would
    contaminate a reading whose only job is to say how the net generalizes on
    fresh self-play (#36). An out-of-sample teacher number, if ever wanted, is
    its own series, not this one.
    """
    kept, held = split_holdout(self_play_files, frac)
    return kept + list(teacher_files), held


def pad_spatial(smaps, channels, map_size):
    """Zero-pad legacy spatial maps up to `channels` (channels were appended)."""
    if smaps.dim() == 4:
        if smaps.shape[1] >= channels:
            return smaps
        b, c, h, w = smaps.shape
        return torch.cat([smaps, torch.zeros(b, channels - c, h, w, dtype=smaps.dtype)], dim=1)
    area = map_size * map_size
    old_c = smaps.shape[1] // area
    if old_c >= channels:
        return smaps
    pad = torch.zeros(smaps.shape[0], (channels - old_c) * area, dtype=smaps.dtype)
    return torch.cat([smaps, pad], dim=1)


def evaluate_value_holdout(model, files, batch_size, spatial_channels, map_size):
    """Win-head MSE / target variance on files the trainer never fit.

    Returns (r2, n_samples); r2 is None when the holdout has no usable data.
    """
    sq_err = 0.0
    tgt_sum = 0.0
    tgt_sumsq = 0.0
    n = 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for f in files:
            try:
                data = load_file(f)
                smaps = pad_spatial(data["spatial_maps"], spatial_channels, map_size)
                players = data["player_states"]
                wins = data["values"]
            except Exception as e:
                print(f"Holdout: skipping {f} ({e})")
                continue
            for j in range(0, wins.shape[0], batch_size):
                bs = smaps[j : j + batch_size].to(DEVICE).view(-1, spatial_channels, map_size, map_size)
                bp = players[j : j + batch_size].to(DEVICE)
                bw = wins[j : j + batch_size].to(DEVICE)
                _, values_pred = model(bs, bp)
                sq_err += ((values_pred["win"] - bw) ** 2).sum().item()
                tgt_sum += bw.sum().item()
                tgt_sumsq += (bw * bw).sum().item()
                n += bw.numel()
    if was_training:
        model.train()
    if n == 0:
        return None, 0
    mean = tgt_sum / n
    var = tgt_sumsq / n - mean * mean
    if var <= 1e-8:
        return None, n
    return 1.0 - (sq_err / n) / var, n


def train(batch_size=BATCH_SIZE, epochs=EPOCHS, lr=LEARNING_RATE, chunk_size=None, benchmark_mode=False):
    if chunk_size is None:
        chunk_size = int(os.environ.get("TRAIN_CHUNK_FILES", "10"))

    # The sidecar is this invocation's output and nothing else's. Every path
    # that exits without writing one -- no data (exit 0), a crash -- would
    # otherwise leave the previous iteration's losses for the loop to read back
    # and log as this iteration's (#37). Benchmarks never write it, so they
    # must not clear a production one either.
    if not benchmark_mode and os.path.exists(METRICS_PATH):
        os.remove(METRICS_PATH)

    # 1. Load Data
    # `games_*` also matches the two non-self-play writers, which must NOT be
    # trained on as self-play: games_human_* (recorder.rs hardcodes win = 0.0,
    # so it drags the value head toward 0 on strong human positions) and
    # games_pro_* (behaviour-cloning exports — real labels, but they belong in
    # teachers/, not in the archive/prune rotation).
    def self_play_only(paths):
        kept, skipped = [], []
        for p in paths:
            (skipped if os.path.basename(p).startswith(("games_human_", "games_pro_")) else kept).append(p)
        for p in skipped:
            print(f"Skipping non-self-play file {p} (bogus or imitation value labels).")
        return kept

    fresh_files = self_play_only(glob.glob("games_*.safetensors"))
    archive_files = self_play_only(
        sorted(glob.glob("archive/games_*.safetensors"), key=os.path.getmtime, reverse=True)
    )
    # Replay window in FILES; run_training_loop.sh exports REPLAY_BUFFER_FILES
    # scaled by its -g so the buffer stays ~constant in GAMES (default 10
    # files ≈ 700 games at 64 games/file). Each sample is trained ~20 times
    # before pruning; reduces overfitting risk. Archive pruning keeps window+1.
    replay_buffer_size = int(os.environ.get("REPLAY_BUFFER_FILES", "10"))
    # Teacher anchor: mix these into every iteration so gradients keep pulling
    # toward known-good play regardless of self-play drift (RLHF-style reference
    # anchor). Never archived or pruned. USE_TEACHERS_DS=0 opts out entirely.
    teacher_files = sorted(glob.glob("teachers/games_*.safetensors")) if USE_TEACHERS_DS else []

    # Held-out validation split, by FILE not by row: rows within one shard
    # come from the same handful of games and are heavily correlated (same
    # map, same trajectory), so a row-level split would leak — entire files
    # go to one side or the other. Sorted (not `random.shuffle`'d, which
    # runs on `game_files` below) so the SAME held-out set is reproducible
    # across separate `train()` invocations trained from the same data —
    # required for comparing configs against each other, which a
    # differently-randomized split every run would silently break.
    # Teacher files are never held out: they're a fixed reference anchor,
    # not a sample of self-play performance to validate against.
    val_holdout_frac = float(os.environ.get("VAL_HOLDOUT_FRAC", "0.0"))
    val_files = []
    splittable_files = fresh_files + archive_files[:replay_buffer_size]
    if val_holdout_frac > 0.0 and splittable_files:
        splittable_sorted = sorted(splittable_files)
        n_val = max(1, int(len(splittable_sorted) * val_holdout_frac))
        val_files = splittable_sorted[-n_val:]
        val_set = set(val_files)
        fresh_files = [f for f in fresh_files if f not in val_set]
        archive_files = [f for f in archive_files if f not in val_set]

    game_files = fresh_files + archive_files[:replay_buffer_size] + teacher_files

    if not game_files:
        print("No training data found (checked ./, ./archive/, and ./teachers/)!")
        if benchmark_mode:
            return 0, 0
        return

    print(f"Training on {len(game_files)} files ({len(fresh_files)} fresh, "
          f"{len(archive_files[:replay_buffer_size])} archived, {len(teacher_files)} teacher"
          f"{'' if USE_TEACHERS_DS else ', USE_TEACHERS_DS=0'}).")
    if val_files:
        print(f"Held out {len(val_files)} files ({val_holdout_frac:.0%}) for validation, "
              f"never trained on: {val_files}")

    # 2. Init Model
    MAP_SIZE = 11
    SPATIAL_CHANNELS = 169  # mirror of features.rs NUM_CHANNELS (incl. obs memory, pursuit, goal channels + v7 SAVE stance plane)
    PLAYER_STATE_DIM = 10

    model = PolyZeroNet(SPATIAL_CHANNELS, PLAYER_STATE_DIM, MAP_SIZE, MAP_SIZE).to(DEVICE)
    loaded_state = None
    if os.path.exists("model.safetensors"):
        try:
            loaded_state = load_file("model.safetensors")
            # strict=False: newly added heads (e.g. v_progress) are absent
            # from older checkpoints and must start fresh WITHOUT discarding
            # the trained trunk — a strict load would throw and silently
            # reinitialize everything via the except branch below.
            missing, unexpected = model.load_state_dict(loaded_state, strict=False)
            if missing or unexpected:
                print(f"Partial checkpoint load — missing: {missing}, unexpected: {unexpected}")
        except Exception as e:
            print(f"Could not load model: {e}")
            print("Starting from scratch.")
            loaded_state = None
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=lr)
    # Adam moments and the cosine position live in a sidecar so they survive the
    # loop's per-iteration re-invocation; rebuilding them every call threw the
    # moment estimates away and restarted the LR at its peak (a sawtooth).
    sched_step = load_optimizer_state(optimizer, model, RUN_ID)
    total_sched_steps = max(1, TOTAL_ITERS * max(1, epochs))

    # In benchmark mode, limit to 1 epoch and max 2 chunks to save time
    if benchmark_mode:
        epochs = 1
        num_benchmark_samples = 0
        benchmark_start_time = 0

    # Resume Adam/scheduler state from the last call, but only if it was saved
    # against the exact weights we just loaded — a fresh Adam is safer than a
    # stale one if model.safetensors was swapped (checkpoint restore, --reset,
    # manual revert) since last training. Fresh runs and mismatches both fall
    # through to the plain optimizer/scheduler created above.
    if loaded_state is not None and os.path.exists(OPTIMIZER_STATE_PATH):
        try:
            current_hash = hash_state_dict(loaded_state)
            saved = torch.load(OPTIMIZER_STATE_PATH, map_location=DEVICE)
            if saved.get("model_hash") == current_hash:
                optimizer.load_state_dict(saved["optimizer"])
                scheduler.load_state_dict(saved["scheduler"])
                print("Resumed Adam/scheduler state (model hash matched).")
            else:
                print(
                    f"{OPTIMIZER_STATE_PATH} model hash mismatch (weights changed "
                    "since last save) — starting fresh Adam."
                )
        except Exception as e:
            print(f"Could not load {OPTIMIZER_STATE_PATH} ({e}) — starting fresh Adam.")
    elif loaded_state is not None:
        print(f"No {OPTIMIZER_STATE_PATH} found — starting fresh Adam.")

    # EXP_ELO_013: frozen reference model for the KL-anchor. Loaded once,
    # never trained (no_grad forward only) — a separate instance from `model`
    # so the optimizer only ever sees `model.parameters()`.
    ref_model = None
    if KL_REF_MODEL and KL_REF_WEIGHT > 0.0:
        ref_model = PolyZeroNet(SPATIAL_CHANNELS, PLAYER_STATE_DIM, MAP_SIZE, MAP_SIZE).to(DEVICE)
        ref_missing, ref_unexpected = ref_model.load_state_dict(
            load_file(KL_REF_MODEL), strict=False
        )
        if ref_missing or ref_unexpected:
            print(f"KL-anchor ref partial load — missing: {ref_missing}, unexpected: {ref_unexpected}")
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False
        print(f"⚓ KL-anchor active: ref={KL_REF_MODEL} weight={KL_REF_WEIGHT}")
    elif KL_REF_MODEL and KL_REF_WEIGHT <= 0.0:
        print(f"KL_REF_MODEL set but KL_REF_WEIGHT<=0 — KL-anchor disabled.")

    # 3. Two load modes, decided by TRAIN_RAM_GB (below): buffers projected to
    # fit are loaded + concatenated ONCE and cached across every epoch (the
    # reload was ~20-25s of pure CPU per pass); larger buffers STREAM — each
    # chunk reloaded per epoch and freed after use — so resident RAM stays
    # bounded by one chunk regardless of buffer size.
    random.shuffle(game_files)
    CHUNK_SIZE = int(os.environ.get("TRAIN_CHUNK_FILES", "10"))
    num_chunks = (len(game_files) + CHUNK_SIZE - 1) // CHUNK_SIZE
    expected_flat = SPATIAL_CHANNELS * MAP_SIZE * MAP_SIZE

    def load_chunk(chunk_files, chunk_idx):
        print(f"Loading chunk {chunk_idx}/{num_chunks} ({len(chunk_files)} files)...")

        # Temporary storage for chunk data
        c_spatial = []
        c_player = []
        c_win = []
        c_progress = []

        c_heads = {
            'action_type': [], 'source_spatial': [], 'target_spatial': [], 'move_option': []
        }
        c_aux = {k: [] for k in AUX_DIMS}
        c_aux_mask = {k: [] for k in AUX_DIMS}

        # EXP_ELO_061 (Stage 3b): macro policy targets. NOT folded into the
        # AUX_DIMS loop below -- those mask per FILE (a head either exists in
        # a shard or it doesn't); this masks per ROW, via self_play's own
        # macro_mask tensor, because even a macro-mcts-heavy run has
        # unsupervised steps (the opponent seat, an anchor game) mixed into
        # files that otherwise carry real targets. Old shards missing all
        # three keys get zero targets + an all-zero mask, same effect as the
        # per-file convention for anything written before this landed.
        c_macro_stance = []
        c_macro_order = []
        c_macro_mask = []
        # EXP_ELO_125 (piece 4): rollout-value target, same per-row-mask
        # shape as macro_stance/order above -- own dedicated mask, not
        # AUX_DIMS's per-file convention (presence varies per row, once per
        # (turn, pov), same shape as macro_ballot).
        c_rollout_value = []
        c_rollout_value_mask = []
        # EXP_ELO_139: opponent's-true-POV counterfactual of the same state.
        # Per-FILE presence (AUX_DIMS convention, not per-row) -- always
        # computable when self_play writes it, never partially present
        # within a file the way rollout_value/eco_ceiling are.
        c_spatial_opp = []
        c_player_opp = []
        c_pov_mask = []

        for f in chunk_files:
            try:
                data = load_file(f)
                sp = data["spatial_maps"]
                if sp.shape[1] != expected_flat:
                    # Channels are only ever appended at the end of the layout,
                    # so any narrower file is index-stable: zero-pad the missing
                    # trailing planes (covers 154 pre-obs-memory, 161 pre-pursuit,
                    # and any future append). Wider-than-expected is a real bug.
                    if sp.shape[1] < expected_flat and sp.shape[1] % (MAP_SIZE * MAP_SIZE) == 0:
                        sp = torch.nn.functional.pad(sp, (0, expected_flat - sp.shape[1]))
                    else:
                        raise ValueError(
                            f"{f}: spatial width {sp.shape[1]} is not a zero-pad of "
                            f"the current layout ({expected_flat}) — channels only append"
                        )
                # Halved to fp16 in RAM — this is the dominant tensor (e.g.
                # ~29GB at fp32 for a 13-file/380K-sample buffer) and now
                # stays resident across all epochs (see cached_chunks below),
                # which pushed a real run into memory pressure (34/36GB used,
                # batch/s dropped ~4x). Model input, not a weight or label,
                # so upcasting to fp32 per-batch (below) costs nothing and
                # loses nothing training-relevant.
                c_spatial.append(sp.half())
                # Since Jul 28 self_play writes f16 files; legacy files are
                # f32. .float() normalizes both so torch.cat never sees a
                # dtype mix (spatial stays half by design, upcast per-batch).
                c_player.append(data["player_states"].float())
                c_win.append(data["values"].float())
                if "progress" in data:
                    c_progress.append(data["progress"].float())
                else:
                    c_progress.append(torch.zeros_like(data["values"], dtype=torch.float32))

                # Load all policy heads
                for head in c_heads.keys():
                    if head in data:
                        c_heads[head].append(data[head].float())
                    else:
                        pass

                # Aux targets: presence is PER KEY, not per file. All-or-
                # nothing meant adding one head silently unsupervised every
                # other head on every file written before it existed.
                # Masked, never zero-filled — a zero-filled target would
                # silently train the head toward 0 on legacy samples.
                n = data["values"].shape[0]
                for k, d in AUX_DIMS.items():
                    if k in data:
                        c_aux[k].append(data[k].float())
                        # EXP_ELO_120 (horizon-compression Stage 1a): row
                        # mask override -- aux_eco_ceiling's presence varies
                        # per-ROW within a file (captured once per
                        # (turn, pov), same shape as macro_ballot), unlike
                        # every other aux head here, which is all-or-nothing
                        # per FILE. Falls back to the blanket per-file mask
                        # only if an old shard somehow carries the target
                        # without its companion mask.
                        if k == 'aux_eco_ceiling' and 'aux_eco_ceiling_mask' in data:
                            c_aux_mask[k].append(data['aux_eco_ceiling_mask'].float().squeeze(-1))
                        else:
                            c_aux_mask[k].append(torch.ones(n))
                    else:
                        c_aux[k].append(torch.zeros(n, d))
                        c_aux_mask[k].append(torch.zeros(n))

                # EXP_ELO_061: macro policy targets, per-row masked via
                # self_play's own macro_mask tensor (see the comment above
                # c_macro_stance) rather than the per-file AUX_DIMS pattern.
                order_dim = 3 * MAP_SIZE * MAP_SIZE
                if "macro_stance" in data and "macro_order" in data and "macro_mask" in data:
                    c_macro_stance.append(data["macro_stance"].float())
                    c_macro_order.append(data["macro_order"].float())
                    c_macro_mask.append(data["macro_mask"].float())
                else:
                    c_macro_stance.append(torch.zeros(n, 4))
                    c_macro_order.append(torch.zeros(n, order_dim))
                    c_macro_mask.append(torch.zeros(n, 1))

                # EXP_ELO_125 (piece 4): rollout-value target, same shape.
                if "aux_rollout_value" in data and "aux_rollout_value_mask" in data:
                    c_rollout_value.append(data["aux_rollout_value"].float())
                    c_rollout_value_mask.append(data["aux_rollout_value_mask"].float())
                else:
                    c_rollout_value.append(torch.zeros(n, 1))
                    c_rollout_value_mask.append(torch.zeros(n, 1))

                # EXP_ELO_139: opponent-POV counterfactual. `sp` is already
                # width-normalized (zero-padded) above; the opp tensor is a
                # brand-new field introduced at the current channel width, so
                # no legacy-width padding path applies to it. Half-precision
                # in RAM, same reason as `sp` -- this is the second-largest
                # tensor in the buffer.
                if "spatial_maps_opp" in data and "player_states_opp" in data:
                    c_spatial_opp.append(data["spatial_maps_opp"].half())
                    c_player_opp.append(data["player_states_opp"].float())
                    c_pov_mask.append(torch.ones(n))
                else:
                    c_spatial_opp.append(torch.zeros_like(sp, dtype=torch.float16))
                    c_player_opp.append(torch.zeros(n, data["player_states"].shape[1]))
                    c_pov_mask.append(torch.zeros(n))

            except Exception as e:
                print(f"Error loading {f}: {e}")
                continue

        if not c_spatial:
            return None

        # Stack into tensors
        try:
            spatial_maps = torch.cat(c_spatial)
            player_states = torch.cat(c_player)

            targets_win = torch.cat(c_win)
            targets_progress = torch.cat(c_progress) if c_progress else None

            target_heads = {}
            for head, tensors in c_heads.items():
                if tensors:
                    target_heads[head] = torch.cat(tensors)

            # Guard against unnormalized policy rows: games generated before
            # Jul 2026 carry raw visit counts (sums up to 64) in move_option —
            # each acts as a ~30-64x weighted sample and destabilizes training.
            # Rows legitimately sum to <=1 (partial mass by design); only
            # renormalize rows whose mass exceeds 1.
            for head, t in target_heads.items():
                rs = t.sum(dim=1, keepdim=True)
                if (rs > 1.001).any():
                    target_heads[head] = torch.where(rs > 1.001, t / rs, t)

            # Kept out of target_heads: the renorm guard above would
            # corrupt fog/ownership rows (their sums are counts, not mass).
            target_aux = {k: torch.cat(v) for k, v in c_aux.items()}
            aux_mask = {k: torch.cat(v) for k, v in c_aux_mask.items()}

            target_macro_stance = torch.cat(c_macro_stance)
            target_macro_order = torch.cat(c_macro_order)
            macro_mask = torch.cat(c_macro_mask)
            target_rollout_value = torch.cat(c_rollout_value)
            rollout_value_mask = torch.cat(c_rollout_value_mask)
            spatial_maps_opp = torch.cat(c_spatial_opp)
            player_states_opp = torch.cat(c_player_opp)
            pov_mask = torch.cat(c_pov_mask)

        except RuntimeError as e:
            print(f"OOM loading chunk: {e}")
            return None

        # Cleanup lists
        del c_spatial, c_player, c_win, c_progress, c_aux, c_aux_mask
        del c_macro_stance, c_macro_order, c_macro_mask
        del c_rollout_value, c_rollout_value_mask
        del c_spatial_opp, c_player_opp, c_pov_mask
        gc.collect()

        dataset_size = len(spatial_maps)
        print(f"  Loaded {dataset_size} samples.")

        return {
            "spatial_maps": spatial_maps,
            "player_states": player_states,
            "targets_win": targets_win,
            "targets_progress": targets_progress,
            "target_heads": target_heads,
            "target_aux": target_aux,
            "aux_mask": aux_mask,
            "target_macro_stance": target_macro_stance,
            "target_macro_order": target_macro_order,
            "macro_mask": macro_mask,
            "target_rollout_value": target_rollout_value,
            "rollout_value_mask": rollout_value_mask,
            "spatial_maps_opp": spatial_maps_opp,
            "player_states_opp": player_states_opp,
            "pov_mask": pov_mask,
            "dataset_size": dataset_size,
            "chunk_idx": chunk_idx,
        }

    def evaluate_holdout():
        """Forward-only pass over `val_files` (never trained on this run).
        No D4 augmentation (validation measures the real distribution, not
        an artificially rotated one) and no KL-anchor term (that's a
        training-time regularizer, not part of what held-out loss means to
        report). Batched under no_grad purely to bound activation memory —
        gradients are never computed either way. Returns None when there's
        no held-out set (VAL_HOLDOUT_FRAC unset/0), so the caller's JSON
        write can tell "not run" apart from "ran, scored 0"."""
        if not val_files:
            return None
        chunk = load_chunk(val_files, "val")
        if chunk is None:
            return None
        was_training = model.training
        model.eval()
        v_loss_t = torch.zeros((), device=DEVICE)
        p_loss_t = torch.zeros((), device=DEVICE)
        loss_t = torch.zeros((), device=DEVICE)
        n_batches = 0
        aux_loss_t = {k: torch.zeros((), device=DEVICE) for k in AUX_DIMS}
        aux_n_t = {k: torch.zeros((), device=DEVICE) for k in AUX_DIMS}
        dataset_size = chunk["dataset_size"]
        with torch.no_grad():
            for j in range(0, dataset_size, BATCH_SIZE):
                idx = slice(j, min(j + BATCH_SIZE, dataset_size))
                b_spatial = chunk["spatial_maps"][idx].to(DEVICE, dtype=torch.float32)
                b_spatial = b_spatial.view(-1, SPATIAL_CHANNELS, MAP_SIZE, MAP_SIZE)
                b_player = chunk["player_states"][idx].to(DEVICE)
                b_values = {'win': chunk["targets_win"][idx].to(DEVICE)}
                if chunk["targets_progress"] is not None:
                    b_values['progress'] = chunk["targets_progress"][idx].to(DEVICE)
                b_targets = {h: t[idx].to(DEVICE) for h, t in chunk["target_heads"].items()}
                b_aux = {k: t[idx].to(DEVICE) for k, t in chunk["target_aux"].items()}
                b_aux_mask = {k: m[idx].to(DEVICE) for k, m in chunk["aux_mask"].items()}

                policy_pred, values_pred, aux_pred = model(b_spatial, b_player)
                if MACRO_STANCE_W > 0.0 or MACRO_ORDER_W > 0.0:
                    blind_spatial = b_spatial.clone()
                    blind_spatial[:, GOAL_CHANNEL_START:, :, :] = 0.0
                    _, blind_values_pred, _ = model(blind_spatial, b_player)
                    values_pred['macro_stance'] = blind_values_pred['macro_stance']
                    values_pred['macro_order'] = blind_values_pred['macro_order']

                loss, p_loss, v_loss, _v_win, aux_losses, _kl, _macro = compute_loss(
                    policy_pred, values_pred, b_targets, b_values,
                    aux_pred, b_aux, b_aux_mask)

                loss_t += loss.detach()
                p_loss_t += p_loss.detach()
                v_loss_t += v_loss.detach()
                n_batches += 1
                for k, l in aux_losses.items():
                    n_k = b_aux_mask[k].sum().detach()
                    aux_n_t[k] += n_k
                    aux_loss_t[k] += l.detach() * n_k
        if was_training:
            model.train()
        aux_n = {k: v.item() for k, v in aux_n_t.items()}
        return {
            "val_loss": (loss_t / n_batches).item() if n_batches > 0 else 0.0,
            "val_policy_loss": (p_loss_t / n_batches).item() if n_batches > 0 else 0.0,
            "val_value_loss": (v_loss_t / n_batches).item() if n_batches > 0 else 0.0,
            "val_aux": {
                k: (aux_loss_t[k].item() / aux_n[k] if aux_n.get(k, 0) > 0 else 0.0)
                for k in AUX_DIMS
            },
            "val_files": len(val_files),
            "val_rows": dataset_size,
        }

    chunk_groups = [
        (game_files[i : i + CHUNK_SIZE], i // CHUNK_SIZE + 1)
        for i in range(0, len(game_files), CHUNK_SIZE)
    ]
    # RAM budget: resident ≈ file bytes (f16 spatial dominates and stays f16;
    # the small non-spatial tensors upcast to f32) — ~1.1x disk. Over budget,
    # chunks STREAM per epoch (reloaded each pass, freed after use) instead of
    # caching for the whole run — re-buying the ~20-25s/pass torch.cat cost
    # the cache removed, in exchange for bounded RSS at any buffer size.
    TRAIN_RAM_GB = float(os.environ.get("TRAIN_RAM_GB", "16"))
    on_disk = sum(os.path.getsize(f) for f in game_files if os.path.exists(f))
    projected_gb = on_disk * 1.1 / 1e9
    cached_chunks = None
    if projected_gb > TRAIN_RAM_GB:
        print(
            f"📦 Streaming chunks: projected ~{projected_gb:.1f}GB resident "
            f"> TRAIN_RAM_GB={TRAIN_RAM_GB:.0f} — reloading per epoch."
        )
    else:
        cached_chunks = [
            c for files, idx in chunk_groups if (c := load_chunk(files, idx))
        ]
        if not cached_chunks:
            print("No usable training data after loading!")
            return

    def iter_epoch_chunks():
        if cached_chunks is not None:
            yield from cached_chunks
            return
        groups = list(chunk_groups)
        random.shuffle(groups)
        for files, idx in groups:
            c = load_chunk(files, idx)
            if c is not None:
                yield c

    if cached_chunks is not None:
        epoch_batch_estimate = sum(
            (c["dataset_size"] + BATCH_SIZE - 1) // BATCH_SIZE for c in cached_chunks
        )
    else:
        # Sample counts straight from safetensors headers — no data read.
        from safetensors import safe_open
        n_samples = 0
        for f in game_files:
            try:
                with safe_open(f, framework="pt") as sf:
                    n_samples += sf.get_slice("values").get_shape()[0]
            except Exception:
                pass
        epoch_batch_estimate = (n_samples + BATCH_SIZE - 1) // BATCH_SIZE
    report_batch_indices = batch_report_indices(epoch_batch_estimate)
    if epoch_batch_estimate <= 10:
        print(f"Reporting all {epoch_batch_estimate} batches/epoch.")
    else:
        print(f"Reporting ~10/{epoch_batch_estimate} sampled batches/epoch.")

    # 4. Training Loop
    for epoch in range(EPOCHS):
        # Loss accumulators live on-device and are only pulled to Python at
        # report points / epoch end (below). A per-batch .item() forces an
        # MPS/CUDA sync that serializes the queue and stalls the pipeline —
        # this was previously happening on every single batch.
        total_loss_t = torch.zeros((), device=DEVICE)
        total_p_loss_t = torch.zeros((), device=DEVICE)
        total_v_loss_t = torch.zeros((), device=DEVICE)
        total_v_win_t = torch.zeros((), device=DEVICE)
        total_batches = 0
        # Streaming mean/variance of the value targets seen this epoch, so
        # value_r2 (below) compares MSE against the actual training-mix
        # variance instead of a guess — small MSE alone doesn't mean the head
        # fits anything if the targets barely vary.
        target_sum_t = torch.zeros((), device=DEVICE)
        target_sumsq_t = torch.zeros((), device=DEVICE)
        target_n = 0
        total_aux_t = {k: torch.zeros((), device=DEVICE) for k in AUX_DIMS}
        total_aux_n_t = {k: torch.zeros((), device=DEVICE) for k in AUX_DIMS}
        total_kl_t = torch.zeros((), device=DEVICE)
        total_macro_t = {'macro_stance': torch.zeros((), device=DEVICE), 'macro_order': torch.zeros((), device=DEVICE), 'rollout_value': torch.zeros((), device=DEVICE), 'pov_consistency': torch.zeros((), device=DEVICE)}
        total_macro_n_t = {'macro_stance': torch.zeros((), device=DEVICE), 'macro_order': torch.zeros((), device=DEVICE), 'rollout_value': torch.zeros((), device=DEVICE), 'pov_consistency': torch.zeros((), device=DEVICE)}

        # In benchmark mode, only process the first chunk to get throughput
        if benchmark_mode:
            num_chunks = 1

        epoch_lr = cosine_lr(lr, sched_step, total_sched_steps)
        for group in optimizer.param_groups:
            group["lr"] = epoch_lr

        print(f"\n=== Epoch {epoch+1}/{epochs} === (schedule step {sched_step}/{total_sched_steps}, lr {epoch_lr:.2e})")

        for chunk in iter_epoch_chunks():
            spatial_maps = chunk["spatial_maps"]
            player_states = chunk["player_states"]
            targets_win = chunk["targets_win"]
            targets_progress = chunk["targets_progress"]
            target_heads = chunk["target_heads"]
            target_aux = chunk["target_aux"]
            aux_mask = chunk["aux_mask"]
            target_macro_stance = chunk["target_macro_stance"]
            target_macro_order = chunk["target_macro_order"]
            macro_mask = chunk["macro_mask"]
            target_rollout_value = chunk["target_rollout_value"]
            rollout_value_mask = chunk["rollout_value_mask"]
            spatial_maps_opp = chunk["spatial_maps_opp"]
            player_states_opp = chunk["player_states_opp"]
            pov_mask = chunk["pov_mask"]
            dataset_size = chunk["dataset_size"]
            chunk_idx = chunk["chunk_idx"]

            indices = torch.randperm(dataset_size)
            num_batches_in_chunk = (dataset_size + batch_size - 1) // batch_size
            chunk_start_time = time.time()
            if benchmark_mode and benchmark_start_time == 0:
                benchmark_start_time = chunk_start_time
                num_benchmark_samples = dataset_size

            for batch_num, j in enumerate(range(0, dataset_size, BATCH_SIZE), start=1):
                batch_idx = indices[j : j + BATCH_SIZE]

                batch_spatial = spatial_maps[batch_idx].to(DEVICE, dtype=torch.float32)
                batch_player = player_states[batch_idx].to(DEVICE)

                batch_values = {
                    'win': targets_win[batch_idx].to(DEVICE),
                }
                target_sum_t += batch_values['win'].sum().detach()
                target_sumsq_t += (batch_values['win'] * batch_values['win']).sum().detach()
                target_n += batch_values['win'].numel()

                if targets_progress is not None:
                    batch_values['progress'] = targets_progress[batch_idx].to(DEVICE)
                if targets_ownership is not None:
                    batch_values['ownership'] = targets_ownership[batch_idx].to(DEVICE)
                    batch_values['ownership_mask'] = targets_ownership_mask[batch_idx].to(DEVICE)
                batch_targets = {}
                for head, tensor in target_heads.items():
                    batch_targets[head] = tensor[batch_idx].to(DEVICE)
                batch_aux = {k: t[batch_idx].to(DEVICE) for k, t in target_aux.items()}
                batch_aux_mask = {k: m[batch_idx].to(DEVICE) for k, m in aux_mask.items()}
                batch_macro_stance = target_macro_stance[batch_idx].to(DEVICE)
                batch_macro_order = target_macro_order[batch_idx].to(DEVICE)
                batch_macro_mask = macro_mask[batch_idx].to(DEVICE)
                batch_rollout_value = target_rollout_value[batch_idx].to(DEVICE)
                batch_rollout_value_mask = rollout_value_mask[batch_idx].to(DEVICE)

                # EXP_ELO_139: sliced only when the loss is actually on, same
                # cost-avoidance convention as every other optional term.
                batch_spatial_opp = None
                batch_player_opp = None
                batch_pov_mask = None
                if POV_CONSISTENCY_W > 0.0:
                    batch_spatial_opp = spatial_maps_opp[batch_idx].to(DEVICE, dtype=torch.float32)
                    batch_spatial_opp = batch_spatial_opp.view(-1, SPATIAL_CHANNELS, MAP_SIZE, MAP_SIZE)
                    batch_player_opp = player_states_opp[batch_idx].to(DEVICE)
                    batch_pov_mask = pov_mask[batch_idx].to(DEVICE)

                # Reshape spatial to (B, C, H, W)
                batch_spatial = batch_spatial.view(-1, SPATIAL_CHANNELS, MAP_SIZE, MAP_SIZE)

                # --- DATA AUGMENTATION (Dihedral Group D4) ---
                # One random transform per batch; global heads (action_type,
                # move_option), player state, and value targets are invariant.
                if AUGMENT_D4:
                    k = random.randrange(4)
                    flip = random.random() < 0.5
                    if k or flip:
                        batch_spatial = apply_d4(batch_spatial, k, flip)
                        for head in ('source_spatial', 'target_spatial'):
                            if head in batch_targets:
                                t = batch_targets[head].view(-1, 1, MAP_SIZE, MAP_SIZE)
                                if k > 0:
                                    t = torch.rot90(t, k, [2, 3])
                                if do_flip:
                                    t = torch.flip(t, [3])
                                batch_targets[head] = t.flatten(1)
                        # Every tile-space aux target must co-transform too.
                        for head in ('aux_ownership', 'aux_fog_units', 'aux_city_spt'):
                            t = batch_aux[head].view(-1, 1, MAP_SIZE, MAP_SIZE)
                            if k > 0:
                                t = torch.rot90(t, k, [2, 3])
                            if do_flip:
                                t = torch.flip(t, [3])
                            batch_aux[head] = t.flatten(1)
                        # macro_order is 3 tile-space planes (one per
                        # OrderKind), not 1 -- same rotation, all 3 channels
                        # together so a kind's plane never separates from
                        # its own tiles.
                        t = batch_macro_order.view(-1, 3, MAP_SIZE, MAP_SIZE)
                        if k > 0:
                            t = torch.rot90(t, k, [2, 3])
                        if do_flip:
                            t = torch.flip(t, [3])
                        batch_macro_order = t.flatten(1)

                optimizer.zero_grad()

                policy_pred, values_pred, aux_pred = model(batch_spatial, batch_player)

                # EXP_ELO_066: macro_stance/macro_order must NOT be read off
                # the forward above -- batch_spatial carries the committed
                # goal already painted into it (the thing macro_stance/order
                # are trying to predict), so those two heads get a second,
                # goal-blind forward instead. Post-D4 batch_spatial is used
                # so the blind copy stays orientation-consistent with the
                # (also D4-rotated) macro_order target. Real extra compute,
                # not free, but training time isn't this project's
                # bottleneck -- self-play generation is.
                if MACRO_STANCE_W > 0.0 or MACRO_ORDER_W > 0.0:
                    blind_spatial = batch_spatial.clone()
                    blind_spatial[:, GOAL_CHANNEL_START:, :, :] = 0.0
                    _, blind_values_pred, _ = model(blind_spatial, batch_player)
                    values_pred['macro_stance'] = blind_values_pred['macro_stance']
                    values_pred['macro_order'] = blind_values_pred['macro_order']

                # EXP_ELO_139: opponent's-true-POV counterfactual, same
                # weights, second forward -- same shape of change as the
                # blind_spatial pass above. NOTE: batch_spatial_opp is not
                # D4-rotated even when AUGMENT_D4 is on (both default off;
                # untested in combination -- see POV_CONSISTENCY_W's comment).
                opp_win_pred = None
                if POV_CONSISTENCY_W > 0.0:
                    _, opp_values_pred, _ = model(batch_spatial_opp, batch_player_opp)
                    opp_win_pred = opp_values_pred['win']

                # EXP_ELO_013: ref forward pass on the identical (possibly
                # D4-augmented) batch, so its spatial heads align tile-for-
                # tile with the live model's without any extra transform.
                ref_policy_pred = None
                if ref_model is not None:
                    with torch.no_grad():
                        ref_policy_pred, _, _ = ref_model(batch_spatial, batch_player)

                loss, p_loss, v_loss, v_win_loss, aux_losses, kl_losses, macro_losses = compute_loss(
                    policy_pred, values_pred, batch_targets, batch_values,
                    aux_pred, batch_aux, batch_aux_mask,
                    ref_policy_pred, KL_REF_WEIGHT,
                    batch_macro_stance, batch_macro_order, batch_macro_mask,
                    batch_rollout_value, batch_rollout_value_mask,
                    opp_win_pred, batch_pov_mask)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss_t += loss.detach()
                total_p_loss_t += p_loss.detach()
                total_v_loss_t += v_loss.detach()
                total_v_win_t += v_win_loss.detach()
                total_batches += 1
                # Mask-count-weighted: batches of teacher/legacy samples add
                # zero weight, so the epoch average can't drift toward 0.
                # Unconditional (no "if aux_n > 0" guard): a zero mask
                # contributes exactly zero either way, and skipping it would
                # require a .item() sync to evaluate the branch.
                for k, l in aux_losses.items():
                    n_k = batch_aux_mask[k].sum().detach()
                    total_aux_n_t[k] += n_k
                    total_aux_t[k] += l.detach() * n_k
                if kl_losses:
                    total_kl_t += sum(kl_losses.values()).detach()
                if macro_losses:
                    # EXP_ELO_125: each key's own mask count, not a single
                    # shared `n_macro` -- rollout_value's mask (once-per-
                    # (turn,pov) label capture) tracks a different thing than
                    # macro_stance/order's (whether a macro-mcts ballot ran
                    # this row), and reusing one count for both would
                    # silently mis-weight whichever key doesn't own it.
                    macro_mask_by_key = {
                        'macro_stance': batch_macro_mask,
                        'macro_order': batch_macro_mask,
                        'rollout_value': batch_rollout_value_mask,
                        'pov_consistency': batch_pov_mask,
                    }
                    for k, l in macro_losses.items():
                        n_k = macro_mask_by_key[k].sum().detach()
                        total_macro_n_t[k] += n_k
                        total_macro_t[k] += l.detach() * n_k

                global_batch_num = total_batches
                if global_batch_num in report_batch_indices:
                    elapsed = time.time() - chunk_start_time
                    batches_per_sec = batch_num / elapsed if elapsed > 0 else 0.0
                    cur_loss = (total_loss_t / total_batches).item()
                    cur_p_loss = (total_p_loss_t / total_batches).item()
                    cur_v_loss = (total_v_loss_t / total_batches).item()
                    print(
                        f"  Epoch {epoch+1} batch {global_batch_num}/{epoch_batch_estimate} "
                        f"(chunk {chunk_idx}/{num_chunks} {batch_num}/{num_batches_in_chunk}) "
                        f"- loss: {cur_loss:.4f} "
                        f"(policy: {cur_p_loss:.4f}, value: {cur_v_loss:.4f}) "
                        f"- {batches_per_sec:.1f} batch/s"
                    )

            # Drain the device caching allocator's pool of per-batch
            # activation/gradient buffers between chunks. The old code did
            # this every chunk too; caching all chunks in RAM across epochs
            # (above) doesn't change that need — without it, RSS climbed
            # from ~11GB to ~29GB over the course of one epoch on a live run
            # (Jul 2026), because nothing ever returned MPS-wired buffers to
            # the OS until the very end. cached_chunks itself is untouched.
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            elif DEVICE == "mps":
                torch.mps.empty_cache()

        if total_batches > 0:
            avg_loss = (total_loss_t / total_batches).item()
            avg_p_loss = (total_p_loss_t / total_batches).item()
            avg_v_loss = (total_v_loss_t / total_batches).item()
            print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f} (Policy: {avg_p_loss:.4f}, Value: {avg_v_loss:.4f})")
        else:
            print(f"Epoch {epoch+1}/{epochs} - No data processed")

        sched_step += 1

    del cached_chunks
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()
    gc.collect()

    # Held-out validation, after training finishes and the training chunks
    # are freed (val_files were never in game_files, so this data was never
    # trained on this run — see the split at the top of this function).
    holdout_result = evaluate_holdout()
    if holdout_result is not None:
        print(
            f"Held-out validation ({holdout_result['val_files']} files, "
            f"{holdout_result['val_rows']} rows): loss={holdout_result['val_loss']:.4f} "
            f"(policy={holdout_result['val_policy_loss']:.4f}, "
            f"value={holdout_result['val_value_loss']:.4f})"
        )
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        elif DEVICE == "mps":
            torch.mps.empty_cache()

    final_loss = (total_loss_t / total_batches).item() if total_batches > 0 else 0.0
    final_p_loss = (total_p_loss_t / total_batches).item() if total_batches > 0 else 0.0
    final_v_loss = (total_v_loss_t / total_batches).item() if total_batches > 0 else 0.0
    final_v_win = (total_v_win_t / total_batches).item() if total_batches > 0 else 0.0
    total_aux_n = {k: v.item() for k, v in total_aux_n_t.items()}
    final_aux = {
        k: (total_aux_t[k].item() / total_aux_n[k] if total_aux_n.get(k, 0) > 0 else 0.0)
        for k in AUX_DIMS
    }
    final_kl = (total_kl_t / total_batches).item() if total_batches > 0 else 0.0
    total_macro_n = {k: v.item() for k, v in total_macro_n_t.items()}
    final_macro = {
        k: (total_macro_t[k].item() / total_macro_n[k] if total_macro_n.get(k, 0) > 0 else 0.0)
        for k in ('macro_stance', 'macro_order', 'rollout_value', 'pov_consistency')
    }
    if MACRO_STANCE_W > 0.0 or MACRO_ORDER_W > 0.0:
        print(
            f"  macro_stance_loss={final_macro['macro_stance']:.4f} "
            f"macro_order_loss={final_macro['macro_order']:.4f} "
            f"(supervised rows: {int(total_macro_n['macro_stance'])}/{target_n})"
        )
    if ROLLOUT_VALUE_W > 0.0:
        print(
            f"  rollout_value_loss={final_macro['rollout_value']:.4f} "
            f"(supervised rows: {int(total_macro_n['rollout_value'])}/{target_n})"
        )
    if POV_CONSISTENCY_W > 0.0:
        print(
            f"  pov_consistency_loss={final_macro['pov_consistency']:.4f} "
            f"(supervised rows: {int(total_macro_n['pov_consistency'])}/{target_n})"
        )

    # R^2 of the value head against the LAST epoch's own target distribution:
    # 1 - MSE/Var. Small MSE alone is meaningless if the targets barely vary
    # (a constant-mean predictor would also score low MSE) — this is the
    # number that actually says whether the head explains anything.
    if target_n > 0:
        target_sum = target_sum_t.item()
        target_sumsq = target_sumsq_t.item()
        target_mean = target_sum / target_n
        target_var = target_sumsq / target_n - target_mean * target_mean
        value_r2 = 1.0 - final_w_loss / target_var if target_var > 1e-8 else 0.0
    else:
        value_r2 = 0.0

    if benchmark_mode:
        if num_benchmark_samples > 0 and benchmark_start_time > 0:
            total_time = time.time() - benchmark_start_time
            samples_per_sec = num_benchmark_samples / total_time
            max_memory_mb = 0
            if DEVICE == "cuda":
                max_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            return samples_per_sec, max_memory_mb
        return 0, 0

    # `value_r2` above is IN-SAMPLE — the buffer the net just fit. Compare it
    # against the holdout number: in-sample high / holdout low is overfitting,
    # both low is underfitting. That contrast is the diagnostic, so report both.
    holdout_r2, holdout_n = evaluate_value_holdout(
        model, holdout_files, batch_size, SPATIAL_CHANNELS, MAP_SIZE
    )
    if holdout_r2 is None:
        print(f"value_r2: {value_r2:.4f} in-sample | holdout unavailable ({holdout_n} samples)")
    else:
        print(f"value_r2: {value_r2:.4f} in-sample | {holdout_r2:.4f} holdout "
              f"({holdout_n} samples, {len(holdout_files)} file(s))")

    # 4. Save Model in f16 for blazing fast CPU inference
    half_state = {k: v.half() for k, v in model.state_dict().items()}
    atomic_write(MODEL_PATH, lambda p: save_file(half_state, p))
    save_optimizer_state(optimizer, model, RUN_ID, sched_step)

    # Persist Adam/scheduler state alongside the weights it was computed
    # against (fingerprinted via hash_state_dict) so the next train() call can
    # resume momentum instead of starting from zero every iteration.
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "model_hash": hash_state_dict(half_state),
        },
        OPTIMIZER_STATE_PATH,
    )

    with open(".last_train_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "loss": round(final_loss, 4),
                "policy_loss": round(final_p_loss, 4),
                "value_loss": round(final_v_loss, 4),
                "value_r2": round(value_r2, 4),
                "aux_own_loss": round(final_aux['aux_ownership'], 4),
                "aux_fog_loss": round(final_aux['aux_fog_units'], 4),
                "aux_spt_loss": round(final_aux['aux_spt'], 4),
                "aux_tech_loss": round(final_aux['aux_opp_tech'], 4),
                "aux_pursuit_loss": round(final_aux['aux_pursuit'], 4),
                "aux_city_spt_loss": round(final_aux['aux_city_spt'], 4),
                "aux_territory5_loss": round(final_aux['aux_territory5'], 4),
                "aux_territory1_loss": round(final_aux['aux_territory1'], 4),
                "aux_eco_ceiling_loss": round(final_aux['aux_eco_ceiling'], 4),
                "aux_pressure_loss": round(final_aux['aux_pressure'], 4),
                "aux_army5_loss": round(final_aux['aux_army5'], 4),
                # Per-head supervised-sample counts. A head added later reads
                # lower than the rest until legacy archives age out; a head
                # reading 0 that used to read high means the mask broke.
                "aux_supervised": {k: int(v) for k, v in total_aux_n.items()},
                "kl_ref_loss": round(final_kl, 4),
                # None when VAL_HOLDOUT_FRAC is unset/0 -- distinguishes
                # "validation not run" from "ran, scored 0".
                "val": (
                    {
                        "loss": round(holdout_result["val_loss"], 4),
                        "policy_loss": round(holdout_result["val_policy_loss"], 4),
                        "value_loss": round(holdout_result["val_value_loss"], 4),
                        "aux": {k: round(v, 4) for k, v in holdout_result["val_aux"].items()},
                        "files": holdout_result["val_files"],
                        "rows": holdout_result["val_rows"],
                    }
                    if holdout_result is not None
                    else None
                ),
            },
            f,
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PolyZero Net")
    parser.add_argument("-b", "--benchmark", action="store_true", help="Run a benchmark to find optimal training parameters")
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark()
    else:
        train()

