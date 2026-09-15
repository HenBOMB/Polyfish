#!/bin/bash
set -e

# Write PID file for server detection, clean up on exit
echo $$ > .training.pid

# NUM_GAMES/MCTS_ITERS/ACTORS/EVAL_SERVERS match self_play CLI flags.
# All iteration-keyed schedules (total iterations, curriculum pacing,
# checkpoint cadence, milestone spacing, replay-buffer retention) are tuned
# in GAMES at BASELINE_GAMES games/iteration and derived from -g below —
# changing -g keeps the training regime per game identical.
# See self_play --help and expert_boost_throughput.md for details.
BASELINE_GAMES=64
ITERATIONS=500
# Verdi, Sep 7 2026: 32, not 64 -- matches ACTORS below (one game per actor,
# a single synchronized wave/burst per iteration, which is genuinely how this
# script invokes self_play: one fresh process per iteration, not a long-lived
# pool). Measured 5x consecutively, back-to-back, zero gap: 137.98/138.21/
# 140.96/135.94/138.21 moves/s -- flat, no thermal decay, zero macOS
# CPU-wakeup-guard warnings across the whole ~9-minute sequence. This
# replaces the old 64-real-actor default, which hit the exact wakeup-guard
# warning this project has been burned by before (SIGKILL under the
# pre-net_root rank_plies-driven rollouts); post-net_root it no longer
# crashes, but it does still trip the OS rate limit (~180 moves/s, warning
# fires every time) -- 32 is the highest cleanly-validated, zero-warning
# rung, not merely the highest-throughput one measured tonight. `scaled()`
# below auto-adjusts CHECKPOINT_EVERY/MILESTONE_EVERY to compensate, so the
# GAMES-based schedule cadence is unaffected by this change.
NUM_GAMES=32
export MCTS_ITERS=64
export DETACH_VALUE_TRUNK=1
# EXP_ELO_072: first net-leaf macro-mcts reading ever to clear parity with
# the heuristic leaf (50.4% vs 44.1% backfill, matched-pair at iter40).
export DETACH_MACRO_HEADS=1
# Verdi, Sep 7 2026: 32, matching NUM_GAMES above -- see that constant's own
# comment for the measurement. The old "128 actors, ~578 moves/s" figure
# below is a Gumbel-backend number from a completely different search
# regime (actors park for free waiting on the eval server there); it was
# never re-validated for the macro-mcts/net_root path this script's
# MACRO_GEN=1 mode actually runs, and doesn't apply to it -- macro-mcts's
# per-actor work is genuinely CPU-adjacent even after removing rank_plies
# from rollouts, so oversubscribing actors past NUM_GAMES buys nothing
# (extra actor threads beyond num-games claim no job and exit immediately,
# per self_play/runner.rs's job-counter loop) and pushing past ~64 real
# concurrent actors trips the same macOS per-process wakeup-rate guard
# every time. If MACRO_GEN is ever unset (falling back to the Gumbel
# backend), consider raising this back toward 128 -- untested this session.
ACTORS=32
# 3 servers × 2 workers measured best on metal after buffer pooling
# (~610-650 moves/s — see expert_boost_throughput.md). 0 = auto (3 on metal,
# 1 on tch/candle). Don't force >1 on tch — MPS serializes across shards.
EVAL_SERVERS=3
# self_play picks fastest backend: metal, tch, or candle.
# Override with --eval-backend if needed.
export RUST_BACKTRACE=1
# stdout is a pipe (tee below), so Python would block-buffer and train.py's
# progress would appear frozen for the whole training phase without this.
export PYTHONUNBUFFERED=1

# Log all output to session.log while still showing on console
LOG_FILE="session.log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to $LOG_FILE"

echo "Building binaries..."
# Detect platform and use appropriate GPU features
if [[ "$OSTYPE" == "darwin"* ]]; then
    # macOS: Metal/Accelerate + metal-eval (MPSGraph, auto-preferred) with
    # tch-eval kept as an explicit --eval-backend tch fallback
    echo "Building with Metal + Accelerate + metal-eval (MPSGraph) + tch-eval for macOS..."
    export LIBTORCH_USE_PYTORCH=1
    export LIBTORCH_BYPASS_VERSION_CHECK=1
    PATH="$(pwd)/.venv/bin:$PATH" cargo build --bin polyfish --bin self_play --bin arena --release --features metal,accelerate,metal-eval,tch-eval
    # The tch-linked binary has no rpath for libtorch; point dyld at the venv's torch dylibs
    export DYLD_LIBRARY_PATH="$(.venv/bin/python3 -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
elif command -v nvidia-smi >/dev/null 2>&1; then
    # CUDA available (Linux/Windows with NVIDIA GPU)
    # `cudnn` matters as much as `cuda`: without it candle uses its own conv
    # kernels, which is exactly what made the Metal backend ~19x slower than
    # PyTorch for PolyZeroNet's conv shapes. Set POLYFISH_NO_CUDNN=1 to drop it
    # if the box's cuDNN is missing/mismatched and the build fails.
    CUDA_FEATURES="cuda,cudnn"
    if [ -n "${POLYFISH_NO_CUDNN:-}" ]; then CUDA_FEATURES="cuda"; fi
    echo "Building with CUDA support (features: $CUDA_FEATURES)..."
    # --no-default-features: opt out of the macOS `metal` default, which does
    # not compile on Linux.
    cargo build --bin polyfish --bin self_play --bin arena --release --no-default-features --features "$CUDA_FEATURES"
else
    # CPU-only fallback
    echo "Building CPU-only version..."
    cargo build --bin polyfish --bin self_play --bin arena --release --no-default-features
fi

# Snapshot the binaries this run will use. Any concurrent `cargo build`/`cargo
# test` (e.g. a dev session) silently replaces target/release/* — possibly
# with different features — mid-run; executing from a private copy makes the
# run immune to that.
RUN_BIN_DIR=".run_bin"
mkdir -p "$RUN_BIN_DIR"
cp -f target/release/self_play target/release/arena target/release/polyfish "$RUN_BIN_DIR/"
SELF_PLAY_BIN="$RUN_BIN_DIR/self_play"
ARENA_BIN="$RUN_BIN_DIR/arena"
SERVER_BIN="$RUN_BIN_DIR/polyfish"

# Parse long options first, then short options via getopts
RESUME_RUN=""
NEW_RUN_EXPLICIT=false
RESET=false
START_SERVER=true
PASSTHROUGH=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume)
      shift
      if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
        RESUME_RUN="$1"
        shift
      else
        RESUME_RUN="latest"
      fi
      ;;
    --new-run|-N)
      RESUME_RUN=""
      NEW_RUN_EXPLICIT=true
      shift
      ;;
    --reset)
      RESET=true
      shift
      ;;
    --no-server)
      START_SERVER=false
      shift
      ;;
    *)
      PASSTHROUGH+=("$1")
      shift
      ;;
  esac
done
set -- "${PASSTHROUGH[@]}"

# Parse arguments
FORCE_TRAIN=false
BOOST=false
CHILL=false
# On by default since EXP_ELO_004 (Jul 13, 2026): a clean matched-baseline
# comparison showed reward-shaping ON (TD(lambda) + final-outcome blend)
# clearly beats the flat final-outcome-only fallback at matched budget (best
# 16-sim vs-Greedy reading to date, 48.4%, vs 35.9% with shaping off). -r now
# OPTS OUT (flips from its pre-Jul-13 meaning of opting in) — pass it to
# reproduce old runs or isolate a regression.
REWARD_SHAPING=true
# Play a league match every LEAGUE_INTERVAL iterations (iteration 10, 20, 30,
# ... by default). 0 disables league play entirely. Override with -l.
LEAGUE_INTERVAL=10
# Strength gauge cadence, DECOUPLED from the league cadence (it used to share
# -l, so reading more often also changed the data diet). Deterministic gauging
# is ~2.5x cheaper per move, so every 5 iterations costs about what the old
# every-10 noisy gauge did. 0 falls back to LEAGUE_INTERVAL.
# NB: ladder.py's plateau rule counts READINGS, not iterations, so halving this
# also halves the iteration span of its 8-reading windows.
GAUGE_INTERVAL="${GAUGE_INTERVAL:-5}"
# EXP_ELO_127 (Verdi, 2026-09-06): pin the ladder on greedy "for the time
# being" -- see ladder.py's own comment. Override to 0 to restore the
# original graduate-past-greedy-at-80%+ behavior.
export LADDER_FREEZE_DISABLED="${LADDER_FREEZE_DISABLED:-1}"
# Exported (like MCTS_ITERS) so arena inherits the run's search budget rather
# than carrying its own default — a reading at a different (mcts, k) is not
# comparable to the ladder.
export GUMBEL_K=16
while getopts "fbcri:g:n:a:e:l:k:p:" opt; do
  case $opt in
    f)
      FORCE_TRAIN=true
      ;;
    b)
      BOOST=true
      ;;
    c)
      CHILL=true
      ;;
    r)
      REWARD_SHAPING=false
      ;;
    i)
      ITERATIONS=$OPTARG
      ITERATIONS_SET=true
      ;;
    g)
      NUM_GAMES=$OPTARG
      ;;
    n)
      MCTS_ITERS=$OPTARG
      MCTS_ITERS_SET=true
      ;;
    a)
      ACTORS=$OPTARG
      ACTORS_SET=true
      ;;
    e)
      EVAL_SERVERS=$OPTARG
      ;;
    l)
      LEAGUE_INTERVAL=$OPTARG
      ;;
    k)
      GUMBEL_K=$OPTARG
      ;;
    p)
      SELF_PLAY_LOOPS=$OPTARG
      ;;
    \?)
      echo "Invalid option: -$OPTARG" >&2
      exit 1
      ;;
  esac
done

# Derive iteration-keyed schedules from -g so the regime is constant in
# GAMES: scaled(x) = max(1, round(x * BASELINE_GAMES / NUM_GAMES)).
# -p runs self_play SELF_PLAY_LOOPS times per iteration (memory stays bounded
# at -g scale per pass); schedules key on the EFFECTIVE games an iteration
# produces.
SELF_PLAY_LOOPS="${SELF_PLAY_LOOPS:-1}"
EFFECTIVE_GAMES=$((NUM_GAMES * SELF_PLAY_LOOPS))
scaled() {
    awk -v x="$1" -v b="$BASELINE_GAMES" -v g="$EFFECTIVE_GAMES" \
        'BEGIN { v = int(x * b / g + 0.5); print (v < 1 ? 1 : v) }'
}

# Minimal JSON helpers. Python is already required by the training pipeline,
# so the loop does not need the optional jq system package.
json_get() {
    local key="$1"
    local default_value="${2:-}"
    .venv/bin/python3 -c 'import json,sys; value=json.load(sys.stdin).get(sys.argv[1], sys.argv[2]); print(value if value is not None else sys.argv[2])' "$key" "$default_value"
}

json_array_values() {
    local key="$1"
    .venv/bin/python3 -c 'import json,sys; [print(value) for value in json.load(sys.stdin).get(sys.argv[1], []) if value is not None]' "$key"
}

json_array_items() {
    .venv/bin/python3 -c 'import json,sys; [print(json.dumps(value)) for value in json.load(sys.stdin)]'
}

if [ "${ITERATIONS_SET:-false}" != true ]; then
    ITERATIONS=$(scaled "$ITERATIONS")
fi
CHECKPOINT_EVERY=$(scaled 50)
MILESTONE_EVERY=$(scaled 100)
# Replay window: constant ~10*BASELINE_GAMES games regardless of -g.
# train.py reads REPLAY_BUFFER_FILES; archive pruning keeps window + 1 in sync.
# self_play shards at 64 games/file (Jul 28), so every file is baseline-sized
# and a fixed file count IS a fixed game window (10 files = 640 games).
ARCHIVE_KEEP="${ARCHIVE_KEEP:-10}"
export REPLAY_BUFFER_FILES=$ARCHIVE_KEEP
echo "Schedule (games-based, -g $NUM_GAMES vs baseline $BASELINE_GAMES): $ITERATIONS iterations, checkpoint every $CHECKPOINT_EVERY, milestone every $MILESTONE_EVERY, league every $LEAGUE_INTERVAL iterations, gauge every ${GAUGE_INTERVAL:-$LEAGUE_INTERVAL} (scale ${GAUGE_GUMBEL_SCALE:-0}, ${GAUGE_GAMES:-100}x2 games), replay window $ARCHIVE_KEEP files"

REWARD_FLAG=""
if [ "$REWARD_SHAPING" = true ]; then
    echo "🎯 Reward shaping enabled (default)."
else
    REWARD_FLAG="--no-reward-shaping"
    echo "⚠️  Reward shaping disabled (-r): flat final-outcome value target only."
fi

# EXP_ELO_025 outcome-space labels (±1 z flat arm + outcome-space TD/q-target
# arm). Default OFF — the experiment was ABANDONED unrun (Jul 28, Verdi:
# shaped labels preferred per EXP_ELO_004); production keeps the legacy
# reward-shaped score labels. WL_LABELS=1 opts in for comparison runs.
WL_FLAG=""
if [ "${WL_LABELS:-0}" = "1" ]; then
    WL_FLAG="--wl-labels"
    echo "⚖️  WL_LABELS=1: win/loss value labels (z=±1 flat arm + outcome-space TD/q-target arm)."
fi

# EXP_ELO_028 Phase 1: GOAL_CHANNELS=1 drives the appended goal channels with
# the Stage-1 scripted goal-setter — self_play net seats get painted orders +
# stance + star gate, and gauges/league probe the model WITH the script on so
# the deployed policy is measured under the same conditioning it trains with.
GOAL_FLAG=""
GOAL_ARENA_FLAG=""
if [ "${GOAL_CHANNELS:-0}" = "1" ]; then
    # Phase 1c: GOAL_W_TREE prices the painted goal in the in-tree rewards
    # (GROW→SPT, ARM→army value, EXPAND→approach progress). Default ON at the
    # designed magnitude; GOAL_W_TREE=0 reverts to channels-only conditioning.
    GOAL_FLAG="--goal-channels --goal-w-tree ${GOAL_W_TREE:-1}"
    GOAL_ARENA_FLAG="--goal-script --goal-w-tree ${GOAL_W_TREE:-1}"
    echo "🎯 GOAL_CHANNELS=1 (EXP_ELO_028): scripted orders/stance drive the goal channels (goal_w_tree=${GOAL_W_TREE:-1})."
fi

if [ "$BOOST" = true ]; then
    ACTORS=$((ACTORS * 2))
    ACTORS_SET=true
    echo "🚀 Boost mode enabled! Using $ACTORS actors"
fi

if [ "$CHILL" = true ]; then
    ACTORS=8
    ACTORS_SET=true
    echo "❄️ Chill mode! Using $ACTORS actors"
fi

if [ "$RESET" = true ]; then
    echo "🗑️  Reset flag detected! Deleting model.safetensors and self-play game data to seed a fresh model..."
    rm -f model.safetensors
    rm -f optimizer_state.pt
    rm -f games_*.safetensors
    rm -f archive/games_*.safetensors
    # Adam moments + cosine position belong to the model they were fit on (#30);
    # keeping them would hand a from-scratch run a floored LR.
    rm -f optimizer_state.pt
    # EXP_ELO_002: the anchor decay clock belongs to the model it graduated.
    rm -f .anchor_decay_start
    if [ -n "$RESUME_RUN" ]; then
        echo "   (ignoring --resume since --reset always starts a fresh run)"
        RESUME_RUN=""
    fi
fi

# A bare launch is a NEW run, which keeps model.safetensors but rewinds every
# iteration-keyed mechanism to iteration 1: curriculum back to 10-turn Tiny
# maps, heuristic prior back to 0.5, value-trust to ~0, anchor-frac to 0.25.
# On a mature model that is ~30 iterations of degenerate data plus 10-turn
# gauge readings joining the ladder series, all looking like a fresh experiment
# in the CSV. Refuse to guess which was meant (#37).
if [ "$RESET" != true ] && [ "$NEW_RUN_EXPLICIT" != true ] && [ -z "$RESUME_RUN" ] \
   && [ -f model.safetensors ] && [ -f training_log.csv ] \
   && [ "$(wc -l < training_log.csv)" -gt 1 ]; then
    echo "" >&2
    echo "================================================================" >&2
    echo " REFUSING TO START: this would be a NEW run on an EXISTING model." >&2
    echo "" >&2
    echo " model.safetensors and training_log.csv history are both present," >&2
    echo " but no --resume was given. A new run rewinds the curriculum, the" >&2
    echo " heuristic prior, value-trust and anchor-frac to iteration 1 while" >&2
    echo " keeping the trained weights — ~30 iterations of degenerate data," >&2
    echo " and short-cap gauge readings joining the ladder series." >&2
    echo "" >&2
    echo " Continue the campaign:   ./run_training_loop.sh --resume [run_id]" >&2
    echo " Deliberately start over: ./run_training_loop.sh --new-run" >&2
    echo " From scratch (no model): ./run_training_loop.sh --reset" >&2
    echo "================================================================" >&2
    exit 1
fi

# Migrate legacy CSV and resolve run (new run by default; --resume to continue)
.venv/bin/python3 training_log.py migrate
if [ -n "$RESUME_RUN" ]; then
    RUN_INFO=$(.venv/bin/python3 training_log.py resolve-run --resume "$RESUME_RUN")
else
    RUN_INFO=$(.venv/bin/python3 training_log.py resolve-run)
fi
RUN_ID=$(echo "$RUN_INFO" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin)['run_id'])")
RUN_STARTED_AT=$(echo "$RUN_INFO" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin)['run_started_at'])")
START_ITER=$(echo "$RUN_INFO" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin)['start_iter'])")
echo "Training run_id=$RUN_ID started_at=$RUN_STARTED_AT starting at iteration $START_ITER"

# Run-scope the trainer (#30): train.py spans its cosine LR schedule and Adam
# moments across per-iteration invocations keyed by these. On resume the
# sidecar keeps the schedule position, so total = prior iterations + this launch.
export TRAIN_RUN_ID="$RUN_ID"
export TRAIN_TOTAL_ITERS=$((START_ITER - 1 + ITERATIONS))

if [ "$FORCE_TRAIN" = true ]; then
    echo "Force training flag detected! Running training immediately..."
    .venv/bin/python3 train.py
fi

# Restore point: snapshot the model at every launch (new run or resume), so
# no experiment can ever start without a recoverable "before" state.
mkdir -p checkpoints
if [ -f model.safetensors ]; then
    LAUNCH_CP="checkpoints/run_${RUN_ID}_iter${START_ITER}_start.safetensors"
    if [ ! -f "$LAUNCH_CP" ]; then
        cp model.safetensors "$LAUNCH_CP"
        echo "Launch checkpoint: $LAUNCH_CP"
    fi
fi

# Set up config.json sync if not present
if [ ! -f "config.json" ]; then
    echo "{\"gamemode\": 2, \"mctsIters\": $MCTS_ITERS, \"cores\": 2, \"tribes\": [\"Imperius\", \"Bardur\", \"Oumaji\", \"Kickoo\", \"XinXi\"]}" > config.json
fi

SERVER_PID=""
if [ "$START_SERVER" = true ]; then
    echo "Starting backend server in background..."
    "$SERVER_BIN" &
    SERVER_PID=$!
else
    echo "Using existing backend server."
fi

cleanup() {
    .venv/bin/python3 training_log.py finish-run 2>/dev/null || true
    if [ -n "${SERVER_PID:-}" ]; then
        kill "$SERVER_PID" 2>/dev/null || true
    fi
    rm -f .training.pid
}
trap cleanup EXIT

# Portable replacement for GNU `shuf` (not present on stock macOS)
portable_shuf() {
    local n=$1
    local lines=()
    while IFS= read -r line; do
        [ -n "$line" ] && lines+=("$line")
    done
    local count=${#lines[@]}
    for ((idx = count - 1; idx > 0; idx--)); do
        local j=$((RANDOM % (idx + 1)))
        local tmp="${lines[idx]}"
        lines[idx]="${lines[j]}"
        lines[j]="$tmp"
    done
    for ((idx = 0; idx < n && idx < count; idx++)); do
        echo "${lines[idx]}"
    done
}

# Keep only checkpoints whose conv1 input-channel count matches the current
# model.safetensors. The Rust opponent loader (self_play) is strict — it does
# NOT zero-pad like train.py — so a stale-arch checkpoint would hard-crash a
# league iteration. Reads candidate paths on stdin (one per line), prints the
# arch-compatible subset. Migrate stale checkpoints with migrate_pursuit.py.
compatible_checkpoints() {
    .venv/bin/python3 -c '
import sys, json, struct
def conv1_in(path):
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        return hdr["conv1.weight"]["shape"][1]
    except Exception:
        return None
ref = conv1_in("model.safetensors")
for line in sys.stdin:
    p = line.strip()
    if p and (ref is None or conv1_in(p) == ref):
        print(p)
'
}

# 0. Initialize & Auto-Restore Model
echo "Initializing/Checking model..."
# If resuming but model.safetensors is missing, restore latest checkpoint
if [ "$START_ITER" -gt 1 ] && [ ! -f "model.safetensors" ]; then
    # Restore only from THIS run. Taking the global latest by iteration silently
    # adopts another run's weights, which is worse than failing to resume.
    LATEST_CP=$(ls checkpoints/model_checkpoint_iter*_run${RUN_ID}_*.safetensors 2>/dev/null | sort -V | tail -n 1 || true)
    if [ -z "$LATEST_CP" ]; then
        LATEST_CP=$(ls checkpoints/run_${RUN_ID}_iter*_start.safetensors 2>/dev/null | sort -V | tail -n 1 || true)
    fi
    if [ -n "$LATEST_CP" ]; then
        echo "🔄 Resuming run $RUN_ID: restoring $(basename "$LATEST_CP") to model.safetensors"
        cp "$LATEST_CP" model.safetensors
    else
        UNTAGGED=$(ls checkpoints/model_checkpoint_iter*.safetensors 2>/dev/null | sort -V | tail -n 1 || true)
        if [ -n "$UNTAGGED" ]; then
            echo "ERROR: resuming run $RUN_ID at iteration $START_ITER but no checkpoint belongs to it." >&2
            echo "       Newest untagged checkpoint is $(basename "$UNTAGGED") (written before checkpoints" >&2
            echo "       carried a run id, or by a different run). Copy it to model.safetensors by hand if" >&2
            echo "       that is really the run you mean to continue." >&2
        else
            echo "ERROR: resuming run $RUN_ID at iteration $START_ITER with no model.safetensors and no checkpoint." >&2
        fi
        exit 1
    fi
fi
.venv/bin/python3 init_model.py

for ((i=START_ITER; i<START_ITER+ITERATIONS; i++))
do
    ITER_STARTED_AT=$(.venv/bin/python3 training_log.py now-iso)
    echo "=================================================="
    echo "Starting Iteration $i"
    echo "=================================================="
    
    # 1. League Training Logic (every LEAGUE_INTERVAL iterations, deterministic)
    # Check if we have checkpoints to play against
    OPPONENT_FLAG=""
    MATCH_TYPE="selfplay"

    # EXP_ELO_007: BOOTSTRAP=1 skips league matches — every training iteration
    # is pure Greedy demonstration data; the net is only measured by the gauge.
    if [ -z "${BOOTSTRAP:-}" ] && [ "$LEAGUE_INTERVAL" -gt 0 ] && [ $((i % LEAGUE_INTERVAL)) -eq 0 ] && [ -d "checkpoints" ] && [ "$(ls -A checkpoints)" ]; then
        # HISTORICAL-ONLY league selection: the latest checkpoint is ~the
        # current net, so playing it is mirror play with extra steps and
        # breaks no symmetry. Prefer genuinely old checkpoints; fall back to
        # anything that isn't the newest one.
        ALL_CPS_RAW=$(ls -t checkpoints/model_checkpoint_iter*.safetensors 2>/dev/null || true)
        # Drop arch-incompatible checkpoints so a league iteration degrades to
        # plain self-play instead of hard-crashing self_play's strict loader.
        ALL_CPS=$(echo "$ALL_CPS_RAW" | compatible_checkpoints)
        RAW_N=$(echo "$ALL_CPS_RAW" | grep -c . || true)
        CMP_N=$(echo "$ALL_CPS" | grep -c . || true)
        if [ "$RAW_N" -gt "$CMP_N" ]; then
            echo "⚠️  League: skipped $((RAW_N - CMP_N)) arch-incompatible checkpoint(s) (conv1 channels != current model.safetensors); migrate them with migrate_pursuit.py"
        fi
        HIST_CPS=$(echo "$ALL_CPS" | tail -n +6)
        NON_LATEST_CPS=$(echo "$ALL_CPS" | tail -n +2)

        if [ -n "$HIST_CPS" ]; then
             SELECTED_CP=$(echo "$HIST_CPS" | portable_shuf 1)
        elif [ -n "$NON_LATEST_CPS" ]; then
             SELECTED_CP=$(echo "$NON_LATEST_CPS" | portable_shuf 1)
        else
             SELECTED_CP=""
        fi

        if [ -n "$SELECTED_CP" ]; then
             OPPONENT_FLAG="--opponent $SELECTED_CP"
             MATCH_TYPE="league"
        fi
    fi

    # Heuristic-anchor games (selfplay iterations only; league already has an
    # asymmetric opponent). ANCHOR_FRAC is the STARTING rate of each
    # iteration's games played vs the network-free heuristic backend so
    # passivity actually loses and the relative value label carries signal;
    # it decays in-binary (see decay_crutch in self_play.rs) alongside
    # prior_heuristic_weight. ANCHOR_FRAC=0 disables.
    # Under MACRO_GEN the anchor's stated rationale is void: Greedy anchors
    # exist because Greedy is exactly what blend_heuristic_prior injects into
    # the net's root — and that blending is Gumbel-only. Anchor games there
    # are just macro-vs-Greedy blowouts diluting the cloning data, so the
    # default drops to 0 (override with ANCHOR_FRAC to opt back in).
    ANCHOR_FLAG=""
    if [ "$MATCH_TYPE" = "selfplay" ] && [ -z "${BOOTSTRAP:-}" ]; then
        if [ -n "${MACRO_GEN:-}" ]; then
            ANCHOR_FLAG="--anchor-frac ${ANCHOR_FRAC:-0}"
        else
            ANCHOR_FLAG="--anchor-frac ${ANCHOR_FRAC:-0.25}"
        fi
    fi

    # EXP_ELO_007: bootstrap mode — every game is Greedy-vs-Greedy demonstration
    # data (soft policy targets + TD labels recorded for BOTH seats); anchor
    # games are redundant while cloning, so ANCHOR_FLAG stays empty above.
    # Stage 3 (Aug 2026): MACRO_GEN=1 — macro-mcts (the repo's strongest
    # agent, NN-free) generates the games instead: one-hot behavior-cloning
    # policy targets for the executed ply + outcome/TD value labels, with the
    # tree's COMMITTED directive painted into the goal channels (not the
    # script's — they disagree on ~40-55% of turns). The trained value head
    # is the Stage-3 macro-leaf candidate; gate it with the registered paired
    # A/B (net leaf vs heuristic leaf) before it touches the tree.
    BACKEND_FLAG=""
    if [ -n "${MACRO_GEN:-}" ]; then
        # EXP_ELO_151: real-per-ply root candidates come from the main net's
        # own policy heads by default now (POLYFISH_NET_ROOT_SOURCE=main_net,
        # EXP_ELO_133's mechanism) instead of the CPU rank_plies heuristic --
        # Verdi's explicit "eat the cost, ship main_net now" call after a
        # fresh measurement confirmed EXP_ELO_133's Sep 7 finding still
        # holds: search's own override rate on the proposed candidates drops
        # 44.3%->13.1% (the net's proposals need far less correction), at a
        # real ~2.6x self-play throughput cost (41.77->16.00 moves/sec, same
        # recipe, today's binary). Set POLYFISH_NET_ROOT_SOURCE=cpu before
        # launching to opt back out to the old CPU-heuristic path (any value
        # other than exactly "main_net" falls through, per net_root.rs's own
        # check) -- scoped to MACRO_GEN since Gumbel never reads this var.
        export POLYFISH_NET_ROOT_SOURCE="${POLYFISH_NET_ROOT_SOURCE:-main_net}"
        # MACRO_LEAF=net makes the tree consult the network at its leaves (and
        # supplies a turn-level root value for the TD bootstrap). Until these
        # flags existed the backend silently ran MacroParams::default(), i.e.
        # the heuristic leaf, no matter what the run intended.
        # sims=64/k=6 (Aug 18, Verdi): EXP_ELO_033b found sims=64 alone at
        # k=4 didn't help (depth saturated at 32 with only ~4 live
        # candidates); raising k too means more candidates competing for the
        # same sim budget, which is a different regime -- see EXP_ELO_061.
        # EXP_ELO_065 (Aug 21): measured 4.5-6.7x self-play throughput with
        # no detected behavioral cost at n=128 vs Greedy by skipping Δφ
        # scoring in the tree's OWN internal rollouts (score_move alone
        # there; the one real per-ply commit stays exact). Unset by default
        # -- current behavior -- set MACRO_ROLLOUT_LAMBDA=0.0 to use it.
        MACRO_ROLLOUT_LAMBDA_FLAG=""
        if [ -n "${MACRO_ROLLOUT_LAMBDA:-}" ]; then
            MACRO_ROLLOUT_LAMBDA_FLAG="--macro-rollout-lambda ${MACRO_ROLLOUT_LAMBDA}"
        fi
        # EXP_ELO_125 piece 3 (2026-09-05): train the macro_stance/
        # macro_order heads by default under MACRO_GEN -- precondition for
        # --macro-root-prior-w to consume a meaningfully-trained prior
        # instead of near-random weights. Scoped to MACRO_GEN only (not
        # exported unconditionally at script top): train.py pays a second
        # forward pass whenever either weight is nonzero, regardless of
        # whether the data has any macro_stance/macro_order supervision --
        # a real, if modest, wasted cost for plain Gumbel-backend runs that
        # never capture these labels at all. Validated matched-pair:
        # macro_stance_loss stable ~1.00-1.01 across 10 iterations, no
        # collapse (the pre-fix EXP_ELO_066/067 -18.75pp regression is
        # fully resolved by the goal-blind fix). Override to 0.0 for a
        # control arm.
        export MACRO_STANCE_W=${MACRO_STANCE_W:-1.0}
        export MACRO_ORDER_W=${MACRO_ORDER_W:-1.0}
        # EXP_ELO_066 (Aug 21): PUCT-style prior at the search root from the
        # macro_stance/macro_order head. Default 0.05 as of EXP_ELO_125
        # piece 3's 2026-09-05 validation, now that the head is trained
        # goal-blind by default (MACRO_STANCE_W/MACRO_ORDER_W above) and the
        # prior is confirmed mechanically safe (flat win-rate, no repeat of
        # the pre-fix collapse). Always passed explicitly (not conditionally
        # omitted) so this script's actual behavior never silently depends
        # on self_play's own CLI default staying in sync. Override to 0.0
        # for a control arm.
        MACRO_ROOT_PRIOR_FLAG="--macro-root-prior-w ${MACRO_ROOT_PRIOR_W:-0.05}"
        # EXP_ELO_125 (piece 4): cheap NN rollout estimator. Default
        # w=1.0/min_depth=1 as of the 2026-09-05 validation: 50.0%/50.0%
        # win rate (zero measured cost) with a confirmed ~3.0x per-move
        # speedup -- ships as the new default, not opt-in. Override
        # MACRO_ROLLOUT_NN_W=0.0 for a control arm.
        MACRO_ROLLOUT_NN_FLAG="--macro-rollout-nn-w ${MACRO_ROLLOUT_NN_W:-1.0} --macro-rollout-nn-min-depth ${MACRO_ROLLOUT_NN_MIN_DEPTH:-1}"
        # EXP_ELO_152 (Sep 13): wave-batching (built+unit-tested Sep 9,
        # 996daf38..b6605d1b, never measured until this entry). Default 64
        # = production's own --macro-sims, so one real turn decision's
        # entire sims budget resolves in ONE wave instead of up to 64
        # sequential ones -- the win is eliminating redundant per-wave
        # CPU setup/dedup-bookkeeping, NOT bigger GPU batches (avg_batch
        # barely moves, 2.92->3.24 measured). Validated both required
        # gates before shipping: throughput +46% (self_play, actors=16:
        # 82.50->120.28 moves/sec) to +5% (arena's higher-concurrency
        # reading -- magnitude is concurrency-dependent, not yet fully
        # reconciled); quality flat (arena n=200 paired eval_seeds:
        # 51.0%/49.0%, inside the ~7-8pp noise floor). An intermediate
        # value is NOT safe to assume interpolates -- leaf_batch=8
        # measured a -28% REGRESSION (wave overhead exceeds the thin
        # batching gain below leaf_batch≈macro_sims). Verdi's explicit
        # "let's turn it on" call. Override MACRO_LEAF_BATCH=1 to revert
        # to the pre-152 strictly-sequential sim loop for a control arm.
        MACRO_LEAF_BATCH_FLAG="--macro-leaf-batch ${MACRO_LEAF_BATCH:-64}"
        BACKEND_FLAG="--search-backend macro-mcts --macro-leaf ${MACRO_LEAF:-net-asym} --macro-sims ${MACRO_SIMS:-64} --macro-k ${MACRO_K:-6} $MACRO_ROLLOUT_LAMBDA_FLAG $MACRO_ROOT_PRIOR_FLAG $MACRO_ROLLOUT_NN_FLAG $MACRO_LEAF_BATCH_FLAG"
        echo "🌲 MACRO_GEN=1 (Stage 3): macro-mcts generates self-play games (behavior cloning + on-distribution value labels), leaf=${MACRO_LEAF:-net-asym} sims=${MACRO_SIMS:-64} k=${MACRO_K:-6} rollout_lambda=${MACRO_ROLLOUT_LAMBDA:-default} root_prior_w=${MACRO_ROOT_PRIOR_W:-0.05} rollout_nn_w=${MACRO_ROLLOUT_NN_W:-1.0}/depth${MACRO_ROLLOUT_NN_MIN_DEPTH:-1} macro_stance_w=${MACRO_STANCE_W} macro_order_w=${MACRO_ORDER_W} macro_leaf_batch=${MACRO_LEAF_BATCH:-64}."

        # EXP_ELO_061 (Aug 2026): ACTORS=128 below is tuned for the eval-server-
        # bound Gumbel/net-leaf path, where actors park (no CPU) awaiting a
        # reply and oversubscribing past core count is free. A heuristic-leaf
        # macro-mcts actor never touches the eval server (EVAL_SERVER_STATS
        # shows forwards=0) -- it's 100% CPU the whole time it runs, so 128 raw
        # OS threads on a 14-core M3 Max is pure scheduler contention, not
        # useful work. Profiling at the real training argv (macro-sims=64,
        # macro-k=6, goal-channels) found semaphore_wait_trap alone eating more
        # sampled time than any single application function. Auto-scale down
        # to core count unless the user explicitly set -a/-b/-c. Net-driven
        # leaves (net/net-asym/net-asym-paint, the default since the
        # net-driven-search push) ARE eval-server-bound, so this must only
        # fire for the heuristic leaf specifically, not just "unset".
        if [ "${MACRO_LEAF:-net-asym}" = "heuristic" ] && [ "${ACTORS_SET:-false}" != true ]; then
            CORE_COUNT=$(sysctl -n hw.physicalcpu 2>/dev/null || nproc 2>/dev/null || echo 14)
            ACTORS=$CORE_COUNT
            echo "🐌 Heuristic-leaf macro-mcts: auto-scaling actors to core count ($ACTORS) instead of the GPU-tuned default -- override with -a N if measured otherwise."
        fi
    elif [ -n "${BOOTSTRAP:-}" ]; then
        BACKEND_FLAG="--search-backend greedy"
    fi

    # A heuristic-leaf macro run reports no root value, so every n-step return
    # bootstraps with 0.0 and the labels are systematically truncated. `mc`
    # carries that weight to the terminal return instead; under a net leaf the
    # root value exists and the flag never fires, so the default is safe there.
    if [ -n "${TD_MISSING_BOOTSTRAP:-}" ]; then
        TD_MISSING="$TD_MISSING_BOOTSTRAP"
    elif [ -n "${MACRO_GEN:-}" ]; then
        TD_MISSING="mc"
    else
        TD_MISSING="zero"
    fi
    TD_MISSING_FLAG="--td-missing-bootstrap $TD_MISSING"

    # EXP_ELO_006: label-only relative weight for TD labels; unset = binary
    # default (reward::REL_W), in-tree backup unaffected either way.
    LABEL_REL_W_FLAG=""
    if [ -n "${LABEL_REL_W:-}" ]; then
        LABEL_REL_W_FLAG="--label-rel-w $LABEL_REL_W"
    fi

    # EXP_ELO_138: dose (0.0-1.0) on de-meaning the TD window reward's
    # delta_abs term against its measured population-average per-turn
    # growth. Unset = binary default (0.0, no-op, production labels).
    LABEL_ABS_DEBIAS_FLAG=""
    if [ -n "${LABEL_ABS_DEBIAS:-}" ]; then
        LABEL_ABS_DEBIAS_FLAG="--label-abs-debias $LABEL_ABS_DEBIAS"
    fi

    # EXP_ELO_140: dose (0.0-1.0) re-centering the TD bootstrap SOURCE
    # (root_value itself) against a per-turn table this run's own self_play
    # process measures and updates every generation. Unset = binary default
    # (0.0, no-op, production labels); VALUE_RECENTER_TABLE is required for
    # the dose to have any effect (read/written by self_play, not this script).
    VALUE_RECENTER_FLAG=""
    if [ -n "${VALUE_RECENTER_DOSE:-}" ]; then
        VALUE_RECENTER_FLAG="--value-recenter-dose $VALUE_RECENTER_DOSE"
    fi
    if [ -n "${VALUE_RECENTER_TABLE:-}" ]; then
        VALUE_RECENTER_FLAG="$VALUE_RECENTER_FLAG --value-recenter-table $VALUE_RECENTER_TABLE"
    fi

    # EXP_ELO_141: weight (0.0-1.0) blending the TD bootstrap toward
    # root_own_value (pre-search, no in-tree shaping) instead of root_value
    # (post-search Q). Unset = binary default (0.0, no-op, production
    # labels). self_play auto-forces POLYFISH_MACRO_ROOT_OWN_VALUE=1 on
    # when this is > 0.0 — no separate env var needed here.
    BOOTSTRAP_OWN_W_FLAG=""
    if [ -n "${BOOTSTRAP_OWN_W:-}" ]; then
        BOOTSTRAP_OWN_W_FLAG="--bootstrap-own-w $BOOTSTRAP_OWN_W"
    fi

    # EXP_ELO_016: development-potential shaping weights — label snapshots
    # (SHAPE_W_LABEL) and the in-tree Gumbel backup (SHAPE_W_TREE) are
    # threaded separately. Unset = 0 = raw score deltas (legacy).
    SHAPE_FLAGS=""
    if [ -n "${SHAPE_W_LABEL:-}" ]; then
        SHAPE_FLAGS="--shape-w-label $SHAPE_W_LABEL"
    fi
    if [ -n "${SHAPE_W_TREE:-}" ]; then
        SHAPE_FLAGS="$SHAPE_FLAGS --shape-w-tree $SHAPE_W_TREE"
    fi

    # EXP_ELO_018: isolated pursuit-progress shaping weights — label
    # (PURSUIT_W_LABEL) and in-tree backup (PURSUIT_W_TREE), independent of
    # the SHAPE_W_* development weights. Unset = 0 = off.
    if [ -n "${PURSUIT_W_LABEL:-}" ]; then
        SHAPE_FLAGS="$SHAPE_FLAGS --pursuit-w-label $PURSUIT_W_LABEL"
    fi
    if [ -n "${PURSUIT_W_TREE:-}" ]; then
        SHAPE_FLAGS="$SHAPE_FLAGS --pursuit-w-tree $PURSUIT_W_TREE"
    fi

    # EXP_ELO_020: DAgger expert dose — blend Greedy's ranking at the model's
    # own states into the policy target. Unset = 0 = off.
    if [ -n "${DAGGER_ALPHA:-}" ]; then
        SHAPE_FLAGS="$SHAPE_FLAGS --dagger-alpha $DAGGER_ALPHA"
    fi

    # EXP_ELO_017: unfreeze the opponent during in-tree EndTurn crossings —
    # training-data generation only. Gauges/arena always search frozen (see
    # arena.rs's hardcoded Some(false)), so no prior strength reading is
    # ever confounded by this flag. UNFREEZE_OPPONENT=1 to enable.
    UNFREEZE_FLAG=""
    if [ "${UNFREEZE_OPPONENT:-0}" = "1" ]; then
        UNFREEZE_FLAG="--unfreeze-opponent"
    fi

    # Final phase-out of both heuristic crutches (search-prior blend +
    # anchor games): both decay to a 10% floor and hold there until this
    # EFF_ITER-relative cutoff, then hard-cut to 0. 150 is a starting point
    # (past curriculum maturity at iter 75 and the floor point at ~53, well
    # inside a default 500-iteration run) — validate/adjust via the
    # hypothesis-driven loop, not a measured value. Ideally this would
    # instead be gated on the model consistently beating the heuristic-only
    # backend (see EXP 10's arena ladder); until that gate is wired up,
    # DECAY_LAST_ITER is the fallback trigger.
    DECAY_LAST_ITER_FLAG="--decay-last-iter ${DECAY_LAST_ITER:-150}"

    # beta on sigma(Q), in-tree and in the exported policy targets. sigma's own
    # scale grows with visits, so this is the dial that makes a bigger --mcts-iters
    # pay off; damping it cancels the budget (EXP_ELO_023 ladder was measured at
    # 1.0). Ramp is RUN-relative (loop iteration i, not EFF_ITER), so on a resumed
    # or ITER_OFFSET-shifted run it re-imposes a warmup the model already earned —
    # hence default off. Set VALUE_TRUST_RAMP_ITERS=30 for a from-scratch model.
    # VALUE_TRUST_CAP env caps the ramp's destination (e.g. from calibration).
    VALUE_TRUST=$(awk -v i="$i" -v r="${VALUE_TRUST_RAMP_ITERS:-1}" -v cap="${VALUE_TRUST_CAP:-1.0}" \
        'BEGIN { t = i / r; if (t > 1) t = 1; t = t * cap; printf "%.3f", t }')

    # Dynamically fetch parameters from config.json (set by dashboard UI).
    # -n on the command line is an explicit override and must survive the
    # whole run — it must not be re-clobbered by config.json each iteration.
    if [ -f "config.json" ]; then
        GAMEMODE=$(json_get gamemode 2 < config.json)
        if [ "${MCTS_ITERS_SET:-false}" != true ]; then
            MCTS_ITERS=$(json_get mctsIters 64 < config.json)
        fi
        # Parse tribes array into bash array safely
        TRIBE_LIST=()
        while IFS= read -r line; do
            if [ -n "$line" ]; then
                TRIBE_LIST+=("$line")
            fi
        done < <(json_array_values tribes < config.json)
    else
        GAMEMODE=2
    fi

    # Fallback to defaults if parsing failed or file missing
    if [ ${#TRIBE_LIST[@]} -eq 0 ]; then
        TRIBE_LIST=("Imperius" "Imperius")
    fi

    # Shuffle and pick top 2
    SELECTED_TRIBES=($(printf "%s\n" "${TRIBE_LIST[@]}" | portable_shuf 2))
    TRIBE1=${SELECTED_TRIBES[0]}
    TRIBE2=${SELECTED_TRIBES[1]}
    
    # EFF_ITER pacing is keyed to GAMES seen, not loop count, and still drives
    # the heuristic-prior/anchor-frac decay ramps (self_play's turn-count
    # curriculum was dropped — max_turns is now a flat 50, see self_play.rs).
    # ITER_OFFSET (env, default 0) shifts the schedule forward — e.g.
    # ITER_OFFSET=76 starts with the heuristic prior mostly annealed, for
    # resuming from a behavior-cloned model.
    EFF_ITER=$(awk -v i="$i" -v b="$BASELINE_GAMES" -v g="$NUM_GAMES" \
        'BEGIN { print int((i - 1) * g / b) + 1 }')
    EFF_ITER=$((EFF_ITER + ${ITER_OFFSET:-0}))

    # EXP_ELO_002: hold anchor_frac at its starting rate until the model has
    # crossed 50% vs the greedy anchor. The gauge block persists the crossing
    # EFF_ITER into .anchor_decay_start; until then, passing the current
    # EFF_ITER keeps the anchor decay exponent at 0 (no decay, no cutover).
    if [ -n "$ANCHOR_FLAG" ]; then
        if [ -f .anchor_decay_start ]; then
            ANCHOR_DECAY_START=$(cat .anchor_decay_start)
        else
            ANCHOR_DECAY_START=$EFF_ITER
        fi
        ANCHOR_FLAG="$ANCHOR_FLAG --anchor-decay-start $ANCHOR_DECAY_START"
    fi

    # One-line config echo so silent env misconfigurations (ITER_OFFSET,
    # LABEL_REL_W, BOOTSTRAP) are visible in the log — EXP_ELO_006 post-mortem:
    # two runs voided by a missing ITER_OFFSET that nothing surfaced.
    echo "CONFIG iter=$i eff_iter=$EFF_ITER iter_offset=${ITER_OFFSET:-0} match=$MATCH_TYPE backend=${BACKEND_FLAG:---search-backend gumbel} anchor='${ANCHOR_FLAG}' td_w=${TD_W:-0.7} td_lambda=${TD_LAMBDA:-0.8} label_rel_w=${LABEL_REL_W:-default} label_abs_debias=${LABEL_ABS_DEBIAS:-0} value_recenter_dose=${VALUE_RECENTER_DOSE:-0} value_recenter_table=${VALUE_RECENTER_TABLE:-none} bootstrap_own_w=${BOOTSTRAP_OWN_W:-0} calib_loss_w=${CALIB_LOSS_W:-0} pov_consistency_w=${POV_CONSISTENCY_W:-0} wl_labels=${WL_LABELS:-0} td_missing=${TD_MISSING} goal_channels=${GOAL_CHANNELS:-0} goal_w_tree=${GOAL_W_TREE:-1} shape_w_label=${SHAPE_W_LABEL:-0} shape_w_tree=${SHAPE_W_TREE:-0} pursuit_w_label=${PURSUIT_W_LABEL:-0} pursuit_w_tree=${PURSUIT_W_TREE:-0} unfreeze_opponent=${UNFREEZE_OPPONENT:-0} dagger_alpha=${DAGGER_ALPHA:-0} value_trust=$VALUE_TRUST games=${NUM_GAMES}x${SELF_PLAY_LOOPS} mcts=$MCTS_ITERS gauge_mcts=${GAUGE_MCTS:-$MCTS_ITERS} gauge_gumbel_scale=${GAUGE_GUMBEL_SCALE:-0} k=$GUMBEL_K kl_ref_model=${KL_REF_MODEL:-none} kl_ref_weight=${KL_REF_WEIGHT:-0} macro_stance_w=${MACRO_STANCE_W:-0} macro_order_w=${MACRO_ORDER_W:-0} macro_root_prior_w=${MACRO_ROOT_PRIOR_W:-0} macro_rollout_nn_w=${MACRO_ROLLOUT_NN_W:-0} net_root_source=${POLYFISH_NET_ROOT_SOURCE:-off} macro_leaf_batch=${MACRO_LEAF_BATCH:-off}"

    SP_LOG=$(mktemp)
    for ((sp=1; sp<=SELF_PLAY_LOOPS; sp++)); do
        if [ "$SELF_PLAY_LOOPS" -gt 1 ]; then
            echo "🎲 Self-play pass $sp/$SELF_PLAY_LOOPS (-g $NUM_GAMES each)"
        fi
        "$SELF_PLAY_BIN" --num-games $NUM_GAMES --mcts-iters $MCTS_ITERS --gumbel-k $GUMBEL_K --actors $ACTORS --eval-servers $EVAL_SERVERS $REWARD_FLAG $WL_FLAG $GOAL_FLAG $OPPONENT_FLAG $ANCHOR_FLAG $BACKEND_FLAG $DECAY_LAST_ITER_FLAG --td-w "${TD_W:-0.7}" --td-lambda "${TD_LAMBDA:-0.8}" $TD_MISSING_FLAG --outcome-scale "${OUTCOME_SCALE:-3.0}" $LABEL_REL_W_FLAG $LABEL_ABS_DEBIAS_FLAG $VALUE_RECENTER_FLAG $BOOTSTRAP_OWN_W_FLAG $SHAPE_FLAGS $UNFREEZE_FLAG --value-trust "$VALUE_TRUST" --tribe1 "$TRIBE1" --tribe2 "$TRIBE2" --iteration "$EFF_ITER" --gamemode "$GAMEMODE" | tee "$SP_LOG"
        SP_STATUS=${PIPESTATUS[0]}
        if [ "$SP_STATUS" -ne 0 ]; then
            echo "Self-play failed with exit code $SP_STATUS" >&2
            rm -f "$SP_LOG"
            exit "$SP_STATUS"
        fi
    done
    rm -f "$SP_LOG"
    
    GAME_JSON=$(.venv/bin/python3 training_log.py parse-self-play)
    GAMES_FILE=$(echo "$GAME_JSON" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin).get('games_file',''))")
    
    # 2. Training
    # Stream train.py's output live (batch/epoch progress) instead of buffering
    # it silently until the process exits. Metrics are read from the sidecar
    # JSON file after train.py finishes.
    .venv/bin/python3 train.py
    TRAIN_STATUS=$?
    TRAIN_JSON=$(.venv/bin/python3 training_log.py parse-train)
    if [ "$TRAIN_STATUS" -ne 0 ]; then
        echo "Training failed with exit code $TRAIN_STATUS" >&2
        exit "$TRAIN_STATUS"
    fi
    LOSS=$(echo "$TRAIN_JSON" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin).get('loss',''))")

    # 3. Log
    # Record the configuration this iteration actually ran at. config.json is
    # re-read inside this loop, so a dashboard edit shifts a run mid-flight;
    # without this the CSV cannot say which iterations ran under which settings
    # (audit M5). The tribe pair matters most: it is reshuffled every iteration
    # and its block effect on the behaviour metrics rivals the whole campaign's
    # measured improvement.
    ITER_CONFIG=$(TRIBE1="$TRIBE1" TRIBE2="$TRIBE2" MCTS_ITERS="$MCTS_ITERS" \
        GUMBEL_K="$GUMBEL_K" NUM_GAMES="$NUM_GAMES" GAMEMODE="$GAMEMODE" \
        ANCHOR_FRAC_EFF="$([ -n "$ANCHOR_FLAG" ] && echo "${ANCHOR_FRAC:-0.25}" || echo 0)" \
        VALUE_TRUST="$VALUE_TRUST" DETACH="${DETACH_VALUE_TRUNK:-}" \
        .venv/bin/python3 -c 'import json, os; print(json.dumps({
            "tribe1": os.environ["TRIBE1"], "tribe2": os.environ["TRIBE2"],
            "mcts_iters": os.environ["MCTS_ITERS"], "gumbel_k": os.environ["GUMBEL_K"],
            "num_games": os.environ["NUM_GAMES"], "gamemode": os.environ["GAMEMODE"],
            "anchor_frac": os.environ["ANCHOR_FRAC_EFF"], "value_trust": os.environ["VALUE_TRUST"],
            "detach_value_trunk": os.environ["DETACH"],
        }))')
    .venv/bin/python3 training_log.py append-row \
        --run-id "$RUN_ID" \
        --iter-started-at "$ITER_STARTED_AT" \
        --iteration "$i" \
        --games-file "$GAMES_FILE" \
        --game-json "$GAME_JSON" \
        --train-json "$TRAIN_JSON" \
        --config-json "$ITER_CONFIG" \
        --match-type "$MATCH_TYPE"
    AVG_SCORE=$(echo "$GAME_JSON" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin).get('avg_score',''))")
    AVG_CAPTURES=$(echo "$GAME_JSON" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin).get('avg_captures',''))")
    AVG_HARVESTS=$(echo "$GAME_JSON" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin).get('avg_harvests',''))")
    AVG_BUILDS=$(echo "$GAME_JSON" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin).get('avg_builds',''))")
    AVG_RESEARCH=$(echo "$GAME_JSON" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin).get('avg_research',''))")
    AVG_ATTACKS=$(echo "$GAME_JSON" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin).get('avg_attacks',''))")
    AVG_REVEALED_TILES=$(echo "$GAME_JSON" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin).get('avg_revealed_tiles',''))")
    AVG_CAPTURED_TILES=$(echo "$GAME_JSON" | .venv/bin/python3 -c "import sys,json; print(json.load(sys.stdin).get('avg_captured_tiles',''))")
    echo "Iteration $i complete. Type: $MATCH_TYPE | Avg: $AVG_SCORE | Loss: $LOSS"
    echo "  -> STATS/GAME: Captures: $AVG_CAPTURES | Harvests: $AVG_HARVESTS | Builds: $AVG_BUILDS | Tech: $AVG_RESEARCH | Attacks: $AVG_ATTACKS | Revealed: $AVG_REVEALED_TILES | Owned: $AVG_CAPTURED_TILES"
    
    # 4. Checkpoint (every CHECKPOINT_EVERY iterations ≈ every 50*BASELINE_GAMES games)
    if [ $((i % CHECKPOINT_EVERY)) -eq 0 ]; then
        TS=$(date +%Y%m%d_%H%M%S)
        echo "Creating checkpoint for iteration $i (Timestamp: $TS)..."
        cp model.safetensors "checkpoints/model_checkpoint_iter${i}_run${RUN_ID}_${TS}.safetensors"
    fi
    
    # Smart Pruning: Keep recent density and historical milestones
    # This keeps:
    # - Last 50 checkpoints (for fine-tuned self-play)
    # - Every 100th checkpoint forever (for long-term diversity)
    # - Iteration 1 (baseline)
    ALL_FILES=$(ls -t checkpoints/model_checkpoint_iter*.safetensors 2>/dev/null || true)
    if [ -n "$ALL_FILES" ]; then
        idx=0
        echo "$ALL_FILES" | while read -r FILE; do
            idx=$((idx + 1))
            # Extract iteration number from filename
            # [0-9][0-9]* not [0-9]\+: BSD sed's BRE has no \+, so on the macOS
            # training box ITER_VAL parsed empty and every milestone past the
            # newest 50 was pruned (#37).
            ITER_VAL=$(echo "$FILE" | sed -n 's/.*iter\([0-9][0-9]*\)_.*/\1/p')
            
            KEEP=false
            if [ $idx -le 50 ]; then
                # Keep the last 50 most recent
                KEEP=true
            elif [ -n "$ITER_VAL" ]; then
                # Keep historical milestones (games-based spacing; checkpoints
                # from runs with a different -g prune on this run's spacing)
                if [ $((ITER_VAL % MILESTONE_EVERY)) -eq 0 ] || [ "$ITER_VAL" -eq 1 ]; then
                    KEEP=true
                fi
            fi
            
            if [ "$KEEP" = false ]; then
                rm "$FILE"
            fi
        done
    fi

    # 5. Strength gauge (EXP 10/11): paired arena reading vs eval_seeds.json.
    # Verdi, Sep 7 2026: deliberately NOT reading the ladder's active anchor
    # for the time being (ladder.py still owns ladder.json's readings/verdict
    # history via the `record` call below, just not anchor SELECTION) --
    # always gauge against plain Greedy instead, unconditionally. This also
    # means the ANCHOR_NAME = "greedy" check below (anchor-frac decay clock)
    # now actually fires, where it silently never did while the ladder's
    # tracked anchor was a stale non-greedy checkpoint.
    GAUGE_EVERY=$([ "$GAUGE_INTERVAL" -gt 0 ] && echo "$GAUGE_INTERVAL" || echo "$LEAGUE_INTERVAL")
    if [ "$GAUGE_EVERY" -gt 0 ] && [ $((i % GAUGE_EVERY)) -eq 0 ]; then
        ANCHOR_PATH=""
        ANCHOR_NAME="greedy"
        GAUGE_LOG=$(mktemp)

        # Readings are only comparable at a FIXED budget — sigma(Q)'s scale grows
        # with visits, so a reading at a new --mcts-iters moves for free (the
        # EXP_ELO_023 ladder spans 44.3% at n=64 to 58.0% at n=2048). Pin
        # GAUGE_MCTS to keep the ladder on one rung while training budget varies.
        GAUGE_MCTS_EFF="${GAUGE_MCTS:-$MCTS_ITERS}"

        # EXP_ELO_127 (Verdi, 2026-09-06): the gauge used to run on the Gumbel
        # backend regardless of what self_play/the live server actually
        # deploy (macro-mcts, net-asym leaf, by default since the net-driven-
        # search push) — it was measuring a search process nobody ships
        # anymore. It also used random/incrementing seeds, whose map-
        # generation variance swamps small behavioral effects (EXP_GATE_001).
        # Both fixed at once: mirror self_play's exact production recipe for
        # config 1, and read from eval_seeds.json (deterministic, no Gumbel
        # RNG, ~1-2pp resolution) instead of random seeds.
        # ⚠️ Readings before this date used a different backend AND a
        # different seed source — do not compare across this boundary.
        # $1 = opponent model path ("" = greedy backend), $2 = seeds (games x2),
        # $3 = per-turn stats dump dir (optional; summarized into the reading)
        GAUGE_MACRO_FLAGS="--macro-leaf1 net-asym --macro-sims1 ${GAUGE_MCTS_EFF} --macro-k1 6 \
                --macro-root-prior-w1 0.05 --macro-rollout-nn-w1 1.0 --macro-rollout-nn-min-depth1 1"

        run_gauge_match () {
            GAUGE_STATS_DIR="$3"
            DUMP_FLAG=""
            if [ -n "$GAUGE_STATS_DIR" ]; then
                DUMP_FLAG="--dump-stats-dir $GAUGE_STATS_DIR"
            fi
            if [ -z "$1" ]; then
                "$ARENA_BIN" --model1 model.safetensors --model2 model.safetensors \
                    --backend1 macro-mcts $GAUGE_MACRO_FLAGS --backend2 greedy \
                    --mcts "$GAUGE_MCTS_EFF" --seed-file eval_seeds.json $DUMP_FLAG \
                    --games "$2" --gamemode "$GAMEMODE" | tee "$GAUGE_LOG"
            else
                "$ARENA_BIN" --model1 model.safetensors --model2 "$1" \
                    --backend1 macro-mcts $GAUGE_MACRO_FLAGS \
                    --backend2 macro-mcts --macro-leaf2 net-asym --macro-sims2 "${GAUGE_MCTS_EFF}" \
                    --macro-k2 6 --macro-root-prior-w2 0.05 --macro-rollout-nn-w2 1.0 \
                    --macro-rollout-nn-min-depth2 1 \
                    --mcts "$GAUGE_MCTS_EFF" --seed-file eval_seeds.json $DUMP_FLAG \
                    --games "$2" --gamemode "$GAMEMODE" | tee "$GAUGE_LOG"
            fi
            GAUGE_W=$(sed -n 's/^Config 1 Wins: \([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_L=$(sed -n 's/^Config 2 Wins: \([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_D=$(sed -n 's/^Draws: *\([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_S1=$(sed -n 's/^Avg Score Config 1: \([0-9.][0-9.]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_S2=$(sed -n 's/^Avg Score Config 2: \([0-9.][0-9.]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_WP1=$(sed -n 's/^Config 1 Wins as P1: \([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_WP2=$(sed -n 's/^Config 1 Wins as P2: \([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_BACKEND=$(sed -n 's/.*| eval \([a-z]*\).*/\1/p' "$GAUGE_LOG" | head -1)
        }

        # Snapshot the exact model each reading measures — without this, peaks
        # between run-start snapshots are unrecoverable (EXP_ELO_007 lost its
        # 45.3% iter-25 clone to a 28% iter-30 overwrite).
        GAUGE_SNAPSHOT="checkpoints/gauge_${RUN_ID}_iter${i}.safetensors"
        cp model.safetensors "$GAUGE_SNAPSHOT"

        # Sep 9 2026 (post-EXP_ELO_139 confirmatory gauge): default bumped
        # 32->100 (the full eval_seeds.json set, 200 games swapped). The
        # n=64 in-training reads this default used to produce resolve
        # ~10pp+ and drove a false "promising" EXP_ELO_139 call that a
        # full-set n=200 re-read (~1-2pp resolution) reversed. Override
        # with GAUGE_GAMES for a cheaper/faster read when precision isn't
        # the point (e.g. a quick sanity check mid-development).
        run_gauge_match "$ANCHOR_PATH" "${GAUGE_GAMES:-100}" "replays/gauge_stats/${RUN_ID}_iter${i}"
        if [ -n "$GAUGE_W" ] && [ -n "$GAUGE_L" ]; then
            VERDICT=$(.venv/bin/python3 ladder.py record --kind gauge \
                --run-id "$RUN_ID" --iteration "$i" \
                --wins "$GAUGE_W" --losses "$GAUGE_L" --draws "${GAUGE_D:-0}" \
                --avg-score-model "${GAUGE_S1:-0}" --avg-score-opponent "${GAUGE_S2:-0}" \
                --mcts "$GAUGE_MCTS_EFF" --gumbel-k "$GUMBEL_K" --eval-backend "${GAUGE_BACKEND:-}" \
                --wins-p1 "${GAUGE_WP1:-0}" --wins-p2 "${GAUGE_WP2:-0}" \
                --model-path "$GAUGE_SNAPSHOT" \
                --actual-opponent "$ANCHOR_NAME" \
                --stats-dir "$GAUGE_STATS_DIR")
            echo "GAUGE: $VERDICT"
            GAUGE_ACTION=$(echo "$VERDICT" | jq -r '.action')

            # EXP_ELO_002: first >=50% reading vs the greedy anchor starts
            # the anchor-frac decay clock (EFF_ITER units, matching
            # --anchor-decay-start above). Not during BOOTSTRAP (EXP_ELO_007):
            # crossing 50% while cloning doesn't graduate the RL model — the
            # decay clock belongs to the released phase-2 run.
            # NO_ANCHOR_DECAY=1 gates the write entirely (EXP_ELO_009): runs
            # that must hold anchor at 1.0 even while scoring >=50%.
            if [ -z "${BOOTSTRAP:-}" ] && [ -z "${NO_ANCHOR_DECAY:-}" ] && [ ! -f .anchor_decay_start ] && [ "$ANCHOR_NAME" = "greedy" ]; then
                CROSSED=$(awk -v w="$GAUGE_W" -v l="$GAUGE_L" -v d="${GAUGE_D:-0}" \
                    'BEGIN { n = w + l + d; if (n > 0 && (w + d / 2) / n >= 0.5) print 1; else print 0 }')
                if [ "$CROSSED" = "1" ]; then
                    echo "$EFF_ITER" > .anchor_decay_start
                    echo "GAUGE: crossed 50% vs greedy at EFF_ITER $EFF_ITER — anchor-frac decay clock started (EXP_ELO_002)"
                fi
            fi

            if [ "$GAUGE_ACTION" = "freeze" ]; then
                TS=$(date +%Y%m%d_%H%M%S)
                NEW_ANCHOR="checkpoints/anchor_iter${i}_${TS}.safetensors"
                cp model.safetensors "$NEW_ANCHOR"
                echo "GAUGE: >=80% vs active anchor — freezing $NEW_ANCHOR, link match (n=64)..."
                run_gauge_match "$ANCHOR_PATH" 64 "replays/gauge_stats/${RUN_ID}_iter${i}_link"
                .venv/bin/python3 ladder.py freeze --run-id "$RUN_ID" --iteration "$i" \
                    --path "$NEW_ANCHOR" --model-path "$NEW_ANCHOR" \
                    --wins "${GAUGE_W:-0}" --losses "${GAUGE_L:-0}" --draws "${GAUGE_D:-0}" \
                    --avg-score-model "${GAUGE_S1:-0}" --avg-score-opponent "${GAUGE_S2:-0}"
            elif [ "$GAUGE_ACTION" = "stop" ]; then
                rm -f "$GAUGE_LOG"
                if [ -n "${IGNORE_PLATEAU:-}" ]; then
                    echo "=================================================="
                    echo "PLATEAU flagged at iteration $i (two consecutive"
                    echo "8-reading/40-iteration windows with no gain vs the"
                    echo "active anchor) -- IGNORE_PLATEAU=1 set, continuing"
                    echo "anyway. Since EXP_ELO_127 this gauge always runs"
                    echo "backend1=macro-mcts vs backend2=greedy (ANCHOR_PATH"
                    echo "is hardcoded empty), so it DOES measure the same"
                    echo "macro policy/value heads MACRO_GEN trains -- this is"
                    echo "not an orthogonal-proxy false positive, it's a real"
                    echo "no-further-gain-vs-greedy signal being overridden"
                    echo "deliberately. ladder.json still records the reading"
                    echo "normally either way."
                    echo "=================================================="
                else
                    echo "=================================================="
                    echo "PLATEAU STOP at iteration $i: two consecutive"
                    echo "8-reading/40-iteration windows with no gain vs the"
                    echo "active anchor (see ladder.json)."
                    echo "Set IGNORE_PLATEAU=1 to keep going anyway."
                    echo "=================================================="
                    break
                fi
            fi

            # Audit block every 5th gauge: greedy + one retired anchor,
            # rotating — observed vs chain-predicted win rate flags cycles.
            if [ $((i % (LEAGUE_INTERVAL * 5))) -eq 0 ]; then
                .venv/bin/python3 ladder.py audit-opponents | jq -c '.[]' | while read -r AUD; do
                    AUD_NAME=$(echo "$AUD" | jq -r '.name')
                    AUD_PATH=$(echo "$AUD" | jq -r '.path')
                    run_gauge_match "$AUD_PATH" "${GAUGE_GAMES:-100}" "replays/gauge_stats/${RUN_ID}_iter${i}_audit_${AUD_NAME}"
                    if [ -n "$GAUGE_W" ] && [ -n "$GAUGE_L" ]; then
                        .venv/bin/python3 ladder.py record --kind audit --opponent "$AUD_NAME" \
                            --run-id "$RUN_ID" --iteration "$i" \
                            --wins "$GAUGE_W" --losses "$GAUGE_L" --draws "${GAUGE_D:-0}" \
                            --avg-score-model "${GAUGE_S1:-0}" --avg-score-opponent "${GAUGE_S2:-0}" \
                            --mcts "$GAUGE_MCTS_EFF" --gumbel-k "$GUMBEL_K" --eval-backend "${GAUGE_BACKEND:-}" \
                            --wins-p1 "${GAUGE_WP1:-0}" --wins-p2 "${GAUGE_WP2:-0}" \
                            --model-path "$GAUGE_SNAPSHOT" \
                            --stats-dir "$GAUGE_STATS_DIR"
                    fi
                done
            fi
        else
            echo "GAUGE: arena reading failed to parse — skipping this reading" >&2
        fi
        rm -f "$GAUGE_LOG"
    fi

    # 6. Cleanup (Fresh Games Only)
    # Move played games to archive so train.py only sees new ones next time
    mkdir -p archive
    # Use || true to avoid script exit if no games were generated
    mv games_*.safetensors archive/ 2>/dev/null || true
    
    # Keep only ARCHIVE_KEEP game files — a constant ~10*BASELINE_GAMES-game
    # replay window regardless of -g (train.py reads the same value via
    # REPLAY_BUFFER_FILES)
    ls -t archive/games_*.safetensors 2>/dev/null | tail -n +$((ARCHIVE_KEEP + 1)) | xargs -r rm

    # 6. Strength gauge (EXP 10/11): paired arena reading vs the ladder's
    # active anchor. ladder.py owns ladder.json (anchors, readings, verdicts):
    # >=80% freezes the model as the next anchor (n=64 link match); two
    # consecutive 8-reading windows that are flat-or-down with slope <= 0 stop
    # the run (plateau, EXP 11's registered rule).
    if [ "$LEAGUE_INTERVAL" -gt 0 ] && [ $((i % LEAGUE_INTERVAL)) -eq 0 ]; then
        ACTIVE_JSON=$(.venv/bin/python3 ladder.py active)
        ANCHOR_PATH=$(json_get path "" <<< "$ACTIVE_JSON")
        ANCHOR_NAME=$(json_get name "" <<< "$ACTIVE_JSON")
        GAUGE_LOG=$(mktemp)

        # M4/#32: match what self-play is currently generating AND the searcher
        # it is generating it with. self_play's schedules are the source of
        # truth; ask it rather than mirroring them here. --decay-last-iter and
        # --value-trust are the same flags the generation call above passes, so
        # the reported knobs are the ones self-play actually searched with.
        GAUGE_CURRICULUM=$("$SELF_PLAY_BIN" --print-curriculum --iteration "$EFF_ITER" \
            $DECAY_LAST_ITER_FLAG --value-trust "$VALUE_TRUST")
        GAUGE_MAX_TURNS=$(json_get max_turns 30 <<< "$GAUGE_CURRICULUM")
        GAUGE_PRIOR_W=$(json_get prior_heuristic_w 0.1 <<< "$GAUGE_CURRICULUM")
        GAUGE_Q_W=$(json_get policy_target_q_w 1.0 <<< "$GAUGE_CURRICULUM")

        # The gauge's tribe pair is pinned, unlike self-play's: the tribe block
        # effect rivals a whole campaign's measured improvement, so a reshuffled
        # pair would move readings for a reason that is not strength. That fixes
        # the instrument's scope to an Imperius mirror while training optimizes
        # the 5-tribe pool -- recorded on every reading and in ladder.json's
        # `scope` note, not assumed (#34).
        GAUGE_TRIBE1="${GAUGE_TRIBE1:-Imperius}"
        GAUGE_TRIBE2="${GAUGE_TRIBE2:-Imperius}"

        # $1 = opponent model path ("" = greedy backend), $2 = seeds (games x2),
        # $3 = per-turn stats dump dir (optional; summarized into the reading),
        # $4/$5 = tribe pair (optional; defaults to the pinned gauge pair).
        # Returns non-zero if arena failed OR its output did not parse — callers
        # must not swallow that (a swallowed error meant the ladder recorded no
        # readings at all for the whole campaign).
        run_gauge_match () {
            GAUGE_STATS_DIR="$3"
            local tribe1="${4:-$GAUGE_TRIBE1}" tribe2="${5:-$GAUGE_TRIBE2}"
            # Fixed seed set: arena otherwise seeds from the wall clock, so
            # readings would not share a map set and could not be compared
            # across iterations.
            local -a cmd=("$ARENA_BIN" --model1 model.safetensors
                --mcts "$MCTS_ITERS" --gumbel-k "$GUMBEL_K"
                --games "$2" --gamemode "$GAMEMODE"
                --max-turns "$GAUGE_MAX_TURNS" --seed "${GAUGE_SEED:-20260811}"
                --symmetric "${GAUGE_SYMMETRIC:-true}"
                --tribe1 "$tribe1" --tribe2 "$tribe2"
                --prior-heuristic-weight "$GAUGE_PRIOR_W"
                --policy-target-q-weight "$GAUGE_Q_W"
                --tree-q-weight "$GAUGE_Q_W")
            if [ -z "$1" ]; then
                cmd+=(--model2 model.safetensors --backend1 gumbel --backend2 greedy)
            else
                cmd+=(--model2 "$1" --backend1 gumbel --backend2 gumbel)
            fi
            if [ -n "$GAUGE_STATS_DIR" ]; then
                cmd+=(--dump-stats-dir "$GAUGE_STATS_DIR")
            fi
            "${cmd[@]}" | tee "$GAUGE_LOG"
            local arena_status=${PIPESTATUS[0]}
            if [ "$arena_status" -ne 0 ]; then
                echo "GAUGE: arena exited $arena_status (opponent '${1:-greedy}', $2 seeds)" >&2
                return "$arena_status"
            fi
            GAUGE_W=$(sed -n 's/^Config 1 Wins: \([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_L=$(sed -n 's/^Config 2 Wins: \([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_D=$(sed -n 's/^Draws: *\([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_S1=$(sed -n 's/^Avg Score Config 1: \([0-9.][0-9.]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_S2=$(sed -n 's/^Avg Score Config 2: \([0-9.][0-9.]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_WP1=$(sed -n 's/^Config 1 Wins as P1: \([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_WP2=$(sed -n 's/^Config 1 Wins as P2: \([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            GAUGE_BACKEND=$(sed -n 's/.*| eval \([a-z]*\).*/\1/p' "$GAUGE_LOG" | head -1)
            # From arena's own output, never from self-play's shuffled pair: the
            # ladder used to be handed the training tribes for a match arena had
            # hardcoded to an Imperius mirror, so the permanent record carried
            # metadata about a variable the gauge never varied (#34).
            GAUGE_TRIBES=$(sed -n 's/^Tribes: \(.*\)$/\1/p' "$GAUGE_LOG" | head -1)
            # A panicked game is dropped by arena, which silently shrinks n and
            # unbalances the side-swap pairing the seeded design depends on.
            # Carry both into the reading instead of recording a clean-looking
            # count (audit M5).
            GAUGE_ATTEMPTED=$(sed -n 's/^Total Games: [0-9]* completed \/ \([0-9][0-9]*\) attempted.*/\1/p' "$GAUGE_LOG")
            GAUGE_DROPPED=$(sed -n 's/^Total Games:.*, \([0-9][0-9]*\) seed(s) dropped.*/\1/p' "$GAUGE_LOG")
            GAUGE_UNPAIRED=$(sed -n 's/^Unpaired Seeds: \([0-9][0-9]*\).*/\1/p' "$GAUGE_LOG")
            if [ -z "$GAUGE_W" ] || [ -z "$GAUGE_L" ] || [ -z "$GAUGE_TRIBES" ]; then
                echo "GAUGE: arena exited 0 but its win counts or tribe pair did not parse (opponent '${1:-greedy}') — output format changed?" >&2
                return 1
            fi
        }

        # A failed reading is fatal: the ladder is the instrument every
        # experiment is judged on, and continuing past a broken gauge is what
        # left the whole campaign without a single recorded reading.
        if ! run_gauge_match "$ANCHOR_PATH" "$GAUGE_GAMES" "replays/gauge_stats/${RUN_ID}_iter${i}"; then
            rm -f "$GAUGE_LOG"
            echo "GAUGE: strength reading failed at iteration $i — aborting instead of continuing blind." >&2
            exit 1
        fi
        VERDICT=$(.venv/bin/python3 ladder.py record --kind gauge \
            --run-id "$RUN_ID" --iteration "$i" \
            --wins "$GAUGE_W" --losses "$GAUGE_L" --draws "${GAUGE_D:-0}" \
            --avg-score-model "${GAUGE_S1:-0}" --avg-score-opponent "${GAUGE_S2:-0}" \
            --mcts "$MCTS_ITERS" --gumbel-k "$GUMBEL_K" --eval-backend "${GAUGE_BACKEND:-}" \
            --wins-p1 "${GAUGE_WP1:-0}" --wins-p2 "${GAUGE_WP2:-0}" \
            --games-attempted "${GAUGE_ATTEMPTED:-0}" --games-dropped "${GAUGE_DROPPED:-0}" \
            --unpaired-seeds "${GAUGE_UNPAIRED:-0}" \
            --tribes "$GAUGE_TRIBES" \
            --max-turns "$GAUGE_MAX_TURNS" \
            --prior-heuristic-w "$GAUGE_PRIOR_W" --q-weight "$GAUGE_Q_W" \
            --stats-dir "$GAUGE_STATS_DIR")
        echo "GAUGE: $VERDICT"
        GAUGE_ACTION=$(json_get action "" <<< "$VERDICT")

        # Audit M3: a reading cannot adjudicate a difference smaller than its
        # own resolution. ladder.py sets these when it cannot, so the log says
        # so at the time the number is taken rather than leaving the next reader
        # to work it out from the interval months later.
        GAUGE_UNDERPOWERED=$(json_get underpowered_for_pp "" <<< "$VERDICT")
        if [ -n "$GAUGE_UNDERPOWERED" ]; then
            echo "GAUGE: this reading resolves to +/-$(json_get resolves_pp "?" <<< "$VERDICT")pp;" \
                 "calling a ${GAUGE_UNDERPOWERED}pp effect needs ~$(json_get games_needed "?" <<< "$VERDICT")" \
                 "games (this reading: $(( GAUGE_GAMES * 2 ))). Trend across readings, not one reading."
        fi

        # EXP_ELO_002: first >=50% reading vs the greedy anchor starts
        # the anchor-frac decay clock (EFF_ITER units, matching
        # --anchor-decay-start above).
        if [ ! -f .anchor_decay_start ] && [ "$ANCHOR_NAME" = "greedy" ]; then
            CROSSED=$(awk -v w="$GAUGE_W" -v l="$GAUGE_L" -v d="${GAUGE_D:-0}" \
                'BEGIN { n = w + l + d; if (n > 0 && (w + d / 2) / n >= 0.5) print 1; else print 0 }')
            if [ "$CROSSED" = "1" ]; then
                echo "$EFF_ITER" > .anchor_decay_start
                echo "GAUGE: crossed 50% vs greedy at EFF_ITER $EFF_ITER — anchor-frac decay clock started (EXP_ELO_002)"
            fi
        fi

        if [ "$GAUGE_ACTION" = "freeze" ]; then
            TS=$(date +%Y%m%d_%H%M%S)
            NEW_ANCHOR="checkpoints/anchor_iter${i}_${TS}.safetensors"
            if ! cp model.safetensors "$NEW_ANCHOR"; then
                rm -f "$GAUGE_LOG"
                echo "GAUGE: failed to snapshot $NEW_ANCHOR — aborting instead of skipping the anchor freeze." >&2
                exit 1
            fi
            echo "GAUGE: cleared the freeze bar vs active anchor — freezing $NEW_ANCHOR, link match (n=$((GAUGE_LINK_GAMES * 2)))..."
            if ! run_gauge_match "$ANCHOR_PATH" "$GAUGE_LINK_GAMES" "replays/gauge_stats/${RUN_ID}_iter${i}_link"; then
                rm -f "$GAUGE_LOG"
                echo "GAUGE: link match failed at iteration $i — aborting instead of freezing an unlinked anchor." >&2
                exit 1
            fi
            .venv/bin/python3 ladder.py freeze --run-id "$RUN_ID" --iteration "$i" \
                --path "$NEW_ANCHOR" \
                --wins "${GAUGE_W:-0}" --losses "${GAUGE_L:-0}" --draws "${GAUGE_D:-0}" \
                --avg-score-model "${GAUGE_S1:-0}" --avg-score-opponent "${GAUGE_S2:-0}" \
                --tribes "$GAUGE_TRIBES"
        elif [ "$GAUGE_ACTION" = "stop" ]; then
            rm -f "$GAUGE_LOG"
            echo "=================================================="
            echo "PLATEAU STOP at iteration $i: two consecutive 8-reading"
            echo "windows flat-or-down with slope <= 0 vs the active anchor"
            echo "(see ladder.json)."
            echo "=================================================="
            break
        fi

        # Audit block every GAUGE_AUDIT_EVERY-th gauge: greedy + one retired
        # anchor, rotating — observed vs chain-predicted win rate flags cycles.
        if [ "$GAUGE_AUDIT_EVERY" -gt 0 ] && [ $((i % (LEAGUE_INTERVAL * GAUGE_AUDIT_EVERY))) -eq 0 ]; then
            while read -r AUD; do
                AUD_NAME=$(json_get name "" <<< "$AUD")
                AUD_PATH=$(json_get path "" <<< "$AUD")
                # Cross-check rows, not the reading the run steers on: report a
                # failure and keep going rather than aborting the whole run.
                if ! run_gauge_match "$AUD_PATH" "$GAUGE_GAMES" "replays/gauge_stats/${RUN_ID}_iter${i}_audit_${AUD_NAME}"; then
                    echo "GAUGE: audit match vs $AUD_NAME failed — audit row skipped (non-fatal)" >&2
                    continue
                fi
                .venv/bin/python3 ladder.py record --kind audit --opponent "$AUD_NAME" \
                    --run-id "$RUN_ID" --iteration "$i" \
                    --wins "$GAUGE_W" --losses "$GAUGE_L" --draws "${GAUGE_D:-0}" \
                    --avg-score-model "${GAUGE_S1:-0}" --avg-score-opponent "${GAUGE_S2:-0}" \
                    --mcts "$MCTS_ITERS" --gumbel-k "$GUMBEL_K" --eval-backend "${GAUGE_BACKEND:-}" \
                    --wins-p1 "${GAUGE_WP1:-0}" --wins-p2 "${GAUGE_WP2:-0}" \
                    --tribes "$GAUGE_TRIBES" \
                    --prior-heuristic-w "$GAUGE_PRIOR_W" --q-weight "$GAUGE_Q_W" \
                    --stats-dir "$GAUGE_STATS_DIR"
            done < <(.venv/bin/python3 ladder.py audit-opponents | json_array_items)

            # Same match, same anchor, this iteration's *training* pair: the one
            # row that says whether the pinned Imperius reading generalizes to
            # the pool training actually optimizes. Cross-check only — recorded
            # under its own kind so it never enters the gauge's window (#34).
            if [ "$GAUGE_TRIBE1,$GAUGE_TRIBE2" != "$TRIBE1,$TRIBE2" ]; then
                if run_gauge_match "$ANCHOR_PATH" "$GAUGE_GAMES" \
                        "replays/gauge_stats/${RUN_ID}_iter${i}_tribes" "$TRIBE1" "$TRIBE2"; then
                    # --opponent, not the active anchor: a freeze earlier in
                    # this same iteration has already retired the anchor this
                    # match was actually played against.
                    .venv/bin/python3 ladder.py record --kind tribe_audit \
                        --opponent "$ANCHOR_NAME" \
                        --run-id "$RUN_ID" --iteration "$i" \
                        --wins "$GAUGE_W" --losses "$GAUGE_L" --draws "${GAUGE_D:-0}" \
                        --avg-score-model "${GAUGE_S1:-0}" --avg-score-opponent "${GAUGE_S2:-0}" \
                        --mcts "$MCTS_ITERS" --gumbel-k "$GUMBEL_K" --eval-backend "${GAUGE_BACKEND:-}" \
                        --wins-p1 "${GAUGE_WP1:-0}" --wins-p2 "${GAUGE_WP2:-0}" \
                        --tribes "$GAUGE_TRIBES" --max-turns "$GAUGE_MAX_TURNS" \
                        --prior-heuristic-w "$GAUGE_PRIOR_W" --q-weight "$GAUGE_Q_W" \
                        --stats-dir "$GAUGE_STATS_DIR"
                else
                    echo "GAUGE: per-tribe audit ($TRIBE1,$TRIBE2) failed — row skipped (non-fatal)" >&2
                fi
            fi
        fi
        rm -f "$GAUGE_LOG"
    fi

done
