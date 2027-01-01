# World model and PPO restart

## 2026-11-21 production port

Base commit `4b287812`. Both collectors use the production player's observation,
observation-filtered legal actions, and typed engine commands on 11×11 Drylands.
Training keeps the Domination outcome rule. Elimination takes precedence over
score, which decides games at the turn cap.

The units256 world model keeps its spatial, summary, and unit graph inputs
and the batched Metal planner and actor. The production adapter uses named
feature channels where the engine layouts differ. The four legacy ghost and
pursuit slots are zero-filled. The village prior is inactive for units256.
PPO uses the production network's 142 map planes, 16 player features, and
12 action types. The collectors write versioned, compressed training records.

`world_pilot greedy-replay` records canonical Greedy games. The same replays
feed `world_pilot graph-replay` and `import_replays export-training` for
the world-model and PPO imitation warm starts. The existing 100 map seeds
are pinned in `polyfish-rs/tests/fixtures/eval_seeds.json`.

## End-to-end smoke

The smoke used fresh diagnostic weights, eight-turn cutoffs, and disjoint
map seeds. The random PPO fixture downweighted EndTurn to exercise more
legal moves. Collection ran on Metal and updates ran on MPS.

- Two disposable Greedy replays produced 204 moves in each bootstrap reader.
- Four world-model games produced 76 turn records, 166 move records, and four
  exact goal forks. All four had the same win/draw/loss outcome as their
  factual branch. Metal and Python selected the same goals and moves on
  both parity fixtures, with maximum errors below 0.000001. Two training
  updates changed the weights. The exported checkpoint collected another
  complete game with 19 move records.
- PPO produced 131 sampled decisions across four games. Replay verified each
  game and Python matched the Metal log probabilities and values within
  0.000002 on 96 sampled decisions. Three updates changed the weights. Two
  fresh games from those weights trained for two more updates with the
  optimizer restored. Both new rollouts replayed exactly.
- A separate head-to-head smoke finished both seats of the same map.
  Five Rust collector tests and 111 Python tests passed. Two local profiling
  tests and one Python test were skipped. The Rust/Python network-width and
  production CLI contract checks passed.

The smoke validates collection, training, and checkpoint refresh. The full
Greedy bootstrap and strength comparison are separate runs.

## Reproduce

On Apple silicon, run from `polyfish-rs` with the project's Python environment
active. The pinned `torch-sys` expects PyTorch 2.12.0 and the project uses
2.12.1. The build below permits that patch difference for this command only.
The smoke check loads the active wheel's libraries and verifies inference parity.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --features world-pilot,metal-eval --bin world_pilot --bin import_replays
python scripts/smoke_world_collectors.py \
  --collector target/debug/world_pilot --importer target/debug/import_replays
```

New graph rollouts use the JEPA model to choose the goal and Strategist to
execute it. Fresh fork panels use Strategist for the prefix, the selected goal,
the opponent reply, and the terminal continuation. Use a new output directory
for these labels. `strategist-replay` produces deterministic bootstrap games.

The original Greedy prefix is retained when `--replay-input` opens a fork
archive without policy metadata. Use `--goal-executor directed --fixed-policy
greedy` to reproduce the previous fork executor and reply policy.
`--goal-executor model` runs the learned move actor for graph rollouts.

## 2026-11-21 slow strategic encoder ablation

The production-format smoke games had no forks with different terminal
outcomes. The older archived fork data used the pre-port observation
schema. We started a separate 192-map collection at seed 90461000 with
30-turn caps and the held-out arena seeds excluded. At turns 3, 7, 11,
and 15 one seat per map supplies a root, when at least two goals are
available. The Rust engine plays every goal for one turn. A fixed Greedy
policy handles the response and the remaining game. The same goal-directed
heuristic supplies all three arms, so this panel measures planning for
those executions.

Seed 90461044 reproduced duplicate Destroy actions after overlapping city
territory entries. We fixed move generation to emit the ability once per
tile, verified the seed and the stale-territory regression test, and
restarted the panel under the corrected engine.

The three arms start from the same reconstruction warm-up, then use the
same minibatches, update count, optimizer settings, and terminal labels.
EMA and EMA + SIGReg supervise the slow pre-EndTurn vector from the EMA
encoder. Joint + SIGReg takes gradients through both encodings for that
one prediction loss. Fast, spatial, post-reply, and real-state value
targets retain EMA supervision. SIGReg operates on the online encoder's
pre-tanh current and pre-EndTurn vectors in both regularized arms. The
penalty uses 256 random unit directions with 17 positive-frequency knots,
averaged across the two views and normalized by view batch size. [SIGReg paper](https://arxiv.org/html/2511.08544#S4.SS2.SSS3)

### Held-out result

The fixed split was 116 train, 38 validation, and 38 test maps. Test had
149 exact fork roots, 82 with different terminal outcomes and 143 with
observable changes in the decoded counters. The run shared 40 reconstruction
updates, then trained each arm for 400 updates at batch 32 on MPS with
SIGReg weight 0.1. The common warm-up took 4.28 seconds.

- EMA. Predicted regret 0.2617, exact regret 0.3087, 84.89 seconds. Per-dimension
  variance was 0.0410 before tanh and 0.0180 after it.
- EMA + SIGReg. Predicted regret 0.2550, exact regret 0.2953, 77.57 seconds.
  Variance was 0.0352 before tanh and 0.0298 after it.
- Joint + SIGReg. Predicted regret 0.2685, exact regret 0.3356, 77.95 seconds.
  Variance was 0.0403 before tanh and 0.0333 after it.

Joint training increased predicted regret by 0.0088 versus EMA on a
map-weighted basis, with a paired 95% interval from −0.0439 to +0.0636.
EMA + SIGReg lowered it by 0.0066 with an interval from −0.0395 to +0.0263.
On the 82 outcome-changing forks, predicted regrets were 0.4756, 0.4634,
and 0.4878 in the same arm order. Joint missed the planning criterion
and had the highest exact regret.

All three arms beat no-change and shuffled-goal controls on decoded
changes in stars, income, cities, and units. The joint arm had the smallest
decoded effect MSE at 0.00357, 38% below no-change and 55% below shuffled
goals. Every arm beat shuffled goals in latent space and had higher
latent effect error than no-change.

The final 50 training updates averaged slow strategic MSE of 0.00195,
0.00333, and 0.00175. Joint had lower training MSE and higher held-out
latent forecast MSE than EMA, at 0.00168 versus 0.00120. The lower training
loss and better decoded effects did not produce better goal selection.

The 192-map corpus, split, per-root results, checkpoints, training logs, and
paired intervals are under `polyfish-rs/diagnostics/slow_joint_sigreg_20261121/`.
The original 100 arena seeds were excluded. Reuse the panel with
`scripts/run_slow_joint_experiment.py`. The result is from one training
initialization and fixed Greedy continuations.
The trained joint checkpoint matched all four Metal/Python planner and actor
choices within 0.000002. The 21 simulator checks and four graph loss checks
passed.

### Current-board reconstruction probe

Decoded 149 unique observed turn starts across the 38 reserved fork-test
maps. Each board was encoded directly. For unit locations, a predicted
owner-channel magnitude above 0.5 counted as occupied. Precision and recall
were calculated on observed tiles. Unit type accuracy measures the
six decoded identity bits on all occupied observed tiles. Exact layouts
require unit location, type, and owner to agree on every observed tile.
The board decoder reads the spatial features. The economy and technology
decoders read the 256-dimensional vector.

- The shared 40-update reconstruction warm-up reached 99.7% unit location
  precision, 33.6% recall, and 3.3% exact unit type. Mean absolute errors
  were 3.00 banked stars and 2.73 stars per turn.
- EMA after 400 joint updates reached 98.4% precision, 57.0% recall,
  49.1% exact unit type, and 1.3% exact unit layouts. Economy errors
  were 1.44 banked stars and 1.00 stars per turn.
- EMA + SIGReg had the highest unit recall at 64.7%, with 98.0%
  precision and 49.4% exact unit type. Joint + SIGReg reached 95.8%
  precision, 58.9% recall, and 45.4% exact unit type. Both decoded exact
  unit layouts on 3 of 149 boards.

These numbers measure the attached decoders on the current-format pilot.
The archived frozen-readout results used different decoders and maps.
Full metrics and denominators are in `run400/reconstruction_probe.json`.

## Bottom-up pretraining on exact move forks

### Collection

`world_pilot graph-move-forks` reused the 192 archived `panel/` shards
from the slow-predictor experiment and its 116/38/38 map split. The archive
stores observed frames and typed actions. Rust recovered the underlying board
from the original map seed, tribe pair, Greedy prefix, and saved branch moves.
Every replayed frame through the selected paths' pre-EndTurn board matched
the saved observation exactly.

The collector sampled the turn start, midpoint, and pre-EndTurn board
from the first and most different saved branch, deduplicating equal
observations within each turn. On each board it kept up to four distinct
legal actions, preferring the recorded move and covering different move
types when available. Each action ran on a separate clone with the same
hidden board. EndTurn was excluded to keep each label within the acting
player's turn. Shards contain the acting player's before and after
observations, the model action code, and the typed Rust command.

A three-map smoke recovered 42 boards and 116 actions. The full export
recovered 2,570 boards and produced 7,296 exact outcomes in 6.02 seconds
with eight workers. The 192 gzip shards occupy about 20 MiB. Train
contains 1,573 saved boards and 4,506 exact successors, validation
489 and 1,375, and test 508 and 1,415.

### Training and selection

Reconstruction used both saved boards and exact successors as real inputs.
The existing `units256` encoder keeps the 32-channel spatial embedding
and 256-dimensional strategic vector. The attached decoder continued to
predict the raw features, economy, and researched technologies. A small
training-only spatial decoder read categorical terrain, resources,
structures, unit identity, unit owner, and city owner. It received only
the spatial embedding.

- Initial fit. Started from the shared 40-update reconstruction warm-up
  from the previous experiment. At batch 64 on MPS, 400 updates took
  19.96 seconds. Validation unit precision and recall were 100% and
  99.94% with the categorical decoder. The attached decoder still
  overpredicted locations, unit health error was 16.13 percentage points
  of max HP, and road recall was zero at its default threshold.
- Balanced continuation. Added explicit loss on positive and empty unit
  owner and road tiles, occupied unit health, and researched technology.
  The extra 1,600 updates took 83.64 seconds on MPS at batch 64. The
  checkpoint passed the expanded validation gates and was selected
  before testing. The gates covered unit locations, type, owner and
  layout, terrain, city locations, roads, tech precision and recall,
  unit health, and errors in banked stars and income.

### Held-out results

On 508 observed boards across 38 held-out maps, all 3,412 observed unit
locations and owners were recovered, with zero false positive locations.
The categorical decoder recovered 3,407 unit types and 503 complete unit
layouts. The attached decoder also found all the locations and recovered
3,388 unit types. The earlier EMA checkpoint's attached decoder on these
same boards returned 97.55% location precision, 40.86% recall, and 48.65%
type accuracy. The checkpoints differ in objectives and training budget.

Known terrain accuracy was 99.92%. City location precision and recall
were 99.66% and 100%. Road precision and recall were 98.05% and 98.82%.
Researched tech precision and recall were 90.87% and 91.71%. Unit health
MAE was 1.60 percentage points of max HP, banked stars MAE was 0.29, and
income MAE was 0.24 stars per turn.

There were 2,069 same-board action pairs, including 1,627 with observed
unit differences. On tiles visible in both outcomes, the decoder
distinguished 3,303 of 3,303 changed unit tiles and correctly recovered
both unit states on 3,300. The corresponding city result was 48 of 54.
When actions produced different bank balances, the decoded difference
was off by 0.18 stars on average. Predicting zero difference would
have been off by 5.16 stars.

These results measure how faithfully the encoding preserves an observed
state after the Rust engine has applied the action. Training the fast
predictor to recover those differences from the starting observation and
action is the next stage. Logs, weights, and the test report are under
`polyfish-rs/diagnostics/bottom_up_20261121/`. The collector and simulator
checks passed (26 Rust tests and 7 Python tests, with 2 Rust checks ignored).

## Fast prediction with the state representation frozen

### Setup

`world_pilot_fast_experiment.py` loaded the selected reconstruction weights
and cached the frozen encodings for the starting observations and real
successors. Inference received only the starting encoding and the four
fields of the legal move. The encoder, both decoders, and all parameters
outside the fast predictor and its move embeddings were verified
bit-for-bit against the reconstruction checkpoint. The same 116/38/38
map split supplied 4,506 training outcomes, 1,363 validation outcomes,
and 1,400 test outcomes. Both evaluation splits used boards with at
least two legal alternatives in the saved forks.

All three arms ran 1,200 updates at batch 64 on MPS. The loss emphasized
fields the engine changed, with a smaller loss across the full board,
and included direct supervision on the frozen successor encodings.
Checkpoint selection used validation unit-change F1 plus weighted
improvements in star balance and changed-unit HP error against no-change.

- Stock predictor. The original spatial update adds the outputs of one
  linear convolution over the current embedding, move markers, and
  broadcast move features. On the same board its difference between
  actions is independent of the board features. Validation selected 900
  updates. The full fit took 15.41 seconds after caching.
- Source and destination routing. A small MLP receives the frozen spatial
  features at both endpoints and the move embedding, then writes its
  learned update to those tiles with a local convolution. The existing
  strategic prediction architecture was kept. Validation selected 1,200
  updates. The fit took 17.23 seconds.
- Routing with extra preservation loss. Penalized errors on unchanged
  categorical map fields and flags with weight 4. This arm had the best
  validation score and selected 1,200 updates. The fit took 17.87 seconds.

### Held-out results

All three controls used the same 357 boards across 38 maps. No-change
copied the starting observation exactly. The shuffled control substituted
each other saved legal move from that board and averaged its errors.
The exact readout encoded the actual successor before decoding it. Unit
metrics use tiles visible before and after the move. F1 counts an edit
as correct when the predicted type and owner, including an empty tile,
match the true new state. A wrong edit and a missed change both lower F1.

- Unit-change F1 was 0.120 for stock, 0.726 for routing, and 0.870 for
  routing with the preservation loss. The two controls for the selected
  arm scored 0.000 and 0.109. The frozen readout of the exact successor
  scored 0.994. The selected predictor recovered 1,223 of 1,265 genuine
  unit tile changes. Unchanged unit tiles incorrectly edited averaged
  10.61, 0.63, and 0.21 per move across the three arms.
- For the 492 steps with both endpoints visible before and after, the
  selected model recovered both endpoints on 487. Both controls
  recovered zero. At distances of one and two tiles the predictor
  recovered 360 of 365 and 125 of 125 respectively. The two longer
  steps also succeeded. Summoning reached 0.909 unit-change F1.
- Banked star MAE was 0.59 for the selected arm, versus 2.32 for
  no-change and 3.37 for shuffled moves. For existing visible units
  whose health changed, MAE was 14.8 percentage points of max HP,
  versus 35.6 and 32.3. Across 2,000 map-clustered bootstrap draws,
  the paired intervals for unit-change F1, step accuracy, banked stars,
  and health all favored the forecast over both controls.
- Attacks reached 0.469 unit-change F1. The predictor frequently
  forecast extra changes to structures, tech, and fog. F1 was 0.096
  for structures, 0.249 for tech, and 0.264 for newly visible tiles.
  Road changes were too uncommon for a useful estimate.

This establishes action-conditioned one-move prediction for movement and
banked stars on these forks. General successor fidelity remains limited
by combat and other state changes. The experiment uses within-turn
actions and measures forecasts from exact starting observations. It does
not establish recursive forecast quality.

The checkpoint, validation logs, map intervals, and per-action numbers
are in the `fast_stock/`, `fast_routed/`, and `fast_routed_preserve/`
directories under `polyfish-rs/diagnostics/bottom_up_20261121/`.

### Fog supervision and structure errors

The original fast loss trained the visibility flag and required the
successor terrain, structures, resources, and units on newly revealed
tiles. The frozen successor embeddings also carried that information.
The `--known-tiles-only` arm retained the same encoder, readouts,
routing, preservation weight, initialization, and 1,200-update budget.
It dropped the direct visibility loss and evaluated the per-tile
training losses and spatial embedding loss only on tiles visible before
and after the action. The strategic embedding and its economy and
technology losses stayed in training. This arm took 18.98 seconds on
MPS after caching and selected update 900 on validation.

On the same 1,400 moves across 38 held-out maps, known-tile
unit-change F1 rose from 0.870 to 0.912. False unit edits fell from
0.213 to 0.105 per move. Recall of the exact new unit state on changed
tiles moved from 96.7% to 95.2%. Star MAE went from 0.585 to 0.513.
Structure-change F1 went from 0.096 to 0.320, and city-owner-change F1
from 0.202 to 0.474. The map-paired 95% interval on the change in
F1 was +0.024 to +0.067 for units and +0.169 to +0.299 for structures.
HP error was similar. Tech-change F1 decreased from 0.249 to 0.219
and reveal-change F1 decreased from 0.264 to 0.013. Of the 496 newly
visible tile outcomes, 28 contained villages. This ablation trains no
separate village probability.

On tiles that were visible across the move, 53 of 74 real structure
changes were builds, 13 were ruin removals, and eight were demolitions
by abilities. Farms accounted for 27 builds, lumber huts 11, windmills
eight, and sawmills one. Harvest affected the resource planes and
contributed no structure changes in this sample. City ownership has
its own readout and metric.

The original forecast got 62 of the 74 changes right and made 1,139
extra edits on unchanged visible tiles, including 533 on movement and
124 on research. The most frequent false additions were farms and
lumber huts. Of the extra edits, 466 were more than one tile from
either action endpoint and another 124 were on actions without an
endpoint. The known-tiles arm got 66 changes right and made 266 extra
edits. The decoder reading the real successor got 70 changes right
with 133 extra edits, giving F1 0.500. The drylands panel has few
building interventions, and the structure score remains sensitive to
false predictions on moves that change no structures.

Saved results and the transition audit are under `fast_known_tiles/`
in the bottom-up experiment directory.

### Preserve structures on moves that leave them unchanged

Kept the fog mask, frozen encoder and readouts, and routed fast
predictor. For a move where the exact successor left every visible
structure unchanged, the new loss penalizes the largest per-tile
structure classification error on that move. The normal loss on real
structure changes is kept. The eligibility label comes from the Rust
fork, so moves are classified by their observed effect during training.
The forecast still uses only the starting observation and move code.

The matched arms used the same starting weights, minibatch order, and
1,200 updates at batch 64. The extra loss weights were 0, 0.3, and 1.0.
Checkpoint selection minimized false edits on validation while
maintaining at least the previous fog-only checkpoint's 72 correct
out of 78 changes, when an eligible checkpoint existed. If every
checkpoint fell short, selection preferred the smallest shortfall.

All three arms selected update 1,200. Validation correct changes and
false edits were 72 and 169 for the control, 72 and 152 for weight 0.3,
and 75 and 129 for weight 1.0. The 1.0 arm was selected on validation
before evaluating the three locked checkpoints on the test maps.
Training took 17.12, 17.38, and 17.41 seconds on MPS after caching.

On the same 1,400 moves from 357 boards across 38 held-out maps:

- The previously selected fog-only checkpoint recovered 66 of 74 real
  structure changes and made 266 false edits. The matched 1,200-update
  control recovered 65 and made 231 false edits. Weight 0.3 recovered
  64 and made 167 false edits. Weight 1.0 recovered 66 and made 143.
- On the 1,326 moves that left all known structures unchanged, the
  previous checkpoint, matched control, and selected arm made 234,
  205, and 115 false edits respectively. On moves with actual changes,
  the matched control made 26 false edits and the selected arm made 28.
  Total false edits fell by 38% against the matched control.
- Against the matched control, the selected arm recovered one more
  build and one more demolition, and missed one more ruin removal.
  Structure F1 rose from 0.345 to 0.457. The paired 95% map-bootstrap
  interval on that increase was +0.063 to +0.174. The interval for
  recall change was −4.8 to +7.0 percentage points. The held-out count
  clears the recall criterion with uncertainty across maps.
- Unit F1 was 0.915 versus 0.911 for the matched control. The selected
  model got both endpoints right on 489 of 492 visible steps, compared
  with 490 for the matched control. Changed-unit health MAE fell from
  18.7 to 14.4 percentage points of max HP. Star MAE rose from 0.56 to
  0.58 stars against the matched control and from 0.51 against the
  previous checkpoint.

The training and test runs verified that the encoder and readouts were
unchanged. A gradient check confirmed the extra loss ignores fog and
moves with genuine structure changes. The seven Python checks passed.
The held-out reports and checkpoints are in
`fast_stable_structure_control/`, `fast_stable_structure_03/`, and
`fast_stable_structure_10/` under the bottom-up diagnostics.

### Frozen-embedding economy readout probe

The selected structure-preserving fast predictor stays fixed, as do
the encoder and spatial readouts. The probe copies the existing economy
MLP and fits it on cached embeddings with stars weighted more heavily
than the other three economy outputs. An exact-only arm uses real
encoded starts and successors. An exact-plus-forecast arm adds the
fixed fast predictor's successor embeddings with labels from the same
exact outcomes. Both train 1,200 updates at batch 128 on MPS, then use
checkpoints chosen on validation. The two arms selected 600 and 1,200
updates respectively. The full probe took 13.55 seconds including
caching and evaluation.

On the fixed 1,400-move, 38-map test panel, the original readout had
0.285 star MAE on exact successor embeddings and 0.578 on forecast
embeddings. The exact-only refit got 0.136 and 0.496. The
exact-plus-forecast refit got 0.158 and 0.424, cutting forecast star MAE
by 0.155 with a map-paired 95% interval of 0.126 to 0.184 stars of
improvement. Rounding to an integer after decoding gave 0.021 star
MAE on real successors for the exact-only refit and 0.281 on forecasts
for the exact-plus-forecast refit.

The economy refits increased errors on other fields. With the
exact-plus-forecast readout, forecast income MAE rose from 0.210 to
0.509 stars per turn, city count MAE from 0.086 to 0.225, and unit
count MAE from 0.242 to 0.342. These are probes of the stored star
signal and its readability. The original economy checkpoint remains
the shared readout.

The probe also measured an observed-balance anchor. It uses the known
starting balance plus the change between the forecast and starting
decodes. The original readout's forecast star MAE went from 0.578 to
0.486 with that anchor, and the combined refit went from 0.424 to
0.401. This measures single moves started from real observations.
Chained predictions on imagined inputs remain a separate test.

The report, validation history, and candidate readout weights are in
`economy_readout_probe/` under the bottom-up diagnostics.

### Star readout on an expanded corpus

The target is below 0.05 stars unrounded MAE when reading a real
successor embedding. The original 116/38/38 map split is fixed and
the new maps enter training only. The encoder and fast predictor use
the same frozen checkpoints as the last economy readout probe. A
dedicated star readout keeps the other economy outputs separate.

`graph-move-forks --graph-fresh-forks` collects from seeded Greedy
games and uses the same observed-state and exact-move schema as the
replayed forks. It samples one seat on even turns, before and after
its first Greedy move, and applies up to four distinct legal
alternatives on clones of each position. The eight-map smoke gave
148 boards and 574 alternatives. The full run used 1,024 new map
seeds starting at 90590000, an 18-turn cap, and eight workers. It
produced 19,538 starting observations and 76,185 exact successors
in 26.37 seconds. The compressed shards occupy 187 MiB.

`world_pilot_star_readout.py` compares the original data and expanded
data under matched training. Both versions train on cached frozen
embeddings. The two objectives are continuous regression and a
distribution over integer balances whose mean is a continuous output.
The latter uses the distribution mean directly for MAE. Checkpoints
and the winning arm are selected by real-successor MAE on validation.

The original corpus supplied 6,079 state records. Expanded batches
drew 25% of examples from the original corpus and 75% from the
95,723 new records. The two corpora covered banks up to 33 and
37 stars in training. Every arm ran 2,400 updates at batch 256.
The four fits took 10.44, 11.88, 14.32, and 13.05 seconds on MPS.
Encoding and fitting together with evaluation took 108.25 seconds.

On the same 1,400 exact successors across 38 test maps, the warm
readout had 0.136 stars of unrounded MAE. Continuous regression
reached 0.115 with the original data and 0.134 with expanded data.
The integer-balance objective reached 0.024 with original data and
0.030 with expanded data. The expanded integer-balance arm was
selected on validation at update 1,600. It reached 0.024 stars on
real starting embeddings and 0.030 on real successor embeddings.
Its map-bootstrap 95% interval on successor MAE was 0.015 to 0.047
stars. The original-data arm also clears 0.05, so the observed gain
on this panel comes from the readout objective.

The selected readout gave 0.407 stars of MAE on the frozen fast
predictor's successor embeddings. That is a separate one-move
forecast metric. The 0.05 target refers to real embeddings. The
readout is saved separately from the shared model checkpoint.

The compressed corpus is in `star_forks_1024/`. Checkpoints and
the complete report are in `star_readout_1024/` under the bottom-up
diagnostics. The seven Python checks and 26 Rust checks passed.

### Fast predictor training through the frozen star readout

`world_pilot_fast_star.py` starts all arms from the selected
structure-preserving checkpoint and uses the frozen
`discrete_expanded.pt` star readout for every measurement. The
original readouts, encoder, fog mask, and structure loss remain
in the pipeline. Each run trains only the fast predictor and
its move embeddings. The new loss supervises the decoded
successor balance, with a smooth loss through its continuous
center to provide gradients when the integer distribution is
already saturated. The original latent and state-field losses
also remain active.

The study compares a matched continuation with weights 0, 0.2, and
0.6 on the new star loss. It combines the earlier forks and the
1,024-map expansion. Batches draw one quarter of their rows from
the earlier corpus and three quarters from the expansion. All arms
use the same starting weights and shuffled minibatches. The
checkpoint and arm are chosen by validation star MAE. The fixed
test maps measure the same star output even for the warm predictor
and matched control.

The mixed training set contains 80,691 exact moves from 20,646
boards across 1,140 maps. Each arm ran 1,800 updates at batch 128
on MPS. Encoding the training and validation boards took 98.85
seconds. The three fits took 47.20, 49.15, and 49.90 seconds.
Validation selected updates 300, 900, and 1,200 at weights
0, 0.2, and 0.6. The 0.2 arm had the lowest validation MAE
(0.177 stars) and was selected before opening the test results.

On the same 1,400 moves across 357 boards and 38 maps, the warm
predictor forecast stars with 0.407 MAE, the matched continuation
reached 0.380, and the supervised arms reached 0.204 and 0.217.
The selected arm improved over the matched control by 0.176 stars
(map-paired 95% interval 0.134 to 0.216). The readout's exact
successor MAE remained 0.030 stars. On moves where the balance
changed, forecast MAE fell from 0.485 to 0.228 versus the warm
predictor. Rounded exact-balance accuracy went from 77.4% to 90.8%.

The selected model made 37 false structure edits, versus 143 for
the warm checkpoint and 94 for the matched continuation. It recovered
70 of 74 genuine structure changes, versus 66 and 68. Unit F1 was
0.910 versus the warm model's 0.915. Changed-unit HP error rose from
14.4 to 17.4 percentage points of max HP, and income MAE rose from
0.210 to 0.274 stars per turn. The 0.6 arm kept HP error at 14.1
percentage points while forecasting stars at 0.217 MAE. The 31
capture actions accounted for 38% of the selected arm's absolute
star error. Those 31 moves averaged 3.53 stars of error.

The frozen weight checks and seven Python tests passed. The report
and per-arm checkpoints are in `fast_through_star/` under the
bottom-up diagnostics. Use the same `discrete_expanded.pt` star
readout to evaluate these checkpoints.

### Longer-training check

For the selected weight-0.2 arm, the mean training objective over
recent batches was 0.998 at update 300, 0.686 at 900, and 0.553 at
1,800. Validation measured decoded star MAE. It reached 0.177 at
900, then rose at each check to 0.193, 0.201, and 0.231. The
weight-0.6 arm reached 0.181 at 1,200 and ended at 0.203.
The current logs give no evidence that extending the schedule
unchanged will improve validation star forecasts.

A held-out capture audit separated village captures from ruins
using the observed structure at the action tile. All 18 village
captures had zero star change and averaged 0.59 stars of error.
The 13 ruin captures averaged 7.59 stars of error and accounted
for 34.5% of total absolute star error. Two gave +10 stars and
eleven left the balance unchanged. The engine chooses an
unhinted ruin reward from an RNG state that the predictor does
not observe. The earlier corpus has 39 ruin action records and
the expansion has 1,209. Across the two sources, 926 of those
1,248 records had zero change in stars. The training median
ruin gain is zero. Using that median for just the 13 test ruins
would have raised absolute error on two outcomes and reduced
total ruin error from 98.70 to 20.00 stars. That diagnostic
substitution puts overall star MAE at 0.148. It measures a
point prediction for MAE and does not measure the value of the
chance of a reward during planning.

### Ruin consumption with the reward unresolved

The capture source tile and its observed ruin flag identify the
transition. The consumption target is built from the starting
observation by clearing the ruin flag and its structure identity
bits. Both the decoded labels and successor latent targets use
that observation. As a result, training sees the removal and the
previously observed state while leaving engine-selected stars,
units, technology, and exploration unresolved. The recorded engine
successors remain available for analysis.

The observed forecast for a checkpoint trained in this mode uses
the same deterministic board edit. It is computed from the
starting observation and action. Once a move is executed, the
real observation resolves the reward. A regression check feeds
identical observations and moves paired with different engine
rewards and verifies identical consumption targets. Village
captures and other moves keep their original engine targets.

The ablation resumed the weight-0.2 fast checkpoint and compared
full rewards with consumption-only targets. Both arms used the
same 80,691 moves, fog mask, structure loss, 900 updates, and
batch 128. The data contained 1,248 training ruins and 14
validation ruins. Selection used star MAE on non-ruin moves and
selected the 900-update checkpoint in both arms. The fits took
14.17 and 13.70 seconds on MPS after caching.

On the fixed test panel, the deterministic forecast removed
all 13 ruins with no extra edits and no forecast reward. The
learned predictor by itself also removed all 13, with 0.077
stars of error relative to the unresolved starting balance.
The full-reward control had 8.032 stars of error against that
same provisional target.

On the 1,387 ordinary moves, the warm, full-reward, and
consumption-only checkpoints scored 0.135, 0.119, and 0.108
stars MAE. The paired 95% interval for consumption-only minus
the matched control was −0.024 to +0.003 stars. The consumption
arm recovered 55 of 61 genuine ordinary structure changes and
made 27 false edits, versus 58 and 17 for the matched control.
These ordinary-move metrics use the real engine outcomes.

The report and checkpoints are in `fast_ruin_targets/`
under the bottom-up diagnostics. The eight Python checks passed.

### Preserve observed resources and technology

The consumption-only checkpoint made 1,094 false resource edits and
1,826 false technology edits on the 1,400-move test panel. It recovered
144 of 146 resource changes and all 321 technology changes. Research
accounted for 584 false resource edits and 791 false technology edits.
Research also revealed 49 actual resource tiles. The engine gates some
resources behind technologies, even on explored tiles. The fixed
readouts made 28 false resource edits and 1,477 false technology edits
when given encoded real successors. The latter measurement indicates
that tech errors also originate in reading the state.
The warm forecasts' tech errors split into 1,093 invented unlocks
and 733 dropped known technologies. The resource errors split into
524 false additions, 561 false removals, and nine substitutions.

The ablation adds the structure-preservation loss to resource and tech
fields. One arm applies it on moves that leave a whole field unchanged.
Another applies it to the unchanged entries on every move, including
research or harvesting. Both retain supervision for genuine changes
and use weight 0.6 per new loss. The matched continuation has weight
zero. All arms inherit the current fog mask, ruin consumption targets,
structure loss, and star loss. Checkpoint selection first minimizes
any validation recovery shortfall in either field against the warm
checkpoint, then minimizes their combined false edits.

The 900-update, batch-128 study reused the 80,691 training moves
and the 38-map validation split. Validation selected updates 900,
750, and 450 for the matched continuation, unchanged-moves arm,
and unchanged-entries arm respectively. On the 38 test maps, the
matched continuation recovered 138 of 146 resource changes and
321 of 321 tech changes, with 583 and 1,759 false edits. The
unchanged-moves arm recovered 134 and 321, with 688 and 1,954
false edits. The unchanged-entries arm recovered 129 and 321,
with 324 and 1,408 false edits. Applying the loss within moves
with real changes reduced both kinds of false edits, and it
missed more resource changes.

The follow-up keeps the unchanged-entry loss and reinforces the
existing labels for genuine resource edits. It tests extra weights
0.6 and 1.2 on those labels. It reuses the saved matched control.
The new checkpoints are selected on validation, with the same
held-out maps reused to diagnose this tradeoff.

Validation selected update 450 for extra resource weight 0.6 and
update 150 for weight 1.2, with the 0.6 arm selected on validation
before evaluating the follow-up. Weight 0.6 recovered 139 of 146
resource changes with 577 false edits. Weight 1.2 recovered 142
with 631 false edits and recovered 318 of 321 tech changes.
The selected 0.6 arm recovered all 321 tech changes with 1,432
false edits. Compared with the matched control, tech false edits
fell 18.6%, and tech F1 rose from 0.267 to 0.310 (paired 95%
interval for the increase +0.025 to +0.065). Resource F1 went
from 0.318 to 0.323, with a paired interval spanning zero.

Against the warm checkpoint, the selected arm made 517 fewer
false resource edits and recovered five fewer real changes.
All seven remaining resource misses were on research. The arm
recovered all 97 changes on other actions and cut false edits
there from 188 to 42 compared with the matched control.
Research false resource edits increased from 395 to 535, which
absorbed most of that gain.

The selected checkpoint preserved the fog and ruin handling.
Unit F1 was 0.944 and banked star MAE 0.096 on the test panel.
The reports and per-arm checkpoints are in
`fast_resource_tech_preserve/` and `fast_resource_tech_recall/`
under the bottom-up diagnostics. The nine Python checks passed.

### City-owner error audit and deferred resource disclosures

The 0.375 city F1 came from 18 correct changes among 78
predicted changes. All 18 real city changes were recovered.
Of the 60 false edits, 54 placed a city on an empty tile,
four flipped a city's owner, and two removed a city.
Predicting from a real encoded successor gave 11 false edits
and still recovered all 18, which separates readout error
from the extra edits introduced during prediction. The
resource-preservation checkpoint reduced false city edits
to 45, giving city F1 0.444 with the same 18 correct changes.

All 321 test research moves left the explored tile mask unchanged.
All 49 research resource changes were disclosures of previously
hidden resources on explored tiles. The Rust research action
spends stars and unlocks the selected tech. Resource visibility
then changes according to the new tech. During the forecast this
resource plane now carries forward the starting observation on
research moves. The visible resource information is resolved
after play through a fresh real observation. Other legal move
families keep the exact resource labels from the engine.

The deferred training target copies only the resource planes
from the starting observation, retaining the exact tech,
stars, and all other successor fields. The successor latent
target is re-encoded from that observation as well. The matched
continuation and the deferred arm use the previous checkpoint,
fog mask, ruin handling, and the same structure, resource, tech,
and star losses. For test comparison both forecasts use the same
resource carry-forward rule, so the exact-label arm is evaluated
against the same known effects as the deferred arm.

The 600-update, batch-128 runs used the same 80,691 training
moves. The resource projection affected 2,276 training
successor observations. Validation selected updates 600 and
300 for the matched control and deferred arm, respectively.
On the 1,400 test moves, the deterministic forecast made zero
research resource edits. The 49 withheld disclosures occurred
on 30 research moves. Both arms recovered all 97 genuine
resource changes on other moves, with 21 false edits for the
matched control and 17 for the deferred arm.

The deferred checkpoint recovered all 18 city changes with
24 false edits, giving city F1 0.600. The matched control had
52 false edits and F1 0.409. Both recovered all 321 genuine tech
changes. Banked star MAE was 0.110 for the deferred arm, 0.138
for the matched continuation, and 0.096 for the warm checkpoint.
All three are measured on the same known effects.

The report and checkpoints are in `fast_defer_research/`.
The new target check verifies that the research tech and cost
remain in the target while the resource disclosure is deferred.
All ten Python checks passed.

### City-specific loss and visibility audit

The standard fast training log records a combined training loss
and selected validation metrics. It omits the city contribution.
The diagnostic replays the 600-update deferred-research run and
measures its weighted city cross-entropy separately on a fixed
4,096-move training sample and the full 1,363-move validation set.
It uses the existing targets, masks, train order, and optimizer.
The full corpus includes 1,297 city changes across 80,691 moves.
The training probe contains 64 positive edits and validation nine.

The forecast produces spatial features for the entire grid.
The encoder input is the acting player's observation, and
the direct city loss and scoring use tiles explored before and
after the action. The strategic latent target is encoded from
the actual successor observation, so newly explored information
can still affect it indirectly. The city-error audit confirms
that 21 of 24 false edits came on moves that revealed no tiles.
Only two false edits were within one tile of the starting fog
boundary. The audit excludes the 13 ruin moves handled by the
deterministic forecast. It reproduces the selected checkpoint's
18 correct changes and 24 false edits.

Training-probe city loss was 0.00248, 0.00189, 0.00132, 0.00222,
and 0.00202 at updates 0, 150, 300, 450, and 600. Validation
city loss was 0.00215, 0.00122, 0.00120, 0.00205, and 0.00160.
All five checkpoints recovered all nine validation city edits.
False edits were 32, 24, 33, 31, and 23, giving F1 of 0.360,
0.429, 0.353, 0.367, and 0.439. Loss improved overall, with a
rebound after update 300. The lowest loss did not correspond
to the fewest false edits. Full denominators and traces are
saved in `city_loss_probe/report.json`.

### City preservation on real successor embeddings

`world_pilot_city_readout.py` uses real successor observations
from the engine. It caches their frozen embeddings and trains
a small residual correction on the copy of the spatial
embedding sent to the city head. The encoder and both existing
readouts are frozen and checked for equality. The experiment
trains on real successors and evaluates their readout.

The matched correction uses the existing city cross-entropy.
The preservation arms add the same loss used for structures,
which emphasizes the worst incorrect city edit on a move with
zero real city changes. The mask covers tiles explored before
and after play. All arms use the same batches and budget, with
additional weights of 0.3 and 1.0. Selection first maximizes
real city changes recovered on validation, then minimizes false
edits. All candidates then run on the same 1,400 test moves.

The fits use 600 updates at batch 128 on 80,691 real successor
observations. The original frozen decoder predicted 14 false
city edits and recovered nine of nine changes on validation.
Validation selected update 150 for the matched correction and
update 300 for both preservation arms. The false edits at the
selected checkpoints were 18, 11, and five for weights 0, 0.3,
and 1.0. All three recovered all nine changes.

On the 1,400 test moves across 38 maps, every arm recovered all
18 genuine changes. The original decoder made 11 extra city
edits (F1 0.766). The matched correction made seven (F1 0.837),
weight 0.3 made three (F1 0.923), and the selected weight-1.0
correction made zero (F1 1.000). The selected arm got all 4,129
observed city-owner labels right on tiles explored across the
move. The test uses real Rust successors and the original
encoder and decoder weights. The result and separate correction
checkpoint are in `city_real_preservation/`. All ten Python
checks and the frozen-decoder gradient check passed.

### City preservation on predicted successor embeddings

Warm-start the fast predictor from the deferred-research checkpoint.
Apply the fixed weight-1.0 city correction to the predicted spatial
embedding before reading city ownership. Freeze the encoder, decoder,
star readout, and city correction. Keep the known-tile mask, ruin
consumption target, deferred resource disclosures, and the existing
structure, resource, and technology losses.

Compare matched retraining with city preservation weights 0, 0.3, and
1.0. Each arm uses 900 updates at batch 128 with the same mixed batches.
Use the same city loss as the real-state experiment, which emphasizes
the worst visible tile on each move where ownership should stay
unchanged. Select checkpoints on validation by real city changes
recovered, then false city edits, then star MAE. After selection, test
all arms on the same held-out exact forks. Measure the warm predictor
with and without the correction to isolate the effect of applying it.

Training used 80,691 exact move outcomes across 1,140 maps. The
three arms and evaluation took 141 seconds on MPS, including 74
seconds to cache training and validation data. The matched
control and weight-0.3 arm selected update 900. The weight-1.0
arm selected update 600. Each recovered all nine validation
changes, with 13, seven, and three false edits, respectively.
Validation selected weight 1.0.

All rows below recovered 18 of 18 real city changes on the
same 1,400 moves from 357 starting boards and 38 maps.

- Original predictor with original readout made 24 false edits (F1 0.600).
- Original predictor with the frozen correction made 48 (F1 0.429).
- Matched retraining with the correction and no extra city loss made 42 (F1 0.462).
- Retraining with weight 0.3 made 11 (F1 0.766).
- Validation-selected retraining with weight 1.0 made 18 (F1 0.667).
- Decoding the exact successor with the frozen correction made zero (F1 1.000).

The weight-1.0 arm reduced false edits by 57% versus matched
retraining. The paired map bootstrap 95% interval was
0.14 to 3.79 fewer false city edits per 100 moves. Relative
to the original predictor, the same checkpoint raised star
MAE from 0.110 to 0.139 and false structure edits from 41 to
55. Weight 0.3 had lower error on those metrics and city edits
on this test panel. The prespecified selection remains weight
1.0. Reloading that checkpoint reproduced the city counts and
all other metrics within floating-point tolerance. The
checkpoints, metrics, and per-arm training logs are in
`fast_city_preserve/`.

#### False city edits by action and location

Replaying the selected checkpoint recovered the same 18 real
changes and isolated 18 false edits on 18 moves, eight starting
boards, and seven maps. Five boards repeated an error at the
same tile across different move alternatives, accounting for
15 edits. The frozen readout decoded ownership correctly from
the real starting embeddings at every affected tile. Sixteen
errors occurred on moves that revealed no tiles. Every error
was on a tile known before and after the move.

The errors occurred on 5 of 492 steps, 4 of 321 research moves,
3 of 56 builds, 3 of 165 abilities (all Recover), 2 of 145
summons, and 1 of 134 attacks. All 18 real edits followed
captures. Ten errors assigned ownership early to three
existing neutral villages, each occupied by a friendly unit
at the start. Two removed friendly ownership from the same
real city while retaining its settlement structure.

The other six assigned city ownership to four field tiles
without a real settlement. Three appeared at separate locations
adjacent to known settlements after builds. The other three
repeated at a single tile two steps from a known settlement
after an attack, a research move, and a step. All are closer
than the Drylands village generator's three-tile minimum,
including diagonals. The predicted structure field also
showed no village at any of the six phantom edits.

`fast_city_preserve/city_error_audit.json` records the seeds,
commands, tile coordinates, owner probabilities, structures,
and distances. The audit uses the saved observations and the
same forecast rules and visibility mask as the main evaluation.

A follow-up briefly tested carrying observed city ownership
forward outside the capture tile. The experiment was withdrawn
and the post-decoder rule was removed. The retained city
metrics above come from decoding the learned embeddings.

### Stronger city preservation with raw forecasts

Start from the validation-selected weight-1.0 city checkpoint.
Retain the previous losses and frozen readouts. The tougher loss
uses the worst unchanged visible ownership error on every move,
including captures at other tiles. It rewards the correct class
logit for clearing competing logits by a margin of 1.0. Genuine
ownership changes retain their normal cross-entropy supervision.
The frozen study compares weights 0.3, 1.0, and 2.0 against the
previous city loss. Every arm offers 900 updates at batch 128
with a fast learning rate of 0.0003 and the same mixed samples.

Validation and test decode their predicted embeddings directly.
Their labels are exact Rust successors. The inherited ruin and
research projections still define targets for training where
those events disclose information, with no projection applied to
the decoded output during this study.

The frozen study used 80,691 training moves and took 159 seconds
on MPS. All checkpoints selected on validation got all nine
ownership changes with two false edits. Weight 1.0 won the
star-error tiebreak among the three tougher loss arms. All
selected checkpoints recovered all 18 test changes on the same
1,400 moves from 357 starting boards and 38 maps.

- Starting checkpoint made 18 false edits, including six phantom edits (F1 0.667).
- Retraining with the previous loss made six false edits, including one phantom edit (F1 0.857).
- Weight 0.3 made 15 false edits, including two phantom edits (F1 0.706).
- Validation-selected weight 1.0 made seven false edits, including one phantom edit (F1 0.837).
- Weight 2.0 made four false edits, including one phantom edit (F1 0.900).

The selected tougher-loss arm improved over its starting
checkpoint. The matched continuation achieved a similar result
with the old loss. The locked, validation-selected weight of 1.0
is used for the second-stage encoder comparison. Results and logs
are in `fast_city_margin/`.

#### Partial encoder unfreeze

Replay the frozen study's validation-selected city loss and
minibatch sequence from the same initial checkpoint. Update only
the last spatial residual block at learning rate 0.00003, one
tenth of the fast predictor's rate. Re-encode the sampled real
starts and successors for the reconstruction objective, weighted
at 0.25. Keep the decoders, city and star readouts, and the cached
successor latent targets fixed. Validation and test re-encode
both ends with the fitted encoder and score the raw forecast.

The matched run took 222 seconds on MPS and selected update 900,
with nine of nine validation changes recovered and two false
edits in both arms. The held-out false edits fell from seven
with the encoder frozen to five with the final block unfrozen.
Both caught all 18 real changes. F1 rose from 0.837 to 0.878.
One phantom city edit remained in each arm. Premature capture
errors fell from three to zero. The paired 95% map-bootstrap
interval spans 0.65 fewer to 0.21 more false edits per 100 moves.

The exact successor readout still recovered all 18 city
changes with zero false edits. Its unit-change F1 moved from
0.9941 to 0.9933, and star MAE from 0.030 to 0.034 stars.
On predicted successors, unit-change F1 stayed at 0.955 and
false structure edits fell from 34 to 28. Only the last spatial
block and the allowed fast-predictor weights changed.
`fast_city_margin_unfreeze/` contains the paired report, notes
on the training settings, and the selected checkpoint.

### Trace of the five remaining city ownership edits

The raw forecasts from the partially unfrozen checkpoint and
the frozen weight-2.0 checkpoint were replayed on the same panel.
Both invented a friendly city on seed 90461036, seat 1, turn 15,
branch 4, ply 4 after building Park of Fortune at tile 92.
The false city was at tile 91, coordinates (3, 8) from the top
left. Both structure decoders still called it a windmill.
The real city at tile 90 is one step away. The models assigned
78.3% and 78.4% friendly ownership. Decoding the real successor
gave 99.4% probability of unowned.

The other four errors all erased friendly ownership at real
city tile 63 (8, 5) on seed 90461054, seat 1, turn 11, branch 1,
ply 3. The four alternatives stepped from 63 to 73, summoned a
Mind Bender at 29, researched Fishing, or stepped from 63 to 74.
The frozen arm made the first three mistakes and kept the
correct owner on the step to 74. All five moves left the
affected tile visible throughout. Details and both sets of
probabilities are in `fast_city_margin_unfreeze/city_error_audit.json`.

The next run freezes the current encoder and readouts and tunes
only the fast spatial convolution and routing. The added loss
penalizes the hardest unchanged tile separately at known
settlements and off-site, using two logits of margin pressure.
True captures retain the normal cross-entropy. The matched
continuation and new weights 0.5, 1.5, and 4.0 use the same
900 updates and learning rate 0.00015. Validation prioritizes
capture recall and bounds unit, structure, resource, and health
regressions before comparing invented cities and other edits.
The slow path and strategic predictor inherit their weights.

The park error depended on the routed update. In the frozen
weight-2.0 checkpoint the friendly probability at the windmill
was 2.7% on the real start, 2.9% after the fast convolution alone,
77.6% with routing alone, and 78.4% with both. In the partially
unfrozen checkpoint routing alone gave 19.5%, and the combined
update gave 78.3%. Only four Park of Fortune builds, all from one
map, appeared among the 80,691 existing training alternatives.

The site-loss study took 150 seconds. Validation selected weight
1.5, which made six false edits including one invented city on
the original panel. Weight 4 at update 600 caught all 18 real
captures with three false edits and zero invented cities on
those boards. Unit F1 rose from 0.9552 to 0.9585, structure F1
from 0.818 to 0.880, and resource F1 from 0.767 to 0.782.
Health MAE fell from 0.122 to 0.115. Strategic predictions
were identical. Weight 4 was locked after this diagnostic and
compared with the starting checkpoint on fresh maps.

On 256 new Greedy maps, the locked arm reduced phantom edits
from 11 to two and total false edits from 39 to six. Capture
recovery fell from 288/288 to 285/288. Unit F1 was essentially
unchanged and structure F1 fell from 0.696 to 0.686. The two
remaining phantom cases were a ruin capture at tile 81 on seed
90640020 and a forge build at tile 107 that invented a city at
tile 95 on seed 90640206. The three missed real captures came
from two maps. The Park of Fortune subtype did not occur in this
general panel. Results and row traces are in `fast_city_sites/`.

The next training comparison uses exact forks from Greedy games
at positions where Park of Fortune is actually legal. The
collector checks every move opportunity and keeps both the park
build and other actions from the same observed position. Park
training and park evaluation are map-disjoint. Capture
supervision separately averages true transfers and captures
that leave city ownership unchanged, including ruins. All
losses act through the existing decoder on the predicted
embedding. No forecast output is overwritten.

The park collector sampled 754 boards across 768 candidate maps.
Training used 2,640 added moves, and one eighth of the new map
seeds stayed in validation. The follow-up started from site
weight 4 and matched all arms for 600 updates, batch 128 and
learning rate 0.000075. All arms sampled eight targeted examples
per full batch. The matched continuation retained the old loss.
The new arms coupled site weights 1, 2, and 4 with capture weight
1.5. Validation selected weight 2, which recovered 18/18 with one
phantom on the original test. The matched continuation recovered
18/18 with one false ownership edit and zero phantoms there.

The matched continuation recovered all 327 captures in a
second 256-map general panel and reduced the initial weight-4
checkpoint's three phantom edits to two. Against the original
partially unfrozen checkpoint, general phantom edits fell from
nine to two and resource F1 fell from 0.670 to 0.654. On the
190-map park challenge with 499 park builds, phantom edits fell
from nine to five and structure F1 rose from 0.149 to 0.815.
Targeted examples helped construction forecasts and left a
measurable resource tradeoff. Results are in
`fast_city_capture_balance/`.

### Settlement tokens in the predicted latent

To represent the board's settlement geometry explicitly,
encode one token for every observed village or city. The token
stores its tile and current owner. The within-turn forecast
learns how to update each token's ownership from the move and
local spatial features. The forecast latent retains the original
map and strategic tensors as well as these tokens. The city
decoder maps the token owners back to board coordinates, so
off-site tiles have no owner value to decode. It uses no
post-decoder correction or exact future data.

The experiment starts from the partially unfrozen checkpoint
and freezes every existing parameter. Only the settlement
transition is trained. It checks exact Rust observations to
verify that known settlement locations stay fixed through
each sampled move. It compares all non-city forecast fields
against the same baseline per move and separately evaluates
the original panel, fresh general maps and a new park challenge.

The token transition trained on 80,691 exact moves from 1,140
maps. Validation selected update 600, which recovered nine of
nine true changes with zero false edits. The entire fit and
all three evaluations took 133 seconds on MPS.

- Original panel. In 1,400 moves across 38 maps the model recovered all 18 changes, made one false ownership edit, and invented zero cities. The prior model made five false edits, including one phantom. The remaining token error assigned an enemy city to the friendly player during Recover at tile 60 on seed 90461127.
- Fresh general panel. In 15,222 moves across 256 maps it recovered 316/316 true changes, made seven false ownership edits, and invented zero cities. The prior checkpoint recovered 315/316, made 62 false edits, and invented 25 cities.
- Fresh park challenge. In 540 moves across 105 maps, including 262 Park of Fortune builds, it made zero false city edits. The prior checkpoint invented four cities, two on the park builds themselves. There were no actual city changes in this panel.

The raw forecast values for all non-city fields matched the
prior checkpoint on every tested move. The known settlement
layout stayed fixed across every measured transition. The
separate building decoder still made one false neutral-village
edit on the original panel. The city metric here counts owned
cities. The report, the reloaded original-panel error trace and
the selected learned transition are in `fast_city_tokens/`.
The Python suite passed with one skip among 117 cases. Five
Rust collector tests passed and two local profiling tests were
ignored.

### End-to-end board fidelity

Reloaded the selected settlement-token checkpoint and compared
decoded real starting boards, decoded real successors, and raw
predicted successors. Starting boards use their explored tiles.
Both successor paths use the same tiles explored before and
after the move. Exact spatial layout compares every categorical
terrain, unit, owner, city, structure, and resource entry and the
road flag. Health, economy, and tech are scored separately.

On the original 357 real starts, the model recovered 354 exact
unit layouts and 312 exact spatial layouts. It correctly placed
every observed unit, and its star MAE was 0.028. Cities are stored
as settlement tokens. Complete tech sets matched on 46% of these
boards. Among 1,400 real and predicted successors respectively,
exact unit layouts were 1,385 and 1,312. Exact spatial layouts
were 1,215 and 1,170. Star MAE was 0.034 and 0.094. Health MAE
on units whose health changed was 1.8 and 12.2 percentage points
of maximum HP.

On 15,222 fresh general forks, encoding the real successor and
predicting the successor gave 97.7% and 92.8% exact unit layouts,
82.1% and 79.3% exact spatial layouts, and 0.023 and 0.110 star
MAE. See `fast_city_tokens/board_fidelity.json` for numerator and
denominator counts and per-field metrics.

### Frozen strategic technology readout probe

Checked the own-player technology flags in the 42-bit labels
against the corresponding graph nodes. All 73,794 bits agreed
across 1,757 original held-out real starts and successors. The
encoder pools the graph into a 256-dimensional strategic vector
and the original decoder reads the 42 bits with one linear layer.

Kept the selected encoder and fast predictor frozen. Used
25,061 real training observations and 1,710 validation
observations to fit matched linear and two-layer probes for
1,600 updates at learning rate 0.002. The runtime checkpoint
was unchanged. On 1,400 real test successors, exact-set
accuracy was 39.9% for the existing head, 45.5% after the linear
refit, and 50.4% for the two-layer probe. The corresponding
per-bit accuracies were 97.2%, 97.8%, and 97.9%. Common errors
included Strategy, Farming, Mining, and Free Spirit.

On predicted successors from the frozen fast model, exact-set
accuracy was 56.3% with the existing decoder, 31.1% with the
real-state linear probe, and 4.2% with the real-state nonlinear
probe. The real-state readout gain did not transfer to the
learned transition. The diagnostic and per-tech counts are in
`fast_city_tokens/tech_readout_probe.json`.

HP MAE over all 9,538 occupied known successor tiles was
0.00806 of max HP for real encoded successors and 0.02871 for
forecasts. On the 233 occupied tiles with the same unit type
and a real HP change, the corresponding errors were 0.01788
and 0.12239 of max HP.

### Unit forecast failures by action

Replayed the settlement checkpoint's frozen fast predictor on
the 1,400 original moves and 15,222 fresh moves. Compared exact
unit type and owner on tiles known both before and after the
move. The diagnostic reproduced the checkpoint's unit scores
and health error. The settlement transition affects city
ownership only, so the unit audit reads the shared spatial
state directly. Results and example forks are in
`fast_city_tokens/unit_forecast_audit.json`.

On fresh maps, 542 of 1,180 attacks had at least one unit-layout
error. Attacks were 7.8% of the moves and 49.3% of the 1,099
wrong layouts. For regular steps, 152 of 6,039 had a wrong
layout and 12,059 of 12,078 genuine endpoint edits were correct.
Summoning recovered 662 of 665 edits. The attack error rate
was also 46% on the original panel.

Across fresh attacks, the model recovered both endpoint
identities on 148 of 421 cases where both units stayed in
place, 324 of 371 cases where the defender disappeared and
the attacker advanced, and 147 of 288 cases where the attacker
disappeared while the defender stayed. When the defender kept
its tile and had a different type from the attacker, 175 of
552 forecasts gave it the attacker's type. In 101 of those
cases it kept the defender's owner. Of 521 surviving attackers
that stayed at their source, 176 decoded as empty. In 165 of
those cases the HP readout still predicted over 10% of max HP.
Rust's actual successor embedding decoded 670 of the 709
forecast-error tiles in attacks correctly. On tiles where HP
changed and unit type persisted, forecast MAE was 9.3 points
of max HP for attackers and 16.8 for defenders. The exact
successor readout gave 2.1 and 1.8 points, respectively.

On seed 90461085, seat 2, turn 11, a rider attacking from
tile 24 to 36 died in retaliation and left the enemy warrior
at half health. The forecast put the friendly rider at tile
36 instead. The direct readout of the real successor recovered
the empty source, enemy warrior, and approximately half HP.

The 104 real unit edits on capture moves comprised 93 on ruin
captures and 11 enemy-unit removals across eight non-ruin
captures. Rust removes a tribe's units on loss of its last
city. The predictor recovered zero of the 11 removals. The
training used consumption-only ruin targets, so raw ruin reward
spawns and displacements score separately from combat. All 17
real unit edits on reward moves followed Super Unit selections.
The model recovered eight of those edits. Research did not
change actual unit layouts. It caused 100 wrong layouts in
3,381 cases, including a recurring misread of an enemy
Juggernaut that also appeared when decoding real positions.

### Learned unit tokens for visible attacks

The pilot encodes observed units into records with a tile,
type, owner, and HP. For attacks with both participants visible,
the unit transition reads both records and local context from
the current observation and frozen spatial embeddings. It
predicts one of four joint outcomes and the remaining HP for
both participants. Surviving units retain their type and owner.
An advancing attacker carries its record to the defender's tile
and a removed unit has no board position. Other unit records
stay in place during this trial.

Train only the unit transition with joint-outcome cross-entropy
and remaining-HP regression. The existing encoder, fast
predictor, readouts, and settlement transition stay frozen.
Select by exact combat endpoints on validation, using surviving
HP error as the tiebreaker. Run the same original, fresh, and
park-heavy held-out panels. Compare every decoded field outside
the changed unit type, owner, and HP path, and compare the
entire forecast on moves outside the attack prototype.

The fit used 5,111 exact training attacks and 124 validation
attacks. AdamW trained at learning rate 0.001 and batch 128 for
1,800 updates. Validation selected update 1,500 with 120 of 124
combat endpoint pairs correct. Collection reuse, training, and
the three evaluations took 84 seconds on MPS. The checkpoint,
metrics by move family, and a reloaded combat trace are in
`fast_unit_tokens/run1800/`.

On the original 134 held-out attacks, both endpoint units were
right on 130 forecasts with unit tokens and 74 with the baseline.
On 1,180 fresh attacks, that rose from 663 to 1,100. Attacker
survival accuracy rose from 78.5% to 97.3%, defender survival
from 69.7% to 95.3%, and advance accuracy from 86.3% to 95.9%.
Advance precision and recall rose from 73.8% and 87.3% to
95.0% and 91.9%.

For fresh attacks where a real survivor's HP changed, attacker
MAE fell from 9.3 to 6.4 points of max HP and defender MAE from
15.8 to 4.3. This compares the same surviving unit at its
actual end tile, so an attacker that replaced a same-type
defender does not count as a surviving defender. On the prior
rider retaliation failure, the reloaded checkpoint correctly
removed the rider and left an enemy warrior at 51.4% HP,
versus 50% in Rust.

Across all original moves, exact known unit layouts rose from
93.7% to 97.9%. On fresh general moves they rose from 92.8% to
95.8%. On the park-heavy panel the new path read both endpoints
correctly in 19 of 21 attacks, compared with seven for the
baseline. No bystander unit or HP changes occurred in these
attack panels. All existing weights were verified unchanged.
City ownership, structures, terrain, roads, resources, unit
status flags, economy, and technology forecasts matched the
baseline per move, as did all predictions outside attacks.
The Python suite ran 118 tests with one skip.

#### Unit-transition continuation

The initial fit first got 120/124 validation attack endpoints
right at update 900 and tied at 1,350 and 1,500. It finished
with 117/124. Surviving-HP MAE had already reached 4.1 points
at 900 and finished at 4.0 points. The final training batches
continued to get easier while validation accuracy fluctuated.

Warm-start two arms from the validation-selected update 1,500.
Use a fresh AdamW optimizer for 1,800 additional updates with
a lower learning rate of 0.0002. One arm repeats the original
training data. The other adds attacks from 256 archived maps
that were used for a city diagnostic and held out of the first
unit fit. Reserve the existing unit test panels and an additional
256-map panel for evaluation. Both arms include the warm checkpoint
in validation selection and compare it with the selected
continuation on the same recorded attacks. The existing predictor,
readouts, and settlement transition stay frozen.

The original-data continuation selected total update 2,400.
It tied the starting checkpoint at 120/124 on validation and
lowered surviving-HP MAE from 4.0 to 3.6 points. On the original
test it went from 130/134 correct endpoint pairs to 128/134.
On the fresh test it went from 1,100/1,180 to 1,098/1,180,
while changing attacker HP MAE from 6.4 to 5.9 points and
defender HP MAE from 4.3 to 4.0. On the additional 1,136 attacks
it tied at 1,060 correct endpoints and reduced those HP errors
from 6.6 and 4.3 to 5.4 and 3.7 points.

The expanded arm used 6,184 attacks instead of 5,111. No
continuation checkpoint reached the original validation
endpoint result and selection retained the warm checkpoint.
Both continuation losses decreased throughout the final part
of training without a corresponding validation endpoint gain.
Runs are in `fast_unit_tokens/continue_same/` and
`fast_unit_tokens/continue_more/`.

The HP-only follow-up uses the expanded dataset and starts
from the original update-1,500 checkpoint. Only the two HP
output rows can change. It trains surviving units' HP for
1,200 updates at learning rate 0.0005. The survival and advance
parameters are checked bit for bit and all decoded unit layouts
must match the original checkpoint on every held-out move.

The HP-only arm selected update 2,550 after 1,050 additional
updates. Validation surviving-HP MAE fell from 4.01 to 3.65
points. Across 2,471 held-out attacks, damage MAE on survivors
whose HP changed fell from 6.52 to 6.18 points for attackers
and from 4.34 to 3.87 for defenders. On the additional 1,136
attacks the respective errors fell from 6.59 to 6.13 and from
4.33 to 3.69. Survival, advance, exact layouts, and all other
forecast fields matched the starting checkpoint per move.
On the original small test panel, averaging over all surviving
attackers, including those whose health stayed flat, increased
MAE from 6.21 to 6.26. The selected checkpoint and comparisons
are in `fast_unit_tokens/continue_hp/`. The Python suite ran
118 tests with one skip.

## 2026-12-01 learned turn-level encoding

`world_pilot_turn_latent_experiment.py` compares two critics on identical
Rust pre-EndTurn observations. The lower `units256` encoder, fast
predictor, readout, and spatial routes come from the balanced state
checkpoint and selected late-spatial fast checkpoint. Their combined
tensor fingerprint matched before and after the experiment. Both arms
score the same outcomes from the archived goal-directed executor and
fixed Greedy continuations. Inputs to the critics are observed
successor encodings. Each label is the branch's terminal game outcome.

The current arm fits a critic over the existing 256-dimensional vector.
The learned arm uses the same scoring network and trains its
256-dimensional hidden layer to serve as a turn-level state. A separate
goal-conditioned transition predicts that layer, with gradients into
both the starting and successor projections and SIGReg weight 0.1.
Both critics use outcome MSE and same-root pairwise ranking loss, with
identical initialization and sampled roots per fit seed. Three matched
fits per arm each run 600 updates at 32 roots per batch. Checkpoints
are selected every 100 updates by validation map-mean regret.

The fixed archive split contains 116 training, 38 validation, and 38
test maps. Test contains 149 roots and 838 exact branches. Outcomes
differ at 82 roots on 35 maps. Regret is half the difference between
the best available and selected terminal outcome, averaged across
ties, fit seeds, and then maps with equal map weight. Lower is better.

- Validation regret fell from 0.1711 to 0.1637. Test regret rose from
  0.2873 to 0.2961. The test delta was +0.0088 with a map-paired 95%
  interval of −0.0307 to +0.0548. Uniform random choice scored 0.2873.
- Restricted to roots where outcomes differ, the map-paired test delta
  was +0.0214 (95% interval −0.0651 to +0.1135). Across these roots,
  pair accuracy was 49.9% and 50.0% for the current and learned arms.

The exact-regret gate required a lower held-out map mean. It did not
pass, so learned forecasts were not evaluated on these forks. The run
took 23.5 seconds, including 14.7 seconds to load and encode the
archives. The report, per-fork scores, and selected weights are in
`polyfish-rs/diagnostics/turn_latent_20261201/`. The Python suite ran
118 tests with one skip.

### Turn embedding collapse audit

The audit loads the same frozen lower checkpoint and verifies its
fingerprint against the experiment. It measures exact end-of-turn
embeddings for the same 838 test branches. No model is retrained.
The only fitted readouts are linear probes for differences in known
game counters, centered within each fork and fit on training maps.
Ridge strength is selected on validation maps for each field.

- Pooled covariance effective rank is 9.15 for the current strategic
  vector and 5.64–7.09 for the three learned turn encoders. Effective
  rank is the exponential of entropy of the normalized covariance
  eigenvalues. On fork-centered embeddings it is 9.58 and 12.35–14.78,
  respectively.
- Within-map variance accounts for 50.3% of total variance in the
  current encoding and 48.1–52.8% in the learned encoding. Within-fork
  variance accounts for 3.42% and 1.17–1.43%, respectively. All 506
  same-fork pairs with different game outcomes remained distinct in
  every checkpoint.
- Held-out within-fork linear probe R² for stars, income, city count,
  and unit count is 0.999, 0.984, 0.974, and 0.971 in the current
  encoding. The learned ranges are 0.974–0.982, 0.889–0.918,
  0.838–0.889, and 0.898–0.929. The reference predicts zero difference
  between branches.

The learned representation retains within-game and same-fork
information. Same-fork differences occupy a smaller share of it
and some game counters are harder to recover. This audit cannot
isolate the effect of SIGReg or establish the cause of the value
head's ranking errors. The script and measurements are saved as
`audit_turn_embedding.py` and `embedding_audit.json` in the same
diagnostics directory.

### 2026-12-06 same-fork ranking readout

Fit linear rankers to exact end-of-turn differences while keeping
the encoders frozen. Center each feature within its fork and scale it
by its within-fork RMS on training maps. Use only same-fork pairs
with different terminal outcomes for the logistic ranking loss. Select
the L2 penalty by validation map-mean regret. Also fit the same readout
on the four exact observed counters for stars, income, cities, and units.
Use the archived checkpoint weights and encode on CPU.

On the original 38 test maps, the learned turn embeddings averaged
0.2917 regret (fits 0.3289, 0.2763, and 0.2697) and 50.8% pair accuracy.
The current vector scored 0.3487 and 49.2%. The four counters scored
0.2959 and 49.4%. Uniform choice had expected regret 0.2873. The
learned embeddings lowered regret by 0.0570 against the linear probe
on the current vector, with a paired 95% interval of −0.1075 to
−0.0044. Compared to uniform choice, the difference was +0.0043,
with a paired interval of −0.0387 to +0.0466.

Feature scaling and within-fork ranking alone yielded no reliable
improvement over random selection. This is a follow-up diagnostic on
the previously inspected test panel. `rank_turn_deltas.py` and
`delta_ranking_audit.json` are in the same diagnostics directory.

## 2026-12-06 all-goal selection and post-reply prediction

The graph pilot considers every catalog goal in value selection.
Proposal score still breaks value ties. The Metal return path and
Python parity selector use the same rule. The catalog gives villages
and ruins, enabled enemy-city targets, and frontier targets first pick
within their category before filling the four spatial slots. Spatial
targets retain 3×3 spacing. Defend goals select up to two cities by
nearest visible threat, and the reserve goal stays in the catalog.

Replaying the revised catalog on the first 16 original maps took
76.63 seconds with eight debug workers. All 63 starting observations
matched. The catalog changed at 14 roots. Mean distinct executed move
sequences increased from 5.37 to 5.48 per root, and distinct post-reply
observations increased from 5.32 to 5.44. Both catalogs had 29 roots
with different terminal outcomes. The targeted Rust tests passed
(7 with 2 ignored) and the Python suite ran 118 tests with one skip.
CPU TorchScript Rust/Python parity matched 12 goal choices and 12
actor choices, each with a five-goal catalog. Metal compiled, but
runtime parity could not start because a Metal device was unavailable.

`world_pilot_reply_experiment.py` compares both horizons on the
unchanged 116/38/38 map split with the old catalog. The engine branches
after one goal-directed own turn and one fixed Greedy opponent reply.
Both arms encode the exact endpoint into the same frozen
`units256` representation. They train matched fresh goal-conditioned
transitions and critics under three fit seeds with 600 updates per
fit. Critic selection uses validation map-mean regret and transition
selection uses validation latent MSE. Frozen fast-state fingerprints
matched before and after. The final CPU run took 25.96 seconds,
including 16.79 seconds to load and encode the panel.

The reply model's held-out latent goal-effect MSE was 0.01024, versus
0.01252 for zero effect, 0.01865 for shuffled goals, and 0.01081 when
using the own-turn forecast to approximate the reply. On stars,
income, cities, and units, the reply model's pooled goal-effect MSE
was 2.70 versus 4.67 for zero effect, 8.86 for shuffled goals, and
2.38 for the own-turn forecast. Post-reply individual MAE was 2.20
stars, 0.73 income, 0.23 cities, and 0.66 units.

On the same 149 held-out roots with 838 branches, predicted goal
regret was 0.2463 at the own-turn horizon and 0.2683 after the reply.
The paired reply-minus-own delta was +0.0219 (95% interval −0.0241
to +0.0658). Uniform choice scored 0.2873, with a reply-minus-random
delta of −0.0191 (interval −0.0537 to +0.0157). Exact-state regret
was 0.2873 for own and 0.2770 for reply.

The staged follow-up fits a 128-dimensional upper encoder and
decoder on exact frozen vectors and four observed counters, then
freezes both while fitting a goal-conditioned reply transition.
Its held-out exact-state reconstruction MAE was 0.38 stars, 0.21
income, 0.15 cities, and 0.28 units. The same decoder on predicted
states has MAE of 2.14 stars, 0.75 income, 0.24 cities, and 0.66
units. This decoder tests strategic counters and reconstruction of
the lower vector. The staged reply model tied the same-seed
unstaged model at 0.2500 predicted regret.
The paired delta was zero with a 95% interval of −0.0395 to +0.0395.
The saved reply forecasts are diagnostic checkpoints. The archive
contains one opponent policy, so this run measures that policy's
reply and leaves multi-scenario forecasting for a separate panel.

The catalog comparison and forecast runs, including per-fork scores,
are stored in `polyfish-rs/diagnostics/reply_forecast_20261206/`.

### Goal execution audit on the archived reply panel

The selected fork turn uses the Directed heuristic. It adds
goal-distance bonuses to step actions and uses a separate star-reserve
rule. Greedy handles the opponent's reply and subsequent turns with
no goal input. The saved terminal labels therefore measure the actual
executed turn followed by that continuation policy.

- Reach. A friendly unit finished on the requested tile on 582 of
  1,807 training branches (32.2%) and 226 of 593 test branches
  (38.1%). On test a unit reached it at some point on 245 branches.
  The matched alternatives for the same target ended there 4.7% of
  the time, averaged over reach branches.
- Bank. The opening star balance already met the reserve. The
  executor issued only EndTurn on all 453 training, 141 validation,
  and 149 test branches. At 29 test roots another goal completed at
  least one action and still met that star reserve.
- Defend. The city stayed friendly through the reply in 90 of 96
  test branches. It remained friendly and free of enemy occupation
  in 83 of 96 (86.5%), versus 85.8% averaged over alternatives for
  the same city. This measures the city result after one response.

Of 82 test roots with different terminal results, 75 still have
different results with the bank branch removed. The audit shows gaps
in the implementation of the goal intervention without measuring how
stable terminal labels would be under different continuation policies.
`audit_goal_adherence.py` and `goal_adherence.json` are saved with the
reply diagnostics.

## 2026-12-07 repair directed fork execution

Bank now keeps the requested reserve while ranking legal moves and
attacks. Spending-sensitive previews use the player's observation.
The collector also checks the floor after the engine commits each
bank action. Reach prioritizes landing on the target, approaching it,
and clearing a blocker, then keeps a friendly occupant on the target.
Defend garrisons and holds the city, favors healing the garrison, and
prioritizes attacks against visible nearby threats. The mandatory
reward discovered in the smoke run can resolve when the normal
12-action pass cap is reached and EndTurn is unavailable.

`world_pilot graph-fork-panel --replay-input` replays the original
Greedy prefix to each saved root, verifies the exact observed root
and complete archive catalog, and changes the Directed execution for
only the selected own turn. The Greedy reply and terminal continuation
are matched. Shards are written separately from their source. All
192 maps, 743 roots, and 4,151 branches matched, and replay took 20.12
seconds for test and 74.64 seconds for training and validation using
12 workers and an optimized Polyfish dev build.

- Bank. All 149 test branches took legal actions and kept the
  reserve on every recorded own-turn state, versus zero active
  branches before. All moved and 69 attacked. Across the corpus all
  741 branches with a legal free move, attack, or capture took an
  action, with zero reserve violations across 743 branches.
- Reach. At test, target occupancy before EndTurn went from 226/593
  to 269/593. When a direct Step was legal at the start, that went
  from 204/237 to 237/237. No branches abandoned an attained target
  before EndTurn, versus 19 previously. Among the 356 branches
  without a direct opening step, progress by the closest friendly
  unit increased from 285 to 312.
- Defend. Test garrisons at EndTurn rose from 73/96 to 91/96.
  The city remained friendly with no enemy occupying it after the
  reply on 86/96 branches, up from 83/96.

On test, 191 terminal outcomes changed and the set of best goals
changed at 92 roots. Outcome-changing roots went from 82 to 85.
Across the corpus 832 terminal outcomes changed. The frozen previous
post-reply model had 0.2818 regret against the revised outcomes.

The matched refit uses the same 116/38/38 split, fixed lower weights,
three fit seeds, and 600 updates per fit, and took 34.88 seconds on
CPU. The new post-reply forecast scored 0.2734 regret on the revised
forks versus 0.2818 for the frozen prior fit and 0.2830 for random.
The paired refit-minus-frozen difference was −0.0084 (95% interval
−0.0409 to +0.0238). On the 85 distinct-outcome roots the new model
picked a best goal 53.5% of the time with equal map weighting, versus
49.6% for the frozen model and 48.3% for random.

With actual Rust post-reply observations, the same refitted critic
scored 0.2295 regret. Its difference from random was −0.0535
(95% interval −0.0951 to −0.0152). Using predicted replies instead
raised regret by 0.0439 (paired interval −0.0044 to +0.0943).
The staged codec arm scored 0.1776 on exact replies in its single
fit and 0.2895 on predicted replies. The forecast result therefore
does not establish an improvement in goal choice. The experiment
still uses one fixed opponent continuation.

Nine Rust tests passed with two ignored, and the Python suite ran
118 tests with one skip. The revised training corpus, held-out
comparisons, and refit weights are under
`polyfish-rs/diagnostics/goal_execution_20261207/`.

## 2026-12-07 Strategist in JEPA collection

The verified GitHub `main` and worktree head are both `7d439542`,
the merge of Strategist in PR #102. The local JEPA integration
uses Strategist for bootstrap replays, execution of JEPA-selected
goals, and fixed-policy fork replies and continuations. The upper
model still selects the goal in graph rollouts. Reach and Defend
become targeted orders, and Bank filters moves against a hard
star reserve. The trainer rejects a fork whose branches carry
different policy metadata. Legacy shards retain their original
prefix policy during recovery.

The matched held-out comparison reused 38 maps, 149 starts, and
838 branches from the repaired Directed experiment. With the same
Greedy continuation, switching only the executor kept direct-step
Reach at 237/237 and left no reached target abandoned. Overall
Reach moved from 269/593 to 254/593, while progress without a
direct step rose from 312/356 to 326/356. The reserve held on all
149 Bank branches, with 148 active turns. Defend produced 92/96
garrisons before the reply and 87/96 secure cities after it,
versus 91/96 and 86/96 with Directed.

Using Strategist for the reply and terminal continuation changed
237/838 terminal outcomes, with identical commands on the
goal-directed turn. The number of roots with different branch
outcomes fell from 75 under Greedy continuation to 57 under
Strategist. These results isolate continuation effects on the
same held-out boards.

Two Strategist bootstrap games re-imported exactly with 208 moves.
Four CPU JEPA-planned, Strategist-executed games yielded 76 turns,
399 moves, and four alternative-goal roots, and completed two
training updates with a verified weight change. The collector
issued 106 plan requests and zero learned-actor requests. Four
fresh Strategist-prefix archives reproduced byte-for-byte on
replay after decompression. Eleven world-pilot and 18 Strategist
Rust tests passed, with five ignored in total. The Python suite
ran 124 tests with one skip. The CLI contract passed with the
PyTorch runtime on the library path. Metal runtime validation
reported that no device was available.

The exact replay of archived training starts stopped on seed
90461001 at turn 15 because the observed root differed on the
current engine. The 38-map exact comparison is preserved. The fresh
Strategist corpus uses the same 116/38/38 split and took 40.89 seconds
to collect. The trainer loaded all 192 shards and verified Strategist
provenance for the prefix, execution, and continuation across 737 roots,
4,372 branches, and 35,894 moves. Held-out branches differed in terminal
outcome at 51 of 144 roots. All records, reports, and smoke weights are under
`polyfish-rs/diagnostics/strategist_20261207/`.

### Reach miss audit

Compare Strategist and repaired Directed on the same 38 archived
maps, holding the Greedy continuation fixed. Use the saved legal
lists and observations at each action. A witness is an executed
line from the same root that puts a friendly unit on the target.

Strategist reached all 237 of 237 initially legal direct steps
and 254 of 593 Reach targets overall. Of the 339 misses, 115
started with an enemy on the target and 45 had a legal attack
on that tile during the selected turn. None had a legal Step
to the target along Strategist's executed path.

An alternative reached 18 of the missed targets and held 17
through EndTurn. The shortest recorded line contained combat in
all 18 cases. Eight finished by attacking the target and ten by
stepping onto it. The first action that differed from Strategist
was already in its legal list for all 18. It was a Step in 17
cases. In the other 321 misses, the saved actions did not establish
same-turn reachability.

For seed 90461186, seat 1, turn 15, Strategist moved the rider
113→103. The witness moved it 113→114, attacked and advanced to
104, then used its remaining movement to step onto target 115.
For seed 90461021, seat 2, turn 15, the first step 92→69 put a
unit in range to attack and take contested tile 57. Strategist
chose 92→79. These lines illustrate setup moves whose immediate
distance score does not express the tactical finish.

Against the fixed continuation, the shortest witness line's
terminal outcome was better in three cases, worse in five, and
the same in ten. This diagnostic measures feasibility and the
outcome of whole executed lines. It does not isolate the causal
effect of reaching the tile. Per-branch witness commands are in
`audit_reach.py` and `reach_audit.json` under the Strategist
diagnostics.

## Reach action-sequence search

Enable the pilot with `--goal-executor strategist-search`. For a
Reach goal without a direct legal Step, the executor can search
up to four nearby Step or Attack moves on a clone of the player's
observation. It tries up to 16 root actions, then retains up to
eight states per depth and six actions per state, for at most
160 search simulations. It rejects friendly casualties and
requires actual friendly occupancy. Among equally short routes,
it prefers retained friendly health and reduced nearby enemy
health. Each remaining action is checked against a fresh
observation and the real legal list before commitment. Strategist
handles other goals, direct arrivals, and unresolved searches.

The collector saves equally short, near-best completing first
actions as optional `completion_starts` labels. The selected
branch must actually retain the requested tile through its own
turn. The actor loss assigns credit to any of those legal starts
and keeps the executed action as the fast transition target.
Older shards still use the single executed action and its
equivalent move codes.

On the 38 matched Greedy-continuation maps, completion rose from
254/593 to 274/593, with 20 newly reached and zero lost targets.
The search recovered 13 of the 18 previously witnessed misses
and found seven additional arrivals. All 237 direct targets were
held and Bank and Defend commands were identical. Six terminal
results improved and one worsened. The sample had 75 roots with
different goal outcomes before search and 74 after. There were
36 sequence-labeled decisions with 77 eligible first actions,
including 22 decisions with multiple options. The 38-map replay
took 28.42 seconds with 12 workers.

The three-action Rider path to 115 on seed 90461186 ran exactly
as witnessed, through Step 113→114, Attack 114→104 and Step
104→115. The two-Rider plan on seed 90461122 held target 48
after both approach steps and two attacks.

The 192-map Strategist-prefix and continuation corpus replayed
all 737 roots and 4,372 branches on the original split in 44.51
seconds. Reach completions rose from 1,154 to 1,187 of 2,920, and
10 terminal labels changed. The number of roots with different
goal outcomes rose from 262 to 265. The sequence teacher
supplied 77 training, 24 validation, and 21 test decisions.

In the frozen-backbone actor probe, three matched fits selected
checkpoints on validation maps after at most 300 updates. On the
21 held-out examples, the single-action Strategist imitation arm
chose a search-verified start in 17/63 selections across fits.
Search imitation chose one in 20/63. The original frozen actor
chose one in 6/21. This small offline probe measures first moves.
It does not measure learned execution through the rest of the
turn or arena strength. The search and comparisons run in Rust;
the learned latent transition is a separate validation target.
The regular JEPA loss also completed an update on two
multi-start examples. The full corpus loaded with 77 training
labels, 26 of which had multiple verified starts. Twelve Rust
tests passed with two ignored, 125 Python tests ran with one
skip, and the CLI contract passed.

The revised corpus, comparisons, actor probes, and reproduced
labels are stored in `polyfish-rs/diagnostics/reach_sequence_20261207/`.

### Matched collection throughput

Replayed the same 192 archived maps and 4,372 exact goal branches
with each executor twice. All runs used the same binary, 12 native
workers, a 30-turn cap, Strategist continuations, and gzip output
on the same filesystem. The M3 Max was plugged in. Run order was
Strategist, Strategist with search, search again, then Strategist.

Strategist took 32.53 and 34.26 seconds. Search took 44.14 and
35.78 seconds. Mean collection time rose from 33.39 to 39.96
seconds (+19.7%), and throughput fell from 130.9 to 109.4
branches per second (−16.4%). The spread across the two pairs
limits the precision of that estimate. These timings include
archive replay, terminal continuations, and compressed writes.
Search runs on the CPU, with at most four own-turn actions,
and this benchmark does not measure learned actor or GPU throughput.

The command and per-run counts are saved in
`polyfish-rs/diagnostics/reach_sequence_20261207/throughput/`.

## Five-action learned actor search

`world_pilot_actor_search.py` tests the frozen `units256` EMA checkpoint
from `slow_joint_sigreg_20261121/run400/ema.pt`. The planner chooses the
goal and target once per turn. At every actual move the actor proposes up
to five distinct first moves in score order and gives each path its
highest-scored follow-up actions. The fast predictor advances both the
spatial and strategic state in a batch at each depth. EndTurn freezes the
path at the pre-EndTurn state. One batch decodes the endpoints and scores
win value. Reach prioritizes target occupancy then nearest friendly unit
distance, Defend prioritizes ownership with a garrison, and Bank
prioritizes meeting the reserve. Win value breaks ties in goal progress.
The actor commits the selected first move and replans with fresh inputs.

The diagnostic Rust bridge checks the archive root and supplies legal
moves for each imagined path from an observation-only simulation. The
actor sees these legal action codes and its own predictions at deeper
levels. The bridge's endpoint measure is used only for analysis. Real
turns and fixed Strategist continuations are played in the Rust engine.
The diagnostic uses the existing integrated actor checkpoint with its
own fast predictor. It does not combine the separate later unit-token
and settlement experiments with this actor.

The three-map validation smoke completed all 36 attempted turns. On
the 38 held-out maps, the three arms played the same 144 roots with
the same starting goals (136 Reach, three Defend, five Bank).

| Actor | Reach fulfilled | Kept after reply | Terminal wins (of 144) | CPU seconds |
| --- | ---: | ---: | ---: | ---: |
| One-move actor | 9/136 | 9/136 | 71 | 10.71 |
| Five paths, depth 3 | 10/136 | 9/136 | 70 | 19.61 |
| Five paths, depth 5 | 9/136 | 8/136 | 71 | 23.06 |

At depth five, three Reach targets were newly met and three were lost
versus one-move execution. The map-mean delta was +0.2 percentage points
with a paired 95% interval of −3.1 to +3.7 points. Both search arms
proposed a completing path at 20 of 136 Reach starts and chose one at
11 of those starts. Nineteen starts had a completing proposal at both
depths. On Reach starts, the depth-five model predicted completion on
seven chosen paths. Three were correct, four were false positives, and
eight additional chosen paths completed in the engine without the
model anticipating it. At least one path actually advanced five actions
at 107 Reach starts. The limited Defend and Bank counts are insufficient
for a separate conclusion.

The CPU timings include the observed-board legality bridge, exact
continuations, and data transport. MPS was unavailable in this session.
The probe measures learned search with engine-assisted action proposals
and a frozen one-step transition. Production GPU performance and learned
action availability remain separate tests.

Reproduce with `world_pilot_actor_search.py --paths 5 --depths 0 3 5`,
the existing `diagnostics/goal_execution_20261207/test_seeds.json`
manifest, and the `diagnostics/strategist_20261207/fresh_training_panel/`
archive. The reports and per-root selections are in
`polyfish-rs/diagnostics/latent_actor_search_20261207/`.

### MPS access and rerun

The workspace-restricted process reported that PyTorch 2.12.1 was built
with MPS, but found zero Metal devices. Its allocation error mentioned
macOS 14 even though the host runs macOS 26.5 on an M3 Max. The same
interpreter and wheel with direct GPU access found one device and
computed a tensor result on `mps:0`. No runtime installation changed.
The probe now defaults to MPS and stops before preparation if the device
is unreachable. A CPU run requires `--device cpu`.

The direct-access rerun used MPS with PyTorch CPU fallback disabled.
All 144 per-root result records matched the CPU run at each depth.
End-to-end times for the one-move actor and depths three and five were
17.61, 36.95, and 47.72 seconds. The probe reads actor scores back to
the CPU at each depth and waits for legal moves from the Rust bridge.
Those times cover the serial Python/Rust probe and its continuations.
The rerun is recorded in `report_mps.json` alongside the original
`report.json`. The Python suite ran 128 tests with one skip, including
the check that an inaccessible MPS device requires explicit CPU selection.

### Depth-five CPU and MPS profile

The profile replays the same saved turns on CPU and MPS using five
paths of depth five, the frozen EMA checkpoint, and the same Rust
legality bridge. CPU PyTorch used four threads. The M3 Max was on AC
power. The wall-clock counters measure model calls, tensor preparation,
blocking score readback, Python bookkeeping, and calls to Rust. Rust
also logs legality and shadow simulation inside each request. Those
inner timers explain the waits and should not be added to outer totals.
Opponent replies and terminal continuations are included in the
end-to-end result and timed separately.

At a cap of 16 boards, the first MPS pass took 46.86 seconds against
23.60 on CPU. Model calls accounted for 20.89 versus 2.05 seconds.
The second MPS pass in the same process fell to 27.71 seconds, with
2.53 seconds in model calls. CPU repeated in 24.03 seconds. Matched
first-pass Rust round trips took 21.13 seconds on MPS and 20.95 on CPU.
Within the MPS imagined-move wait of 11.65 seconds, Rust spent 7.05
seconds generating legal moves, 3.33 seconds cloning/simulating paths,
and the remainder preparing observations, replies, and transport.

The first MPS pass spent 1.32 seconds in 1,073 blocking readbacks
totalling 1.62 MiB. A separate pass drained MPS before reading and
observed 0.48 seconds in those readback calls, including allocation and
transfer. Explicit drains added barriers and isolate readback from
queued model work. The wall-clock profile preserves the original
ordering for measuring throughput. Follow-up actor scoring accounted
for 11.11 seconds of first-pass model call time versus 0.54 when
replaying the same batch shapes in the same Python process.

| Concurrent board cap | Saved turns processed | CPU first pass | MPS first pass | MPS readbacks | Mean fast-predictor batch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 144 | 23.60 s | 46.86 s | 1,073 | 32 paths |
| 64 | 144 | 21.98 s | 36.21 s | 391 | 87 paths |
| 144 | 144 | 21.19 s | 25.77 s | 142 | 236 paths |
| 512 | 576 | 87.33 s | 101.23 s | 273 | 498 paths |

The largest load repeats the same 144 starts four times as independent
boards. It processes the same 4,720 real moves on both devices, with
identical per-turn results. Imagined-move waits were 47.38 seconds on
CPU and 47.32 on MPS, of which about 28.7 seconds per arm were legal
move generation. The latter runs serially in each Rust request.
The GPU-to-CPU time ratio improved from 1.99 at 16 to 1.16 at 512.
Throughput on MPS nearly levelled between the 144 and 512 caps,
at 5.59 and 5.69 saved turns per second.

Per-stage timings, result parity records, and the sequential runner
are in `polyfish-rs/diagnostics/latent_actor_search_20261207/profiling/`.
The separate short native host trace showed 1,077 samples inside
`MPSGraph compileWithDevice` and five additional samples in Metal
pipeline compilation, out of 6,257 Python stack samples. This confirms
compilation in the first-pass workload. The stack counts describe the
short trace and the wall timings above describe the full matched panel.
Rust pilot tests and the CLI contract passed, and the Python suite
ran 128 tests with one skip.

## Native latent action proposals and 512-game benchmark

The proposal head trains on the observed tactical legal lists and
chosen moves from the 116 training maps of the Strategist corpus.
Each forecast starts from the frozen EMA `units256` encoder and
uses teacher actions for training latents up to four moves ahead.
The tactical code table has 6,506 entries for Step, Attack, Capture
and EndTurn. All real legal move families remain available at the
first move. The tactical restriction applies to imagined follow-ups.
Validation selected update 1,600. On 5,145 held-out rolled
observations, the top proposal was legal 80.1% of the time and
at least one of the top five was legal in 93.3%. The frozen integrated
EMA checkpoint supplies the actor and fast transition.

The Metal sequence executable chooses up to five distinct exact legal
first moves, rolls each path forward five actions inside the same
MPSGraph submission, and computes the endpoint goal progress and
win value. The proposal head shortlists seven tactical follow-ups,
plus EndTurn, and the existing actor ranks the shortlist.
EndTurn holds the pre-EndTurn latent. A real execution uses the
winning candidate and stops after an illegal suffix, a non-Step
action, a fog reveal, or the end of the own turn. Native input batches
use cached shapes and permit three submissions in flight. Only the
endpoint scores and proposed codes leave the graph.

The held-out native audit replays all five paths at the same 144
saved starts and selected goals. The Torch predictor reproduced
all 720 goal-progress scores and differed by under 0.000001 on
endpoint win value. Rust accepted 40 of 720 entire sequences, including
34 of 680 Reach attempts. Two of 136 Reach starts offered a completely
legal sequence that finished on the target. Twenty starts offered a
prefix that reached the target before the first illegal move or sequence
completion. In 117 of the 680 broken paths, the first illegal action
repeated a move code that had already been played in the same path.

The full-game benchmark uses both seats on 256 fresh maps starting
at seed 92370000, a 30-turn cap, and the same fixed Strategist opponent.
The goal-directed no-search control uses the frozen planner and
Strategist to carry out the selected goal. The present engine-assisted
arm checks each imagined prefix with Rust and commits one actual move
per decision. The native arm uses the learned proposal head and executes
the verified prefix of the winning path. The current engine-assisted
control uses parallel shadow branches, compact observation messages,
and padded MPS action batches. The native arms use the optimized Rust
build and 12 engine workers with a GPU batch cap of 64.

| Arena arm | Complete games | Elapsed | Wins against fixed Strategist | Actor actions |
| --- | ---: | ---: | ---: | ---: |
| Plain Strategist | 512 | 2.15 s | 256 | 81,855 |
| Frozen planner with goal-directed Strategist | 512 | 3.10 s | 28 | 47,805 |
| Engine-assisted search, PyTorch MPS | 512 | 257.31 s | 24 | 42,483 |
| Engine-assisted search, PyTorch CPU | 512 | 63.56 s | 24 | 42,512 |
| Latent-only imagined search, native MPSGraph | 512 | 19.26 s | 38 | 50,341 |

The engine-assisted control proposed 677 of 680 fully legal Reach
sequences when replayed on the same real held-out starts. Twenty of
the 136 Reach starts offered an entirely legal completing path, and
the engine-assisted actor chose one at 11 starts. For the native arm,
43,204 of 46,259 winning real prefixes executed one action, 2,266
executed two, 590 executed three, 160 executed four, and 39 executed
five. The 13.36× gain against the engine-assisted MPS implementation
includes both the native backend and the changed search scheduling.
The optimized exact arm spent 6.96 seconds inside Rust's imagined
action handlers, so Rust simulation alone accounts for a small share
of the old implementation's full wall time in this benchmark.
The same engine-assisted search ran on CPU in 63.56 seconds with
the same overall win count. Native MPSGraph was 3.30× faster than
that control.

Native games stopped on elimination or after turn 30. Of 512 games,
486 ended by elimination, with the learned side eliminated in 463.
The other 26 reached the cap and were decided by score. The median
terminal turn was 16. The engine-assisted MPS arm ended at median
turn 15, with 494 eliminations and 18 score decisions.

The native arm's +2.73-point paired win-rate difference against the
engine-assisted MPS arm has a 95% map-bootstrap interval of
−0.005 to +5.66 points. The native and
engine-assisted arms use the same frozen planner as the goal-directed
Strategist control. The plain Strategist arm generates its own strategy.
This benchmark records terminal outcomes and counters, and each game
has one experimental side. Historical self-play collection numbers
include different opponents and records.

Run `python scripts/run_latent_actor_benchmark.py --part full` from
`polyfish-rs` using the training environment and optimized Metal
collector. Use `--output-dir` for a fresh run or `--part postflight
--exact-device cpu` for the standalone Strategist and CPU comparisons.
By default the runner reads the saved checkpoint, Metal export, and
replay panel described above and writes to
`polyfish-rs/diagnostics/latent_only_20261207/`. The proposal head's
training metrics and serialized artifacts are in
`polyfish-rs/diagnostics/latent_actor_search_20261207/learned_proposals/`.
The native Rust suite passed 14 tests with two local profiler cases
ignored. The Python suite ran 128 tests with one skip. The CLI contract
passed.

## Latent action sequence generation, Phase 0 — December 7, 2026

The autoregressive control uses the frozen EMA `units256` checkpoint
and existing 6,506-code proposal head. The experiment writes the
checkpoint, proposal, binary, Metal manifest, and replay split hashes
to its result files. The candidate width is five and the depth is five.
Use `python scripts/run_latent_actor_benchmark.py --part baseline`
from `polyfish-rs` with a fresh output directory.

With AC power, 12 workers, a Metal batch cap of 64, and the same fixed
Strategist opponent, the 512-game warm-up took 19.10 s (28 graph
compiles). The three measured runs took 13.52, 17.16, and 19.31 s
with zero graph compiles. Each won 38 games. The median run produced
29.83 games, 2,933 real actor actions, 2,695 planning decisions, and
10,867 candidate paths per second. Executed actions per decision
averaged 1.088. There was a four-action difference in the median
run's total work relative to the other two measured runs. The latter
two also reproduced the historical action and outcome counts.

Of the 43,204 decisions that executed exactly one action in the
final repetition, 10,513 stopped on an illegal suffix. The other
32,691 stopped on EndTurn, terminal state, fog reveal, an attack,
a capture, or another non-Step move. Across all 46,259 decisions,
12,102 stopped on illegal moves. Keep the execution safeguards fixed
when measuring how much better generation changes burst length.

Rust replayed the same 720 drafts on the same 144 held-out starts.
It reproduced all historical draft codes, exact progress, and legal
prefix lengths. The largest difference from the past native endpoint
value was 0.00000021. At positions one through five, legal moves
numbered 720/720, 462/718, 221/462, 95/221, and 38/95 among actions
actually attempted. The counts of unreached actions by position
were 0, 0, 256, 497, and 623. The non-EndTurn legality rate was
1,534/2,214 attempted actions. There were 117 first illegal moves
that repeated an already executed code. Two drafts ended early by
EndTurn, both before satisfying their assigned goal.

Reach had 34/680 fully legal drafts, including 32/678 five-action
drafts. The latter averaged a 2.13-action legal prefix. Two of 136
Reach starts had a fully legal completing draft, and the actor chose
one at both starts. At one of those two starts the goal was still
fulfilled after Strategist's reply. The latent endpoint predicted
Reach completion on 39 paths. The four paths that both replayed
legally and reached the target had predicted endpoints short of
the target. The audit could replay the opponent reply for 709/720
drafts. The other 11 stopped at an own-turn decision that offered
no legal EndTurn and required another choice. The audit retains
their exact prefix results and leaves their reply result empty.
The panel has three Defend and five Bank starts, so treat their
results as descriptive until there is a balanced evaluation panel.

On the same 64 saved starts, batches of 8, 16, and 64 boards took
4.91, 7.58, and 14.28 ms median wall time per warmed native search
request. The corresponding mean Metal completion waits were
1.45, 3.06, and 7.10 ms. The wall measurement includes observation
preparation, the full native sequence graph, result readback, and
the probe's serialization. Each measured request dispatched one
cached sequence graph. These records are in `phase0/fixed/`.

An isolated GPU timing test reused the native proposal and selection
operators and the same frozen weights on deterministic synthetic
latents. Across 60 rounds per shape after eight warmups, root selection
plus four follow-up selections took a median 1.36, 1.04, and 1.49 ms
of GPU timeline time for 8, 16, and 64 boards. At 64 boards the p90
was 1.70 ms. The test uses Metal command buffer timestamps bracketing
the isolated graphs and includes marker overhead and gaps between their
command buffers. It excludes encoding, the transition model, and
endpoint scoring. The isolated graphs matched normal MPSGraph execution
byte for byte. See `gpu_generation.jsonl` for the per-stage timings
and `sequence_generation_gpu_profile` for the opt-in test.

For corpus preparation, the saved Strategist archive partitions into
116 training, 38 validation, and 38 test maps with 21,891, 7,155, and
6,848 recorded decision positions. Taking a window from every decision,
allowing any first move and stopping the continuation at EndTurn or
before a move outside the tactical vocabulary, gives 3,753 training
windows of length five. There are 9,246 training windows of length one.
Keep padding separate from an observed EndTurn when reusing them. The
test archive already includes 153 assigned Defend and 144 assigned Bank
turn continuations across those held-out maps, which can supply
candidate positions and goals for the balanced panel.

The native Rust suite passed 16 tests with three opt-in diagnostics
ignored. The generation diagnostic passed separately on Metal.
The Python suite ran 130 tests with one skip, and the CLI contract
passed.

Raw records are in
`polyfish-rs/diagnostics/latent_sequence_generation_20261207/phase0/`.

### Exact sequence corpus

`world_pilot graph-sequence-corpus` replays each archived Strategist
command spine and checks every starting observation against the saved
frame. From each decision it keeps up to 24 distinct exact paths from
the same board and goal. Sources include the archived Strategist
sequence, a sampled root followed by goal-directed exact choices,
random legal paths, and perturbed archived paths. Every first move
comes from the real legal list. Follow-ups use the existing 6,506-code
tactical vocabulary. Records store the legal list at every prefix and
root-relative changes to the observed frame. Shorter recorded paths
carry an explicit stop reason. EndTurn is a real move and training pads
only after the last recorded action.

The first ingestion caught a mismatch between engine move enums and
the policy's action IDs. The v2 corpus uses the policy IDs, and a Rust
test checks the complete 6,506-code vocabulary. The verified v2 train
split contains **456,149 paths** on 116 maps, built in 51.36 s (8,881
paths/s) while the validation collector ran concurrently. Counts were
21,891 Strategist, 137,732 goal-directed, 155,766 random, and 140,760
perturbed paths. The 38 validation maps yielded **150,151 paths** in
36.69 s. Together the exact compressed shards occupy about 1.3 GiB.
Encoding and verification took 93.21 s for training and 30.02 s for
validation. The per-map feature manifests keep shard hashes and the
frozen EMA checkpoint hash.

The held-out balanced panel has 144 new turn starts on 37 test maps.
It includes 48 Reach and 48 Defend goals that were unfulfilled at
the start, and 48 Bank maintenance goals. It is disjoint from the
original 144-start panel by turn start. Training and test are disjoint
by map. The panel uses the native planner's target vector for each
assigned goal and the same exact Rust reply policy as the original audit.

### Parallel generator and matched-data control

The generator uses the frozen 32-channel spatial representation and
256-dimensional strategic vector, the assigned goal, and the exact
first action. Its four continuation slots attend to each other and the
board. It has three width-128 blocks, four attention heads, dropout
0.1, and 682,189 trainable parameters. A1 fine-tunes the existing
22,128-parameter autoregressive proposal head. The native root and
endpoint rankers remain frozen in both arms.

Each arm first ran 3,600 updates at batch 128 with the same seeded
sample order and validation split. B trained in 85.76 s with
validation loss falling from 4.223 at update 450 to 3.508. A1 trained
in 77.80 s with validation loss falling from 3.865 to 3.651.
The objectives differ in their handling of PAD and the autoregressive
availability auxiliary, so compare each loss curve within its own arm.

On the 148-start validation audit, B produced 428/710 fully legal
Reach paths and had a completing path at 19/142 Reach starts.
It proposed 480 early EndTurns and only 1/148 five-action Reach
drafts was fully legal. Repeating a previously applied move was
the first mistake on 222 of 282 invalid Reach paths.

The selected first-pass B proposed 39,814 drafts on training maps.
Rust replayed them in 6.07 s and found 13,888 with an illegal move.
The repair labels keep the exactly verified prefix. Both arms ran
another 1,500 matched updates at batch 128, with one batch in four
drawn from these verified failures and the rest from a single
goal-progress-ranked legal teacher per board/first-action pair.
A margin favors verified tactical moves over a premature stop or
the first exact illegal draft move at that same prefix. Post-EndTurn
padding is excluded from the continuation loss.

For checkpoint selection, maximize exact legal non-EndTurn follow-ups
per candidate on the validation Reach panel with a five-percentage-point
guard on the share of starts that have a completing path. The selected
B at adaptation update 1,500 averaged 1.08 legal follow-ups per draft,
up from 0.85, with 13/142 Reach starts offering a legal completion.
Its 330 early EndTurns were 150 fewer than the first pass. The A1
selection was the earlier supervised checkpoint, which averaged 1.63
legal follow-ups and had a completing path at 4/142 starts. Earlier and
adapted candidates, the locked decisions, and raw validation reports
are in `development/selection_A1.json` and `development/selection_B.json`.

### Energy refiner and native parity

The locked B checkpoint generated a fresh set of 41,468 training-only
drafts in 8.05 s. Rust checked them in 6.72 s and flagged 23,344
with an illegal move. Refiner batches mix these exact draft/repair
pairs with synthetic changes to verified paths. The synthetic edits
include repeated moves, reordered moves, incompatible action codes,
and premature EndTurn. Legal premature EndTurns supply a correction
example without a legality energy penalty. The unchanged root move
and legal prefix provide identity supervision.

The refiner starts from a copy of B plus draft embeddings and a
scalar energy head, with 1,515,214 trainable parameters. B remains
frozen. The refiner took 80.36 s for 2,250 updates at batch 128.
Validation loss fell from 4.250 to 4.046. The selected final
checkpoint averaged 1.18 legal non-EndTurn follow-ups per candidate
and offered a legal completing path at 14/142 validation Reach starts,
up from B's 1.08 follow-ups and 13/142 starts. See
`development/selection_C.json` and `experiment/training_curves.png`.

In native Metal, the root scorer selects the same distinct exact
first actions. The generator emits the entire continuation, the
refiner can revise it, and the existing sequential transition model
plays the chosen tokens out to the endpoint. The frozen alignment
and value heads still rank those endpoints. The energy head supplies
training supervision and reports draft energy for analysis. Search
and refinement use one native sequence dispatch, with real-move
application guarded by Rust. In the trained-model PyTorch parity
fixture, all generated and repaired IDs matched exactly. Maximum
absolute errors were 0.00000954 in generator logits, 0.00001144 in
refiner logits, and 0.00000226 in draft energy.

### Held-out exact replay

The 144 archived starts and the 144 balanced starts use identical
observations and goal assignments for all arms. The original Reach
subset has 136 starts and 680 drafts. “Offers” counts starts where
any draft is fully legal and completes the goal. “Selects” counts
starts where the frozen endpoint ranker chooses such a draft.

| Arm | Fully legal Reach drafts | Fully legal five-action Reach drafts | Offers | Selects | Selected and held after reply |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0 original autoregressive | 34/680 | 32/678 | 2 | 2 | 1 |
| A1 retrained autoregressive | 54/680 | 52/678 | 1 | 1 | 0 |
| B parallel generator | 221/680 | 4/336 | 7 | 0 | 0 |
| C one refinement pass | 240/680 | 16/333 | 9 | 1 | 1 |

The balanced panel has 48 assigned goals of each kind. The number
of starts offering a legal completion was as follows.

| Arm | Reach | Defend | Bank |
| --- | ---: | ---: | ---: |
| A0 | 0/48 | 0/48 | 2/48 |
| A1 | 0/48 | 3/48 | 11/48 |
| B | 6/48 | 5/48 | 18/48 |
| C | 4/48 | 7/48 | 19/48 |

Across all goal types and draft lengths, B raised legality
by 23.33 percentage points versus A1 on the archived panel (paired
95% map interval +15.24 to +31.75 points). Among five-action drafts
the change was −7.12 points (−10.82 to −3.85). The balanced panel
gave +17.78 points overall and −10.89 points at five actions.
Early EndTurn accounted for 337 B drafts on the archived panel,
versus 2 for A1. B's balanced-panel gain was +10.42 points in starts
offering a completed goal (95% interval +1.43 to +19.86) and +6.25
points in starts selecting one (+0.64 to +12.59).

A single refinement pass raised five-action legality by 3.32 points
on the archived panel (+1.38 to +5.32) and 3.30 points on the balanced
panel (+0.90 to +6.42). Across all draft lengths, C fixed 34 and
broke 15 drafts on the archived panel, and fixed 32 and broke 21
on the balanced panel. C's change in balanced-panel selected goal
completion was 0.00 points (−4.11 to +3.60). The energy head's AUC
for separating illegal from legal B drafts was 0.470 on the archived
panel and 0.508 on the balanced panel.

- On map 90461186, turn 7, seat 1, B captured at 94, moved 79 → 90,
  then tried 79 → 90 again. C replaced the second move with 56 → 67.
  All five actions then replayed, and the unit held the target at 90
  through the reply. The frozen ranker selected another first action.
- On map 90461175, turn 7, seat 2, B reached and held tile 68 by
  moving 60 → 59 and 69 → 68. C redirected the second move to 59,
  which the first move occupied. The replay stopped after one move,
  leaving the goal one tile away.

### Matched Metal arena and throughput

On AC power, an M3 Max ran all four primary arms on the same 256
maps in both seats, with the 30-turn cap, Strategist opponent,
12 workers and Metal batch cap of 64. The three measured repetitions
per arm reused cached executables and compiled zero new graphs.
The table reports median rates across those repetitions.

| Arm | Timed wall seconds, three repetitions | Wins in each 512-game repetition | Games/s | Real actions/s | Decisions/s | Drafts/s | Actions/decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 | 17.12, 20.15, 19.25 | 38 | 26.59 | 2,615 | 2,403 | 9,689 | 1.088 |
| A1 | 13.35, 17.28, 19.72 | 43 | 29.63 | 3,139 | 2,807 | 11,442 | 1.118 |
| B | 5.53, 5.51, 5.57 | 7 | 92.54 | 4,171 | 3,222 | 14,619 | 1.294 |
| C | 7.37, 7.26, 7.39 | 7 | 69.50 | 3,121 | 2,409 | 10,946 | 1.296 |

B's win rate fell 7.03 points versus A1 (paired 95% interval −9.77
to −4.49 points in all three repetitions). C's change against B was
0.00 points (−1.17 to +1.17). B and C finished at median turn 13,
against turn 17 for A1. They executed roughly 23,000 actor moves
across the arena, versus 54,245 with A1. That was about 3.2 moves
per actor turn with either parallel arm and 5.9 with A1. B cut
illegal-suffix stops from 11,146 to 360 and cut one-action decisions
from 91.2% to 72.7%. Faster games included substantially less play.

On the same saved starts at batch 64, the complete search request
took a median 14.61, 14.47, 15.03, and 22.27 ms for A0, A1, B, and C.
The isolated GPU span for follow-up generation was 1.08 ms for A1
and 6.86 ms for B. The separate latent rollout stage dropped from
2.37 to 1.73 ms. In C, the isolated additional refinement stage took
6.99 ms. GPU timings use markers and synthetic latent inputs with
the trained weights. They exclude encoder and endpoint scoring.
Saved-start timings include the whole graph and probe. The arena
shows how faster execution bursts and shorter games change total work.

On the original Reach panel, C reached 35.3% fully legal overall,
an average five-action legal prefix of 2.52, a completing candidate
at 6.6% of starts, and 77.2% non-EndTurn legality among attempted
moves. This falls below the respective 80%, 4.5, 15%, and 97%
initial targets. B and C both met the 20-second raw arena target.
The fixed-size results establish the per-request cost separately.

### Extra refinement passes

On the same Reach starts, two passes produced 235/680 fully legal
drafts, including 12/332 five-action drafts. Four passes produced
236/680 and 12/331. Each offered a completing candidate at 8/136
starts and selected a legal completion once. A single pass offered
one at 9/136 starts and delivered 16/333 legal five-action drafts.
On the balanced panel, each additional-pass arm selected the same
number of completing drafts as one pass (16/144).

At 64 boards, the isolated refinement stage took 6.99, 13.78,
and 27.06 ms for one, two, and four passes. The full saved-start
request took 22.27, 29.06, and 42.38 ms respectively. Exact replay
and the fixed-batch GPU profiles cover the extra passes. The
three-repeat game arena covers the four primary arms.

### Conclusion

- **H1 · Joint generation.** B offered more legal goal-completing
  drafts. A1 produced more executable five-action drafts on both
  panels. B's overall legality gain depended on shorter drafts.
- **H2 · Refinement.** One pass improved exact five-action
  legality by about 3.3 percentage points, with paired intervals
  excluding zero on both panels. The energy readout was near
  chance, more passes added cost, and selected balanced-panel
  completions and arena wins stayed level.
- **H3 · Throughput.** B completed the arena faster, with shorter
  games and roughly 58% fewer actor moves than A1. On identical
  fixed-batch requests, B took longer, with a larger GPU
  generation span. C added more per-request time. Both parallel
  arms won 7/512 against A1's 43/512.

The frozen endpoint also missed observed completions. Across all
goals on the archived panel, C's latent endpoint indicated 29
completions. Rust verified 18 legal completions, with two paths
in both sets. This leaves a separate ranking problem even when a
draft is executable.

The native Rust suite passed 18 tests, and the selected checkpoint
parity and isolated Metal profiles passed separately. The Python
suite ran 142 tests with one skip, and the CLI contract passed.
All raw comparisons, map-paired intervals, and the loss plot are
in `polyfish-rs/diagnostics/latent_sequence_generation_20261207/experiment/`.
The matched runner is `scripts/run_action_sequence_experiment.py`.

### Doubled update-budget follow-up

Continue the locked B generator for 5,100 additional updates and the
locked C refiner for 2,250, giving cumulative budgets of 10,200 and
4,500. Each uses its final training objective, the same cached exact
and model-repair examples, batch 128, and the original final-stage
learning rate. The generator and the refiner are tested independently.
C keeps the original B generator as its fixed parent. The old checkpoints
contain weights only, so the continuation starts with fresh AdamW state
and a new training-row shuffle. The validation seed and sampled rows
remain fixed. Save B checkpoints every 850 updates and C checkpoints
every 750.

For this follow-up, select on the original, separate 38-map validation
split. Count legal five-action Reach drafts over all proposed candidates
to account for short plans, and require at least as many selected legal
goal completions as the locked checkpoint. Advance an arm to the matched
arena when one measure rises and the other holds or rises. Evaluate the
locked extension on the original and balanced replay panels.

B finished the additional 5,100 updates in 125.42 s. Training loss
fell from 3.799 at the original cutoff to 3.478, and validation loss
from 4.260 to 4.229. C finished the additional 2,250 updates in
85.62 s, with training loss moving from 3.214 to 2.706 and validation
loss from 4.046 to 3.334. The final checkpoint won validation selection
for each arm.

| Arm | Legal five-action drafts, of 710 candidates | Selected legal Reach completions, of 142 starts |
| --- | ---: | ---: |
| B original → extended | 3 → 10 | 3 → 5 |
| C original → extended | 8 → 19 | 4 → 4 |

The paired change in legal five-action drafts per candidate was +0.99
percentage points for B (95% interval −0.29 to +2.30) and +1.55
points for C (+0.14 to +3.15). Both advanced to the arena. See
`extension/validation/selection_B.json`, `selection_C.json`, and
`extension/training_curves.png` in the experiment directory.

The held-out results were mixed across boards. On the original Reach
panel, B improved from 4/336 to 17/360 legal five-action drafts.
Per candidate, that was +1.91 percentage points (paired 95% interval
+0.45 to +3.64). C improved from 16/333 to 21/334, a +0.74-point
change per candidate (−0.74 to +2.37). On the balanced Reach panel,
B stayed at two legal five-action drafts and C went from seven to
nine. On the original Reach panel the selected draft completed its
goal at 0 → 1 starts for B and 1 → 2 for C. Across all 144 balanced
starts, selected completions moved 16 → 13 for B and 16 → 19 for C.

In three warmed arena repetitions on the same 256 maps in both
seats, B won 2/512 each time, down from 7/512. The paired change was
−0.98 points (95% interval −2.15 to 0.00). C won 3/512 each time,
down from 7/512, a change of −0.78 points (−1.76 to +0.20). Median
wall times were 5.31 s for B and 7.38 s for C, with zero compilation
in the measured repetitions. Longer training improved executable
five-action drafts on the original panel. The arena results leave
the win-rate gap to the retrained autoregressive control unresolved.

The extended checkpoints and original controls used matching engine
and board archive identities. The refiner still used the original
generator. Raw held-out audits and arena records are in
`extension/eval_B/` and `extension/eval_C/`. Paired comparisons
are in `extension/paired_results.json`.

### EndTurn attribution experiment

The original frozen B arena committed 4,088 of its 7,186 EndTurns
as sequence follow-ups. It averaged 2.21 non-EndTurn moves per turn
and won 7/512. A1 committed every EndTurn from the root, averaged
4.90 non-EndTurn moves per turn, and won 43/512. This experiment
holds the original frozen B checkpoint and the rest of the world
model fixed.

- **B control** uses its normal proposal, latent rollout and execution.
- **Defer** uses the same native graph, score and draft selection.
  Rust stops immediately before a legal follow-up EndTurn, refreshes
  the real board and legal list, and requests another decision with
  the same goal. The root may still end the turn. Each decision has
  already committed a move before it can defer. The move limit still
  forces a root EndTurn at the existing cap.
- **Mask** removes EndTurn from the four follow-up logit rows before
  token selection. Tactical moves and the sequence-stop token remain
  available. A root EndTurn still uses the real legal list.

A1 is a separate reference. The matched audit runs each assigned own
turn on the original and balanced saved starts. It records an offer
when an initial draft replays legally and finishes its assigned goal.
It records achievement from the real turn endpoint before the
opponent acts. The arena reuses the same 256 maps in both seats
against Strategist, with the 30-turn cap, 12 Rust workers, native
batch cap of 64, a graph warm-up and three timed repetitions.
The experimental flags apply only when requested by the runner.

The execution-only arm reproduced all 720 initial drafts and their
ordering on each 144-start panel. Goal-progress scores matched and the
maximum endpoint value difference was 0.00000024. Rust tests verified
root EndTurn and progress before deferral. The native GPU test verified
that masking chooses the next tactical token or sequence stop before
truncation. Every timed arena repetition compiled zero graphs.

| Arm | Arena wins by repetition (512 each) | Median seconds | Median actions/s | Non-EndTurn moves per turn | Root EndTurn on a mid-turn replan |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 reference | 43 / 43 / 43 | 17.03 | 3,185 | 4.90 | 22.4% |
| B control | 7 / 7 / 7 | 5.95 | 3,879 | 2.21 | 25.3% |
| B defer execution | 30 / 30 / 30 | 10.75 | 3,627 | 3.65 | 29.8% |
| B mask follow-ups | 21 / 20 / 21 | 10.78 | 3,592 | 3.68 | 30.8% |

Deferral raised win rate by 4.49 percentage points versus B (paired
95% map interval +2.54 to +6.45). Masking gained 2.54 to 2.73 points
across repetitions. Its lowest interval bound was +0.78 points.
The original B and A1 win counts reproduced. Deferral recovered 23
of their 36-win gap.

| Arm | All proposed EndTurns, root / follow-up | Selected EndTurns, root / follow-up | Executed EndTurns, root / follow-up |
| --- | --- | --- | --- |
| A1 | 20,943 / 23 | 9,170 / 7 | 9,170 / 0 |
| B | 5,917 / 64,169 | 3,101 / 12,707 | 3,101 / 4,088 |
| B defer | 12,728 / 117,269 | 8,358 / 22,677 | 8,358 / 0 |
| B mask | 13,432 / 0 | 8,299 / 0 | 8,299 / 0 |

Counts describe the final timed repetition. The deferred actor
intercepted 5,812 passes. It chose a root EndTurn on the next
decision 2,087 times (35.9%). The ply limit forced 680 of those.
Actual arena goal completion per finished turn was 5.34% for B,
7.41% for defer, 7.86% for mask, and 8.95% for A1. The goal mix
can change over full games, so use the paired saved-turn panel
to compare execution on identical assignments.

| Arm | Original mean draft length / legal prefix | Original legal five-action drafts | Original goal offered / achieved | Balanced legal five-action drafts | Balanced goal offered / achieved | Same 64-board request |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 4.99 / 2.49 | 59/718 | 4/144 / 16/144 | 82/720 | 14/144 / 45/144 | 14.15 ms |
| B | 4.10 / 2.36 | 4/365 | 9/144 / 16/144 | 2/398 | 29/144 / 59/144 | 14.97 ms |
| B defer | 4.10 / 2.36 | 4/365 | 9/144 / 15/144 | 2/398 | 29/144 / 52/144 | 14.88 ms |
| B mask | 4.07 / 2.11 | 1/422 | 8/144 / 17/144 | 0/458 | 13/144 / 50/144 | 14.91 ms |

The balanced panel's mean draft length / legal prefix was 5.00 / 2.56
for A1, 4.17 / 2.33 for B and defer, and 4.18 / 2.13 for mask.
All three B arms achieved 11 of 136 Reach goals on the original
starts. On the balanced panel, Bank maintenance fell from 33/48
with B to 22/48 with defer and 19/48 with mask. Both treatments
improved Defend from 21/48 to 25/48. The longer own turns did not
yield higher completion across those fixed goal assignments.

The execution-only win gain supports premature handoff as one cause
of B's arena deficit. Masking alone improves the arena and reduces
the quality of the initial drafts, so it provides a useful control
for retraining the generator to end a sequence independently.
Raw arena rates, paired uncertainty and per-position counts are in
`polyfish-rs/diagnostics/latent_sequence_generation_20261207/endturn/`.

#### Retrain sequence stopping

Start from the original B weights and train for 1,500 additional
updates at batch 128 on the existing exact and repaired traces.
Use the first PAD token as the learned sequence stop. A follow-up
EndTurn label becomes that stop, and padding after the stop is
outside the loss. Exclude EndTurn from follow-up logits during
training and inference. The real-board actor still selects root
EndTurn from the engine's legal moves. Use fresh AdamW state and
the fixed final checkpoint. The run took 35.64 s.

Compared with the frozen mask, the trained stop raised balanced-panel
legal completion offers from 13/144 to 29/144 and actual own-turn
completions from 50/144 to 56/144. The paired change in actual
completion was +4.17 points (95% interval 0.00 to +8.39). On the
original panel, actual completions were 17/144 with the frozen
mask and 15/144 with the trained stop. The original panel had
3/258 legal five-action drafts with the trained stop, compared
with 1/422 for the frozen mask. The balanced panel had 2/269,
compared with 0/458. The trained generator issued fewer full-length
drafts.

The trained stop won 22/512 in all three warmed repetitions,
versus 21, 20, and 21 with the frozen mask. The paired gain was
0.20 to 0.39 points, with intervals spanning zero. It averaged
3.55 non-EndTurn moves per turn. All 8,245 executed EndTurns in
the final repetition were root actions. Median arena time was
9.98 s and fixed 64-board search latency was 14.78 ms. Frozen
execution-only deferral had the highest win count among the B
variants, at 30/512.

See `endturn/stop_training/training.json`, `endturn/stop_eval/`,
and `endturn/stop_paired_comparisons.json` for the trained comparison.
Run the frozen experiment with `scripts/run_endturn_experiment.py`.
The trained run uses the same script with `--arms mask`, the
1,500-update generator export, and a separate output directory.
The Rust pilot suite passed 22 tests and the focused Metal mask
test passed separately. The Python suite ran 145 tests with one
skip, and the CLI contract passed.

### Longer training with execution-only deferral

Re-run the 10,200-update generator and 4,500-update refiner with
execution-only deferral on the same 512-game arena. For the refiner
comparison, also run the original 2,250-update refiner with deferral.
Both refiners keep the original frozen B generator as their parent.
Use the original B deferral run as the generator control. All run on
AC power with the byte-identical Metal evaluator, 256 maps in both
seats, the 30-turn cap, one warm-up followed by three warmed runs,
12 workers, and a batch cap of 64.

| Checkpoint | Wins without deferral | Wins with deferral | Deferred median seconds | Deferred non-EndTurn actions per turn |
| --- | ---: | ---: | ---: | ---: |
| Original generator | 7 | 30 | 10.75 | 3.65 |
| Longer generator | 2 | 22 | 9.53 | 3.52 |
| Original refiner | 7 | 28 | 13.68 | 3.58 |
| Longer refiner | 3 | 23 | 13.25 | 3.54 |

Each win count repeated in all three 512-game runs. The without-deferral
columns reuse the previously frozen comparisons. Switching on deferral
added 20 wins for each longer-trained checkpoint (+3.91 points, paired
95% interval +2.15 to +5.66). With deferral held fixed, more training
changed generator strength by −1.56 points (−3.52 to +0.59) and refiner
strength by −0.98 points (−2.73 to +0.78). All measured runs compiled
zero new graphs. Records and paired comparisons are in
`endturn/longer_eval/`.

### Contiguous Strategist demonstrations

Collect plain Strategist play on the same 116 training maps, split
each turn into consecutive chunks of up to five actions, and supply
the observations and legal lists along each actual path. The first
action can be any legal action. A continuation uses the existing
tactical vocabulary. Real EndTurn marks the boundary of the turn.
The model learns to stop its current sequence, with the real-board
actor responsible for ending the turn.

For the imitation comparison, start both arms from the same longer
generator. Train for 1,500 updates at batch 128 with the same
explicit-stop objective. Replace one in four original-corpus
batches with Strategist chunks in the treatment. Evaluate the fixed
final checkpoints with the same follow-up mask, held-out boards and
matched arena. The saved A1 games contain outcomes and counters,
which serve as a reference for how many moves the actor makes per
turn. The new demonstrations come from Strategist.

The collector verified 33,283 real non-EndTurn actions across 116
training-only self-play games and produced 17,560 non-overlapping
chunks. Lengths one through five occurred 10,565, 2,735, 1,563, 926,
and 1,771 times. The partition first minimizes the number of chunks,
then avoids cutting links such as movement followed by an attack or a
retreat, and then prefers full chunks. It keeps the original move
order. There were 11,667 boundaries before a root-only action such
as an economy move that the current follow-up vocabulary cannot
express. All 4,700 real EndTurns were recorded as turn boundaries.
The goals are hindsight annotations from the actor's visible
turn-start catalog. The data includes exact legal lists, exact
observations along each path, and the goal's progress before the pass.
On eight Rust workers, collection took 2.35 s and used about 65 MiB
of compressed storage. See `strategist_chunks/collection.json`
and `strategist_chunks/audit.json`.

Encoding the new chunks with the frozen backbone took 21.41 s. Both
training arms reached the fixed 1,500-update checkpoint. On the old
validation distribution, per-slot legal-action rate rose from 75.1%
with the control to 79.3% with the mixed corpus. Total validation
loss was 4.114 and 4.135 respectively.

| Evaluation | Original-corpus training | One-quarter Strategist batches |
| --- | ---: | ---: |
| Original starts with a legal completing initial draft | 8/144 | 14/144 |
| Original starts where the played turn achieved the goal | 16/144 | 13/144 |
| Original legal five-action drafts | 2/268 | 3/254 |
| Balanced starts with a legal completing initial draft | 26/144 | 31/144 |
| Balanced starts where the played turn achieved the goal | 56/144 | 51/144 |
| Balanced legal five-action drafts | 2/268 | 0/246 |
| Non-EndTurn moves per arena turn | 3.50 | 3.53 |
| Arena wins in each of three warmed 512-game repetitions | 20 | 20 |
| Median arena seconds | 9.82 | 12.98 |
| Median fixed 64-board search latency | 14.56 ms | 14.97 ms |

On the original starts, the teacher mix increased the chance of
offering a legal completion by 4.17 percentage points (paired 95%
map interval +1.38 to +7.33). The balanced played-turn completion
change was −3.47 points (−7.09 to 0.00). The arena win-rate change
was 0.00 points (−1.95 to +1.95). All executed EndTurns were at
the root in both arms. The actor's non-EndTurn move count stayed
near 3.5 per turn, versus 4.90 for A1 in the frozen EndTurn study.
The new data helped the generator offer legal completing drafts
more often on the original starts. Actual completion and wins
did not follow that gain.

The Rust collector suite passed 25 tests. Raw training reports,
held-out audits, warmed arena results, and paired intervals are in
`strategist_chunks/`, including `paired_training_comparisons.json`.

### A1 versus Strategist as sequence teachers

Record the actual moves of the frozen A1 agent against Strategist,
in both seats on the same 116 training maps. Keep A1's own turns
only. Use the shared chunk partition and hindsight labels from the
visible goal catalog used for the Strategist corpus. EndTurn is
recorded as a boundary. The dataset contains each committed
non-EndTurn action once, including moves committed inside a burst.

Start both students from the same longer-trained B checkpoint.
Match the unique teacher chunk counts by map, taking the smaller
available count from the two sources. Leave relative chunk lengths
free to reflect what each teacher played. Mix a teacher batch every
fourth update in both arms and hold the remaining corpus, loss,
batch size, learning rate, and 1,500 updates fixed. Compare their
final checkpoints on the same two exact replay panels and three
warmed 512-game arenas. Both students reserve real EndTurn for
the root actor.

The full A1 capture covered 232 games and 4,181 actor turns.
It recorded 20,241 non-EndTurn moves and 4,175 real EndTurns.
All real EndTurns were root decisions. Exact replay covered each
non-EndTurn move once and matched the arena counters. There were
10,895 chunks, with lengths one through five occurring 6,235,
2,179, 1,097, 563, and 821 times. The Strategist corpus has
17,560 chunks, including 1,771 of length five. Each teacher
faces Strategist on the same maps. A1 uses the frozen planner
and its retrained autoregressive actor, while plain Strategist
chooses its own moves. The student sees the same hindsight
labeling procedure in both datasets.

The capture and independent coverage audit are in `a1_teacher/`.
Run the experiment with `scripts/run_a1_teacher_comparison.py`.

Native capture took 13.79 s. Every A1 row identifies its teacher
explicitly and uses the same imitation weight as a Strategist
example. The matched sampler kept 10,245 unique chunks per teacher
by taking the smaller count on each of the 116 maps. Both arms
scheduled 375 teacher batches over 1,500 updates. A setup retry
fixed sampler access to the preserved path-to-seed mapping and
reused the verified feature cache. Both measured arms started
from the locked longer generator.

Each final checkpoint played the same 256 arena maps in both seats
against Strategist, with the 30-turn cap and the native follow-up
EndTurn mask. All three warmed repetitions produced 23/512 wins
for the Strategist-trained student and 26/512 for the A1-trained
student. The paired win-rate change was +0.59 percentage points
(95% map interval −1.37 to +2.54). Median arena time was 9.29 s
and 9.80 s, respectively. Median fixed 64-board search latency
was 14.99 ms and 14.85 ms. The arena averaged 3.53 and 3.55
non-EndTurn moves per actor turn. A1 itself averaged 4.90 in
the frozen EndTurn study. Both students executed every EndTurn
as a root decision.

On the original 144 held-out starts, training on A1 reduced the
fully legal draft rate from 42.78% to 35.14% (paired 95% map
interval for the change −11.69 to −3.88 points). The balanced
144 starts also dropped from 35.56% to 28.33% (−10.21 to −4.37).
The A1 student proposed five-action drafts more often on both
panels. Fully legal five-action drafts were sparse: 2/228 versus
0/273 on the original panel and 0/217 versus 5/276 on the balanced
panel, with Strategist first. The number of turns with an initial
legal goal-completing draft dropped from 15 to 10 on the original
panel and from 36 to 27 on the balanced panel. Whole-turn goal
completion after replanning was 14 versus 15 and 50 versus 49.
The extra arena wins fall within the paired map uncertainty, and
A1 imitation left the students' average arena turn lengths close.

The final paired report is `a1_teacher/paired_teacher_comparisons.json`.
The Python suite passed 147 tests with one skip. The Rust pilot
suite passed 26 tests with six opt-in GPU tests ignored. The
native capture and both benchmark arms ran on Metal.

### Cached sequence scores and legal continuations

Freeze the A1-trained parallel generator, the selected goals, and
all archived first moves across both 144-board panels. Omit the
two original EndTurn first moves. Require five non-EndTurn actions
in each tested path. Python reproduced all 1,438 archived native
drafts. The experiment reuses one model forward for each batch of
boards and root choices. Rust chooses continuations on a cloned
player observation with fixed shadow randomness. After choices
are frozen, exact replay checks them against the authoritative
board. The exact reachability search also replays its witnesses.

The reachability search used up to 4,096 simulated follow-up moves
per fixed first move. The tactical catalog admits a legal five on
401/718 original and 448/720 balanced requests. Only three and two
requests remained unresolved, so the maximum possible coverage was
56.3% and 62.5%. The full action list admitted legal fives on 654/718
and 703/720, with two and one unresolved. Among exhausted tactical
starts with an unrestricted witness, recruitment appeared in 145/250
and 132/253 such witnesses. Research appeared in 110/250 and 87/253.
These counts describe the first unrestricted witness the search found.

The archived parallel drafts yielded zero and five legal fives on
the two panels. Greedily selecting the legal move with the highest
cached score at each step raised that to 341/401 (85.0%) and 384/448
(85.7%) among verified tactical-feasible starts. Using the same greedy
selection with engine heuristic scores yielded 328/401 (81.8%) and
333/448 (74.3%). The paired learned gain was +3.24 points (map-seed
95% interval −0.84 to +7.44) and +11.38 (+5.99 to +17.45). With the
archived first choice held fixed per board, cached greedy yielded
64/80 and 74/87 legal fives on feasible starts. It used 2,034 and
2,164 simulated edges across the respective panels.

A bounded learned search with all saved scores and up to 128 edges
per request yielded 391/401 (97.5%) and 422/448 (94.2%). The same
budget with the engine heuristic yielded 381/401 (95.0%) and
397/448 (88.6%). The learned tree used about ten times as many
simulated edges as learned greedy. Legal fives completing the
given goal were 50 versus 61 on the original panel and 196 versus
191 on the balanced panel, with the learned tree listed first.

The feasibility-conditioned 80% legality gate passed with the
frozen generator and greedy legal selection. The current tactical
catalog limits unconditional coverage. This was an offline probe
of exact replays and model score usefulness. It gives no 512-game
timing or measurement of actions executed per GPU call. The normal
arena still has execution boundaries for combat, captures, and fog.
The reproducible runner is `world_pilot_sequence_decode_audit.py`.
Reports are in `sequence_decode_audit/exact.json` and `balanced.json`.

### Live ranked follow-ups and correction labels

Enable `POLYFISH_LATENT_SEQUENCE_RANKED_FOLLOWUPS=128` with the
parallel sequence checkpoint and follow-up EndTurn mask. Metal
keeps the existing first-move ranking and returns four ranked
lists of tactical IDs for the winning first move in the same
submission. Rust refreshes the acting player's legal list after
each committed action and takes the first legal candidate. PAD
stops the current sequence. EndTurn remains a first-move choice.
The actor replans after a fog reveal, attack, or capture as before.

The training capture uses the actual planner goal and one chunk
per native dispatch. It records the initial proposal and chosen
replacement for every committed correction, along with the exact
observed state and legal list at that slot. The training reader
keeps the committed path and emits an additional `model_repair`
example per correction. The rejected proposal is an invalid move
label at that prefix. Rows outside the training split are excluded
by the collector.

On 116 training maps in both seats, capture took 10.07 s and
recorded 13,018 non-EndTurn moves in 10,677 chunks, including
591 replacements among 2,341 ranked follow-ups. The Rust counters,
recorded corrections, and Python feature manifest all agreed on
591 repair examples. The replay audit checked every chunk and
3,711 separate EndTurn boundaries. This corpus is saved under
`ranked_followup_live/corpus/train/`. Its feature cache is under
`ranked_followup_live/features/`.

On the original 144 saved boards, enabling rank readback reproduced
all 720 original root choices and raw drafts. All 365 active raw
follow-up tokens on the winning drafts matched the first ranked ID.
A four-update trainer smoke run loaded all 591 eligible corrections
through `--natural-features --failed-drafts-only`. Rust passed 27
pilot tests with six opt-in GPU tests ignored. Python ran 149 tests
with one skip. The native audit and arenas ran on Metal.

Across three warmed runs on the fixed 512-game arena, the baseline
won 26 games each time and the guided actor won 23 each time. The
paired difference was −0.59 percentage points (95% map interval
−1.76 to +0.59). Guided play increased actions per actor decision
from 1.122 to 1.153 (paired change +0.031, 95% map interval +0.022
to +0.040), with 104 five-action bursts compared with zero. Median
arena time was 10.05 s for the baseline and 10.64 s for ranked
decoding. There were 1,212 replacements in 4,850 ranked follow-ups
in each guided repetition. The trainer smoke verified the new
labels through optimization. The arena used the frozen checkpoint
in both arms. See `ranked_followup_live/paired_arena.json`,
`capture_audit.json`, and `integration_audit.json`.

### Staged whole-sequence refinement

Freeze the board encoder, fast predictor, goal planner, first-move
scorer and endpoint ranker. Keep the same five legal first moves
where available and allow four tactical follow-ups. EndTurn stays
at the root. The live Rust ranked decoder is disabled for these
arms. Rust supplies replay labels and offline verification.

On the frozen original and balanced panels, 258/267 and 261/272
full-length proposals on independently feasible first moves repeat
an action code. Baseline legal tactical fives are 0/401 and 5/448
on feasible requests, 0/718 and 5/720 over all non-EndTurn requests.
The fixed 64-board baseline median is 14.85 ms. Use both conditional
legality and unconditional coverage to expose shorter drafts.

Lock the staged checkpoints at the matched budget. The sequence
score must rank the verified repair lower than the broken draft
on at least 70% of length-matched natural validation pairs, with
the lower map-bootstrap interval above 50%. The highest local error
score must find the exact first failure for at least 55% of those
pairs. Non-reached suffix slots have no local loss. The validation
labels come from 6,961 drafts on disjoint validation maps, including
2,431 verified strict five-action repair pairs across 35 seeds.
The independent autoregressive comparison uses the same proposal
architecture width, initialization and 1,500 updates with causal
self-attention and prior action token embeddings.

#### Stage 1. Duplicate penalty

Both arms began with the same A1-imitation generator. They used
1,500 updates, batch 128, the same base and real repair batches,
and the same learning rate and seed. The penalty ranks the
verified action above an earlier action code only when that
repeated code is absent from the exact legal list at that slot.
It exempts verified repeats and sequence stops. The fixed final
checkpoint was used in both arms.

| Decoder and panel | Repeats in full drafts | First illegal slot, 2/3/4/5 | Mean legal prefix | Legal fives, feasible / all roots | Short drafts | Goals offered / achieved | Fixed 64-board ms |
| --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| Frozen original | 264/273 | 46/310/93/18 | 2.139 | 0/401 / 0/718 | 445 | 10/15 | 14.78 |
| Frozen balanced | 265/276 | 72/330/112/2 | 2.078 | 5/448 / 5/720 | 444 | 27/49 | |
| Matched original | 247/261 | 38/278/118/22 | 2.235 | 3/401 / 3/718 | 457 | 10/13 | 14.72 |
| Penalty original | 223/252 | 44/257/107/25 | 2.245 | 5/401 / 5/718 | 466 | 10/15 | 15.31 |
| Matched balanced | 240/249 | 64/306/111/13 | 2.119 | 1/448 / 1/720 | 471 | 32/52 | |
| Penalty balanced | 211/233 | 65/266/114/35 | 2.215 | 2/448 / 2/720 | 487 | 36/51 | |

The first failure repeated an earlier code on 296→186 original
drafts and 302→229 balanced drafts. Other first failures rose from
160 to 247 and 192 to 251. Short drafts also increased slightly.
The mechanism worked on repetition and only a few more sequences
became playable all the way through. Continue the masked training
and its matched control from the penalty checkpoint.

#### Stage 2. Shared masked reconstruction

The two matched arms each continued for 1,500 updates. One
always receives four masks. The treatment also sees partial
verified sequences and masks one or more edits in real failed
drafts while keeping matching context. The same Transformer
generates action scores from an all-mask input and fills holes.
STOP and inactive padding have distinct embeddings from MASK.
The fixed final all-masked validation losses were 3.664 and
3.661, with training times of 39.87 and 39.45 seconds.

| Decoder and panel | Repeats in full drafts | First illegal slot, 2/3/4/5 | Mean legal prefix | Legal fives, feasible / all roots | Short drafts | Goals offered / achieved | Fixed 64-board ms |
| --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| All-mask control original | 101/114 | 38/231/76/9 | 2.102 | 3/401 / 3/718 | 604 | 17/12 | 15.12 |
| Mixed-mask original | 134/145 | 38/262/86/10 | 2.136 | 6/401 / 6/718 | 573 | 16/12 | 15.16 |
| Mixed-mask plus one unguided edit, original | 134/145 | 38/260/86/11 | 2.141 | 6/401 / 6/718 | 573 | 16/12 | 29.52 |
| All-mask control balanced | 113/120 | 62/246/92/4 | 2.046 | 3/448 / 3/720 | 600 | 49/52 | |
| Mixed-mask balanced | 140/147 | 62/301/90/10 | 2.068 | 2/448 / 2/720 | 573 | 39/48 | |
| Mixed-mask plus one unguided edit, balanced | 139/147 | 62/301/89/11 | 2.069 | 2/448 / 2/720 | 573 | 39/48 | |

The duplicate-triggered repair pass changed only four of 720
original and five of 720 balanced drafts. It repaired one broken
original draft, damaged zero valid drafts, and changed no goal
completions. It preserved draft lengths. The model often proposed
the original token again for the masked slot.

#### Independent autoregressive comparison

The matched autoregressive Transformer has the same 682,189
parameters as the one-shot generator. It conditions on selected
action tokens using causal self-attention and completes generation
before latent rollout. It trained for 1,500 matched updates in
38.17 seconds. Its teacher-prefix validation loss was 4.119 versus
4.187, and teacher-prefix per-slot legality was 74.97% versus
75.73% for the matched parallel control.

| Decoder and panel | Repeats in full drafts | First illegal slot, 2/3/4/5 | Mean legal prefix | Legal fives, feasible / all roots | Short drafts | Goals offered / achieved | Fixed 64-board ms |
| --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| Token AR original | 233/275 | 33/233/120/30 | 2.343 | 16/401 / 16/718 | 443 | 13/14 | 34.70 |
| Token AR balanced | 245/276 | 61/253/142/28 | 2.253 | 5/448 / 5/720 | 444 | 34/51 | |
| Latent AR A1 original | 200/718 | 192/189/185/93 | 2.496 | 59/401 / 59/718 | 0 | 4/16 | 14.19 |
| Latent AR A1 balanced | 196/720 | 191/196/156/95 | 2.557 | 82/448 / 82/720 | 0 | 14/45 | |

Token AR gained 3.24 percentage points over the parallel control
on feasible original roots (paired map 95% interval +0.93 to
+6.10) and 0.89 points on balanced roots (0.00 to +2.05). CPU
head inference and Metal reproduced the same exact legal-five
counts. The larger Transformer adds serial passes inside the
same dispatch and costs more at fixed workload than latent AR A1.

#### Stage 3. Score validation and calibration

The synthetic-only and mixed natural-error controls trained for
1,000 updates with the same warm start, batches, and objective.
Their final natural-pair rank accuracies were 60.6% and 53.6%,
with pooled AUC near 0.51. Highest-local-score first-error
accuracy was 4.9% and 6.8%. An additional equal-length natural
run balanced the failure slot against the known legal prefix.
It reached 65.1% pair ranking and 43.8% localization at 1,000
updates. None passed the locked gate. Times were 33.25, 33.83,
and 33.47 seconds respectively.

The earliest repeated code alone matched 73.6% of the first
errors on the original generator's verification pairs. The
learned local score often picked a later, unreached slot. Fit a
linear calibration on 11,068 training-map pairs, combining model
scores with repetition and position features. Earlier legal slots
and the first illegal slot supply local labels. Unreached suffixes
remain unlabeled. The energy calibration uses same-length paired
differences. The calibration is the only scorer advanced to Metal.

| Natural validation drafts | Pairs | Raw pair rank / first error | Calibrated pair rank / first error | Calibrated AUC | Gate |
| --- | ---: | --- | --- | ---: | --- |
| Frozen original generator | 2,431 | 65.1% / 43.8% | 96.0% / 73.3% | 0.934 | Pass |
| Fresh masked generator | 2,392 | 62.2% / 44.9% | 93.3% / 72.3% | 0.910 | Pass |

The fresh masked validation drafts were generated and verified on
the same disjoint validation maps, with four tactical slots for
controlled length. The pair-ranking 95% map intervals are 94.6–97.5%
and 91.8–94.9%. This measures distinguishing broken proposals from
known verified repairs. It leaves open whether the generator will
actually propose a useful repair among its three candidates.

#### Stage 4. Energy-guided repair

Each pass masks slots flagged by the calibrated local score and
proposes three replies in the same graph. Their whole drafts are
batched through the scorer. Guided decoding retains the original
when all replies have higher or equal energy. The unguided control
uses the same masks and proposal model and selects the first reply.
Only masked slots can change. All variants preserve the stop slot
and draft length, and retain the five first-move candidates.

| Decoder and panel | Repeats in full drafts | First illegal slot, 2/3/4/5 | Mean legal prefix | Legal fives, feasible / all roots | Short drafts | Goals offered / achieved | Fixed 64-board ms |
| --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| Scored zero original | 134/145 | 38/262/86/10 | 2.136 | 6/401 / 6/718 | 573 | 16/12 | 18.47 |
| Unguided one original | 134/145 | 38/261/86/11 | 2.138 | 6/401 / 6/718 | 573 | 16/12 | 36.05 |
| Guided one original | 67/145 | 38/171/98/34 | 2.350 | 15/401 / 15/718 | 573 | 19/11 | 49.66 |
| Unguided two original | 134/145 | 38/261/86/11 | 2.138 | 6/401 / 6/718 | 573 | 16/12 | 53.80 |
| Guided two original | 28/145 | 38/162/93/32 | 2.394 | 24/401 / 24/718 | 573 | 19/13 | 80.18 |
| Unguided four original | 134/145 | 38/261/86/11 | 2.138 | 6/401 / 6/718 | 573 | 16/12 | 89.02 |
| Guided four original | 24/145 | 38/161/94/31 | 2.397 | 25/401 / 25/718 | 573 | 19/13 | 141.45 |
| Scored zero balanced | 140/147 | 62/301/90/10 | 2.068 | 2/448 / 2/720 | 573 | 39/48 | |
| Unguided one balanced | 139/147 | 62/303/86/12 | 2.068 | 2/448 / 2/720 | 573 | 39/48 | |
| Guided one balanced | 77/147 | 62/171/103/26 | 2.368 | 25/448 / 25/720 | 573 | 58/49 | |
| Unguided two balanced | 139/147 | 62/303/86/12 | 2.068 | 2/448 / 2/720 | 573 | 39/48 | |
| Guided two balanced | 41/147 | 62/166/92/28 | 2.408 | 33/448 / 33/720 | 573 | 60/48 | |
| Unguided four balanced | 139/147 | 62/303/86/12 | 2.068 | 2/448 / 2/720 | 573 | 39/48 | |
| Guided four balanced | 39/147 | 62/165/91/28 | 2.415 | 35/448 / 35/720 | 573 | 60/49 | |

One guided pass lowered energy on 326 original and 360 balanced
paths and raised it on zero. It repaired 61 and 102 initially
illegal drafts and damaged six and one valid drafts. It changed
the previously legal prefix in 54 and 50 cases. Relative to the
matched one-pass control, strict legal fives increased by 2.24
points (95% map interval +0.26 to +4.81) on feasible original
roots and 5.13 points (+2.31 to +8.43) on balanced roots. The
changes in actual turn goal completion were −0.69 points
(−3.82 to +2.11) and +0.69 points (−1.47 to +2.86).

Two guided passes found nine and eight more strict legal fives
than one. Four passes found just one and two more than two.
Carry the lowest-budget guided arm into the arena with its
one-pass control and the zero-pass masked generator. Include
the two one-shot training arms, token autoregressive and A1
as separate references. Each arena uses one warmed timed
repetition of the same 512 games, with intervals paired by map.

| Arm | Wins against Strategist | Arena seconds | Actions per decision |
| --- | ---: | ---: | ---: |
| Stage 1 control | 30/512 | 10.32 | 1.123 |
| Stage 1 duplicate penalty | 21/512 | 9.96 | 1.119 |
| Masked, zero passes | 26/512 | 10.05 | 1.111 |
| Unguided, one pass | 21/512 | 20.92 | 1.109 |
| Guided, one pass | 31/512 | 26.96 | 1.113 |
| Token autoregressive | 24/512 | 23.30 | 1.129 |
| Latent AR A1 | 43/512 | 16.92 | 1.118 |

Guided repair gained 1.95 win-rate points against unguided repair
(95% paired map interval 0.00 to +3.91) and 0.98 points against the
zero-pass masked generator (−0.98 to +2.93). The zero-pass arm ran
the same arena in 37% of the guided time. A1 won 19 more games than
token autoregression (+3.71 points, +0.98 to +6.25) and was faster.
All timed runs report zero Metal graph compilations. The per-arm
reports, paired intervals, and training curves are in
`diagnostics/staged_sequence_refinement/`.

The early-stop autoregressive fixture matched all action tokens.
Its largest Metal–PyTorch logit difference was 2.67e-5 across
84,578 scores and passed the float32 absolute-plus-relative
tolerance. Guided two-pass parity matched all tokens and stayed
within 1.67e-6 absolute on fixture energy.

### Training on live ranked follow-up corrections

Reuse the 591 verified replacements from the 116 training maps.
Each label compares the action Rust committed with the GPU's
first-ranked illegal action at that exact prefix. The correction
loss ranks the committed action higher and applies only to that
slot. Both short runs start from the same A1-trained generator
and see the same corrected paths and legal masks. The matched
control also retains the existing continuation margin, which can
already penalize a rejected move. The treatment adds the explicit
pairwise loss at weight 1. Both use batch 64, 600 MPS updates, one
correction batch every eight updates, and the same frozen encoder.
Evaluate step 600 for both arms. Training took 15.62 and 15.29 s.

On reachable five-action starts, raw legal fives were 0/401 and
5/448 for the frozen generator, 3/401 and 0/448 for the matched
control, and 3/401 and 0/448 for the pairwise treatment. The
treatment lengthened the average raw legal prefix by 0.015 plies
on each panel over the matched control. The original and balanced
panels recorded 16 and 47 completed goals in 144 played turns
with pairwise supervision, compared with 15 and 52 in the matched
control and 17 and 52 frozen. All played-turn comparisons use
Rust's ranked legal selection.

The 512-game arena used the same 256 seeds in both seats, with
three warmed timings per arm. Outcomes repeated. One control
repetition differed by five executed follow-ups and three
corrections.

| Generator | Rust replacements per executed follow-up | Five-action bursts | Wins | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 1,212/4,850 (25.0%) | 104 | 23 | 9.45 |
| Matched training control | 1,103/5,344 (20.6%) | 91 | 20 | 9.19 |
| Additional pairwise loss | 960/5,144 (18.7%) | 70 | 17 | 9.30 |

Relative to frozen, the pairwise arm reduced the replacement rate
by 6.33 points (95% paired map interval −9.64 to −3.02). Relative
to matched continuation training, the change was −1.98 points
(−5.19 to +1.33). Each rate is conditional on the follow-ups
actually executed by that agent. The paired arm's win-rate change
was −0.59 points versus the matched control (−2.54 to +1.56)
and −1.17 points against frozen (−3.32 to +0.98). Keep the frozen
checkpoint as the benchmark reference. The correction pipeline and
training artifacts are available for the next collection.

Reproduce with `scripts/run_ranked_followup_training.py`. The
reports are in `ranked_followup_live/correction_comparisons.json`
under the sequence experiment diagnostics. Rust passed 27 tests
with eight opt-in tests ignored. Python ran 160 tests with one
skip, including the gradient check for the exact correction slot.

### A1 with energy-guided repair

The existing latent autoregressive actor generates all five
drafts by advancing its imagined state between action choices.
The same Metal graph then asks the masked repair Transformer for
three revisions of each draft and accepts a revision only when
its energy is lower. The first move and termination point stay
fixed. The graph replays the edited draft before scoring goal
progress and value. For the selected root, Rust receives up to
128 ranked alternatives per subsequent slot. The final draft
leads each list and A1 supplies backups from its revised imagined
prefix. Rust checks the actual legal list at execution time.

Sampled archived roots produced 42,246 frozen-A1 drafts on 116
training maps and 13,819 on 38 validation maps. Rust identified
38,911 and 12,972 broken drafts and recovered 12,290 and 4,313
full-length repairs while preserving the original verified prefix.
The offline sampler used archived fp16 inputs and the PyTorch
equivalent of A1's seven tactical proposals plus EndTurn, followed
by the frozen actor and fast predictor. The Python sampler
produced the same 198 drafts on CPU and MPS on one sampled
validation map. The test panels exercise the native MPSGraph
implementation.

Continued A1 training for 1,500 MPS updates, with the frozen
backbone and one verified A1 repair batch every four updates.
Training took 36.13 seconds. The final training legal-action
rate was 77.05% conditional on teacher prefixes, and the same
validation metric was 76.12%. The inference comparison fixes
the 1,500-update checkpoint.

| Energy model on the same 4,313 A1 validation pairs | Correct repair ordering | First-illegal localization |
| --- | ---: | ---: |
| Prior parallel scorer with prior calibration | 61.21% | 30.21% |
| Prior scorer with A1 training-map calibration | 61.81% | 30.63% |
| A1-trained scorer, 2,000 updates | 70.65% | 33.23% |
| A1-trained scorer with A1 calibration | 72.66% | 37.44% |

Final map-paired 95% intervals were 68.89–76.38% for repair
ordering and 31.19–43.50% for the first illegal move. The scorer
cleared the 70% ordering target and missed the 55% localization
target. Apply the repaired arm only in the explicitly flagged
diagnostic evaluator. Use the same fixed roots, ranked Rust
executor and seeds across all benchmark arms.

| Arm | Legal fives, original / balanced | Goals reached, original / balanced | Fixed 64-board median |
| --- | ---: | ---: | ---: |
| Frozen A1 | 59/401 / 82/448 | 19/144 / 47/144 | 26.16 ms |
| Frozen A1 and energy | 35/401 / 53/448 | 19/144 / 46/144 | 60.25 ms |
| Trained A1 | 74/401 / 91/448 | 13/144 / 49/144 | 26.06 ms |
| Trained A1 and unguided mask repair | 44/401 / 52/448 | 14/144 / 50/144 | 54.18 ms |
| Trained A1 and energy | 51/401 / 55/448 | 17/144 / 53/144 | 60.54 ms |

The denominators count roots where the exact tactical oracle
demonstrated a five-action path. Continued A1 training gained
3.74 points (paired map 95% interval +0.75 to +7.39) on the
original panel and 2.01 points (−1.04 to +5.30) on the balanced
panel. Conditional fifth-action legality rose from 40.4% to
51.4% and from 48.0% to 54.8%.

The energy pass on trained A1 restored seven and nine legal
fives and broke 30 and 45, for a net decline of 5.74 points
(−10.10 to −1.80) and 8.04 points (−12.85 to −3.20).
It edited 498 and 475 out of 720 drafts and preserved every
draft length. Energy selection recovered seven and three legal
fives over unguided masking. Both intervals crossed zero.
Across the two panels and five arms, all 7,200 returned
endpoint progress scores matched a PyTorch replay of the
returned moves. The scorer pass plus revised rollout cost
2.32 times the fixed-batch time of trained A1.

The first native energy audit stopped during output readback.
The earlier buffer layout used index three for either float
energy or integer ranks. The combined path types both outputs
separately. The final profiles and arenas use a fresh build with
that fix. Earlier smoke data and its failure log are archived
under the A1 experiment diagnostics.

The arena used 256 fixed maps, both seats, against Strategist
with a 30-turn cap. Each arm ran one warm-up and two timed
repetitions with zero Metal graph compilations in the timed
runs. Every arm repeated its win count.

| Arm | Wins per 512 games | Median elapsed | Actions per decision | Five-action bursts |
| --- | ---: | ---: | ---: | ---: |
| Frozen A1 | 46 | 12.68 s | 1.265 | 498 |
| Frozen A1 and energy | 34 | 28.62 s | 1.254 | 357 |
| Trained A1 | 49 | 13.15 s | 1.281 | 634 |
| Trained A1 and unguided mask repair | 33 | 27.33 s | 1.252 | 397 |
| Trained A1 and energy | 25 | 35.89 s | 1.266 | 436 |

The energy pass on trained A1 changed the win rate by −4.69
points (95% paired map interval −7.62 to −1.76) and completed the
games in 2.73 times the elapsed time. The trained A1 change
against frozen A1 was +0.59 win-rate points (−2.73 to +3.91).
The win counts and raw legal fives support using trained A1 as
the next proposal checkpoint. The repair branch stays available
for diagnostics. Improving first-error localization and
preserving a good prefix are the clearest targets for revisiting
repair.

The benchmark runner is `scripts/run_a1_energy_repair.py` with
`--diagnostic-energy` for the tested scorer. The corpus inventory
and exact replay audit are in `diagnostics/a1_energy_repair/a1_corpus/`.
The fixed-board results and paired arena intervals are in
`diagnostics/a1_energy_repair/benchmark.json`. Python ran 160
tests with one skip. Rust passed 28 tests with eight opt-in tests
ignored. The explicitly run PyTorch parity test matched all draft
tokens and measured 1.67e-6 maximum absolute energy error.

## Action dependencies in A1 sequences

### A. Structured follow-up actions

The original scorer embeds each follow-up with a learned lookup
by catalog ID and adds an exact-repeat feature. The treatment
reuses the catalog IDs for engine I/O and feeds the same
structured feature layout to the scorer and repair Transformer.
Each follow-up contains a move family, normalized source and
destination coordinates, their displacement, the applicable
option, source and destination presence, explicit mask and stop
states, and the frozen starting-board spatial embedding at each
tile. Missing tiles contribute zero spatial features. The root
representation, exact-repeat feature, fast transition and
endpoint ranker stay fixed. The two heads learn their own
projection of the shared feature layout.

The frozen tuned A1 proposes 42,246 training, 13,819 validation
and 13,181 test drafts from disjoint 116, 38 and 38 map sets.
Both arms start with the same shared weights and zero action
inputs. Each receives the same draws and 2,000 updates per head.
The scorer and repair generators are trained and compared in
that order. The first comparison holds the repair generator,
localization mask and three resulting candidates fixed. Only
energy acceptance changes. The second comparison uses each
arm's own localization and masked repair model. We locked the
structured representation and step 2,000 on validation.

| Scorer | Validation pair order / first error | Test pair order / first error |
| --- | ---: | ---: |
| ID lookup | 71.8% / 33.8% | 64.4% / 30.1% |
| Structured | 93.0% / 35.8% | 90.9% / 35.9% |

Validation uses 4,252 equal-length, same-position verified
pairs, and test uses 3,954. Calibration uses training maps only.
Both scorers stayed below the 55% first-error gate. On the
3,569 sampled test drafts, 3,382 began illegal and 187 began
legal.

| Repair comparison | Valid candidate offered on broken drafts | Fixed / broke | Edited only after failure | Mean chosen legal prefix |
| --- | ---: | ---: | ---: | ---: |
| Shared proposals, ID scorer | 54 | 28 / 88 | 779 | 1.936 |
| Shared proposals, structured scorer | 54 | 32 / 83 | 754 | 1.953 |
| ID scorer and ID repair | 57 | 33 / 76 | 767 | 1.937 |
| Structured scorer and structured repair | 65 | 40 / 84 | 709 | 1.992 |

The unchanged drafts averaged 1.910 legal actions on these
sampled test roots. The structured scorer's large gain when
ranking a known verified repair translated to four additional
fixes when ranking the same real proposals. The structured
repair generator offered eight additional legal alternatives
on broken drafts. Both combined systems broke more drafts than
they fixed.

The saved tile-54 case is
`polyfish-rs/tests/fixtures/action_dependency_saved_case.json`.
Move three is a step from 54 to 42, and the later attempted
step from 54 to 53 fails. The frozen A1 draft instead closes
with the legal step from 30 to 29.

| Native arm | Legal fives, original / balanced | Mean legal prefix, original / balanced | Whole-turn goals, original / balanced | Fixed 64-board median |
| --- | ---: | ---: | ---: | ---: |
| Plain tuned A1 | 74/401 / 91/448 | 2.890 / 2.908 | 13/144 / 49/144 | 26.00 ms |
| ID scorer and repair | 50/401 / 69/448 | 2.808 / 2.797 | 13/144 / 49/144 | 60.45 ms |
| Structured scorer and repair | 62/401 / 76/448 | 2.853 / 2.888 | 23/144 / 54/144 | 61.65 ms |

The structured actor fixed 16 and 17 native drafts and broke
28 and 32. The ID actor fixed seven and 11 and broke 31 and
33. Structured edits only after the first failure fell from
200 to 161 on the original panel and from 192 to 169 on the
balanced panel. Both variants preserved the correct fifth move
in the tile-54 replay. All three native arms preserved the
frozen first-move candidate sets, and all 4,320 endpoints passed
the replay progress check. The structured PyTorch/Metal fixture
matched all action tokens and differed by at most 5.73e-6 in
energy. The original-panel 10-goal gain from structured repair
was +6.94 points (95% paired map interval +2.74 to +11.81).
The balanced gain was +3.47 (−1.37 to +8.39). Carry the
validation-locked structured arm and plain A1 into a warmed
512-game diagnostic arena on the strength of the whole-turn
goal result.

The warmed timed arena used 256 maps in both seats and the
same ranked Rust executor. Plain A1 won 49/512 in 12.69 s,
and structured repair won 23/512 in 28.28 s. The paired
win-rate difference was −5.08 points (95% interval −8.01
to −2.34). Both timed runs recorded zero Metal graph
compilations. The structured representation advances to the
offline drift experiment based on its pair-ranking result.
Plain A1 remains the live benchmark reference.

Stage A artifacts and pre-test selection are in
`diagnostics/action_dependencies/stage_a/`. The training,
candidate replay and native benchmark are reproducible with
`train_action_dependency_models.py`,
`probe_action_dependency_repairs.py`, and
`benchmark_action_dependency_models.py` in `polyfish-rs/scripts/`.

### B. Intermediate state and transition drift

Lock the Stage A structured action projections and the board
encoder and fast transition. Compare the same action and
prefix with one of three inputs. Use the original starting
board, the encoded exact Rust observation immediately before
the candidate action, or the recursively fast-predicted
embedding along that same prefix. Stop at the first illegal
choice and censor prefixes when new observed terrain,
resources, or enemies appear. The exact input is an offline
diagnostic. Each arm uses 1,500 MPS updates, with the same
initial weights, matched queries, and a validation-only
threshold.

The held-out set comprises 19,092 queries, 9,466 first-error
episodes and 6,535 legal/illegal pairs that share an exact
prefix. The causal alarm metric requires the scorer to pass
earlier legal actions before firing at the first failure.
Retrospective top-1 over truncated episodes can favor the
last observed slot and is less diagnostic.

| State input | Pair order | Causal first-error alarm | Legal-action false alarm | Depth-four pair order |
| --- | ---: | ---: | ---: | ---: |
| Starting board | 90.60% | 59.20% | 15.10% | 78.32% |
| Exact pre-action | 89.24% | 62.57% | 26.80% | 84.88% |
| Fast-predicted pre-action | 89.63% | 56.26% | 19.38% | 78.87% |

Compared with starting-board context, predicted context lost
0.98 points in pair order (paired map 95% interval −1.94 to
−0.11) and 2.94 in causal alarms (−4.70 to −1.21). The exact
context's depth-four rank gain was +6.56 points across 549
pairs, with a wide interval of −2.03 to +12.93. Substituting
predicted states into the fixed exact-trained scorer lowered
pair rank from 89.24% to 80.26% and first-error alarms from
62.57% to 44.31%. Spatial fast-to-exact latent RMSE rose from
0.168 at the first follow-up to 0.591 at the fourth, versus
0.109 to 0.245 for holding the starting embedding.

An oracle-given, same-prefix one-slot choice fixed 3,095,
3,458 and 2,935 illegal steps for starting, exact and
predicted, out of 6,535 available legal alternatives. Reversing
those two-candidate pools broke 160, 266 and 151. Only fixes
at the last slot verified the entire original draft. These
numbered 211, 165 and 157. The experiment excluded 27,217
post-failure draft tokens and reported zero edits exclusively
after a failure by construction. The oracle choices measure
selection with a supplied valid replacement. Whole-turn play
and generated repair availability remain the native
benchmarks in A and C.

Keep the starting-board input for the data-volume comparison.
Reproduce the offline diagnostic with
`polyfish-rs/world_pilot_intermediate_drift.py`. The depth
counts, paired intervals and fitted checkpoints are in
`diagnostics/action_dependencies/stage_b/results/`.

### C. More verified natural drafts

The original tuned-A1 corpus has 116 training maps. The
expanded corpus adds 384 new Strategist maps and keeps the
same frozen tuned A1 and archived validation and test maps.
The fresh replays contain 135,527 natural drafts, 125,153
with a verified first failure, and 10,374 clean drafts.
They add 37,793 full-length tactical repairs. Verified
nonduplicate failures number 117,942, with 13,864 prior
source-vacating and 7,371 prior destination-use indicators.
Those action-coordinate categories can overlap.

The exact scorer selection retains 11,900 length-matched
small-corpus pairs and 49,691 expanded pairs after the
same-prefix, legal-replacement checks. Both arms use the
same starting-board structured inputs, shared initialization,
original base teacher features and 2,000 updates per head.
They sample all four error slots equally, favor coordinate
conflicts, downweight duplicates and use one clean
preservation batch every eight updates. Each scorer spends
1,750 updates on verified failure pairs and 250 on clean
drafts. The masked repair's base teacher data stay fixed
across the size comparison.

| Updates | Small validation pair order | Expanded validation pair order | Small masked loss | Expanded masked loss |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 89.53% | 90.69% | 3.669 | 3.582 |
| 1,000 | 90.45% | 91.67% | 3.697 | 3.575 |
| 1,500 | 90.80% | 93.34% | 3.698 | 3.576 |
| 2,000 | 91.58% | 93.58% | 3.696 | 3.568 |

These are raw validation metrics. After train-only calibration,
pair order was 92.05% / 93.89% and first-error localization
was 33.91% / 37.70%. The validation proposal audit retained
192 / 171 legal sequences from 213 legal raw drafts. Lock both
2,000-step checkpoints for the size comparison and prefer
the smaller checkpoint on validation preservation.

On the identical 3,954 held-out pairs, calibrated pair order
was 91.07% / 92.51%, and first-error localization was
35.66% / 37.08%. On 3,382 broken held-out drafts, both models
offered 63 Rust-verified valid candidates. Energy accepted
39 / 49 valid fixes, but the same passes broke 80 / 90 previously
legal drafts. Each arm therefore kept 146 legal drafts
overall, from 187 before repair. They edited only after the
first failure 810 / 795 times. Mean legal prefixes were
1.982 / 1.988, from 1.910 before repair. Candidate generation
therefore supplied the same number of legal fixes to choose
from, and the extra accepted fixes offset extra damage.

The matched validation curves are in
`diagnostics/action_dependencies/stage_c/validation_curves.png`.

| Native arm | Legal fives, original / balanced | Mean legal prefix, original / balanced | Whole-turn goals, original / balanced | Fixed 64-board median |
| --- | ---: | ---: | ---: | ---: |
| Plain tuned A1 | 74/401 / 91/448 | 2.890 / 2.908 | 13/144 / 49/144 | 26.50–26.75 ms |
| Small corpus | 60/401 / 88/448 | 2.850 / 2.904 | 14/144 / 48/144 | 59.99 ms |
| Expanded corpus | 61/401 / 69/448 | 2.868 / 2.917 | 13/144 / 48/144 | 60.56 ms |

Relative to the small corpus, the expanded corpus gained
0.25 points in full legality on the original panel (95%
paired map interval −3.09 to +4.28) and lost 4.24 points
on the balanced panel (−8.31 to −0.43). In the tile-54
case, the expanded model preserved the valid fifth move.
The small run replaced it with a repeat of the earlier
attack from 39 to 49. In the native original and balanced
panels, expanded-data repair fixed 22 / 15 and broke
35 / 37. The small arm fixed 12 / 27 and broke 26 / 30.
Expanded edits only after the first failure numbered
159 / 154, compared with 191 / 175 for small.

Both C arms fell short of plain A1 on native five-action
legality, and the whole-turn goal results were within one
turn of plain A1 on each panel. The C comparison stops at
the native audit and latency measurement. The stage-A
512-game arena remains the end-to-end playback result.
Neither adding verified data nor adopting fast-predicted
intermediate state supplied evidence to promote the repair
path. On the offline held-out proposal pool, legal
alternatives existed on only 1.86% of broken drafts in
each data-size arm.

Fresh cohort generation is in
`polyfish-rs/scripts/expand_action_dependency_corpus.py`.
Train both arms with `train_action_dependency_models.py
--representations structured_v1 --preserve-clean
--balanced-natural` and the original `--reference-split`.
Use the respective natural corpus split for each arm.
The raw, calibrated, and paired native reports are saved in
`diagnostics/action_dependencies/stage_c/`. Both data-size
arms held the same update count. The small-control fit
overlapped replay preparation, so training wall times serve
as run logs. Fixed-batch latency was measured separately on
the plugged-in M3 Max.

The final Python run executed 172 tests with one skip.
The Rust pilot passed 29 tests with eight opt-in tests
ignored. The explicitly run structured GPU parity check
passed.

### A follow-up. Isolate the repair generator

Replay the same 3,569 held-out tuned-A1 drafts, including
3,382 broken drafts, with the original 2,000-update Stage A
checkpoints. Run one comparison with the ID scorer shared and
one with the structured scorer shared. Each shared scorer
supplies identical edit masks and energy acceptance for both
generators. Only the masked generator weights vary.

| Shared scorer | Broken drafts offered a valid revision, ID / structured generator | Legal drafts retained, ID / structured generator |
| --- | ---: | ---: |
| ID | 57 / 60 | 144 / 149 |
| Structured | 55 / 65 | 133 / 143 |

Structured inputs gained 0.09 and 0.30 percentage points in
valid-proposal coverage. The paired map 95% intervals were
−0.24 to +0.41 and 0.00 to +0.60 points. The resulting legal
draft count rose in both comparisons, with both paired intervals
crossing zero. The result concerns the masked repair proposal
generator. The initial autoregressive A1 drafts remained frozen.
Replay manifests and paired intervals are under
`diagnostics/action_dependencies/stage_a/repairer_test_shared_*`
and `paired_repairer_effects.json`.

### A1 follow-up. How often rollout changes the first move

Reconstruct the initial actor rankings in PyTorch on the two
saved 144-position panels, using each archived goal and the
frozen backbone. The five legal root choices matched the
archived plain tuned-A1 Metal results at all 288 positions.
The endpoint-ranked winner came from actor ranks one through
five 118, 59, 43, 30 and 38 times. The chosen first move
changed from the actor's top pick 170/288 times (59.0%),
including 92/144 on the original panel and 78/144 on the
balanced panel. Of the 170 changes, 31 improved predicted
goal progress and 139 tied on progress and improved the
predicted endpoint value. These counts cover the first search
decision at each saved position. Per-position rankings and
endpoints are in `diagnostics/action_dependencies/stage_a/native/root_rank_replay.json`.

### A1 root shortlist distillation and self-play sampling

The root ranker starts from the original actor's MLP weights and learns
pairwise preferences between legal root moves from the same observation
and goal. The encoder, latent transitions, proposal model, follow-up actor
and endpoint scorer stay fixed. The native ranker is opt-in through
`POLYFISH_PILOT_ROOT_RANKER` and uses the same five rollout paths.

`scripts/collect_root_distillation.py` reused Strategist-reconstructed
boards. Each board offers the original actor's top nine unique legal roots
and up to three additional roots sampled with action-type diversity.
Each candidate gets an unranked A1 draft. Rust executes its legal prefix,
then Strategist completes the own turn and plays the opponent reply.
Labels compare exact reply goal progress, then the frozen critic on the
original player's observed reply board. Terminal wins and losses outrank
nonterminal progress in their respective directions. This measures a
controlled continuation under Strategist. The native arena uses A1's
ranked legal follow-ups.

- Training used 691 boards across 116 maps and adjudicated 8,249 roots.
  Validation used 228 boards across 38 maps and adjudicated 2,716 roots.
  The disjoint test used 223 boards across 38 maps and adjudicated 2,663
  roots. All entries into the distilled test top five were covered by the
  wider audit.
- The frozen-actor initialization trained for 20 epochs with AdamW at
  0.0003. The loss used same-board comparisons, with a 0.02 minimum critic
  gap at equal goal progress. There were 29,410 pairs from 662 boards.
  Validation picked epoch 1. Training loss fell from 1.084 to 0.676 while
  validation recall fell from 35.4% at epoch 1 to 24.8% at epoch 20
  against the original actor's 35.0%.
- Held-out best-tested-root recall among 221 boards with differing
  labels was 75/221 for the original actor and 76/221 for the distilled
  ranker, a paired change of +0.45 percentage points with a 95% map
  interval of −1.40 to +2.34 points. The ranker changed 32 shortlists,
  gaining the best tested root on three boards and losing it on two.
  Mean progress regret among scored pools increased from 0.290 to 0.321.
- Against Strategist, both timed repetitions over 256 maps in both
  seats gave 49/512 wins with the original actor and 42/512 with the
  distilled ranker. The paired change was −1.37 points, with a 95%
  interval of −3.71 to +0.78 points. Warmed median times were 13.12
  and 13.89 seconds, respectively, on AC power. Keep the original root
  actor for online play.

`--self-play-temperature` enables exploration during collection.
In native A1 training capture it samples five unique legal roots without
replacement and lets the existing endpoint scorer choose among them.
In model-actor GraphMirror it samples from legal move logits on both
seats, including sampled training continuations. `--self-play-sampling-seed`
keys the draws by decision so worker scheduling does not control exploration.
Online inference and the arena use deterministic selection. Temperature
defaults to zero for exact reproduction of prior runs.

At temperature 0.5, recorded native A1 trajectories changed on all eight
smoke-test maps. Changing the exploration seed also changed all eight.
The model-actor GraphMirror trajectories changed on all four smoke-test
maps. Repeating each collector with the same seed reproduced its played
actions. The Metal smoke independently checked legal slates, repeatability,
zero-temperature parity, and a ranker loaded with identical actor weights.

Compressed data, the checkpoint, training and paired arena reports, and
the sampling smoke are under `polyfish-rs/diagnostics/root_distillation/`.
The final sampling run is recorded in `sampling_final/summary.json`.

### A1 search width and depth

`--search-width` caps the number of distinct legal roots. `--search-depth`
caps the imagined actions in each path, including the first move. Both
defaulted to five in this experiment. A1 can vary them from 1 to 16. The same
flags work in the latent arena and saved-board native audit. Metal
reports the configured dimensions separately from the padded legal-list
stride.

The autoregressive actor supports variable depth. The fixed-length
sequence generator and repair checkpoints use five-action paths.
Ranked capture also uses five-action training chunks, so larger depths
can be evaluated in the arena and audit with existing checkpoints.

The original and configurable default builds returned identical goals,
root choices, action sequences, follow-up rankings and progress on 10
saved boards. The largest value difference was about 1.4e-7. The 1×1
and 12×8 shapes each completed eight smoke-test games with ranked
follow-ups enabled. The Metal shape test also passed at 1×1, 2×2 and
7×7. Results are in
`polyfish-rs/diagnostics/search_shape_smoke/verification.json`.
The 12×8 audit matched Python and Metal progress on all 168 drafts
with a maximum value difference of 2.6e-7. The raw eight-action drafts
had zero fully legal replays on these 14 boards. The arena uses the
ranked Rust executor and replans after a stopped burst.

### A1 width 12 and mirror self-play

The native actor now defaults to 12 roots, with depth still five.
`graph-mirror --goal-executor a1` runs the batched Metal sequence actor on
both seats and writes the usual compressed world-model trajectories.
GraphMirror defaults to A1 when a Metal proposal checkpoint is configured.
Each factual turn follows one selected goal. The mirror collector also
can save one alternative-goal branch per game at a sampled turn.

The matched arena used the same executable and frozen tuned-A1 weights
on 256 maps in both seats, with a 30-turn cap against Strategist. Each
width ran one warm-up and two compilation-free timed passes on AC power.
Width 5 took a median 13.47 seconds per 512 games (38.0 games/s).
Width 12 took 15.87 seconds (32.3 games/s). Wins were 49 and 15 per
512 games respectively in both repeats. Goal completion fell from
8.53% to 5.49%. Turns that passed immediately with another move available
rose from about 1.3% to 26.3%. The logs are in
`polyfish-rs/diagnostics/a1_width12/arena_{5,12}_5.json`.

The 12×5 A1 mirror generated 512 compressed training games with a
30-turn cap and root sampling temperature 0.5. The three-worker attempt
saved 387 complete games in 143.67 seconds before a Metal GPU timeout.
The resume preserved seeds and tribe pairs. One Metal worker with batch
cap 16 and 32 host workers finished the remaining 125 in 52.92 seconds.
Total collection runtime was 196.59 seconds across both attempts
(2.60 games/s), including file writes. The resumed run selected A1
automatically and used sequence search on both seats.

The online trainer resumed the frozen checkpoint on the new shards and
completed two smoke-test updates. The updated checkpoint was exported
again to Metal and completed four more 12×5 A1 mirror games.

The pass diagnostic replayed the same goals and starting boards at both
widths. On 64 arena opening positions, the five-root search passed zero
times. The 12-root search passed 22 times. All 22 passes had newly entered
the shortlist and tied the best active draft on predicted goal progress.
The value head favored the unchanged latent board by 0.0177 on average.
Of 144 archived turn starts, three switched to a pass. Two won the value
tiebreak and one had higher predicted progress. On seed 92370017, the
best active draft's first legal step brought a unit from two tiles away
to one. The latent endpoint tied the pass at two tiles away, and the pass
won on value, 0.5885 to 0.5713. The next imagined move reused the source
tile the unit had already left. The real five-root actor ended that turn
one tile closer. See `polyfish-rs/diagnostics/a1_width12/pass_diagnostic.json`.

### Exact endpoint reranking of the A1 pass diagnostic

Regenerated the width-12, depth-5 slates on the same 64 openings and
144 archived turn starts. Forced the recorded goal and verified the
original selected draft and predicted progress on all 208 boards.
Rust replayed all 2,462 drafts until their first illegal action or
EndTurn. The rerank used exact Rust goal progress, then the same
frozen value head on the observed endpoint before handoff. No
opponent reply or fallback substitution was added to the drafts.

The exact legal-prefix rerank improved goal progress on 47/64 openings
and 80/144 archived starts, with 36 newly completed goals overall.
It avoided all 25 original immediate passes and introduced none.
Exact progress alone overturned 23 passes. The re-encoded value
tiebreak overturned the other two. Stopping at native replan
boundaries also avoided all 25 passes and improved progress on
54/64 openings and 83/144 archived starts.

This compares decisions within frozen candidate sets. The paired
slates and summary are under
`polyfish-rs/diagnostics/a1_width12/exact_endpoints/`.
Reproduce with `scripts/audit_a1_exact_endpoints.py` and the tuned A1
benchmark environment.

### Training on verified A1 action prefixes

Froze the tuned 12-root, depth-five A1 drafter. For each starting board
and goal, Rust replayed all proposed drafts and saved the acting
player's observation and exact legal list after each valid action.
The first illegal action ends the state targets. Its preceding legal
list supplies supervision for the proposal head. EndTurn is a legal
completion and the last state is always from before the handoff.
There is no opponent simulation in these targets.

| Split | Map seeds | Boards | Drafts | Verified non-pass actions | Collection |
|---|---:|---:|---:|---:|---:|
| Train | 116 | 693 | 8,198 | 18,323 | 31.0 s |
| Validation | 38 | 228 | 2,718 | 5,980 | 14.5 s |
| Test | 38 | 225 | 2,681 | 5,492 | 14.2 s |

The corpus includes both opening seats and up to four archived starts
per map. `scripts/collect_a1_legal_prefixes.py` writes compressed
latents, legal labels and exact goal progress. Each of the 8,198
training drafts also contributed a root ranking label based on exact
endpoint goal progress, with the frozen critic as the tiebreaker.
Rank targets and comparisons are local to the same board and goal.

`world_pilot_legal_prefix_train.py` trained the fast spatial and
strategic transitions for 500 MPS updates at batch 48, then the
follow-up proposal head for 500 updates. It rolled out from its own
predictions during training. The encoder, decoder, value, planner,
and base actor were frozen. Validation selected step 500 for both
heads. A separate root ranker fit used the frozen backbone and 29,546
ranked pairs. Validation selected epoch 10 of 12.

On the 225 test boards, the best tested root appeared in the root
ranker's top five on 116 boards versus 98 with the baseline actor,
a paired increase of 8.0 points (95% map interval 1.8 to 14.0).
The best was defined within the frozen slate of up to 12 roots, so
this does not score the full legal list or a completed game.

Over five verified moves (137 test prefixes), fast training lowered
changed spatial latent MAE from 0.600 to 0.167, and strategic latent
MAE from 0.123 to 0.015. Decoded goal progress MAE increased from
1.18 to 2.10 on those same five-action prefixes. Over all frozen
test drafts, progress MAE was 3.05 before training and 3.02 after.
On the frozen follow-up states with tactical options, first-choice
tactical legality was 70.7% frozen, 73.3% fast-only, and 76.1% with
the trained proposal. These checks replay fixed histories. Native
play generates fresh paths from each trained model.

The native audit replayed the same 64 opening and 144 archived
positions with frozen goals. The control reproduced the archived
width-12 choice and completed turn on all 208 boards. The Metal
export of the fast fit changed six tensors, all in `fast` or
`fast_map`. Root scoring uses the fast predictor's successor, so
this fit can change which roots are searched even when actor weights
are frozen. The separately trained root ranker ran on the original
backbone. Rust still validated every executed action.

| Arm | Immediate passes / 208 | Goals completed / 208 | Fully legal five-action drafts | Arena wins / 512 | Warmed Metal time |
|---|---:|---:|---:|---:|---:|
| Frozen A1 | 25 | 15 | 8.15% | 15 | 15.58 s |
| Fast predictor | 14 | 24 | 6.55% | 6 | 12.12 s |
| Fast predictor and proposal | 11 | 13 | 12.15% | 0 | 11.19 s |
| Root ranker | 33 | 16 | 8.15% | 4 | 13.13 s |

The arena ran 256 matched maps in both seats against Strategist,
with 12 roots, depth five, a 30-turn cap, and one timed run after
warm-up per arm. Replay and arena tests used different measures of
goal adherence. The arena also switched goals as the games diverged.
The best full-length legality gain was 4.0 points (paired map 95%
interval 0.2 to 8.0). The fast-only goal completion gain on replay
was 4.3 points (1.4 to 7.3). Paired arena win-rate changes versus
frozen A1 were -1.76 points for fast-only (95% interval -3.71 to
0.00), -2.93 for fast plus proposal (-4.69 to -1.56), and -2.15 for
the root ranker (-3.71 to -0.59). Faster games also had fewer actor
turns and replans. These wall times measure complete games, with
different amounts of work under each checkpoint.

All data, training logs and results are in
`polyfish-rs/diagnostics/a1_legal_prefix/`. The locked test results
are `fit/heldout.json`, `root_fit/heldout.json`, and the four native
reports and paired comparison in `native/`. The native runner is
`scripts/audit_a1_prefix_training.py`. The fitted checkpoints are
experimental. Rust world-pilot tests passed (33 passed, 10 ignored)
and Python training tests passed (175 run, one skipped).

### Low-rate encoder updates on A1 prefixes

The earlier partial-unfreeze city experiment updated the final spatial
residual block at one tenth of the fast predictor rate. This test
uses the same scope at 0.000015 for the block and 0.00015 for the
predictor. Both arms start from the original frozen A1 checkpoint, use
the same 500 update batches of 48, and select the checkpoint by the
same full validation latent loss. The decoder, value, planner, actor,
and follow-up proposal weights are fixed in both arms. The prior
frozen-encoder fit is a historical reference.

The exact drafts were replayed with `--save-observations`. Every
path, state ID, action, legal target, goal, map seed, and visibility
array matched the locked corpus. The new compressed observation
sidecars preserve the full Rust legal lists before proposal
vocabulary filtering, plus the packed fogged input for each state.
The new capture exposed sporadic large and nonfinite errors in the
MPS target cache that combined host transfer and a half-precision
cast. The suspect observations were normal when directly encoded
in float32 on CPU and MPS. That check did not establish the
underlying runtime failure. The collector now moves tensors to CPU
before casting and checks finiteness. All 29,390 fixed successor
targets for this comparison were rebuilt in float32 on CPU before
the host cast. The original captured targets remain in
`mps_targets.npz` for diagnosis.

Both training arms encode the real root through their own current
encoder. Future targets stay in the original encoder's coordinates.
The goal-progress readout on real encoded endpoints is evaluated
separately from forecast progress. This checks for drift in the
encoder's compatibility with the fixed decoder.

On MPS the frozen arm took 65.89 seconds and the partial arm took
72.30 seconds. Both selected step 500. Validation latent objectives
were 0.17614 and 0.17597. Tensor comparison of the Metal export
confirmed that partial unfreezing changed the eight final-block
tensors in addition to the six fast predictor tensors.

On the 137 held-out five-action prefixes, decoded progress MAE was
2.10 with the frozen encoder and 1.74 with the partial unfreeze.
The original untrained-for-prefixes A1 had MAE 1.18 on that subset.
Exact encoded endpoint progress MAE across all 2,681 test drafts
changed from 3.00 to 2.96, and forecast endpoint progress MAE from
3.00 to 2.83. Same-position root regret changed from 0.809 to 0.791.
The chosen root had the best measured progress on 91 of 225 boards
with the frozen encoder and 93 with the partial unfreeze.

On the 208 native replay starts, the frozen and partial arms
completed 20 and 21 goals, respectively. Immediate passes were
15 and 14. Full five-action draft legality was 6.05% and 6.26%.
In the matched 512-game arena against Strategist, wins were 3
and 4. The paired change was 0.20 percentage points (95% map
interval -0.78 to 1.17). One warmed Metal run took 11.69 seconds
for the frozen arm and 11.20 for the partial arm. The arena
does not establish a strength gain.

The corpus, both checkpoints, held-out reports and native results
are in `polyfish-rs/diagnostics/a1_prefix_encoder_lr/`. The paired
summary is `comparison.json`. To regenerate clean targets with the
collector, pass `--device cpu --save-observations`. Rust still uses
the frozen Metal drafter. Both fits used `--encode-roots
--fast-steps 500 --proposal-steps 0 --validation-paths 0` on MPS.
The partial arm additionally set `--encoder-lr 0.000015`.
The Python suite ran 176 tests with one skip.

### Root ranking in each online A1 training round

`world_pilot_graph_online.py` now fits a root ranker after the
world-model update on each configured collection round. Supply the
Metal `--root-proposal` or `POLYFISH_LATENT_PROPOSAL` for the
first A1 round. The default engine is `target/profiling/world_pilot`
and the default ranker budget is four epochs. A resumed checkpoint
carries the configuration forward.

The probe restores the original tribe pair and turn cap from each
game and replays its saved factual Rust commands. It checks the
observations at turn starts and the final outcome. It samples up to
four starts across the game and keeps the recorded goal. With
the updated world model exported to Metal, it searches 12 roots at
depth five and replays each legal prefix before EndTurn. Labels
use exact progress and the refreshed critic as the tiebreaker.
The ranker receives new actor inputs, including the updated fast
predictor's successor estimate. Prior ranker weights initialize the
next fit when present. Its optimizer is reset for the new features.

The root fit reserves one fifth of the new map seeds for its own
validation. This split measures ranker selection within the round
conditional on the updated world model, which trained on the whole
round. Use a separate arena for end-to-end strength. The ranker is
saved beside the world checkpoint under
`<world-checkpoint>.root/<checkpoint-sha256>/` and can be evaluated
through the existing opt-in Metal loader. A data round with no
informative comparisons records that status. `--root-only` can
finish the ranking stage against the same shards and checkpoint.

Two eight-game smoke rounds used A1, temperature 0.5, an eight-turn
cap, and two world-model updates and two ranker epochs per round.
Rust recovered 32 sampled starts per round. The ranker trained on
1,322 and 1,400 fresh pairs respectively. The second run inherited
the first configuration and loaded its fitted weights. The first
ranker loaded and played successfully with the matching Metal
checkpoint. A ranking-only retry reused the completed second fit.
Reports are in `polyfish-rs/diagnostics/a1_online_root_smoke_20261208/`.

The partial-unfreeze fast fit's loss still fell late in training.
From step 400 to 500, training loss moved from 0.1783 to 0.1740 and
validation loss from 0.1826 to 0.1760. In that window, validation
five-action decoded progress MAE moved from 2.379 to 2.417 and
root regret from 0.820 to 0.838. The loss supports a tighter latent
fit. The measured planning results support testing slow and fast
training together next, with decoded progress and same-board
ranking as validation measures.

### One 512-game joint A1 round

The round starts from the partial-unfreeze checkpoint. The training
handoff copies its inference weights into the EMA teacher and clears
the old optimizer slots for the 14 changed predictor and encoder
tensors. The remaining optimizer history and learning rate of
0.0007 carry forward. The original weights and proposal are used
for generation and the starting-point arena.

A1 collected 512 fresh mirror games on seeds 95120000–95120511,
with a 30-turn cap, 12 roots, depth five, ranked follow-up width 128,
and root sampling temperature 0.5. Collection used one Metal worker,
32 game workers and a batch cap of 16. All shards finished in
230.83 seconds. The 16-game replay check recovered all 64 sampled
turn starts. The compressed shards, starting-state metadata and
logs are under `polyfish-rs/diagnostics/a1_joint_round_512_20261208/`.

The joint pass uses the online EMA-target objective on MPS at
batch 32, streaming eight games at a time with independent sampler
streams. Every recorded move in the round is scheduled once.
The ranker stage uses the existing A1 proposal and recomputes labels
using the new world checkpoint.

The world pass finished in 528.65 seconds with 159,887 move
examples, 29,958 recorded turns, 124 goal forks with differing
results, and 2,527 optimizer updates. Tensor checks confirmed
changes in fast, own-turn, opponent-reply, actor and critic
weights and finite outputs. The automatic ranker pass took about
47 seconds and replayed 2,048 starts. It used 68,596 comparisons
from 1,559 training groups. Validation selected epoch two of four.
Best-tested-root recall in the top five was 42.65% for the refreshed
actor and 42.89% for the selected ranker on 408 validation starts.
Ranker training loss fell from 0.717 at epoch two to 0.688 at epoch
four while shortlist recall fell to 29.66%.

The starting and trained checkpoints saw the same historical
test panels on CPU, outside the 512 training seeds. On 137 legal
five-action prefixes, forecast progress MAE fell from 1.745 to
0.949. Real encoded endpoint MAE fell from 2.964 to 0.152 across
2,681 prefixes. The improvement in the encoder and decoder's
readout is part of the end-to-end forecast improvement. Fast
root regret on the 225 fixed slates fell from 0.791 to 0.124.
On 149 archived slow goal forks across 38 maps, predicted terminal
regret fell from 0.336 to 0.302, with a paired map interval for
the change of -0.092 to +0.026. On the 85 forks with different
terminal outcomes, regret fell from 0.588 to 0.529. The slow
opponent-reply action-effect error fell from 0.00792 to 0.00620.
The zero-effect control scored 0.00512.

On the archived board panel, real unit identity accuracy declined
from 49.66% to 43.46%. Single-move changed-unit identity accuracy
increased from 16.38% to 55.02%. Direct reconstruction fidelity
and action forecast fidelity remain separate measurements.

| Arm | Wins / 512 | Immediate passes / actor turns | Goals completed / actor turns | Replayed goals / 208 | Warmed Metal time |
|---|---:|---:|---:|---:|---:|
| Starting partial-unfreeze | 4 | 1,143 / 7,076 | 623 / 7,076 | 21 | 11.53 s |
| Jointly trained | 6 | 221 / 7,583 | 1,221 / 7,583 | 23 | 14.41 s |
| Jointly trained plus new root ranker | 6 | 103 / 7,698 | 1,195 / 7,698 | 23 | 15.46 s |

The arena used the same 256 maps in both seats against Strategist,
with 12 roots, depth five, ranked follow-up width 128, and a
30-turn cap. The joint checkpoint's paired win-rate change was
+0.39 percentage points, with a 95% map interval of -0.78 to
+1.56. The ranker changed wins by 0.00 points on top of the joint
checkpoint, with an interval of -0.98 to +1.17. Immediate passes
on the 208 fixed-goal replay turns fell from 14 to one in both
trained arms. The stronger fast forecasts and reduced passing
have yet to establish a game-strength gain.

The new checkpoint is `world.pt`. The ranker and Metal export are
in its SHA-bound `world.pt.root/` sidecar. Full comparisons and
per-map arena outcomes are in `heldout.json`, `arena/` and
`comparison.json` in the experiment directory.

### A1 cycle throughput

The original end-to-end round took 16m 39s, including its
2m 43s evaluation and roughly 29s of handoffs. Collector tuning
reuses the original starting checkpoint, seed prefix, tribe
schedule, root-sampling seed, width 12, depth five, and complete
saved-game format. The main 512-game run uses the original
world-model handoff checkpoint and training budget.

| Saved collector sample | Seconds | Boards per sequence dispatch |
|---|---:|---:|
| 64 games, original settings | 31.03 | 4.86 |
| 64 games, 64 game workers and cap 32 | 31.91 | 6.08 |
| 64 games, cap 32 and 3 ms without interleaving | 32.63 | 6.23 |
| 64 games, profiled control | 33.75 | 4.80 |
| 64 games, interleaved at original worker and batch caps | 29.12 | 5.76 |
| 64 games, aggressive tight shapes | 70.63 | 4.93 |
| 128 games, interleaving, 128 workers, cap 48 | 45.18 | 23.53 |
| Same 128 games with regular tighter buckets | 50.59 | 25.51 |

With interleaving, a plan and a sequence can wait in the same
coalescing window for compatible work. The scheduler retains
the order of deferred requests. The best 128-game arm used
the original warm shape reuse, one evaluator, two in-flight
dispatches, and a 2.5 ms coalescing window. It reproduced all 128
original gzip shards byte-for-byte. The regular tight arm raised
move-slot fill from 38.4% to 58.6%. Its compiled shape count rose
from 26 to 48 and host submission time from 19.80s to 33.14s.
The fastest measured collector used the existing bucket policy.

Metal GPU timings sample command-buffer timestamps. In the
profiled 64-game control, 587 samples gave 2.246 summed seconds
of GPU timeline spans and host submission took 30.93 seconds.
The samples spanned split dispatches, so the timeline can include
gaps between their buffers. These values are separate from
trajectory output. That same control recorded 4.185 cumulative
writer worker-seconds, with 3.231 serializing and 0.881 in
compression and buffered writes.

On matched saved MPS batches, policy scoring used 20,608 legal
moves in place of 86,784 padded slots. Synchronized update times
were 223.8 ms padded, 190.3 ms after legal-only scoring, 109.4 ms
after spreading indexed writes from missing graph edges, and
95.5 ms after compacting the graph further. The compact profiles
reduced graph positions per board from 441 to 120 in the
sample. The first loss agreed and the maximum gradient
difference was 5.36e-7. The 16th losses differed by 0.000160.
The same checkpoint gave identical fast forecast statistics
on 2,681 held-out prefixes and the same slow ranking on 149
archived forks when switching graph layouts. The online trainer
also prefetches one corpus chunk and reports how long training
blocks on it.

Routine arena evaluation runs one cold pass per variant on the
same maps and both seats. Warmed repetitions remain available
for measuring throughput. Starting-point reuse requires matching
provenance for the engine, weights, arena configuration, and
relevant environment. The original warmed artifact lacks the
cold-pass provenance required for reuse.

The first full cycle finished collection in 173.64 seconds and
averaged 28.49 boards across 7,171 sequence dispatches. Its
trainer exposed a regression missed by the warmed profile.
Compact action batches had almost unique legal row counts and
mask widths from update to update. The run was stopped at 437
updates and all 512 completed games were retained.

Two-chunk runs through the actual online driver reproduced the
slowdown. Serial loading took 19.01s for 85 updates, an explicit
MPS synchronization after each update took 19.48s, and full-size
graphs with spread edges took 21.53s. Rounding compact actor rows
to 256 or 512 and loss widths to 32 took 12.87s and 12.64s
respectively. The second 41-update chunk in the 512-row arm took
4.75s. Dummy score rows scatter outside the legal mask and have
zero gradient. A matched MPS replay of the aligned path had the
same first and last measured losses as the padded path, with
maximum first-gradient difference 5.96e-7. The online MPS default
uses the measured 512-row alignment, and `--policy-alignment 0`
retains the unaligned control.

`scripts/benchmark_a1_training_cycle.py` runs the full measured
configuration and emits stage and end-to-end wall times. It runs
the CPU held-out diagnostic alongside the single-pass strength
evaluations. The timed rerun uses 128 game workers, a Metal
batch cap of 48, a 2.5 ms coalescing window, two in-flight
dispatches, and the original bucket policy. The world training
batch and game chunk stay at 32 and eight.

#### Completed 512-game pass

The December 8 measured cycle took 10m 10s, down from 16m 39s.
Collection took 163.43s and world training took 315.66s. The
automatic root-ranker stage took 45.72s. Evaluation took 83.48s
with the held-out checks and arena overlapping. The first arena
attempt hit a nested Metal timing-counter error after training
finished. Evaluation restarted from the saved checkpoint. The
total sums the successful stages and excludes the repair pause
and failed attempt. Repeating the starting evaluation with the
new report as its baseline confirmed a cache hit on the exact
same engine and weights.

Collection averaged 28.83 boards across 7,087 sequence
dispatches, compared with 5.22 across 39,075 dispatches in the
original round. The same seed range reproduced 504 of the 512
original compressed shards byte-for-byte. The updated round
processed 160,081 moves, 29,995 turns, and 124 ranking groups in
2,531 updates at 124.72 ms per update. It spent 1.44s waiting for
the corpus while the loader parsed chunks for 83.35s. Trajectory
output used a cumulative 39.89 writer worker-seconds, with
31.32s serializing and 7.94s compressing and writing.

Held-out five-action goal-progress MAE fell from 1.745 at the
starting checkpoint to 0.818 after training. Predicted terminal
goal regret fell from 0.336 to 0.275 on 149 archived forks. The
paired 95% map interval for the regret change was -0.138 to
+0.013. The earlier round finished at 0.949 five-action MAE and
0.302 terminal regret. Against the earlier round, fast root regret
also fell from 0.124 to 0.102. Exact encoded endpoint progress MAE
rose from 0.152 to 0.257, and slow opponent-reply action-effect
MAE rose from 0.00620 to 0.00647. Both slow forecasts still trailed
the 0.00512 zero-effect control.

The automatic root-ranker fit used 65,294 pairs. On 408 validation
starts, epoch two put the best tested root in the top five in
50.5% of cases, up from 42.9% for the refreshed actor. Training
pairwise loss fell from 0.707 at epoch two to 0.681 at epoch four,
while validation recall fell to 38.5%. The selected ranker uses
the epoch-two checkpoint.

Against Strategist on the same 256 maps in both seats, the
starting, jointly trained, and jointly trained plus root-ranker
variants won 4, 6, and 8 of 512 games. The final variant changed
win rate by +0.78 percentage points versus the start, with a
paired 95% map interval of -0.39 to +2.15 points. Goal completion
rose from 8.80% to 21.59% and immediate passing fell from 16.15%
to 2.76%. Relative to joint training alone, the ranker reduced
passing further from 6.51%. Goal completion was 21.93% before
the ranker. The new final variant also completed more goals than
the prior round's final variant, 21.59% versus 15.52%, while
passing more often, 2.76% versus 1.34%.

Artifacts are in `polyfish-rs/diagnostics/a1_cycle_throughput_20261208/verified512/`.
`cycle_seconds.json` records each stage, `comparison.json` includes
the prior round and paired arena metrics, and `world.pt.root/`
contains the SHA-bound ranker and Metal export for `world.pt`.

#### Continual A1 training

The December 8 run starts from the completed throughput checkpoint
and its root ranker. It budgets up to five 512-game rounds over
about an hour. Each round generates two-seat self-play on fresh
map seeds starting at 96000000, uses temperature 0.5 at search roots,
trains the world model on those compressed trajectories, and fits
the root ranker with exact legal-prefix replays. Both the training
state and the latest ranker carry into the next round.

Each checkpoint plays the same 512 arena games against Strategist
with deterministic inference. The run also scores the archived
held-out turn and move forks. The starting reference is eight
wins, 21.59% goal completion, and 0.2752 predicted terminal regret.
Stop after two rounds without a new improvement of at least two
arena wins, one percentage point of goal completion, or 0.02 lower
predicted terminal regret against the best tracked values. These
are run-control thresholds. The repeated arena is a progress panel.

The run directory is
`polyfish-rs/diagnostics/a1_continual_20261208_run/`.
`summary.json` records the seeds, metrics, and stop decision for
each round. The launcher retains the compressed games and model
checkpoints for every completed round.

Round 1 finished in 11m 17s. It saved all 512 games, trained on
203,485 moves in 3,213 updates, and selected root-ranker epoch
three using 66,578 training pairs. Arena wins fell from eight to
zero and goal completion fell from 21.59% to 20.11%. The paired
95% interval for the win-rate change was -2.73 to -0.59
percentage points. Five-action progress MAE fell from 0.818 to
0.555 and predicted terminal regret fell from 0.275 to 0.238.
The regret change met the continuation threshold, so the run
advanced to round 2.

A read-only comparison confirmed the same arena engine, maps,
seats, settings, and proposal weights. Round 1 averaged 2.94
non-EndTurn actions per turn versus 3.89 at the start. Only 55
games recorded a capture in a burst, down from 223. All
four shorter forecast horizons worsened, and fast root regret
rose from 0.102 to 0.173 on the 225 fixed slates. The five-action
MAE improvement applies to 137 paths. The slow regret reduction
had a map-paired 95% interval of -0.118 to +0.046. The frozen
arena compared the jointly updated model and ranker together.

Round 2 finished in 9m 32s. It trained on 155,406 moves in
2,455 updates and selected ranker epoch four from 69,917 pairs.
It won one arena game, completed 34.79% of its goals, and raised
its immediate-pass rate to 5.40%. Predicted terminal regret
rose to 0.268 and five-action progress MAE fell to 0.387.
Goal completion cleared the continuation threshold and round 3
started. Capture bursts recovered to 141 games and non-EndTurn
actions rose to 3.09 per turn. The starting checkpoint recorded
capture bursts in 223 games and 3.89 non-EndTurn actions per turn.

Round 3 finished in 10m 33s. It trained on 173,498 moves in
2,741 updates and selected ranker epoch two from 74,799 pairs.
It won zero arena games. Goal completion fell to 21.82%, and
immediate passing rose to 13.08%. Predicted terminal regret
rose to 0.322 and five-action progress MAE rose to 2.226. This
was the first round without a qualifying improvement and the
loop started round 4.

The user stopped the loop during round 4 training. All 2,048
fresh game shards were saved, including round 4's 512 games.
The last reported round 4 batch brought the trainer to 1,372
updates. Round 4 ended before checkpoint export, root fitting,
and arena evaluation. Rounds 1–3 finished at 0, 1, and 0 wins
respectively, compared with eight wins for the saved starting
checkpoint with the ranker. The earlier six-win result was for
that world checkpoint evaluated without its new ranker.

#### Continual regression analysis

The four checkpoints used identical Strategist arena maps, seats,
engine, and deployment settings. With learned A1 and the root
ranker enabled, the starting checkpoint and rounds 1–3 won 8, 0,
1, and 0 of 512. The 8 starting wins disappeared in every round.
Non-EndTurn actions per turn fell from 3.89 to 2.94, 3.09, and
2.60. Games with a capture burst fell from 223 to 55, 141, and 77.

Two Metal ablations kept those map and seat assignments. Removing
the distilled ranker gave 6, 0, 1, and 0 wins. Passing each
checkpoint's selected goals to the same deterministic Strategist
executor gave 33, 35, 21, and 33 wins. The paired 95% map intervals
for this second comparison against the starting planner were
-2.34 to +2.93, -4.69 to 0.00, and -2.73 to +2.54 percentage
points. The learned execution stack accounts for the sustained
regression in the full agent. Round 2 also showed weaker results
with the common executor. The executor swap can compensate for
some goal differences, so its result is conditional on Strategist.

On the identical 208 fixed-goal replay turns, the full learned actor
completed 20, 22, 20, and 26 goals. Immediate passes rose from
4 to 5, 10, and 11. The fixed panel is concentrated on Reach goals.
Its completion counts capture limited own-turn objectives and miss
the broad arena decline. Instrumented arena replays reproduced
every prior terminal result and action counter. They showed that
round 2 chose reserve goals on 4,097 of 7,203 turns (56.9%),
versus 611 of 7,936 turns (7.7%) at the start. Completion rates
before and after that change average over very different goals.

On 2,681 frozen legal prefixes, progress error from actual
encoded endpoints improved from 0.257 to 0.115, 0.172, and
0.214. Error at the same recorded endpoints when forecasting
from the start rose from 0.579 to 1.156, 0.646, and 1.552.
Fast goal-progress regret on 225 fixed root slates rose from
0.102 to 0.173, 0.169, and 0.258. Factual move agreement on the
same held-out data fell from 31.0% to 26.8%, 23.7%, and 21.9%.
The depth-five average covers only 137 paths. Its improvement
in the first two rounds hid deterioration over the broader
endpoint panel. Board reconstruction MAE improved every round.

The first continual collection changed the teacher to the latest
world checkpoint with its root ranker enabled. The earlier round
collected without the ranker. Both play sampled A1 on both seats
and teach the executed action to the actor. Those trajectories
provide exact next observations for played moves. The mirror
writer does not save alternative move outcomes, and the online
world loss supervises one-step transitions without unrolling
action prefixes. The separate root-ranker stage still replays
alternatives and fits ranking labels. Each world update can change
the encoder, actor, and fast predictor, so matching real states and
the behavior policy can improve independently of rollout fidelity.

AdamW carried its state and 0.0007 learning rate across rounds.
Round 1 saw 203,485 moves and 3,213 updates, 27% more updates than
the earlier 512-game pass. The new teacher, fresh examples, and
update count changed together. These artifacts identify where the
model lost performance and leave the separate causal effects of
the changed training inputs and update count unresolved.

The ablations, paired map results, and matched goal traces are in
`polyfish-rs/diagnostics/a1_continual_regression_20261208/`.

#### Matched-goal execution replay

The saved-turn trace probe forced the same orders on identical
boards. It captured the actions A1 actually committed, including
ranked follow-up corrections, and replayed those actions in Rust.
Goal-guided Strategist received the same board and order with a
fresh executor. Each turn was measured before EndTurn income
and then played through one Strategist reply.

On 144 Reach starts, the starting checkpoint and rounds 1–3
reached the designated tile on 18, 20, 18, and 19 turns. Strategist
reached it on 61. On 97 Defend starts, 67 already had a friendly
garrison. A1 ended with the ordered city owned and garrisoned
on 68, 67, 61, and 78 turns, compared with 86 for Strategist.
On 144 Reserve starts, all reserve targets were met initially.
A1 retained the reserve on 11, 97, 50, and 102 turns. Strategist
retained it on all 144 because its reserve executor filters
actions that spend below the floor.

On seed 90461175, turn 7, seat 2, the Reach goal was tile 68.
Strategist moved the archer from 69 to 68 and captured both
villages at 24 and 92 with units already standing there. The
round 3 actor's first slate omitted the legal step to 68. It
moved the two units off their villages, moved the archer from
69 to 79, and ended without either capture. The starting A1
checkpoint also missed the Reach goal but captured both villages.

On seed 90461103, turn 15, seat 2, the Reach goal was tile 84.
Strategist attacked with the warrior at 74, killed the archer
on 84, and occupied the target. Round 3 considered the same
legal attack. Its predicted line put the closest unit 11 tiles
away, while replaying the four legal actions in that line kept
the warrior on the target. A1 chose a line that began by moving
a different warrior from 87 to 86 and eventually moved the
warrior at 74 away. It ended two tiles short. Strategist reached
the target before handoff and lost that foothold on the reply.

The online actor loss makes the played move more likely given
the current observation and goal. The reserve and defense gains
show that some goal behavior transferred. The Reach counts show
little change. The two traces show distinct failures at action
proposal and the forecast-based ranking of the proposed line.

The per-move traces, counts, and exact endpoint checks are in
`polyfish-rs/diagnostics/a1_goal_execution_trace_20261208/`.

#### Village capture ranking on seed 90461175

The round 3 replay verified both Capture Village actions were
legal and present in the first 12 roots. Moving from 92 to 91
ranked first with forecast Reach progress -2 and value 0.426.
Capture 24 ranked fourth at -3 and 0.545, and Capture 92 ranked
fifth at -3 and 0.515. Both capture drafts had legal first
actions and then proposed an attack from tile 29, where the
actor had no unit. The selected move's draft also had an illegal
second action. The latent ranking used all five forecast actions
before Rust checked the continuation.

At the next two decisions, Capture 24 stayed legal and appeared
in the slate. It ranked 11th and then eighth on predicted
progress -4. The winning movements had predicted progress -1
and -2. Each committed movement revealed fog, which stopped
the burst and caused a fresh search on the real board. No
ranked follow-up was used on this turn. Turning off ranked
follow-ups reproduced all four committed actions. The starting
checkpoint captured both villages as first actions in fresh
dispatches after replanning.

The exact legal prefixes of the three opening choices all
ended one tile short of the Reach goal. Applying the same
value head to those real endpoints gave 0.466 for stepping
away, 0.847 for Capture 24, and 0.791 for Capture 92.
Rescoring all 12 candidates on the Rust state at the next
replan boundary made Capture 24 the winner. Repeating that
offline control for the whole turn with the same proposer and
critic, and committing one root at each replan, captured 24,
moved the archer from 69 to 68, and captured 92. The actor
ended with four cities and kept them and tile 68 through one
Strategist reply. The result isolates a ranking error on this
turn. The production actor was not changed by the probe.

Full details are in
`polyfish-rs/diagnostics/a1_goal_execution_trace_20261208/village_path_trace.json`.

#### Prospective multi-order Strategist bootstrap

The portfolio pilot uses up to three distinct unit and target
assignments from each real turn start. Its initial kinds are
capture a village now, approach a village, explore at a visible
frontier, and garrison a threatened city. At turn start the
unit is identified by its source tile. A selected order uses
an immediately available legal action or a standing defense.
This keeps early supervision grounded in what can happen this
turn. Moving onto a village and taking ownership are separate
labels. Empty portfolios are valid. Exact ownership, occupancy,
and exploration are measured before EndTurn income.

The first teacher forced its orders before routine tactics.
It completed most assignments and won 7/64 games on the
development arena. The revision proposes orders from the
ordinary Strategist scores before any action. It preserves
ordinary tactical and economic decisions and only prefers an
assigned step from the same unit within two scoring points of
a safe autonomous step. Its win count rose to 31/64 on those
maps and was 32/64 on 32 different seeds played in both seats.
The lower assignment completion rate reflects optional
orders when stronger choices emerge.

The revised 128-game teacher corpus contains 5,216 turns
and 40,761 legal move decisions. On 1,901 turns at least two
assignments required action. It fulfilled all required orders
on 1,243 of those turns. Seed 96500032, turn 7, seat 2 records
two village captures at 57 and 92, then a different unit
exploring from 59 to 49. The orders were recorded before
the first choice. Another 24 map-disjoint games are held for
validation. Traces include the real observations and legal
lists, assignment state, pre-pass outcomes, actual opponent
reply, and terminal result in compressed full-game shards.

The isolated portfolio model initializes from the verified
256-dimensional world checkpoint. It pools typed source and
target assignments for a joint whole-turn forecast and
conditions actions on the outstanding set. The proposal learns
both which assignments to pick and how many to use. The pilot
plays through a batched PyTorch interface with exact Rust legal
moves. The existing scalar-goal Metal search remains a
separate agent.

The bootstrap completed 640 MPS updates at batch eight. On 288
held-out teacher turns, proposal count accuracy was 52.1% and
the exact selected set matched on 28.1% of turns, or 13.1% of
nonempty turns. The actor matched 55.3% of all sampled legal
teacher moves and 77.1% of moves labeled as serving an order.
On a separate 373-move audit focused on successful second or
third assignments, the same checkpoint matched the teacher
63.3% of the time with all assignments and 27.1% with only
the first. The map-paired 95% interval was +31.9 to +40.6
percentage points. Own-turn latent error beat persistence,
while decoded changed-tile error remained worse than persistence.

The bootstrapped model produced 24 full self-play games with
1,065 turns and 8,058 decisions. The refresh used 160 updates
at batch eight and learning rate 0.00008. It mixed teacher
rehearsal with self-play transition and terminal value labels.
Proposal and move imitation stayed on the teacher examples.
On the identical 373 held-out moves after the refresh, full
portfolio accuracy was 74.8% and first-order-only accuracy
was 29.2%. Exact nonempty teacher-set agreement was 15.4%.

The closed-loop arena used 32 fresh maps in both seats
against plain Strategist. The bootstrap won 21/64 with the
learned portfolio, 23/64 with the same model capped at one
order, and 22/64 with teacher-proposed portfolios. The
self-play refresh won 22/64 with its own portfolios. The
paired 95% interval for the refresh minus the bootstrap was
-7.81 to +10.94 percentage points. For the bootstrap
portfolio minus its one-order cap it was -12.50 to +6.25.
The held-out execution gain shows the actor uses the extra
orders. The arena currently leaves game-strength gains
unresolved. Refreshed changed-tile own-turn MAE was 0.0662
against 0.0596 for persistence.

Full results, example turns, compressed corpus shards, and
both model checkpoints are in
`polyfish-rs/diagnostics/portfolio_prospective_20261208/`.

#### Seven-slot portfolio and technology saving

The planner can select zero through seven orders. Spatial
orders reserve distinct units and destination tiles. One
order can be a turn-wide funding goal for a named technology
and uses neither a unit nor a tile. The teacher gets that
target from the Strategist's current investment decision
or an immediate research action. The learned planner can
consider its preceding target again while it remains
unowned. The actor sees the technology alongside any
outstanding spatial goals. The 11×11 board shape still
applies.

The trace records stars, the remaining cost at current
prices, and the prerequisite count at the start and end
of each turn. Buying a prerequisite can advance the goal.
Owning the named technology completes it. Turn-end
measurements occur before income.

The 32-game teacher run produced 1,285 turns and 9,749
decisions. One turn used seven slots. On seed 96510014,
seat 1 began turn 9 with six exploration orders and a
Construction goal. It completed five exploration orders
and researched Construction. On seed 96510005, seat 2
held seven stars while exploring on turn 6 with Forestry
costing eight. It began turn 7 with 12 stars and bought
Forestry. There were 85 named technology orders and
53 showed funding progress on the measured turn. Four
started with insufficient stars for the remaining route.
The teacher won 32/64 against plain Strategist on 32
separate maps played in both seats.

The model resumed the three-slot checkpoint and trained
on the new traces for 96 updates at batch eight on MPS.
The smoke used 768 teacher turns and 2,229 sampled moves
and took 39 seconds including validation. The validation
sample had five technology orders and no seven-order
turns. The checkpoint completed eight MPS self-play
games on fresh maps, with 349 turns and 2,830 legal
decisions. Its largest selected set had three orders.
It selected 107 technology orders, of which 14 made
funding progress and 12 completed that turn. Fourteen
started short on stars. None showed the same hold-stars
then buy sequence observed in the teacher traces. This
checks checkpoint migration, collection, and learned
play. It leaves reliable learned saving and the effect
of seven slots on playing strength unresolved.

Reports, compressed traces, and the checkpoint are in
`polyfish-rs/diagnostics/portfolio_seven_20261208/`.

#### Strategist portfolios on 14×14 Drylands

The Strategist runner now supports 14×14 Drylands with
optional per-turn order details. The seven-slot default
still selects only eligible, compatible orders. The
14×14 run records exact goal outcomes and uses no
learned board encoding. The 11×11 training reader loaded
all 24 turns from a fresh two-game smoke collection.

Each arm used the fixed 100 seed and tribe entries in
both seats against plain Strategist, with a 30-turn
cutoff. The seven-slot arm on 14×14 chose four or more
orders on 976/5,126 turns (19.0%), versus 250/4,053
(6.2%) on 11×11. It filled seven slots on 48 turns and
completed all seven on four. On 14×14 it averaged 1.33
orders on turns 0–4, 3.11 on turns 5–9, and 2.02 from
turn 10 on. On the 976 turns with four or more orders,
2,988 of 4,205 orders that required action completed.

Seed 358661092, turn 11, seat 1 completed seven orders.
It captured a village, approached another, explored two
frontiers, kept two threatened cities garrisoned, and
researched Forestry. Two garrisons were already in place
at turn start. The technology order used no unit.

The seven-slot arm won 103/200 against plain Strategist
on 14×14. The matched three-slot control won 100/200.
Three games changed winner, all in favor of seven slots.
The map-paired bootstrap 95% interval was 0.0 to +3.5
percentage points. The larger goal cap enabled wider
portfolios. Its effect on strength remains uncertain.

The comparison and raw per-turn reports are in
`polyfish-rs/diagnostics/portfolio_drylands14_20261208/`.

#### Readiness check on 11×11 Drylands

The seven-slot checkpoint was evaluated without further
training on 64 fresh Strategist mirror games. Across
2,522 turns it matched the teacher's exact nonempty set
on 250/1,856 turns. The teacher used four or more orders
on 170 turns. The model selected at most three throughout.
For successful teacher captures it selected the exact
order on 123/199 turns. Given the teacher portfolio and
the recorded board at decision time, the actor matched
187/199 capture choices and 3/99 research choices serving
a technology order. Research accuracy here measures the
exact action when the teacher bought the prerequisite or
target. Multi-turn saving needs its own outcome test.

On 904 held-out moves serving a later successful spatial
order, actor top-1 agreement rose from 25.7% with only
the first order to 67.5% with all orders. The map-paired
95% interval was +38.2 to +45.8 percentage points.
This tests conditioning on the recorded observation.

On the fixed 100 maps played in both seats, the learned
actor won 72/200 against plain Strategist with its own
portfolios and 62/200 with Strategist portfolios. The
map-paired 95% interval for own minus Strategist was
-2.5 to +12.0 percentage points. Supplying teacher
orders increased same-turn exact spatial completions,
while the win-rate comparison left strength unresolved.
The actor completed 46 of 1,578 selected technology
orders with its own portfolios and 40 of 1,816 with
Strategist portfolios. These counts include opportunities
to continue an existing technology goal.

Use a focused 11×11 pass before a full training loop.
Prioritize demonstrated capture opportunities, actionable
four-plus order sets, and observed saving and research
sequences. Check same-board proposal recall and exact
actor execution through the next income and purchase
before comparing paired arena strength. The existing
self-play refresh supplies transition and terminal value
labels. Direct proposal and action supervision still
come from Strategist examples.

The held-out diagnostics and paired arena reports are in
`polyfish-rs/diagnostics/portfolio_readiness11_20261208/`.

#### Focused 11×11 goal imitation

The pass used 384 new Strategist games, 15,830 turns,
and 123,152 engine decisions. There were 1,188 turns
with a witnessed successful capture, 584 with at least
four initially unmet orders and at least three witnessed
completions, and 592 with a research move advancing a
named technology. The natural corpus had zero verified
reserve-retention then next-turn purchase sequences.

The uniform and focused arms each resumed the same
seven-slot checkpoint for 224 MPS updates at batch 12 and
learning rate 0.00008. Only the proposal, count, and actor
heads changed. A regular batch for the focused arm
contains seven ordinary turns, one capture turn, two
wider turns, and two research turns. The legal-action
sample includes the move serving the focal goal.

A separate collection of 576 Strategist games asked the
teacher to hold a real, one-step, underfunded technology
goal through the next income payment. It produced 35
verified save-and-buy sequences. A third arm used the
same update budget and used each paired demonstration
once, including the actual pre-income pass and next
research move. A separate 192-map collection yielded
12 such sequences on 11 held-out maps.

On the original 64 held-out maps, recall of successful
capture goals was 123/199 at the start, 124/199 for
uniform, 156/199 for focused, and 151/199 with the saving
supplement. On the 142 turns with four or more goals
requiring action, the two focused arms chose wider sets
on 77 and 94 turns. Each matched four of the teacher's
required assignments on three turns. The focused arm's
actor matched 167/199 capture choices on recorded
teacher prefixes, down from 187/199. Research choices
matched 7/99 and 6/99 for the two focused arms, compared
with 3/99 at the start. In the separate 12-pair saving
test all three checked models missed both the recorded
bank-pass and next-turn research decision.

On the fixed 100 arena seeds in both seats, the learned
portfolios won 72/200 at the start, 67/200 for uniform,
76/200 for focused, and 75/200 with the saving supplement.
The map-paired 95% interval for focused versus start
was -4.5 to +8.5 percentage points. Supplying Strategist
portfolios increased the actor result from 62/200 to
78/200 for focused (+1.0 to +15.0 points) and 82/200
with the saving supplement (+3.5 to +16.5 points).
With its own goals, the focused arm completed 226
capture orders compared with 118 at the start. It
issued four or more goals on 467 turns and completed 110
named technologies. The saving-supplement arm completed
127. The start completed 46. Exact next-turn saving
and buying appeared on two live games for focused, one
for the saving supplement, and zero for the start.

A three-slot control using the same focused checkpoint
won 83/200. Its paired difference from the seven-slot
run was +3.5 points, with a 95% interval of -1.0 to
+8.5. The control changed only the inference cap.

The focused pass improved live execution when given
teacher goals and improved capture proposal recall.
Learned goal selection and deliberate saving remain the
limits before a full training loop.

Checkpoints, loss histories, seed-disjoint traces,
held-out action audits, and paired arena reports are in
`polyfish-rs/diagnostics/portfolio_focus11_20261208/`.

#### Direct self-play credit on 11×11 Drylands

The portfolio trainer can add positive proposal and
legal-action imitation losses from factual self-play via
`--self-play-credit`. An active order must have a
witnessed serving move and an exact new completion.
Exploration also requires new visibility near the
destination immediately after its own committed move.
An underfunded technology can receive delayed credit
when the player retains stars, gets enough income, and
researches the same named technology on its next turn.
Crediting that pass also requires a real legal choice
and no other initially unmet order left unfinished.
Unattempted goals stay unlabeled. Order-count targets
still come from teacher portfolios.

The focused checkpoint generated 128 complete self-play
games in 35.0 seconds on CPU, with 5,809 turns and
46,328 legal decisions. The corpus contained 4,653
credited goal choices, including 3,876 exploration,
291 capture, and 181 technology labels. There were
4,654 credited moves and one credited saving pass.

The two matched full refreshes used the same focused
checkpoint, 384 Strategist games, and the same 128
self-play traces. Each ran 160 updates on MPS at
batch eight, four sampled moves per turn, and learning
rate 0.00008. The treatment added the new losses at
weight 0.25 each. It used 511 positive proposal labels
and 280 legal-action labels. Of the 511 proposals, 434
were exploration. The sampled batches contained zero
credited saving passes.

The second comparison froze the encoder, predictors,
decoder, value, and order count. Both arms trained only
the proposal and actor heads on CPU with the same
update and sampling budget. Checkpoint comparison
confirmed that only those two heads changed.

On the fixed 100 arena seeds in both seats, the full
refresh won 49/200 without credit and 60/200 with it,
against 76/200 for the starting checkpoint. Both full
refreshes selected at most three goals. With Strategist
portfolios, the corresponding results were 62/200,
57/200, and 78/200. Supplying teacher goals still left
both full refreshes weaker on this panel.

With the world model frozen, the head-only control
won 72/200 on the fixed panel and the credited arm won
82/200. A second 100-map panel from fresh seeds reversed
the ordering at 76/200 and 71/200. The starting
checkpoint won 72/200 on the fresh panel. Across both
panels, credit added five wins over the head-only
control, with a map-paired 95% interval of -3.0 to +5.5
percentage points. The held-out capture recall for the
two frozen arms was 148/199 and 143/199. Research action
matches were 4/99 and 5/99. The exploration-heavy mix
improved agreement on other spatial actions from
1,617/2,343 to 1,664/2,343. Each frozen arm recorded
zero verified saving sequences in the fixed arena.

Retain the focused starting checkpoint. Factual goal
credit is available as an experiment flag. Keep the
full refresh at pilot scale while its strength regresses.
Future credit comparisons need coverage of tactical and
economic alternatives from the same observation.

The corpus audit, checkpoints, and fixed and fresh
arena reports are in
`polyfish-rs/diagnostics/portfolio_selfcredit11_20261208/`.

#### Fixed Greedy strength check

The retained focused portfolio checkpoint and plain
Strategist played the same deterministic world-pilot
Greedy on the persistent `tests/fixtures/eval_seeds.json`
panel. Each of the 100 map and tribe entries was played
in both seats on 11×11 Drylands, with fog, Domination,
and a 30-turn limit.

The portfolio won 169/200 games (84.5%), with 89 wins in
seat 1 and 80 in seat 2. Strategist won 183/200 (91.5%),
with 91 and 92 wins by seat. Both arms had zero draws.
The map-paired gap was 7.0 percentage points in favor of
Strategist, with a 95% interval of +1.5 to +12.5 points.
Repeating both arms reproduced every game outcome.

The portfolio runner accepts `--opponent greedy` for
these comparisons. Both runs, their repeats, the exact
seed manifest hash, and the checkpoint hash are in
`polyfish-rs/diagnostics/portfolio_greedy_gauge11_20261208/`.

The direct head-to-head used the same checkpoint and
the same 100 seed and tribe entries in both seats.
Plain Strategist won 124/200 (62%). The portfolio won
76/200 (38%), including 47/100 from seat 1 and 29/100
from seat 2. There were zero draws. The portfolio
win rate's map-paired 95% interval was 32.5% to 44.0%.
All 200 outcomes reproduced the earlier focused
checkpoint arena. The document `head_to_head.json`
records the summary alongside the Greedy runs.

#### Planner and actor swaps on the fixed 11×11 panel

The four arms used the retained portfolio checkpoint,
100 fixed seed and tribe entries in both seats, plain
Strategist as opponent, and the same 30-turn limit.
The Strategist proposal arm supplies the existing
prospective portfolio labels at the start of each turn.
The Strategist execution arm runs the whole turn in
Rust. It prioritizes legal actions matching the order's
unit and target, holds completed destinations for
approach and defend orders, uses Strategist's named
technology savings directive, and falls back to
Strategist for the remaining legal decisions. It does
not invoke the learned actor. The deterministic actor
uses its own Strategist instance, so candidate
generation retains its existing state and logic.

The learned planner and actor won 76/200. Substituting
only the Strategist proposer yielded 78/200 (+1.0 points
with a paired 95% interval of -6.0 to +8.5). Substituting
only the Strategist executor yielded 57/200 (-9.5 points
with an interval of -17.5 to -1.5). Using both
Strategist components through the portfolio interface
yielded 93/200.

With the same deterministic executor, exchanging the
learned goals for Strategist goals gained 18.0 points
(paired interval +10.0 to +26.0). Both arms completed
about 97% of goals that required action. With
Strategist goals, substituting the deterministic actor
for the learned actor gained 7.5 points (paired interval
+0.5 to +14.5). The actor also has room to improve when
given the stronger goals.

Two repeated arms with the deterministic executor
logged immediate legal capture options. Learned
planning produced 233 such opportunities and
Strategist planning produced 297. The deterministic
actor captured every one of them that turn, including
45 opportunities that the learned planner omitted from
its written orders. Both repeats matched every game
outcome and the aggregate turn metrics. This points
the next comparison toward the plans that create
capture opportunities earlier in the game.

The per-turn traces, exact-action completion counts,
and paired comparisons are in
`polyfish-rs/diagnostics/portfolio_component_swap11_20261208/`.

#### Actor-only training from corrections on learner boards

The original actor played both seats at temperature zero.
An independent Strategist labelled the same pre-action
board and ordered legal list without intervening in play.
One collection used learned goals and Strategist's
conservative preference for near-tied, goal-serving steps.
The other used Strategist goals and the exact bound
executor as its labeler. Each trace preserves the actor's
committed move and records the teacher's legal choice
separately. Forced single-action decisions supply no
imitation labels.

The 96-game guarded collection yielded 31,320 legal-move
labels. The 64-game bound collection yielded 17,834.
The direct actor pass used both sources, ordinary
Strategist rehearsal, targeted on-route research, and
35 observed save-and-buy sequences. Only the four
tensors in the actor head changed. The 320-update
checkpoint had a better combined development result
than the 160-update checkpoint. Each batch used 12
turns with up to three decisions per turn and a
learning rate of 0.00008.

On 32 disjoint labelled games, the 320-update actor
matched 122/1,011 moves serving a technology goal,
compared with 32/1,011 at the start. It chose the
teacher's continuation on 115 of the 465 positions
where the greedy student had ended its turn. It
matched 331/565 correct teacher passes, down from
429/565. A matched pass-balanced arm reserved two
batch rows for nonforced EndTurn examples. It matched
372/565 correct passes, 115/1,011 goal-serving
research moves, and 100/465 continuations. All three
checkpoints matched zero of the recorded banking and
follow-up purchase decisions on the separate
12-sequence saving panel.

On the fixed 100 maps in both seats, with learned
goals, the starting actor won 76/200, the 320-update
actor won 63/200, and the pass-balanced actor won
67/200. The same three arms won 71, 70, and 63 on
another 100 maps played in both seats. Across both
panels, the first update lost 3.5 points relative to
the start (map-paired 95% interval -8.25 to +1.25).
The pass-balanced update lost 4.25 points (interval
-8.75 to 0.0). With Strategist goals, combined wins
were 163/400 at the start, 152/400 for 320 updates,
and 129/400 for pass balancing. The latter difference
was -8.5 points (paired interval -13.0 to -4.0).

Blending 25% or 50% of the pass-balanced actor weight
update into the original yielded 26/64 wins for both
blends on the development panel with learned goals.
The original won 29/64. With Strategist goals the
blends won 17/64 and 20/64 versus 19/64. Keep the
original actor as the strength baseline. The new
labels give specific research and turn-ending
examples, and future actor experiments can compare
the real outcomes of alternative legal decisions.

A repeated collection of two identical games with
actor labels enabled reproduced every one of the
24 factual turns and added 114 correction labels.
The label and training flags, checkpoints, move
audit, and paired arena records are in
`polyfish-rs/diagnostics/portfolio_actor_dagger11_20261208/`.

#### Inputs to the current portfolio actor

The portfolio actor forecasts a turn-end target once
from the selected goals. At each real decision it scores
every Rust-legal move using the board latent, a one-move
forecast, the fixed turn-end target, the outstanding
goals, and the move embedding. The fast transition uses
the current state and action, including local source and
destination features. Goal conditioning enters the
downstream actor score. The older A1 search uses a
different ranking path in which board and economy
readouts give a deterministic goal-progress score.
Its learned value head breaks progress ties between
imagined endpoints.

On the 10,233 held-out labelled moves, the frozen
portfolio actor matched 3,387 teacher choices. Replacing
its turn-end forecast with the start latent changed
116 choices. Removing the fast state delta changed
5,659 choices and cut matches to 2,831. Replacing the
direct goal context with the empty-portfolio context
changed 1,930 choices. Matches on goal-serving moves
fell from 620/2,136 to 304/2,136. Capture matches went
from 163/213 to 204/213 and attack matches from
541/1,065 to 709/1,065.

An exact endpoint probe replayed both nonpass moves
on 5,636 disagreement boards from 32 additional
games. The learner endpoint was checked against its
recorded next observation in every pair. The fast
predictor's global-latent MSE was about 4.7 times
persistence on this panel. Feeding the actor the
exact encoded endpoints made it prefer the teacher
in 1,664/5,636 pairs. Feeding it the unchanged
current state made it prefer the teacher in
1,752/5,636. These are pairwise rescoring tests on
selected disagreements.

On the fixed 200-game Strategist-goal panel the normal
actor won 78 games. Suppressing the fast delta won
17. Suppressing the slow forecast won 80. Masking the
direct goal input won 93, while the completion rate
of issued goals that required action fell from 79.3%
to 38.1%. The same mask won 98/200 versus 85/200 on
the second seed panel. Across both, the paired gain
was +7.0 points (95% interval +2.0 to +12.0). With
learned goals, it won 192/400 versus 147/400, a
paired gain of +11.25 points (interval +6.0 to +16.5).
The arena mask keeps the chosen goals and the forecast
and suppresses the direct context on the actor call.
The results identify how that score trades goal
adherence against other actions as the main target
for the next actor change.

Exact endpoint traces, offline comparisons, and
paired arena reports are in
`polyfish-rs/diagnostics/portfolio_actor_inputs11_20261208/`.

The actor's training loss averaged 2.009 in its first
40 updates and 2.037 in its last 40. The pass-balanced
run averaged 2.015 and 2.019 on the same windows.
Mean legal-action negative log-likelihood on all
10,233 labelled decisions from the two held-out
panels was 2.392 at the start, 2.367 at update 160,
and 2.343 at update 320. The pass-balanced checkpoint
scored 2.351. The main actor's goal-serving research
loss fell from 3.964 to 3.196 and its correct EndTurn
loss rose from 0.752 to 1.003. Pass balancing brought
the latter to 0.925. The breakdown is in
`loss_comparison.json` in the same experiment directory.

### Same-board action audit with direct goal context masked

Replayed the focused checkpoint with its learned planner on the persistent
100 maps and 100 additional maps beginning at seed 96565000. The actor kept
the slow forecast and used the empty direct-goal context. Both seats were
played against plain Strategist with a 30-turn cap on 11×11 Drylands.
The instrumented replays reproduced every seat's result and action count.
The fixed panel won 94/200 in 31.6 seconds and the fresh panel won 98/200
in 32.6 seconds.

A shadow Strategist chose on the learner's observed board and exact legal
list for every learner action. The actor matched 23,267 of 66,805 actions
(34.8%), including 3,114 forced actions. With multiple legal choices it
matched 20,153 of 63,691 (31.6%). The median legal list had 27 entries and
a uniform choice would match 7.8% of the time on these lists. Strategist
was in the actor's top three 53.0% of the time and top five 65.0% of the
time. On disagreements its median rank was sixth and 48.7% were in the
top five. Agreement was 96.0% on captures, 61.3% on attacks, and 16.7%
on movement.

Reservoir sampling selected one disagreement per game. Each pair copied
the same engine state and Strategist memory, applied one competing legal
action, and ran plain Strategist on both seats through the normal ending
or turn cap. The actor's action produced the better win/draw/loss result
in 12 pairs, Strategist's in 13, and 375 had the same result. Weighting
each sampled pair by its game's number of disagreements, an estimated
37.0% of all learner actions either matched Strategist or strictly improved
the continuation result (map-paired 95% interval 35.5–38.6%). Where
Strategist improved the result, the teacher action's median actor rank
was fourth and nine of 13 were in the top five. These ranks compare the
two actions under fixed continuation.

Scoring each predicted single-move latent with the existing turn-value head
put Strategist first 6.3% of the time and at median rank 13. It ordered
12 of the 25 differing-outcome pairs correctly. The head's outcome labels
are attached to end-of-turn and post-reply states. This was zero-shot
rescoring of fast successor latents on the same recorded legal lists.

Run the probe with `scripts/run_portfolio_pilot.py --mode arena --actor-ablation goals --audit-actor`.
Reports and the aggregated ranks are stored in
`polyfish-rs/diagnostics/portfolio_actor_ranks11_20261209/`.

#### Matched goal inputs for the learned and deterministic actors

The preceding audit compared the masked learner to autonomous Strategist.
This replay kept the learner's direct goal context enabled and used the
same portfolio bindings, outstanding flags, and observed legal list for
the shadow Strategist. The shadow used the portfolio executor employed
in the actor-swap arena. The learned path also used its turn-end forecast.

On the persistent 100 maps in both seats, the Strategist-planner replay
reproduced 78 wins and all individual action counts in 30.4 seconds.
The actors agreed on 11,465/31,282 actions (36.7%) and 10,013/29,830
nonforced actions (33.6%). Among the 17,379 nonforced decisions with
outstanding orders, a move explicitly served an order for the learner
4,475 times (25.7%) and for Strategist 11,600 times (66.7%).

The learned-planner replay reproduced 76 wins and all individual action
counts in 31.4 seconds. The actors agreed on 10,217/33,002 actions (31.0%)
and 8,760/31,545 nonforced actions (27.8%). Among 21,746 nonforced
decisions with outstanding orders, 3,689 learner actions (17.0%) and
13,623 Strategist actions (62.6%) explicitly served an order. These
per-move counts use the same order/action matcher in both arms. Whole-turn
goal completion is recorded in the actor-swap arena.

The sampled continuations still used identical plain Strategist
policies after the contrasting first action. With Strategist goals,
the learner's choice did better in 10 of 200 sampled disagreements,
the deterministic choice in one, and 189 had the same game result.
With learned goals the counts were 5, 9, and 186. These probe how much
that first move mattered under the shared continuation.

Run the matched probe with
`scripts/run_portfolio_pilot.py --mode arena --audit-actor bound`.
The original Strategist-planner source is selected with `--teacher-goals`.
Reports are in `polyfish-rs/diagnostics/portfolio_actor_bound11_20261209/`.

### Goal-free actor imitation and exact-move ranking

The goal-free mode skips proposal and forecasting, gives the actor an
empty order context, and supplies the current board encoding in the
target slot. The fast predictor still estimates each legal action's
successor. Checkpoint metadata routes both trained stages through this
mode. Verification found changes in exactly the four actor tensors.

The imitation collector used the original goal-free version of
`focused.pt` at temperature 0.35. Autonomous Strategist chose on the
same observed boards and legal lists. The 128 games took 33.8 seconds
and yielded 39,923 nonforced labels. The actor fit cross-entropy over
the legal list for 960 updates at batch 32 and learning rate 0.00008.
On 6,991 decisions from 25 held-out maps, NLL went from 2.20149 to
2.16025 and top-one teacher agreement went from 35.5% to 36.4%.
The run selected update 960 on validation. The fixed 100 maps in both
seats gave 95/200 wins before imitation and 109/200 after (+7.0 points,
paired 95% interval +1.0 to +13.0).

For exact forks, a seeded draw sampled roughly one in 20 nonforced
decisions from the imitation checkpoint at temperature 0.3. Up to four
distinct encoded legal actions included the learner's choice,
Strategist's choice, and uniform alternatives. Each branch committed
one move and then ran autonomous Strategist in both seats from identical
engine and Strategist states to the normal result. Four matched smoke
games reproduced every factual record and added 598 sampled positions
with 2,316 alternative outcomes.

The 128-game ranking corpus took 76.9 seconds and yielded 1,765 roots
with 6,806 exact continuations. Different win/draw/loss results occurred
at 323 roots. We used 253 decisive roots to train and 70 to select
checkpoints. The fit averaged `softplus(logit_loser - logit_winner)`
over ordered pairs within a root and added 0.25 times imitation NLL
on separate rehearsal batches. Ranking used 320 updates at batch 16
and learning rate 0.00004. Checkpoint selection first minimized
validation regret and then pairwise loss. At update 320 validation
pairwise loss fell from 1.855 to 0.892, and validation pair accuracy
went from 54.4% to 55.8%. Separate rehearsal validation NLL rose from
2.160 to 2.497.

The untouched fork test used 32 other games, 705 roots, and 2,745 exact
continuations. On its 119 decisive roots, pair accuracy went from
49.0% to 48.0% and mean regret on the -1/0/+1 outcome scale went from
1.059 to 1.076. Test pairwise NLL fell from 1.540 to 0.801. A separate
calibration control selected a 16× logit temperature on the validation
roots and reduced untouched imitation logits' test NLL to 0.689 with
identical action ranks. The ranking checkpoint's mean absolute
pair margin shrank from 3.116 to 0.901. The arena fell to 86/200
wins, a change of -11.5 points relative to imitation (paired 95%
interval -18.5 to -4.5). The imitation checkpoint is the stronger
goal-free actor from this pilot.

The diagnostic checkpoint at update 40 retained imitation validation NLL
of 2.158. It won 105/200, two points below imitation (paired 95%
interval -7.5 to +3.5). Untouched pair accuracy was 49.4% and regret
was 1.042. This tested the early update after the primary comparison.
The existing conditioned actor reproduced four fixed arena games,
including their action and order counts. All 40 active Rust pilot tests,
eight graph-loss tests and three portfolio-credit tests passed.

Use `run_portfolio_pilot.py --goal-free-actor --label-actor plain` for the
initial collection and add `--actor-fork-rate 20` for the ranking data.
Train with `scripts/train_portfolio_goal_free.py` and use its `--rank`
and `--rehearsal` flags for the second fit. The logs, compressed shards,
and checkpoints are in `polyfish-rs/diagnostics/portfolio_goal_free11_20261209/`.

### Goal-adherence label sources

Replayed 249 sampled turn starts from the first 64 archived goal-free
imitation games, preserving their original seeds and tribe assignments.
The loader checked packed start observations and the ordered legal
lists along the recorded games. The experiment issued small Strategist
portfolios and added an attack order for a nearby visible enemy city
when compatible. The grader used exact city ownership or occupancy,
frontier reveals, movement distance, and technology funding. The
explicit attack order was used in the replay panel. The fixed arena
used the existing Strategist portfolio catalog.

All three fits started with the same goal-free 109/200 checkpoint and
trained a zero-initialized action-logit correction for 80 updates.
The backbone and base actor were frozen. The objective assigns summed
probability to favorable actions within the judged subset and
penalizes the squared correction. Unjudged moves are outside the
ranking loss. The final arena and turn evaluations used the base actor
when the outstanding goal set was empty.

- One-move engine progress produced labels at 236 roots, including
  186 training roots and 50 validation roots. The complete collection
  took 1.41 seconds. Validation preference loss fell from 2.519 to
  1.472 and top preference rose from 38.0% to 54.0%.
- Bounded Rust turn search considered 1,848 first actions with up to
  two explicit second actions and a shared goal-aware Strategist
  finish. It produced labels at 226 roots, including 179 training
  roots and 47 validation roots. The complete collection took 1.90
  seconds. Validation loss fell from 0.384 to 0.317 and top preference
  rose from 76.6% to 78.7%.
- Astra reviewed 30 training cards in roughly 90 seconds and proposed
  26 legal edits. Rust verified one improvement against the same
  Strategist finish after the factual choice. On that root, the edit
  completed three orders versus two for the factual first action.
  Search also completed three with a higher secondary progress grade.
  The single accepted root fit to loss 0.171 from 4.111. It supplied
  no independent review validation examples.

On 122 untouched starts from 32 maps, 232 goals required action.
The base actor completed 118. Progress, search, and review completed
118, 123, and 142. Goal-bound Strategist completed 173. Search's
gain was 2.2 points with a map-paired 95% interval of +0.5 to +3.9.
The review fit raised exploration from 88/134 to 119/134 while
capture fell from 13/13 to 5/13 and attack fell from 6/56 to 2/56.
A same-root, one-label search control completed 124. Removing goal
features from the review fit in a diagnostic run yielded 98.
Both diagnostics used the initial ungated executor.

On the fixed 100 arena maps in both seats, progress, search, and
review won 32, 115, and 8 of 200 games. Search improved by three
points versus the 109-win base, with a paired interval of -3.0
to +9.5. Before switching off the extra scores for empty goal sets,
the same heads won 31, 113, and 4. A zero-correction arena reproduced
every baseline result, action count, and ending turn. On the common
104 exact-search ranking test roots, baseline and the three fits
scored 82.7%, 86.5%, 84.6%, and 90.4% on the top comparison. These
first-action scores show little about match strength in this pilot.

Reproduce with `scripts/run_portfolio_adherence.py`. The archived
label sources, review proposals, loss curves as JSON, checkpoints, and
paired report are in
`polyfish-rs/diagnostics/portfolio_adherence_20261209/`.
The 40 active Rust pilot tests and three portfolio credit tests passed.

#### Search labels later in the turn

The replay now samples the first, middle, and last nonforced decisions
on each archived turn. It retains the original turn-start goal portfolio
and grading reference, verifies the observation at each sampled ply,
and forks the current board with its exact remaining legal moves.
Each alternative is graded at the end of the same turn. Completed
orders are masked in the actor inputs using the same logic as replay
inference. The change reproduced all 249 original first-action boards,
orders, legal lists, factual outcomes, and search labels exactly.

On the same 64 source maps, collection took 3.73 seconds and produced
733 decision roots. Of the 412 roots with usable preference labels,
222 were first actions, 131 middle actions, and 59 late actions.
The first-only and mixed fits used one sample per turn from the
same 104 training turns, with 32 validation turns apiece and 80
updates. The mixed training sample contained 35 first, 51 middle,
and 18 late decisions. The all-positions arm used the same update
budget and 322 training decision roots on those source maps, including
177 first, 100 middle, and 45 late.

On the separate 32-map panel, all three arms preferred a verified
action on 86/102 first-decision comparisons. The first-only arm
preferred one on 10/27 late comparisons, and both arms trained on
later decisions did so on 14/27. On 15 late decisions where EndTurn
gave up a reachable goal, the learned choice was EndTurn six times
after first-only training and twice in each of the other arms.

The first-only fit completed 121/232 goals from whole-turn starts,
versus 126/232 for each of the two later-position fits. The map-paired
gain was +2.2 points with a 95% interval of 0.0 to +4.3. Research
completion rose from 3/19 to 9/19 for the matched mixed arm and to
10/19 using all examples. The count of initially defended cities
that lost their garrison increased from three to seven. Starting
from the archived middle positions, completion also rose from
27/142 to 32/142. From the late positions it rose from 3/123 to
7/123. These suffix counts score only goals that still needed action
at the branching board.

On the fixed 100 arena maps in both seats, the matched first-only
fit won 110/200, the mixed fit 103/200, and all positions 99/200.
The mixed change versus matched first-only was -3.5 points with a
paired 95% interval of -10.5 to +3.5. The previous prefix search
checkpoint remained strongest at 115/200. The new fits establish
better late goal follow-through on the saved panel. They did not
raise arena strength in this experiment. The arena retained the
existing goal catalog and the saved-turn panel included Attack.

Collect with `run_portfolio_adherence.py labels --method search
--position all`, fit with `--sample matched-first` and
`--sample matched-mixed`, and use `rank-test` for the common
preference panel. Results and checkpoints are in
`polyfish-rs/diagnostics/portfolio_adherence_late_20261209/`.
All 40 active Rust pilot tests and three portfolio credit tests passed.

#### Goal feasibility, longer actor fits, and learner corrections

Reused the same 122 turn starts on 32 held-out maps, 232 orders that
required action, and 26 defenses that were already held. The original
completion score is retained. The corrected report uses the assigned
unit and destination terrain to grade exploration from the actual
reveal radius. Nine of the 134 exploration orders targeted fog in that
radius with every tile in the old one-tile radius already visible.
For example, the move from tile 15 toward tile 26 on seed 96572416,
turn 7, seat 1 reveals relevant fog outside the old grading radius.

Attack completion still requires occupation or ownership of the city.
The audit additionally credits damage to the defender or reduced
estimated distance to weapon range as progress. It also checks progress
toward positioning and research funding and reports held defenses
separately. Reduced distance is a geometric measure. Whether an attack
is tactically sound requires a separate check after the opponent replies.

The Rust witness audit tried every legal first move with a goal-aware
Strategist finish, plus continuations focused on individual orders.
Across 5,072 exact continuations it found jointly achievable turn
endings preserving the existing garrisons and completing 175 original
orders or 184 under the corrected checks. It found joint outcomes that
completed or advanced 230. Of the 56 Attack orders, eight had completion
witnesses and 47 others had progress witnesses. Seed 96572427, turn 8,
seat 2, had no such witness for its Attack from tile 45 toward city 24.
On seed 96572409, turn 8, seat 2, all four orders could advance or
complete separately, and the best sampled continuation did so for three
together. Every pair of individually witnessed completions on the same
turn had a compatible witness. These counts establish what the sampled
lines accomplished. The bounded suffix leaves other lines open.

The 80-, 320-, and 960-update fits kept the same frozen base and 322
training positions. Preference loss on 90 residual-validation examples
fell from 0.494 to 0.315 to 0.239. The 320-update fit gained 36 original
completions over 80 updates, or +15.5 points with a map-paired 95%
interval of +11.2 to +19.8. The 960-update fit gained another eight
original completions while losing 16 arena wins relative to 320 updates
(-8.0 points, paired 95% interval -13.5 to -2.5). Its corrected capture,
approach, and newly staffed defense counts matched Strategist. The
remaining corrected completion gap was two exploration orders and two
research orders. It also gave up five already-held defenses.

| Executor | Original completed / 232 | Corrected completed / 232 | Additional progress | Garrison held / 26 | Arena wins / 200 |
|---|---:|---:|---:|---:|---:|
| Goal-bound Strategist | 173 | 182 | 43 | 26 | |
| Goal-free learned actor | 118 | 121 | 38 | 23 | 109 |
| Prior first-move search fit | 123 | 126 | 39 | 22 | 115 |
| Prior 80 updates | 126 | 129 | 39 | 19 | 99 |
| 320 updates | 162 | 166 | 41 | 21 | 112 |
| 320 + 160 anchored updates | 168 | 177 | 40 | 19 | 98 |
| 960 updates | 170 | 178 | 44 | 21 | 96 |
| Dense original labels, 320 updates | 161 | 165 | 42 | 17 | 105 |
| Dense corrected labels, 320 updates | 152 | 155 | 42 | 17 | 107 |
| Dense corrected labels, 640 updates | 167 | 173 | 40 | 16 | 100 |
| Learner feedback and rehearsal | 169 | 178 | 39 | 18 | 96 |
| Focused defense and rehearsal | 165 | 171 | 33 | 26 | 94 |
| 960 updates, correction confined to related moves | 168 | 176 | 43 | 20 | 104 |
| Focused defense, correction confined to related moves | 170 | 176 | 35 | 25 | 94 |

The dense arms replayed every decision on 128 archive maps. Of 3,786
roots, 2,210 were usable under both graders, with 1,746 for training and
464 for validation. Corrected branch labels prioritize keeping a held
defense, then new completions, then additional progress. The shortlists
explicitly include actions that vacate an ordered defense, attacks at
the ordered city, and relevant research. The matched 320-update arms
showed no improvement in adherence from switching labels alone.

To collect feedback on boards the learner visits, ran the 320-update
dense corrected actor on 497 archive turns and evaluated 3,487 decisions
in Rust. It chose a demonstrably worse continuation at 379 decisions.
The follow-up fit used 289 training corrections and 289 training
rehearsal examples, with 180 validation examples. At the same update
budget as another pass on the corrected archive labels, learner
feedback added two original and five corrected completions. Arena wins
were 96 versus 100.

The defense audit found that the old grader compared leaving the
garrison on seven of the 26 first decisions and labelled none of those
moves negative. All seven defenses the 80-update actor gave up were
omitted from those first-decision comparisons. Starting at the
320-update checkpoint, trained 160 more updates at 0.0004 with an
anchor to the starting correction. Used 126 exact defense comparisons
plus 126 regular examples, with five validation examples of each.
This fit held all 26 garrisons on the disjoint replay panel. It won 94
arena games. Restricting the correction to actions tied to outstanding
orders and EndTurn raised the 960-update arm from 96 to 104 wins, with a
paired interval of -1.5 to +9.5 points, and left the defense fit at 94.

The 320-update arm had the strongest arena result among the new fits
and closed much of the adherence gap. Its +1.5-point change versus the
goal-free actor has a paired interval of -5.0 to +7.5. The 960-update
arm came closest to Strategist on the full turn panel. A better actor
target should separate order progress from the tactical quality of
achieving it, using a common opponent response before ranking closely
matched branches. The arena uses the existing Strategist order catalog.
The saved-turn panel additionally includes Attack. Use independent maps
for any subsequent checkpoint selection and final evaluation.

Reproduce with `scripts/run_portfolio_adherence.py`. Use `witnesses`
for the feasibility audit, `labels --method intent --position every`
for amended labels, and `correct` for learner-visited comparisons.
Reports, witnesses, checkpoints, and map-paired comparisons are in
`polyfish-rs/diagnostics/portfolio_adherence_intent_20261209/`.
The Rust pilot tests passed with 41 active tests and 10 ignored local
Metal cases. The three Python portfolio credit tests passed.

#### Same-turn achievable orders and action adherence

Advanced the 320-update actor as the base for follow-up pilot fits.
`polyfish-rs/diagnostics/portfolio_goal_contract_20261209/active_actor.json`
pins its frozen model, learned correction, hashes, and 112/200 arena
reference. All fits here start from that actor or its descendants.

The saved-turn harness now grades legal action and game outcome
separately. An Attack is fulfilled by a legal attack on the target or
occupation or ownership of the city at EndTurn. A nonlethal attack earns
credit. Moving closer by itself earns no attack credit. For Defend, an actual counterattack on a besieger
or a garrison at EndTurn can fulfill the order. The report distinguishes
intervening from deliberately keeping an existing garrison. City
ownership, occupation, and security after one fixed Strategist reply are
separate measures. The terminal board is used if there is no reply.
Research still requires purchasing the named technology for fulfillment.
Buying a prerequisite or reducing the funding gap can earn partial credit.

The feasibility pass tries all legal first moves, direct attack follow-ups,
and focused order continuations. It picks the largest subset witnessed
in one legal turn while preserving already-held defenses, using original
order priority to break ties. This is an offline exact-engine audit.
Decisions in each rollout use player observations and filtered legal
lists. The initial selection of witnessed orders is hindsight information
and stays outside the live arena policy. Unverified orders and orders
without a common sampled continuation get separate statuses. Neither
status proves impossibility. They were excluded from actor supervision.

On the original 122 turn starts, 31 of 56 outstanding Attack orders
had a joint witness. Twenty-four had no individual witness and one
was dropped for lack of a compatible joint witness. The new denominator
is 233, including 26 deliberate garrison holds and excluding those 25
attacks. Five attacks were already fulfilled at the start. In the 48-map
confirmation panel, 370 orders were eligible on 189 turns. It included
59 Attack orders, and 43 orders were deferred. These boards were collected
from fresh Strategist games after training the fits.

| Executor | Witnessed orders followed, original | Witnessed orders followed, fresh | Arena wins / 200 |
|---|---:|---:|---:|
| Goal-bound Strategist | 225/233 | 356/370 | |
| Goal-free actor | 160/233 | 275/370 | 109 |
| Advanced 320-update checkpoint | 206/233 | 332/370 | 112 |
| Action labels, 160 added updates | 211/233 | | 102 |
| Action labels, 480 added updates | 216/233 | 344/370 | 105 |
| Matched new labels, 160 updates | 213/233 | 338/370 | 107 |
| Matched old labels, 160 updates | 214/233 | 340/370 | 107 |
| Learner feedback, 160 more updates | 224/233 | 353/370 | 82 |
| Rehearsal control, 160 more updates | 214/233 | 341/370 | 97 |

The full action corpus sampled 3,786 decisions on 128 archive maps,
with 2,247 usable comparisons. It ranks preservation of existing
defenses first, then fulfillment, then the degree of completion. Replay
labels were checked against factual execution and equivalent reruns
reproduced every model input, legal list, and preference label. The
matched old-vs-new label arms share the same 2,126 decisions, identical
goal masks, and the same fit and evaluation budget. Their results did
not establish an advantage from the new loss targets by themselves.

The feedback arm started from the 480-update fit and collected corrections
on 497 archive turns under its own policy. It made 218 choices for which
an exact continuation witnessed a better grade. The fit used 150 such
training decisions plus 150 archived examples, with 136 validation
decisions. Its matched-size control used archived decisions exclusively.
The extra feedback improved on the advanced checkpoint by 7.7 points on
the saved panel and 5.7 points on fresh maps. The map-paired 95% intervals
were +3.9 to +12.0 and +3.3 to +8.3. It lost 15.0 points in arena against
the advanced checkpoint, with an interval of -22.0 to -8.0. Arena used
the fixed 100 seeds in both seats and the existing goal catalog, so the
saved-turn Attack probe was not issued there.

On saved turns, the feedback actor attacked or occupied 29/31 witnessed
enemy cities, versus 24/31 for the advanced checkpoint. Both occupied
six at EndTurn. Five remained occupied after the reply for the feedback
actor and four for the reference. The feedback actor fulfilled 28/30 defense orders,
up from 25/30, with 24/26 existing garrisons held. All 30 ordered cities
were secure after Strategist's reply for both policies on these saved
turns, so this panel cannot separate them on that outcome. That makes
winning and achievable action adherence separate acceptance criteria.
Keep the 320-update checkpoint as the active pilot parent. No follow-up
fit demonstrated improved arena strength.

The Rust pilot tests passed with 42 active tests and 10 ignored local
Metal cases. The three Python portfolio credit tests passed. Reproduce
with `run_portfolio_adherence.py labels --method contract --position every`
and `evaluate --goal-contract`. The run reports and paired tables are in
`polyfish-rs/diagnostics/portfolio_goal_contract_20261209/`.

#### Actor-only arena with the same Strategist planner

For every actor, the identical Strategist portfolio planner selects
orders from the current observed turn start. The 320-update actor,
the learner-feedback actor, and the bound Rust Strategist executor
receive that planner's orders and the same legal-action interface.
The planner and executor have separate state. Once play diverges,
later orders can differ because the boards differ. A separate
saved-position panel measures behavior on identical boards and orders.

Each arm used the fixed 100 map and tribe entries in both seats, on
11×11 Drylands with fog and the same 30-turn setting. Ran both common
opponents and a head-to-head where the opposing planner and actor were
Strategist's portfolio planner and bound executor. The mirror check
reproduced the exact absolute-seat result from both orientations for
all 100 maps. The common plain-Strategist runs reproduced every prior
learned outcome and aggregate turn stat.

| Evaluated actor with Strategist orders | Wins vs Greedy / 200 | Wins vs plain Strategist / 200 | Wins directly vs goal-bound Strategist / 200 |
|---|---:|---:|---:|
| Bound Strategist executor | 182 | 93 | 100 |
| Learned 320-update checkpoint | 187 | 112 | 109 |
| Learned feedback checkpoint | 185 | 82 | 99 |

There were zero draws. Against Greedy the learned arms were +2.5 and
+1.5 points relative to the code executor, with map-paired 95% intervals
of -2.0 to +7.0 and -3.5 to +6.5. Against plain Strategist the differences
were +9.5 points (+2.0 to +17.0) and -5.5 points (-12.0 to +1.5).
Head-to-head, the learned results were 54.5% and 49.5%. The paired
intervals around the 50% mirror were -1.5 to +10.5 and -7.0 to +6.0
points. The feedback checkpoint came much closer to parity in the
head-to-head than against plain Strategist.

In the empty-order controls the code executor won 183 against Greedy
and 100 against plain Strategist. The shared learned base actor won
179 and 109. The planner's orders do not consistently help or hurt
across executors and opponents. Removing orders from the learned arms
disables their goal-conditioned corrections and recovers the same
base policy. In the plain-Strategist matchup, feedback with orders lost
13.5 points against that base (paired interval -21.5 to -5.5).

The live capture metric points to an execution regression. Against
plain Strategist, the 320-update actor completed 364/364 issued Capture
orders, feedback completed 344/401, and code completed 297/297. In the
head-to-head those rates were 359/359, 339/383, and 309/309 in the
code mirror. The live audit compared the learned and code action at
each learned decision using the exact same observation, outstanding
orders, and legal list. Where the code actor chose a capture serving
an outstanding order, the 320-update actor immediately agreed on
274/281 decisions and feedback on 266/339. The original turn
adherence panel had only 13 Capture orders requiring action and also
included an experimental Attack order absent from the live catalog.
All 57 misses against plain Strategist had a legal Capture available.
In each case the final decision with Capture available was a Recover
by the unit on the village. Recover spends the unit's remaining action
eligibility. For example, seed 844033336 in seat 1 repeats this choice
on tile 90 on turns 8–11. The archived action-label corpus includes
20 decisions with both the ordered Capture and same-unit Recover
legal. The branch shortlist left Recover unjudged in all 20.

A diagnostic replaced a chosen Recover with Capture only when both
moves were legal for the unit on an ordered village. The planner and
checkpoint were unchanged. It restored completion to 358/358 issued
Capture orders against plain Strategist, 451/451 against Greedy, and
348/348 head-to-head. Win counts changed from 82 to 85, 185 to 186,
and 99 to 99. The paired change against plain Strategist was +1.5
points (95% interval 0.0 to +3.5). The other two intervals included
zero. This isolates an execution error and shows that fixing it alone
leaves most of the original matchup gap. The intervention was an
arena diagnostic outside the learned policy.

The runner is `scripts/run_portfolio_adherence.py arena`, with
`--code-actor`, `--opponent greedy`, `--goal-bound-opponent`, and
`--without-orders` selecting the respective controls. The paired game
records and single-decision audit are in
`polyfish-rs/diagnostics/portfolio_actor_matched_20261209/`, with
`audit_recover_choice.py` reproducing the intervention. The 42 active
Rust pilot tests and three Python portfolio credit tests passed.

#### Why the active actor misses reachable orders

Replayed the fresh 48-map panel with exact action, legal-list, and
funding traces. The audit saved the single legal continuation used to
certify each turn's selected orders and replayed it again from the same
start. All 370 counted orders were witnessed jointly on their respective
turns. This establishes same-turn feasibility in the archived game.
It does not establish that each goal was strategically advantageous or
that the opponent would let the result stand. Every original actor
score and order outcome reproduced with tracing enabled.

Selecting one best complete turn per root in hindsight among the active
actor, feedback actor, and goal-guided Strategist reached 365/370.
Strategist executed 30 of the active actor's 38 misses, feedback
executed 26, and between them they executed 33. Four Attack orders
and one Approach were missed by all three, even though each has a
verified continuation. This is a whole-turn selection result, with
no action splicing between actors.

| Goal | Followed / eligible | Misses | Trace finding |
|---|---:|---:|---|
| Attack | 46/59 | 13 | Only two actual turns exposed a direct attack or entry on the target. Eleven witnesses used a setup step. In ten of those, the actor used the witness's unit for a different action. |
| Technology | 5/15 | 10 | All ten named techs were legal at the root. Nine became unaffordable after other spending. The remaining one was still affordable at EndTurn. |
| Explore | 205/211 | 6 | All six intended steps were legal at the root. On the final opportunity, the actor stepped elsewhere three times, recovered twice, and attacked once. |
| Defend | 28/34 | 6 | The actor walked a unit off five already-garrisoned cities and routed away from the city requiring a new defender. All six cities were still secure after the fixed reply. |
| Approach | 23/26 | 3 | All three requested steps were legal at the root. The actor reached two targets, then attacked from them and ended the turn off the target. |
| Capture | 25/25 | 0 | All witnessed captures were completed. |

For seed 96574015, turn 17, seat 1, all three actors missed the Attack
order on city 29. The Rust witness moved the unit from tile 51 to 39
and then attacked 29. The active actor instead attacked tile 40 from
51. For seed 96574039, turn 9, seat 1, Archery was legal with 14 stars
and cost 10. The actor built and harvested and ended with zero stars.
The certified line bought Archery and fulfilled the other retained
orders. Most misses consumed a required unit action or the money for
the order before completing it. A few report a meaningful action with
a different endpoint, particularly the two Approach cases.

Reproduce the action and witness logs with `run_portfolio_adherence.py
evaluate --goal-contract --trace-contract` on `fresh_archive`.
The compressed traces, compact miss report, and scoring script are in
`polyfish-rs/diagnostics/portfolio_contract_misses_20261209/`.
The 42 active Rust pilot tests and three Python portfolio credit tests
passed.

#### Training on forks that give up research or an attack

Resumed the advanced 320-update actor. Replayed 2,207 turn starts
from 128 existing and 256 fresh training maps under that actor. The
new collector uses `correct --goal-contract --preserve-reachable`.
It compares the actor's actual choice with exact legal continuations
that deliver an open order. A research comparison requires a legal,
affordable named purchase before the chosen move. It grades the chosen
continuation through EndTurn so that a recovered purchase is excluded.
An attack comparison includes legal direct attacks or city entry and
exact setup steps followed by an attack from the landing tile. It
excludes choices that leave any direct or one-step setup route on the
next decision, and checks whether the chosen suffix fulfills the order.
The positive endpoint must also preserve the other fulfilled orders
and garrisons held by the chosen continuation. This is bounded exact
search and gives no impossibility claim for unexplored attack routes.

Collected 249 usable comparisons, 132 research and 117 attack. After
keeping one comparison per order and separating maps, there were 198
focused training examples on 144 maps and 28 validation examples on
22 fresh maps. The focused set contained 106 tech and 92 attack cases.
Seventy-eight attack cases had a verified step-and-attack alternative.
The matched control used 198 general examples on the same maps.
Both arms used the same 198 rehearsal cases, anchored to the starting
correction, with 320 updates at 0.0002. The focused fit preferred a
verified action on 22/28 validation decisions, versus 9/28 for the
control. The parent selected the negative in these examples by design.
An additional fit used the focused data and the same update count at
0.00005. It preferred the verified action on 16/28 decisions.

| Actor | Original turns / 233 | Fresh turns / 370 | Fresh tech / 15 | Fresh attack / 59 | Fresh capture / 25 |
|---|---:|---:|---:|---:|---:|
| Advanced parent | 206 | 332 | 5 | 46 | 25 |
| Matched general training | 209 | 340 | 7 | 48 | 24 |
| Focused training | 207 | 330 | 13 | 49 | 8 |
| Focused training, smaller updates | 205 | 330 | 8 | 43 | 22 |
| Focused training, reranking limited to tech and attacks | 216 | 345 | 15 | 51 | 25 |

For all 17 missed fresh Capture orders in the unrestricted focused
fit, the exact trace shows a valid Capture at the last opportunity.
The actor stepped the unit off the village 12 times and chose Recover
five times. Its arena loss was therefore accompanied by a clear
regression on decisions outside the focused training labels. The
smaller-update fit also regressed on capture and did not improve attack.

The restricted reranking arm is a diagnostic. It keeps the parent
choice outside the studied cases and whenever an ordered Capture is
available. For tech it compares the incumbent spending choice with
legal research on the ordered route. For attacks it considers direct
attacks and steps toward the target by the unit the parent was about
to use. The trained head chooses among these options. On fresh maps
it improved fulfillment by 13/370 versus the parent (+3.5 points,
map-paired 95% interval +1.4 to +5.6). On the original panel it gained
10/233 (+4.3 points, interval +2.0 to +6.9). This was evaluated after
observing the unrestricted fit's regression on those panels.

| Actor | Wins vs Greedy / 200 | Wins vs plain Strategist / 200 | Wins vs goal-bound Strategist / 200 |
|---|---:|---:|---:|
| Advanced parent | 187 | 112 | 109 |
| Matched general training | 184 | 109 | 109 |
| Focused training | 87 | 24 | 21 |
| Focused training, smaller updates | 161 | 75 | 82 |
| Focused training, reranking limited to tech and attacks | 187 | 100 | 99 |

Every arm used the fixed 100 map entries with both seats, the Strategist
planner, and the same 30-turn setting. The matched code opponent was
the Strategist planner plus its bound actor. The live catalog lacks the
experimental Attack orders, so the restricted arm's live changes were
entirely tech choices. It completed 346/379 tech and 356/356 capture
orders head-to-head, compared with the parent's 204/474 tech and
359/359 capture. The head-to-head difference was -5.0 points (paired
95% interval -10.5 to 0.0). Against plain Strategist it was -6.0 points
(-9.5 to -2.5), while Greedy wins were unchanged. The earlier parent
arenas were matched by seed and seat and used as cached controls. The
parent's saved-turn measures reproduced exactly on both reruns.

Keep the 320-update actor active. The focused comparisons sharply
improve action ranking on the sampled errors. A hard emphasis on
fulfilling the tech order comes with a measured matchup cost, even when
unrelated move ranking is preserved. The run data, exact capture traces,
checkpoints, and paired comparisons are in
`polyfish-rs/diagnostics/portfolio_preserve_reachable_20261209/`.
The 42 active Rust pilot tests and three Python portfolio credit tests
passed.

#### Training the planner on exact portfolio forks

Pinned the restricted actor's base, 320-update reference head, focused
head, and action-selection gate. The experiment adds Attack through an
opt-in Rust protocol. A visible enemy city can receive an order when a
unit can attack or enter it directly, or take an observed legal step
that opens an attack from its landing tile. The strategist uses the
certified first action's score. The five-kind reference retains the
same candidate indices. The actor keeps its original source binding
and reports setup, engagement, entry, and control after the reply.

The 128-root smoke used 673 portfolios on 32 archived maps. Alternate
goals changed actions at 121 roots and changed results at 32. The
best observed exact branch, chosen in hindsight, gained 0.057 mean
outcome over Strategist with Attack. Each branch used the pinned actor
for the selected turn. Exact continuations used Strategist for the
focal player and used Strategist or Greedy for the opponent. Outcome
labels average the two terminal results. Win, draw, and loss map to
1, 0.5, and 0. All cases share the same initial board and legal lists
within a root.

Collected 512 training roots, 128 validation roots, and 128 sealed test
roots on 171, 43, and 43 distinct maps, respectively. Collection took
75.6, 26.3, and 26.8 seconds while other experiment jobs were running.
The three splits contain 2,699, 666, and 683 branches. Terminal values
differed at 142 training roots, so the planned expansion was unnecessary.
Sixty-one training maps were reused from the actor's training archive.
Validation, test, and arena maps are disjoint from the actor's training
and from the planner's development splits wherever applicable.

Fit the direct, imitation, and exact reply critics for the same
320-update budget using a frozen board encoder. The training batch held
32 roots. Validation selected updates 160, 280, and 320, respectively.
The direct ranker used only the observed root and typed portfolio. The
exact critic read the frozen strategic encoding of the actual Strategist
reply and trained on the same mean two-opponent outcome target.

| Planner or critic | Validation regret | Sealed-test regret |
|---|---:|---:|
| Strategist, five kinds | 0.0898 | 0.0781 |
| Strategist with Attack | 0.0859 | 0.0820 |
| Imitation | 0.0781 | 0.0781 |
| Direct outcome ranker | 0.0625 | 0.0625 |
| Direct outcome ranker, Attack masked | 0.0664 | 0.0664 |
| Exact reply critic | 0.0664 | 0.0625 |

The sealed-test difference for the direct ranker against expanded
Strategist was -0.0195 with a map-paired 95% interval of -0.0516 to
+0.0155. It missed the retention gate. Validation did not show an
advantage for the exact critic over direct scoring, so the slow
predictor was not fit. On 40 matched Attack comparisons in the sealed
split, adding the order improved the mean continuation result once,
worsened it twice, and tied 37 times. The Attack branch engaged on 37
of those cases and retained an occupation after Strategist's reply in
three. None owned the targeted city after that reply.

| Planner with the pinned restricted actor | Wins vs Greedy / 200 | Wins vs plain Strategist / 200 |
|---|---:|---:|
| Strategist, five kinds | 187 | 100 |
| Strategist with Attack | 187 | 106 |
| Learned with Attack | 185 | 106 |
| Learned, Attack masked | 182 | 105 |

All 400 five-kind games reproduced the historical results and turn
metrics exactly. In the common Strategist matchup, adding Attack to
Strategist planning gained 3.0 points with a paired interval of -2.0
to +7.5. Learned versus expanded Strategist was 0.0 points with a
paired interval of -7.0 to +7.0. Against Greedy the same learned ranker
was -1.0 points with an interval of -5.5 to +3.5. These comparisons use
all 100 fixed seeds in both seats and all arms had zero draws.

With the restricted actor on both sides, the learned planner won
107/200 against Strategist with Attack. The win rate was 53.5%, with
a map-paired 95% interval of 48.0% to 59.0%. With the 320-update actor
on both sides, the learned planner won 94/200 against the same planner
control (47.0%, interval 41.5% to 52.5%). Strategist with Attack won
106/200 against the five-kind Strategist planner using the 320-update
actor on both sides (53.0%, interval 50.0% to 56.0%). The common-opponent
arms passed the five-point guardrail. The paired comparisons did not
establish a strength gain, and live defaults stay pinned.

The compressed forks, frozen actor checkpoint identities, ranker
checkpoints, split manifests, and paired comparisons are in
`polyfish-rs/diagnostics/portfolio_planner_20261209/`. Use
`scripts/run_portfolio_planner.py` to collect forks and run arenas and
`scripts/train_portfolio_ranker.py` for the matched fits. All 43 active
Rust pilot tests and three Python portfolio credit tests passed. Ten
local Metal checks were ignored. The mirror arena ran each explicit
seat once per map and recorded identical actor action counts by role.

#### Promoted six-goal agent against full Strategist

Advanced the direct portfolio ranker and the restricted actor as the
portfolio pilot defaults. `polyfish-rs/portfolio_active.json` pins the
four unchanged checkpoint files by SHA-256. The files are kept in the
ignored `polyfish-rs/checkpoints/portfolio_20261209/` directory, separate
from the experiment archives. Attack is a standard goal for both agents.
The live portfolio slate uses the same add, drop, swap, and sampling
rules across order types. The earlier matched Attack slate is available
through the arena's catalog ablation option. The old five-kind runners
request their original catalog for reproducibility.

Played the full Learned planner and restricted actor against the full
Strategist planner and deterministic goal-bound actor on the fixed 100
maps in both seats, with a 30-turn cap. Learned won 105 of 200 games
(52.5%, paired map 95% interval 47.0% to 58.0%). It won 58 games as
seat 1 and 47 as seat 2. Learned won 100 games by elimination and five
on score. Strategist won 90 by elimination and five on score. Learned
swept 19 maps, split 67, and lost both seats on 14. The engine reported
33,852 learned actions and 28,367 goal-bound Strategist actions, and
the turn planners assigned 1,459 and 928 Attack orders, respectively.

| Metric | Learned | Strategist |
|---|---:|---:|
| Mean first neutral village turn | 4.70 | 5.52 |
| Games with a neutral village capture | 170 | 153 |
| Neutral villages captured per game | 1.72 | 1.32 |
| Cities lost to opponent per game | 1.55 | 1.48 |
| Enemy cities taken per game | 1.48 | 1.55 |
| Pooled kills per casualty | 0.74 | 1.31 |
| Army value lost per game, stars | 44.03 | 34.77 |
| Army value produced per game, stars | 75.36 | 60.07 |
| Unique unit types produced per game | 2.82 | 3.80 |
| Mean final score in wins | 4,967.5 | 5,891.1 |
| Mean first Giant turn | 14.39 | 11.52 |
| Games with a Giant produced | 96 | 136 |
| Giants produced per game | 0.92 | 1.79 |

First-event means are conditional on the event occurring. Production
uses the nominal value of units created by recruiting, ruins, and
SuperUnit rewards, including free units and excluding starting units.
Army loss uses the existing per-move reduction in nominal army value,
excluding removal of survivors at elimination. City transfers include
capital captures. The sample shows stronger neutral expansion by
Learned and stronger unit trades and Giant production by Strategist.

The repeat from the promoted checkpoint bundle reproduced all 200
per-game results, action counts, and gameplay statistics exactly. The
per-game output is `polyfish-rs/diagnostics/portfolio_promoted_20261209/promoted_arena.json`.
Reproduce with
`scripts/run_portfolio_planner.py arena --output <report.json>` in the
pilot training environment. The Rust suite passed 43 active tests with
10 ignored Metal probes. The Attack regression test verifies the native
actor can follow a setup step with an attack. The CLI contract and
three Python portfolio credit tests passed.

#### Might rules and capital-aware planner training

The December 9 replay used Domination, in which a player can continue
after losing their capital if they own another city. The portfolio pilot
now defaults to 1v1 Might. Its outcome labels use the engine's capital
winner ahead of score and surviving cities. Score remains diagnostic,
and the 30-turn training cutoff supplies a neutral outcome. New archives
record the rules and turn cap. Old archives default to Domination, and
the Might collector rejects archives recorded under another rule. A
visible, legally capturable enemy capital can also be offered as a
Capture order.

The Might replay of seed 1515078127 ends on turn 7 with Kickoo's
capture of the Xin-Xi capital. It contains 80 commands. The original
Domination replay goes to turn 25 and remains playable. Both replays
passed exact Rust reconstruction. A regression test gives the player
who loses their capital another city and a large score lead, then verifies
that the opponent still wins immediately. The same capture under
Domination leaves the game in progress. All 44 active pilot tests and
three Python portfolio credit tests passed.

The fresh data uses the live six-kind slate. With the actor and board
encoder frozen, collected 512 training, 128 validation, and 128 test
turn starts on disjoint maps. They contain 3,698, 918, and 917 branches,
respectively, with two exact continuations per branch. Of the 7,396
training continuations, 6,872 ended on a capital capture and 524 reached
the turn cap. Portfolio choice changed the outcome at 246 training roots.

The direct ranker was warm-started from the promoted checkpoint and
updated for 240 steps with learning rate 0.0001 and batches of 32 turn
starts. Validation selected update 40. The imitation and exact-reply
controls shared the update budget. Exact replies lowered validation
regret by 0.033 against the direct ranker, so the existing gate also
ran the slow predictor fit. The slow checkpoint was selected at update
200.

| Planner or critic | Validation regret | Sealed-test regret |
|---|---:|---:|
| Strategist | 0.0938 | 0.1328 |
| Original direct ranker | 0.0859 | 0.1504 |
| Might direct ranker | 0.0898 | 0.1465 |
| Imitation | 0.0879 | 0.1465 |
| Exact reply critic | 0.0566 | 0.1016 |
| Learned reply predictor and critic | 0.0801 | 0.1445 |

The Might direct ranker improved sealed-test regret by 0.0039 versus the
original direct ranker (paired 95% interval -0.0098 to 0). The exact
reply critic found useful information in real replies. Most of that gain
did not survive learned prediction.

The general test sample had no branches that differed on whether the
capital fell by the next reply. Added 320 training, 112 validation, and
112 test roots selected from the observed board for units occupying or
adjacent to either capital. The combined fit had 832 training roots and
305 with distinct outcomes. On the combined test, direct regret was
0.1115 versus the original ranker's 0.1156 (paired interval for the
difference -0.0099 to 0). The targeted panel offered 16 immediate
capital captures and every measured planner converted all 16. The
choice could avert immediate capital loss on one test root
(`96584810:15:2`). Both learned rankers and Strategist chose losing
portfolios there. The targeted data provides little direct evidence of
improved capital defense.

| Planner against full Strategist under Might | Wins | Turn-cap draws | Losses | Matched score change vs original |
|---|---:|---:|---:|---:|
| Original direct | 105 | 4 | 91 | — |
| Might direct | 110 | 3 | 87 | +2.25 pp [-3.25, +7.50] |
| Might forecast and critic | 105 | 10 | 85 | +1.50 pp [-4.50, +7.50] |
| Might direct with capital-focused data | 108 | 1 | 91 | +0.75 pp [-4.75, +5.75] |

Each arena used the fixed 100 maps in both seats and the same restricted
actor. Score gives half credit to a turn-cap draw. The paired intervals
include zero, so the original weights remain active under the corrected
Might rules. The compressed data, training summaries, and paired
results are under `polyfish-rs/diagnostics/portfolio_might_20261209/`.
The new playable replay is
`polyfish-rs/replays/strategist-vs-learned-might-1515078127.replay.json`.

#### Why Learned left capital 29 open on turn 5

Reproduced all 80 commands from the Might replay of seed 1515078127
with the active checkpoint bundle and the same goal-bound Strategist
opponent. On turn 5, Learned had 11 stars and could see the Warrior at
28 next to its empty capital at 29. The goal catalog contained
`Defend(19,29)`. None of the eight scored portfolios included it, and
the ranker chose the empty portfolio. All eight exact reruns allowed
the siege on the next reply. Adding standalone Defend to the same score
comparison placed it eighth of nine.

Forcing the actual `Defend(19,29)` order moved the retreat from 14th to
sixth among the legal actions. The learned actor still stepped from 19
onto the ruin at 20 and recruited at city 60. Injecting a city-targeted
Defend feature without changing the catalog also allowed the same siege.
The normal Defend order binds an existing unit to a step and carries no
reservation for a later capital recruit.

The ruin approach revealed the lighthouse at tile 10, adding one
population to capital 29. The factual 2-star recruit at 60 came before
6-star Hunting and the 2-star animal harvest at 19. Harvest then raised
capital 29 to level 2 and offered Workshop, but only one star remained.
When we delayed the center recruit, Hunting, harvest, and Workshop
left three stars and both recruit locations were legal. With no goal
the actor still ranked 60 first and 29 second. With the injected
city-targeted order it ranked 29 first at the same board. In a separate
run, masking only the center recruit while the capital was empty led
the actor to select the entire same turn as the manually reconstructed
capital recruitment sequence, including the ruin approach and Workshop.

| Turn-5 sequence | Capital after Strategist's reply | Stars at start of turn 6 | Income at start of turn 6 | Capital captured |
|---|---|---:|---:|---:|
| Factual center recruit | Under siege | 4 | 3 | Turn 7 |
| Move Warrior from 19 back to 29 | Garrisoned | 6 | 5 | Turn 8 |
| Recruit at 29 after Hunting, harvest and Workshop | Garrisoned | 8 | 7 | Turn 8 |

All three lines ended turn 5 with one star. Retreat preserved the
center recruit and postponed the capital level-up because it skipped
the lighthouse discovery. The 29 recruit preserved the ruin approach
and Workshop. The same continuation lost the capital a turn later,
after Strategist won the fight against the garrison.

Exact plans, per-action ranks, and continuations are in
`polyfish-rs/diagnostics/capital29_siege_trace_20261209/`. The alternative
replay at `polyfish-rs/replays/capital29-recruit-defense-1515078127.replay.json`
passed canonical replay parity.

#### Capital 29 garrison counterattack

The recruit-at-29 branch of seed 1515078127 kept the capital garrisoned
through turn 6. The Kickoo Warrior at 39 attacked first, leaving the
Xin-Xi Warrior at 6 HP and itself at 5 HP. Xin-Xi counterattacked from
29 on the same turn, leaving both Warriors at 1 HP. Kickoo killed the
garrison and entered 29 on turn 7. Xin-Xi had no legal action to lift
the siege, and Kickoo captured on turn 8.

The actor had an empty order list and put Attack first and Recover
eighth. Its base action head learns from move labels. The restricted
order correction was inactive here. Terminal Might labels train the
planner but play no part in this move selection. At the same decision,
forcing Recover healed the Warrior to 10 HP for zero stars. Strategist
withdrew the attacker on its turn. The same continuation policies
produced a Xin-Xi win on turn 21. Deferring the attack and holding the
garrison let Xin-Xi choose Recover later in the turn and produced the
same winner and ending turn.

The first experimental check masked garrison attacks that let a visible
opponent occupy a previously safe capital with one attack. The reply
simulator needs a corrected combat assumption for the visible Warrior
on the mountain at 39. The observation strips enemy technology, so the
check infers Climbing from the visible land unit and terrain. Without
that inference the simulator overestimated the garrison's damage and
missed the loss. With it, masking the attack alone redirected the
actor from 29 to 40 and still allowed a siege. The actor lifted that
siege and won on turn 18.

The revised check compares the garrison attack against a legal Recover
using the same observed position and exact Rust combat. It selects
Recover if an immediate visible attack would occupy the capital after
the chosen attack and recovery avoids that reply. The check applies to
one move in two-player Might and runs after actor scoring.

On the recruit-at-29 branch, the check selected Recover and reproduced
the entire turn-21 win from the forced-Recover control. The original
turn-5 recruitment decision is a separate failure. The check requires a
garrison that can recover.

On the fixed 100 maps in both seats against goal-bound Strategist, wins,
draws and losses moved from 105/4/91 to 106/4/90. The check changed six
decisions across five games. One loss became a win, for a paired
game-score difference of +0.5 percentage points with a 95% map bootstrap
interval of 0 to +1.5. Seed 976948301 supplied the flip with Learned in
seat 1. Its turn-7 attack from 84 to 95 became Recover at 84, and a
turn-8 loss became a turn-21 win. Both arena replays and the corrected
seed 1515078127 replay passed Rust replay parity. All 43 world pilot
Rust tests passed.

Enabled the recovery check for the promoted portfolio pilot. Explicit
checkpoint runs can opt in with `--capital-safety`. Use
`--no-capital-safety` to reproduce the promoted baseline. The planner
and actor checkpoints retain their recorded identities. The arena
results only cover direct, visible replies in two-player Might.

Artifacts are in `polyfish-rs/diagnostics/capital_garrison_20261209/`.
Playable replays are `capital29-garrison-recovery-1515078127.replay.json`
and `capital-recovery-976948301-{before,after}.replay.json` in
`polyfish-rs/replays/`.

#### Multi-turn planning horizon audit

The existing portfolio labels follow the frozen actor's first turn with
fixed-policy continuations to a valid ending. The live direct ranker
chooses one portfolio from the current observation. In the archived
`portfolio_might_20261209/test_forks.jsonl.gz` panel, 128 roots contained
662 branches with two continuations each. Relative to each fork's
numbered turn, 55 of 1,324 continuations ended via capital capture by
+1, 218 by +3, 397 by +5, and 767 by +10. Continuing games at those
cutoffs still need an evaluable state or a prediction of eventual
outcome. Changing the horizon of the labels and allowing a persistent
plan to change subsequent orders are separate experiments.

#### Named technology commitments over three and five turns

The exact Rust fork pilot retained a named technology across successive
portfolios. It compared the unmodified promoted planner, a one-turn
saving order, and three- and five-turn commitments to the same target.
The branch horizon was five own turns and replies for every arm. One
or two candidate technologies per root were chosen from a fixed catalog
using observed affordability. The estimate called for two to four
uninterrupted income payments. It excluded targets already researched.

The actor, ranker and capital recovery check were shared. An active
commitment reserved stars and completed the next legal prerequisite if
the actor was about to end the turn. It suspended saving while a visible
enemy was within two tiles of the capital. The full reserve protected
the remaining route cost. The paced variant allowed spending against
projected income before the fifth-turn deadline. The Rust action guard
enforced the floor against previews on the acting player's observation.
The actual saved world was used for offline branch execution. Each side
selected moves from its own observation. After five exchanges, fixed
policies played to a valid terminal Might outcome.

The reused archive provided 64 training, 24 validation, and 64 test turn
starts on disjoint maps. The 64 test roots covered 43 maps and 119
root-target pairs. The named durations for each target matched at every
step through the first exchange. The three- and five-turn versions also
matched through exchange three. The same 64 roots and target options
were replayed against Greedy as an opponent transfer test. Collection on
the Strategist panel took 61.6 seconds for 35,294 actor decisions. The
Greedy test collection took 33.9 seconds. Both include archived replay
verification and terminal continuation.

| Saving plan on identical test roots | Tech acquired by exchange five vs Strategist | Same vs Greedy | Eventual game score vs Strategist | Same vs Greedy |
|---|---:|---:|---:|---:|
| Current planner | 6/119 | 5/119 | 0.462 | 0.702 |
| One-turn full reserve | 7/119 | 5/119 | 0.349 | 0.706 |
| Three-turn full reserve | 34/119 | 44/119 | 0.340 | 0.643 |
| Five-turn full reserve | 62/119 | 83/119 | 0.340 | 0.626 |
| One-turn paced reserve | 7/119 | 5/119 | 0.391 | 0.718 |
| Three-turn paced reserve | 17/119 | 19/119 | 0.395 | 0.685 |
| Five-turn paced reserve | 46/119 | 62/119 | 0.374 | 0.639 |

Game score weights each root-target pair and counts a draw as half.
Against Strategist, mean army at exchange five was 15.73 stars using
the current planner, 9.97 with the five-turn full reserve, and 11.12
with the five-turn paced reserve. The full five-turn arm lost 8.0 game
score points against its one-turn control against Greedy, with a
map-paired 95% interval of −13.7 to −1.1 points. The retrospectively
best longer full-reserve branch beat all shorter alternatives on one
Strategist root and two Greedy roots. The exploratory paced alternative
raised this to two and three roots. At 96584818:5:2, a three-turn Forestry
commitment converted a loss into a win against Strategist without buying
Forestry by turn nine. The altered investment path changed play before
the named milestone.

The endpoint probe compared two learned 32-dimensional representations.
One projected the current frozen 256-dimensional state. The other
encoded observed economy and tech, visible military and territory,
capital occupancy and garrison health, and nearby enemy and friendly
unit distances. Both used 150 exact reconstruction updates followed by
100 matched value and within-root ranking updates. Checkpoints were
selected on the validation maps. Finished branches received their exact
terminal result and shorter completed paths were carried forward.

| Exact endpoint | Current input regret vs Strategist | Coarse input regret vs Strategist | Current input regret vs Greedy | Coarse input regret vs Greedy |
|---|---:|---:|---:|---:|
| Exchange 1 | 0.0982 | 0.0754 | 0.0946 | 0.1011 |
| Exchange 3 | 0.0625 | 0.0677 | 0.0321 | 0.0477 |
| Exchange 5 | 0.0781 | 0.0781 | 0.0234 | 0.0469 |

At exchange three against Strategist, the coarse representation read out
stars with 3.09 MAE versus 3.71 and known technology recall of 0.84 versus
0.73. The change in regret had a paired 95% interval of −0.0620 to
+0.0426. The current representation's five-turn exact endpoint ranker
improved score against Greedy from 0.6953 to 0.7500, with a paired
interval of +0.0058 to +0.1279. Its three-turn selection tied the current
planner against Strategist and its five-turn selection fell below it.
These are offline endpoint results using realized observations. They
leave live multi-turn forecast and 10-turn planning untested.

The run, compressed branches and saved probes are in
`polyfish-rs/diagnostics/portfolio_commitments_20261209/`.
All 43 world pilot Rust tests passed, including the existing fog test.

#### 192-dimensional commitment embedding

Widened both endpoint critics from 32 to 192 and widened the encoder's
hidden layer from 64 to 192 so it could use the additional dimensions.
Reused the archived boards, validation selection, 150 reconstruction
updates, and 100 ranking updates. The current actor observation encoder
remained frozen. The 192-wide version is the default for this experiment,
and `--embedding-width 32` reproduces the narrower architecture.

The coarse input lowered three-exchange regret against Strategist from
0.0677 to 0.0469 and five-exchange regret against Greedy from 0.0469 to
0.0156. The paired width-change intervals were −0.0504 to 0 and −0.1221
to +0.0058. Five-exchange regret against Strategist held at 0.0781.
Three-exchange regret against Greedy rose from 0.0477 to 0.0555. The
report and six verified checkpoints are saved under
`polyfish-rs/diagnostics/portfolio_commitments_20261209/critics_width192*`.

#### Learned five-turn hierarchy

The high planner ranks an observation-derived catalog of continuing the
ordinary plan, expansion, a currently available capital defense, and
named tech commitments. It emits three distinct valid goals, forecasts a
192-dimensional state five own turns and replies ahead for each, and
scores those predicted states with its value head. The experimental
arena holds the winning goal and its predicted state for five own turns.
It then replans from the real board. It uses the ordinary planner before
turn 3, after turn 18 if no intent is active, or if less than three goals
are available. The capital recovery check and actor weights are shared
with the control.

The lower planner reuses the turn ranker's slate and adds a learned score
conditioned on the high goal, its shared endpoint, and the time left.
Exact one-exchange Rust forks compare the chosen portfolio with up to two
alternatives under the same high goal. Progress uses distance from each
observed post-reply state to the same predicted target. Terminal results
supply a separate pairwise ranking loss. The Rust probe replays the
incumbent and the collector checks that its moves and endpoint reproduce
the main branch. The high critic uses final Might outcomes with a common
fixed-policy continuation after five exchanges. Forecasts use the current
observed board and the proposed goal. Actual future observations supply
labels during training and exact regret evaluation.

The bootstrap used 128 training and 32 validation roots. It produced
663 candidate trajectories and 1,194 one-turn probe panels. Forecast
effect error on validation was 0.01254 versus 0.01631 for no effect and
0.02205 for shuffled goals. High regret reached 0.0625 at update 20,
then ended at 0.1562 at update 160 while training loss and forecast error
were lower. The checkpoint uses the early value-ranking result.
Separating win/loss gradients from the forecast improved effect error
to 0.00852 but worsened goal regret to 0.09375.

For the first lower fit, validation turn regret was 0.07447 for the old
ranker, 0.06596 with outcome-only training, and 0.05532 with progress
included. The first fixed 100-map arena went from 106 wins, four draws,
and 90 losses to 103 wins, two draws, and 95 losses. The paired score
delta was −2.0 points with a 95% map interval of −9.0 to +4.75.
Expansion was selected for 522 of 553 high-level decisions.

The second cycle recollected both the five-turn trajectories and the
local alternatives under the hierarchy, on 172 training roots and the
same 32 validation roots. None of the high updates beat the warm-start
checkpoint. For the lower planner, more training improved distance to
the target while validation turn regret stayed above the old ranker's
0.05085. Using progress only to rank portfolios with equal eventual
outcomes improved regret from 0.06356 to 0.05932. On those refreshed
validation roots the high planner picked expansion 30 times out of 32.
Its exact game score equaled choosing expansion every time, and the
best of its three tested goals could add only 0.03125 game score.

On the same 64 sealed test roots, both executors received identical
high-level proposals and predicted targets. Replacing the first lower
checkpoint with the tie-trained one raised exact continuation score
from 0.3828 to 0.4297 and lowered regret among the three proposals from
0.1172 to 0.0859. The paired score delta interval was −0.0233 to +0.1453.
The paired regret delta interval was −0.1453 to +0.0698. The refined
hierarchy scored 0.4453 if it always selected expansion on that same
panel. The high head picked expansion at 62 of 64 roots. Against Greedy
the refined model's exact score was 0.6875 and its regret was 0.0703.

The second arena with the unrestricted progress loss reached 103 wins,
three draws, and 94 losses. Its −1.75 point paired score delta versus
the old planner had a 95% interval of −8.5 to +5.25. The tie-trained
version reached 105 wins, four draws, and 91 losses. Its paired score
delta was −0.5 points with a 95% interval of −7.75 to +6.75.
Further training paused because the high ranker plateaued and closer
execution did not produce a verified arena gain. All 43 world pilot
Rust tests passed. The rollout corpus, checkpoint histories, and
per-map results are in
`polyfish-rs/diagnostics/portfolio_hierarchy_20261209/`.

#### Review active goals at the start of each own turn

The arena now supplies the incumbent from the preceding turn. The
proposal shortlist reserves a slot for it even if the current catalog
would omit it. The frozen model scores the incumbent and challengers from
the current observation using the same five-turn forecast. This scores a
fresh commitment as a proxy for the incumbent's possibly shorter time
remaining. A challenger needs strictly more than 0.05 additional
predicted game score to switch. Keeping the incumbent preserves its
original target embedding and deadline. Switching sets both anew.
The same goal can be renewed at expiration. An affordable prerequisite
can remain protected, and completed tech goals lose incumbent status.
The original five-turn lock is available with `--fixed-goals`.

At the default margin the fixed 100 maps in both seats produced 2,731
goal reviews. The margin blocked 435 positive challengers. The largest
estimated gain was 0.00539, so no challenger cleared the margin.
Reviewing the incumbent scored 103 wins, four draws and 93 losses,
compared with 105/4/91 under the original lock. The matched score delta
was −1.0 percentage point with a 95% map interval of −3.5 to +1.5.
A zero-margin 24-game diagnostic exercised six actual switches.
The audit verified which goal prevailed and that retaining a goal
preserved its clock. A same-binary fixed-goal smoke matched the prior
arena outcomes on all 24 corresponding games. All 44 Rust world pilot
tests and three Python review tests passed.

The reproduced bootstrap audit measured mean squared endpoint embedding
error of 0.0540 at update 20 and 0.0332 at update 160. Error on the
differences between goals fell from 0.01254 to 0.00953. The exact Rust
endpoint ranker at update 160 identified a highest-outcome goal within
each of its own three-proposal shortlists on the 32 validation roots.
The same critic on predicted endpoints at that update had 0.1250
regret within the shortlist. The shortlist itself missed a further
0.03125 score relative to the full tested catalog. These results locate
the larger failure where the critic consumes the learned forecast.
They do not identify which forecast features caused particular mistakes.
The audit and comparison reports are in the same diagnostics folder.

#### Discrimination on exact and predicted endpoints

The selected high planner was frozen while comparing the exact and
predicted endpoints for its own three proposals on the same held-out
five-turn forks. These forks used the first hierarchy checkpoint and its
lower planner, matching the executor used to recollect the readout
training data. Only 15 of 64 starts had different continuation outcomes
within the shortlist. They yielded 31 ordered better versus worse pairs.

The existing head ordered 24/31 pairs correctly on exact endpoints and
16/31 on forecasts. It selected a best outcome on 11/15 decisive turns
with exact endpoints and 7/15 with forecasts. The median estimated score
gap between the better and worse goal fell from 0.07826 to 0.00021.
For the 24 pairs whose two branches were still live at exchange five,
pair accuracy was 17/24 on exact and 14/24 on predicted endpoints.
The map-paired interval for the forecast-minus-exact accuracy difference
included zero.

Matched readout-only fits used 172 training and 32 validation roots
with the forecaster frozen. Across three initialization seeds, fresh
heads on forecasts ordered 17–19 of the 31 test pairs. Fresh heads
on exact endpoints ordered 22–24. The direct board-and-goal control
ordered 16 in each fit. Refitting recovered some forecast signal at the
tested capacity. The remaining gap includes realized opponent replies
available to the exact endpoint and leaves room for both forecast and
readout error. The per-fork example and metrics are in
`polyfish-rs/diagnostics/portfolio_hierarchy_20261209/critic_endpoint_diagnosis.json`.

#### Distill five-turn value gaps into the forecaster

Ran the same three proposals per starting board with the first hierarchy
checkpoint as the executor. Reused the archived Strategist continuations
and added Greedy continuations from the same boards. The collector and
training reader checked the starting observation, proposed goals, and
each forced goal's action trace before the first opponent reply.
The readers enforced map-disjoint training, validation, and test splits.
The final comparison used 172 training boards, 96 validation boards
from 44 maps, and 64 previously audited test boards from 43 maps.
Greedy split collection took 58.4, 11.3, and 25.7 seconds for 172, 32,
and 64 boards. The widened 96-board validation collections took 24.8
seconds against Strategist and 34.8 seconds against Greedy.

The value head learned from exact five-exchange endpoints and end-of-game
results. It was then frozen. The predictor trained against the mean of
the two exact latents, with a separate loss on latent differences across
goals. The value-gap arm also matched the differences in the critic's
expected game scores for goals from the same board. Expected game score
was the mean of the two opponent-specific win/draw/loss scores or, for
distillation, the mean of the two critic probabilities. Pairs supported
by both game results contributed full weight. Pairs with one tie
contributed a quarter weight. Pairs with conflicting outcomes or a
critic ranking contrary to the outcomes were excluded from this loss.
Of 132 eligible training comparisons, 21 had full weight. The encoder,
proposal head, actor, and lower planner were frozen. The same executor
and shortlist supplied the outcomes for all offline comparisons.

The exact critic and both forecast arms were selected on validation
regret, with Brier score breaking ties. The forecast budget was 240
updates, including the starting forecast as an eligible checkpoint.
Each matched fit and evaluation took about four to five seconds on CPU.

| Forecast fit | Validation boards | Ordinary best update and regret | Value-gap best update and regret |
| --- | ---: | ---: | ---: |
| Full predictor with outcome loss | 32 | 0 / 0.0469 | 0 / 0.0469 |
| Final layer only, lower LR and drift penalty | 32 | 20 / 0.0313 | 10 / 0.0469 |
| Full predictor with outcome loss | 96 | 0 / 0.0703 | 0 / 0.0703 |
| Final layer only, weaker embedding anchor and no outcome loss | 96 | 35 / 0.0703 | 0 / 0.0703 |

At update 240 on the wider validation split, the standard value-gap arm
reduced latent MSE from 0.04818 to 0.02470. The validation score-gap loss
rose from 0.04533 to 0.07208 and regret rose from 0.07031 to 0.12760.
The lighter, gap-focused fit ended at 0.10417 regret. Both wider
validation runs selected the original forecast for the gap-loss arm.

| Readout on the archived test forks | Three-goal regret | Chose a best goal on decisive boards | Correct better-worse pairs |
| --- | ---: | ---: | ---: |
| Original planner | 0.1172 | 16/30 | 35/63 |
| Refitted critic, original forecast | 0.1289 | 15/30 | 34/63 |
| Refitted critic, exact endpoints | 0.0703 | 21/30 | 42/63 |
| Short final-layer fit without gap loss | 0.0898 | 20/30 | 39/63 |

The map-paired 95% interval versus the original planner was
−0.1105 to +0.0407 for the exact critic and −0.0814 to +0.0116 for the
short ordinary fit. The same refitted critic correctly ordered eight of
nine pairs that both opponents agreed on with exact endpoints, compared
with three of nine on forecasts. With both branches still live at the
five-exchange endpoint, its accuracy was 27/47 exact and 26/47
predicted. The exact critic also sees the realized opponent reply, so
the difference is an indication of missing decision signal in the
forecasts and does not isolate a recoverable forecasting error.

The wider fits selected before test scoring were reproduced with the
same weights, and the final tooling reproduced the same decisions.
Checkpoint checks verified that only the value and forecast modules
could change. Further training paused because the gap objective did
not improve validation decisions. The short ordinary fit remains an
offline result with an unresolved interval. There was no arena run or
checkpoint promotion. Compressed forks, all update histories, and the
paired reports are under
`polyfish-rs/diagnostics/goal_value_distillation_20261209/`.

#### Refit the five-turn ranker on live alternatives

Expanded exact training to 512 starts from the original 172 archived
maps. Retained the 96 validation starts on 44 disjoint maps. Created a
fresh 192-start test from 72 new Might maps, with separate Strategist
and Greedy continuations for all three proposed goals and the rest of
the catalog. Each training opponent produced 2,131 branches in 150.1
and 180.4 seconds respectively. Each test opponent produced 801 branches
in 66.6 and 78.3 seconds. The collector verified matched observations,
catalogs and action traces before the first reply.

The three arms warm-started the value head from `fit1.pt` and froze every
other weight. All used exact-embedding outcome BCE and cross-goal
ranking on the three proposals. One added same-opponent pairs from the
full catalog, and another restricted those extra pairs to branches both
still live after five exchanges. Of 1,578 unequal-outcome catalog
pairs, 1,396 met that restriction. The two-update smoke fit checked the
trainer on the smaller archive. The matched 240-update fit and audit
then took 5.1 seconds on CPU. Validation picked by regret on decisive
same-opponent slates whose three goals were still live, with an overall
regret guardrail. It selected updates 50, 220, and 70 respectively.
The checkpoint hashes were locked before running the new test.

| Value head | Exact live regret, validation | Exact live regret, test | Predicted live regret, test | Predicted overall regret, test |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.2391 | 0.2675 | 0.2895 | 0.0938 |
| Ordinary refit | 0.2065 | 0.2237 | 0.2544 | 0.0833 |
| Extra catalog pairs | 0.1957 | 0.2193 | 0.3333 | 0.1042 |
| Extra live-only pairs | 0.2283 | 0.2149 | 0.2807 | 0.0911 |

The test had 114 decisive all-live slates and 249 live pairs in the
three-goal shortlists. The ordinary refit's overall predicted regret
delta was −0.0104 with a map-clustered 95% interval of −0.0205 to
−0.0026. Its live regret delta was −0.0351 with interval −0.0714 to
−0.0084. The catalog pairs arm won exact validation selection, but its
forecast inputs raised live regret by 0.1140 versus using exact
endpoints with that same head, with interval +0.0269 to +0.2037.
Its exact improvement versus the ordinary refit had an interval
including zero. Live-only pairs raised correct live comparisons from
167/249 to 180/249 on exact endpoints, with a paired accuracy gain
interval of +0.012 to +0.094. Predicted comparisons improved from
164/249 to 165/249.

After freezing the catalog-pairs head, fitted the predictor for 240
updates on the same 512 starts. The matched control kept latent
reconstruction and outcome losses. The new arm added direct ranking
from eventual outcomes for same-opponent pairs whose branches were both
live at exchange five. Tried the full predictor at learning rate 0.001
and a final-layer-only fit at 0.00015 with a drift penalty. Both runs
took about seven seconds and selected update zero in both arms. At the
end of the full fit, the live-order arm lowered latent MSE from 0.0482
to 0.0265 while overall validation regret rose from 0.0729 to 0.1250.
The conservative fit ended at 0.0990. Further predictor training paused
at the validation failure, so those updates did not enter the test or
arena.

Expansion was in every test shortlist. It had regret 0.0833 if chosen
unconditionally, exactly the ordinary refit's result. Its predicted
ranker selected Expansion on all 192 starts. Another available goal
had a better result than Expansion on 40 of those starts. The
catalog-pairs head found a better choice on 27 of the 40 with exact
endpoints and on six with forecasts. Across all 192 starts the exact
input led it to choose a worse-than-Expansion goal 20 times and the
forecast input led it to do so 16 times. Its overall regret deltas
against always expanding were −0.0117 on exact endpoints and +0.0208
on forecasts. Their map-paired 95% intervals were −0.0378 to +0.0146
and +0.0013 to +0.0408 respectively.

The arena used the persistent 100 maps in both seats against
goal-bound Strategist, with the 0.05 switch margin and the same actor,
lower planner, proposer, and forecast. The original hierarchy had 108
wins, two draws, and 90 losses. The ordinary refit had 104 wins, three
draws, and 93 losses. The paired game-score delta was −1.75 points
with a 95% interval of −5.0 to +1.5. The original selected Expansion
on 521 of 625 commitments. The refit selected it on all 620. At the
200 matched first commitments, it switched 31 choices from Normal to
Expansion. The ranker was not promoted. This identifies a problem in
the forecast-to-value path for choosing departures from Expansion
and leaves uncertainty about how much the exact ranker can improve
on that same baseline.

The compressed forks, locked checkpoints, and full loss histories are
under `polyfish-rs/diagnostics/live_portfolio_ranker_20261210/`.

#### Include observed tile and graph features at five-turn endpoints

The original target encoded economy, military, technology, territory,
and capital facts into 192 dimensions. The new pooled control adds the
frozen Units256 board vector, which summarizes the map, graph and scalar
inputs. The spatial arm also takes the 32-channel 11×11 feature map
whose tiles carry unit-graph messages. It projects each tile to eight
features and flattens those in tile order before combining them with the
pooled vector and original facts. The output stays at 192 dimensions.
Both new encoders train on exact, fogged Rust observations and
reconstruct unit ownership and type, cities, villages, and the original
facts. Hidden tiles and empty-tile unit identities are masked.

The 512 training starts and 96 validation starts were reused. New
Strategist and Greedy continuations provided 192 test starts on 71
eligible maps from 72 new Might games, with 808 branches per opponent.
The branch collections took 52.1 and 64.7 seconds. Both sides used the
same frozen starter, goal shortlist, and actor. The preliminary
800-update run exposed a mistaken village-label lookup. The final fits
use the explicit village plane and ran up to 2,400 reconstruction, 240
exact-critic, and 600 forecast updates. The corrected matched fit and
validation took 30.2 seconds. It selected reconstruction updates 880
and 2,320 for pooled and spatial. A separate input ablation supplied
the current board's 11×11 features directly to the forecaster while
keeping each fitted endpoint encoder and critic frozen.

| Five-turn target and forecast input | Validation exact regret | Validation forecast regret | Fresh exact regret | Fresh forecast regret |
| --- | ---: | ---: | ---: | ---: |
| Facts, pooled current input | 0.0443 | 0.0599 | 0.0612 | 0.1341 |
| Facts and pooled board, pooled current input | 0.0651 | 0.0833 | 0.0625 | 0.1172 |
| Facts and tiled board, pooled current input | 0.0339 | 0.0755 | 0.0664 | 0.1328 |
| Facts, tiled current input | 0.0443 | 0.0703 | 0.0612 | 0.1224 |
| Facts and tiled board, tiled current input | 0.0339 | 0.0755 | 0.0664 | 0.1380 |

Always expanding had fresh regret 0.1224 and the original hierarchy
had 0.1198. Validation selected the facts-only forecast among the
new fits, and that selection did worse on the fresh maps than both
references. The pooled endpoint control reached 0.1172 on fresh maps
with a paired interval against Expansion of −0.0446 to +0.0345.
Although the spatial target improved exact regret on validation,
its test regret was 0.0052 higher than the matched facts-only critic.
On the 114 decisive, all-live test slates, exact regret was 0.2281,
0.1711 and 0.2018 for facts, pooled and spatial respectively.

On fresh exact endpoints, keeping the tiled features improved own
unit F1 from 0.252 to 0.789, visible enemy unit F1 from 0.278 to 0.778,
city F1 from 0.351 to 0.840, and village F1 from 0.346 to 0.848 versus
pooling. Unit type accuracy at occupied tiles was 46.3% pooled and
43.9% spatial. A matched 30.7-second fit added a unit-type loss of
weight 0.35. Spatial validation type accuracy rose from 44.1% to
45.6%, while own unit F1 fell from 0.783 to 0.688, enemy unit F1 fell
from 0.802 to 0.734, and exact regret rose from 0.0339 to 0.0781.
The type-weighted fit stopped at validation failure.

For the spatial target on the fresh starts, goal-effect MSE was
0.0952 versus 0.1077 for no effect and 0.1305 with shuffled goals.
The two-opponent variance floor for a single forecast was 0.1256
in the same representation. This measures how much the realized
five-turn target differed across the two continuation policies. It
does not identify the predictability of any particular opponent.
Despite beating the effect controls, the forecasts did not carry
through the exact critic's goal-ranking performance.

The versioned upper-ranker checkpoint loads the richer forecast for
goal scoring while preserving the original target sent to the lower
planner. Four hierarchy tests passed, including a test for matching
shortlists, lower targets, and new value scores. A six-map, both-seat
arena exercised the tiled input path end to end. It finished all 12
games for each arm, with 7/0/5 for the original and 5/1/6 for the new
ranker. The smoke was for integration. The live checkpoint remains
the original. The compressed forks, locked weights and reports are
under `polyfish-rs/diagnostics/spatial_portfolio_endpoint_20261210/`.

#### Decode the predicted five-turn state

The previous reconstruction scores decoded the exact Rust endpoint
embedding. This audit applies the same saved readout to the five-turn
forecasts from the map-at-both-ends arm. It uses its 192 saved starts,
three proposals, and two realized replies per goal for 1,152 endpoint
comparisons on 71 maps. Of these, 954 endpoints were still live. The
same single forecast per goal is compared separately to each realized
opponent outcome. Tile metrics score the observed portions of those
outcomes.

| Readout input | Friendly unit F1 | Visible enemy unit F1 | City F1 | Village F1 |
| --- | ---: | ---: | ---: | ---: |
| Starting board carried forward | 0.221 | 0.214 | 0.807 | 0.851 |
| Encoded exact endpoint | 0.793 | 0.777 | 0.844 | 0.852 |
| Forecast with exact-trained decoder | 0.212 | 0.173 | 0.696 | 0.687 |
| Forecast with decoder refit on forecasts | 0.293 | 0.279 | 0.671 | 0.665 |
| Goal-shuffled forecast with refitted decoder | 0.289 | 0.277 | 0.671 | 0.666 |

The diagnostic refit updated only the two linear readouts, starting
from their exact-trained weights. Training and validation used only the
live endpoints of the original 512 and 96 starts. Validation loss fell
from 1.2388 to 0.6799 at update 280, the selected checkpoint, then
rose to 0.6869 at update 400. The forecasts, encoder and planner weights
stayed frozen. The refit recovered some occupancy signal. Its occupancy
scores were almost unchanged when swapping forecasts between goals from
the same board, so this readout recovered little goal-specific location
information. The exact-trained decoder did recover some economic
signal. On live endpoints stars MAE was 3.64 and income MAE was 2.62,
compared with 4.18 and 3.36 for carrying the initial values forward.
The best checkpoint and full report are stored beside the spatial
endpoint experiment as `decoded_forecast_with_probe.pt` and
`decoded_forecast_with_probe.json`.

#### Compare value gaps on exact endpoints and forecasts

On the same 192 starts, compared the frozen spatial head on its
original 192-dimensional training targets and its map-conditioned
forecasts. Averaged the two exact scores per goal over the recorded
opponents before comparing scores. Among 252 same-start pairs with
different mean game outcomes, the median absolute value gap was
0.1635 on exact endpoints and 0.0471 on forecasts. The head ordered
180/252 pairs correctly from exact embeddings and 133/252 from
forecasts. The median change in the exact score gap across the two
opponents was 0.2301. In 191/252 pairs the forecast gap was smaller
than half that observed swing. These two fixed continuations give
a sensitivity check for the paired goals. They do not establish a
general uncertainty interval. Both forecast input arms and the
live-pair slices are in `goal_score_spread.json` in the same folder.

#### Condition the five-turn forecast on first-turn orders

The exact mean latent retained 183/252 correct goal comparisons on the
preceding test, versus 180/252 when averaging separately scored exact
endpoints and 133/252 when scoring learned forecasts. This motivated
testing a more concrete description of goal execution. The archived
first-turn portfolios differed on 235 of 252 decisive goal pairs.

The training input adds the frozen lower planner's ordered list of
first-turn orders to the existing board and goal features. Each order
keeps its type, source and destination tile or technology. These are
the orders selected before the first action, recovered from
`rounds[0].orders`. The loader checks that both opponent continuations
match through the first own turn. It uses no realized actions or future
observations in the predictor input. The encoder, value head, actor,
lower planner, and shortlist stayed fixed.

Used the existing 512 training and 96 validation starts for three
matched arms. All began with the same map-conditioned forecast, and the
new order projection contributed zero at initialization. The real
arm received the actual orders, the shuffled arm received other goals'
orders from the same start, and the masked arm received zeros.
Each arm used 400 updates with batches of 64 at learning rate 0.0003.
Validation selected updates 120, 400, and zero respectively. The
training and validation run took 13.1 seconds. Validation forecast loss
for real orders rose from 1.604 at initialization to 1.621 at the
selected update despite lower training loss. The real-order validation
regret was 0.0729 versus 0.0703 for both the original planner and always
choosing Expansion.

The held-out panel had 192 roots from 72 new maps. Each opponent run
produced 795 branches. Strategist collection took 48.8 seconds and
Greedy took 59.3 seconds. The deterministic test shuffle changed 707
of 795 candidate portfolios. Another control swapped orders during
evaluation of the exact same real-order model.

| Five-turn prediction | Validation regret | Fresh regret |
| --- | ---: | ---: |
| Original planner | 0.0703 | 0.1380 |
| Always choose Expansion | 0.0703 | 0.1445 |
| Matched masked orders | 0.0755 | 0.1250 |
| Shuffled-order training | 0.0651 | 0.1367 |
| Real-order training | 0.0729 | 0.1302 |
| Real-order fit, orders swapped at evaluation | 0.0964 | 0.1458 |

Real orders lowered fresh regret by 0.0078 versus the original
planner, with a map-clustered 95% interval of −0.0421 to +0.0284.
They raised regret by 0.0052 versus the masked control
(−0.0159 to +0.0253). Real orders beat swapping the same model's
orders by 0.0156 (−0.0417 to +0.0103). The decoded friendly-unit
direction on changed, mutually observed tiles was correct 55.8%
of the time with real orders and 55.7% with masked orders. The
real-order model found 35 better-than-Expansion choices out of 63
opportunities and selected 27 worse-than-Expansion choices. The
masked control found 49 better and selected 36 worse.

The spatial diagnostic and fresh regret did not support advancement to
live order preview integration or an arena. The ranker checkpoint stays
pinned. Order encoding, within-board derangement, initial forecast
parity, and locked-checkpoint reproduction passed. The compressed
forks, loss histories, and paired comparisons are under
`polyfish-rs/diagnostics/portfolio_order_conditioning_20261210/`.

#### Inspect five-turn latents along the value head's sensitive direction

Exported 576 forecasts per checkpoint and 1,152 matching exact
endpoints on 192 held-out starts from 72 maps. The primary snapshot
was the experimental map-at-both-ends forecaster before order
conditioning. Also exported the original hierarchy on the same forks.
The files contain the frozen critic weights, root and goal identities,
the two Rust endpoints per goal, outcomes, and 25 observed board
facts. The probe fit used the 512 training starts and chose penalties
or checkpoints on 96 disjoint validation starts.

Separate linear probes measured absolute state facts and changes
between goals at the same board. The experimental forecast explained
63% of variation in absolute known-tile count. On the differences
between goals, its explained variance was 0.081 for income, 0.011
for visible enemy-unit count, and 0.002 for whether the capital was
under siege. The matched exact representation gave 0.527, 0.659,
and 0.902. Own army and friendly presence near villages were somewhat
readable from the forecast, with within-board R² of 0.242 and 0.128.
The label of the goal alone gave 0.252 and 0.137 for those features.
A single Expansion-minus-Normal offset from training explained
86.9% of squared forecast differences against a zero-offset baseline
on the test boards. It explained essentially none of the real
differences. The original forecaster was more constant at 96.7%.

Astra independently found the leading direction of frozen value
logit gradients on the training endpoint vectors. It represented
97.7% of the squared gradient magnitude in the experimental value
head. The largest individual coordinate accounted for 4.4% of its
squared weight. On held-out live pairs, differences in military
facts explained 61.8% of the exact direction's squared differences
and economy and territory facts explained 42.7%, with overlap.
These are associations measured on exact embeddings. Replacing
each semantic probe's four-dimensional span independently left
experimental regret unchanged.

The intervention kept each predicted vector and restored only
its missing exact goal effect projected onto that direction.
It changed 0.96% of the experimental squared goal-effect error,
yet correct orderings rose from 138/251 to 166/251 and regret fell
from 0.1250 to 0.0846. The map-paired 95% delta interval was
−0.0733 to −0.0115. A random single direction averaged 0.1267.
Replacing the exact mean embedding shared by all goals left regret
at 0.1250. Rescaling the existing forecast effects to the exact norm
gave 0.1302. Repeating the intervention with the original checkpoint
lowered regret from 0.1380 to 0.0690 with clipping to the output range,
and 0.0716 without clipping. It improved jointly live orders from
92/175 to 118/175 on the original. The experimental gain was
smaller on jointly live orders, from 101/175 to 108/175, with a
paired interval including zero. Most of its gain occurred on pairs
with a terminal endpoint, from 37/76 to 58/76. These substitutions
use realized future information and measure what missing signal
matters to the frozen value head.

The fixed direction was also read with train-only linear and small
nonlinear probes using the forecast vectors. On the experimental
snapshot, they yielded regret of 0.1185 and 0.1224, respectively,
versus 0.1250. Their paired intervals included zero. On the original
they yielded 0.1315 and 0.1341 versus 0.1380. The nonlinear readouts
selected updates 60 and 20 against validation latent-direction MSE.
The probe results leave much of the exact intervention gain unexplained
by what these small readouts can recover from the predicted vectors.

In the jointly live position `96585671:12:2`, the experimental
forecaster scored Expansion 0.030 and Normal 0.035. Expansion
actually won against both opponents, while Normal lost against
Strategist and won against Greedy. The Expansion endpoints averaged
2.5 more income, seven more stars of own army value, and four fewer
visible enemy units. The exact-mean critic scored them 0.301 and
0.078. This example was selected to illustrate the measured failure.

The vector files, probe checkpoints, frozen-critic interventions
and independent Astra audit are under
`polyfish-rs/diagnostics/five_turn_latent_interpretability_20261210/`.

#### Check whether goal differences improve during forecast training

Replayed the existing map-aware forecast fit for 600 updates with the
saved encoder and critic, using the original 512 training and 96
validation starts. The replay reproduced the saved update-200 weight
tensors. The 192-start diagnostic panel was used only to audit
checkpoint behavior. The comparator for each goal pair subtracts
that pair's mean difference on the training boards from each of
the corresponding exact and forecast vectors separately.

On the held-out starts, the 200-update forecaster explained 21.5%
of the between-board variation in the mean endpoint relative to a
training-mean baseline. The original explained 9.5%. For
Expansion versus Normal after removing the training offset, the
experimental forecast RMS was 0.0090 and the exact RMS was 0.4904
in the same representation. Their signed cosine was −0.0037. In
the original representation the respective RMS values were 0.0038
and 0.0946. This is strong compression of board-dependent goal effects
with some board information still retained.

| Forecast update | Held-out endpoint MSE | Held-out ranking regret | Still-live Expansion/Normal value-direction R² versus fixed pair average |
| ---: | ---: | ---: | ---: |
| 20 | 0.3443 | 0.1289 | −0.0001 |
| 200 | 0.2901 | 0.1250 | −0.0164 |
| 600 | 0.3562 | 0.1328 | −0.2001 |

The early regret change at 200 updates was −0.0039 with a
map-paired 95% interval of −0.0132 to +0.0052. By update 600 the
forecaster was emitting larger board-specific effects, with lower
accuracy than the fixed pair average along the value direction.
The best validation R² for that direction on the still-live
Expansion/Normal slice was 0.0230. Increasing separation by itself
did not establish an improvement.

Astra checked that the original critic has headroom on the broader
set of jointly live alternatives. A fixed prior fitted to each
named goal pair orders 89 of 175 decisive held-out pairs correctly.
The original forecast orders 92 correctly and its exact-direction
substitution orders 118 correctly. A follow-up can target the
board-specific residual for the same goal pair across boards, using
continuous factual effects from live forks and a frozen critic.
The replay and prior metrics are saved as `collapse_dynamics.json`
under the latent-interpretability experiment.

#### Train a residual on the same live goal pair across boards

Froze the original five-turn encoder, forecast, critic, proposer,
and executor. Used the original value head's leading direction from
training embeddings. Each example compares the same named pair
on two map seeds where both goals leave the game live under both
recorded opponents. The model sees the initial observation, the goal,
the planned orders, and the frozen map features at the order tiles.
It predicts the missing directional change along with differences in
income, army value, and visible enemy counts. The loss compares
these effects across the two boards, so a fixed preference for one
goal cancels. A training-only average per pair supplies the
component that the contrast loss cannot identify. All three goals
are scored before applying the live mask for evaluation.

The 512 training starts supplied 1,037 live pairs across 13 named
pairs. The 96 validation starts selected checkpoints from 400
updates. Every matched run includes a head trained with the maps
swapped within the same goal pair. The first fit used a 64-wide
hidden layer and 24-order projection at learning rate 0.001.
Its held-out directional R² peaked at 0.019 at update 40 and ended
at −0.665 versus the pair mean. A compact fit with a 16-wide layer,
8-order projection, learning rate 0.0003, and stronger decay peaked
at 0.022 at update 120 and ended at −0.158. Both real-input fits
selected update zero on validation decision regret. Only the static
training prior contributed to their selected scores. Their shuffled
controls selected updates 140 and 60. The two fits took 8.7 and
8.2 seconds.

Collected 192 starts on 84 fresh Might maps. The 800 exact branches
per opponent took 53.7 seconds for Strategist and 65.1 for Greedy.
The evaluation included 121 fully live slates and 176 decisive
jointly live pairs. Checkpoint hashes were locked before evaluation.

| Five-turn scorer | Fully live regret | Jointly live pair accuracy |
| --- | ---: | ---: |
| Original planner | 0.1136 | 106/176 |
| Training outcome prior by named pair | 0.1178 | 96/176 |
| Training axis prior with the frozen critic | 0.1198 | 101/176 |
| Selected real-input residual, either fit | 0.1198 | 101/176 |
| Shuffled standard-size fit | 0.1322 | 101/176 |
| Shuffled compact fit | 0.1157 | 100/176 |
| Exact directional correction | 0.1033 | 111/176 |

The selected real-input fits had a paired live-regret delta of
+0.0062 versus the original, with a 95% map interval of −0.0208
to +0.0337. The exact directional correction's delta was −0.0103
with an interval of −0.0470 to +0.0289. The fresh panel showed
limited headroom for the correction, and both trained heads failed
to improve decisions on validation. The original actor and planner
remain pinned. Verified that the pair reconciliation preserves an
exact common per-goal ordering. The corpus, checkpoints, and
reports are under
`polyfish-rs/diagnostics/portfolio_live_residual_20261210/`.

#### Compare learnable goal effects after one, two, and five exchanges

Reused the archived 512 training, 96 validation, and 192 test starts
on 172, 44, and 84 disjoint maps. Used the same observed board,
first-turn orders, and 1,037 training and 378 evaluable test pairs
at each horizon. Both branches of each pair stayed live through the
fifth exchange against both opponent policies. A separate compact
head per horizon fitted signed, same-pair cross-map effects for
income, army value, visible enemy count, friendly units in the
center, villages near friendly units, and friendly cities near
enemies. Validation chose among 400 updates by normalized factual
error relative to the training-only average per goal pair. No
forecast or critic weights changed. The audit took 15.6 seconds.

| Exchanges | Selected update | Validation R² vs pair mean | Held-out R² vs pair mean | Held-out R² with boards swapped |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 160 | 0.0052 | −0.0018 | −0.0016 |
| 5 | 220 | 0.0074 | −0.0102 | −0.0064 |

The one-exchange head did not beat the pair average at any
validation checkpoint. This occurred despite highly consistent
one-exchange effects for own economy and army across the two
opponent continuations. The cosine between the two policies'
board-specific army effects fell from 0.962 at one exchange to
0.633 at two and 0.382 at five. The income effect fell from 0.943
to 0.766 and 0.251. The first-exchange visible enemy counts already
had low agreement at 0.049. Thus the tested forecasts struggled
even where the immediate own-side effect was consistent, and
longer continuations added sensitivity to the opponent policy.
The checks measure the two archived policies and their realized
maps. The three heads and histories are under
`polyfish-rs/diagnostics/portfolio_live_residual_20261210/effect_horizons/`.

#### Forecast named strategic outcomes at five exchanges

Added a 38-field strategic representation of the observed futures.
Four sectors around the starting capital record exploration reach,
explored and controlled tiles, and friendly unit counts. The remaining
fields track nearby village discovery and confirmed capture, treasury
and income, army and city counts, hostile contact, technology, capital
safety, troops positioned near an unsieged enemy city, and observed
siege or confirmed enemy capture. Preparation and payoff are distinct
labels. Near-city positioning is geometric proximity. Post-reply
snapshots can miss short-lived sieges or captures on sites not seen
in the preceding observation. Tech flags cover the six existing
commitments. The catalog does not contain a Cloak commitment.

The forecaster uses the frozen current-board and goal embeddings,
observed starting summaries, and regional opportunities such as fog
within two tiles of friendly units. A matched control arm also sees
first-turn order counts by region and kind. It learns a shared board
forecast and a goal-specific change on top of a training-only typical
effect for each named pair. The training loss uses the mean strategic
endpoints over Greedy and Strategist and the differences between goals
on the same board. Goal-effect evaluation uses pairs still live under
both opponents, with controls that use only the goal-pair average or
swap boards within the same goal pair. A separate small value reader
trains on exact summaries and eventual outcomes, then scores both
exact and predicted summaries.

The 512 training and 96 validation starts were reused. The initial
test added 192 starts on 84 maps, with 810 branches per opponent.
The collectors took 54.0 seconds for Strategist and 67.0 for Greedy.
Both forecasts selected update 160 out of 400. The full initial fit
took 15.9 seconds. On the first test, the order-aware model reduced
absolute error relative to the root-plus-prior baseline from 0.85 to
0.73 tiles for east exploration reach, 2.45 to 2.22 stars per turn
for income, and 0.42 to 0.24 previously observed nearby villages
captured. Its normalized error on goal differences improved only
0.18%, with an interval spanning zero. The regional family improved
1.35% with a 95% map interval of +0.68% to +2.10%.

Continued the selected order-aware fit with a frozen base and one
shared small predictor for the four sectors. It reused the same
regional observations and orders, updating only goal differences
for regional fields. Validation picked update 340 of 400. Regional
validation skill increased from 1.75% to 5.90% versus the named-pair
mean. On the initial test it reached 4.79% with interval +2.82% to
+6.93%. The original combined arms, the regional continuation and
the exact reader took 16.4 seconds. At the selected update there
was no verified improvement in ranking goals.

The confirmation used the locked weights on 128 starts from 64
new maps, with 539 branches per opponent. Strategist and Greedy
collection took 34.0 and 40.0 seconds. The evaluation took 12.9
seconds. The shared-sector model reduced regional goal-effect error
by 3.33% from the fixed pair average, with a map-paired 95% interval
of +0.82% to +5.92%. Matched forecasts reduced regional error by
4.10% to 10.13% versus swapping boards within each pair. The joint
effect across all fields still trailed the fixed prior by 0.91%.

| Five-turn input to the value reader | First test regret | Confirmation regret |
| --- | ---: | ---: |
| Current planner | 0.1068 | 0.0820 |
| Always choose Expansion | 0.1133 | 0.0762 |
| Root plus average goal effects | 0.0990 | 0.0664 |
| Predicted strategic summary, with orders | 0.1081 | 0.0742 |
| Predicted strategic summary, shared sectors | 0.1198 | 0.0762 |
| Exact strategic summaries | 0.0794 | 0.0391 |

On confirmation, exact summaries lowered regret by 0.0430 versus
the current planner (paired 95% interval −0.0795 to −0.0079). Scoring
the mean exact summary gave regret 0.0410. The best exact result
demonstrates headroom for the representation on this panel. The
regional forecast's regret delta was −0.0059 with interval −0.0360
to +0.0238. We kept the original planner. The compressed forks,
locked model weights, field-level intervals, and illustrative
board forecasts are under
`polyfish-rs/diagnostics/strategic_forecast_targets_20261210/`.

#### Continue training the shared regional forecast

Resumed the validation-selected update-340 weights in two matched
arms of 400 updates with batches of 64. One reused the original 512
turn starts on 172 maps. The other added 256 starts on 96 maps. Only
the shared regional head received gradients. The checkpoint stored
weights, so both arms started with fresh AdamW at half the original
learning rate (0.0003). Both used the original training priors and
normalization, the same actor, base forecaster, exact value reader,
and loss. Verified the starting validation score and that the
nonregional predictions and base weights stayed identical. Saved
the optimizer and sampler state for the selected and last updates.

Rust generated 1,066 training forks per opponent for the added
starts (82 seconds against Strategist and 100 seconds against
Greedy). The fresh test comprised 128 turn starts on 63 disjoint
maps and 533 forks per opponent (48 and 57 seconds, respectively).
Selected weights using the original 96 validation starts before
reading the fresh test. The test had 289 supported goal pairs that
stayed live through five exchanges under both opponents. Fitting
and evaluation took 19 seconds after collection. A replay with
choice-change logging reproduced both training curves and all
forecast metrics in 18 seconds.

| Head | Additional updates selected | Validation regional skill | Test regional skill | Test goal regret |
| --- | ---: | ---: | ---: | ---: |
| Starting checkpoint | 0 | 5.90% | 1.89% | 0.1055 |
| Continue on 512 starts | 360 | 6.41% | 2.09% | 0.1055 |
| Continue on 768 starts | 360 | 6.70% | 1.94% | 0.1055 |

Regional skill is error reduction over the training goal-pair
mean. Relative to the starting checkpoint, the 512-start fit
reduced test regional error by 0.20% (paired 95% interval −0.17%
to +0.55%). The 768-start fit reduced it by 0.05% (−0.73% to
+0.72%). Validation loss went from 0.25381 to 0.25367 and 0.25360
at the selected checkpoints. Both arms fell below their peak
validation skill by update 400. The new fits changed the selected
goal on two and three test starts, respectively. All changed
choices had the same observed outcome as the original choice.
With exact five-exchange summaries the same reader reached 0.0645
regret, a paired reduction of 0.0410 (95% interval 0.0039 to
0.0762). We paused regional-only training at this plateau and kept
the starting checkpoint as the reference. The remaining gap measures
the effect of substituting predicted summaries for exact ones.

The runner is `polyfish-rs/scripts/continue_strategic_forecast.py`.
The compressed forks, locked checkpoints, and full loss histories
are under `polyfish-rs/diagnostics/strategic_forecast_continuation_20261210/`.

#### Measure goal separation after regional continuation

Reused the 128 confirmation starts with the frozen update-340 and
expanded-data checkpoints. For each named goal pair, subtracted its
training mean from the predicted and exact goal differences separately.
Normalized fields with the original training gap scales. The resulting
differences measure how the effect of the same pair varies by board.
Across 289 jointly live pairs, the latest regional residual was 21.3%
of the exact RMS and had signed cosine 0.157. For the 96 Expansion
versus Normal pairs it was 16.2% with cosine 0.112. Before continuation
the corresponding Expansion versus Normal metrics were 12.7% and
0.114. The larger differences brought no directional gain on that pair.
These are direct five-exchange forecasts. This comparison measures no
successive application of the predictor.

Kept the predicted per-board mean across goals and replaced only the
differences between goals with exact mean differences from the two
Rust continuation policies. Evaluated the same frozen value reader
with and without clipping the resulting summaries to their valid ranges.
Overall regret was 0.1055 with the original forecasts. It was 0.0664
with all differences restored and clipping, and 0.0586 without clipping.
The bounded regret reduction of 0.0391 had a 95% map-paired interval
of 0.0059 to 0.0736. Substituting just stars, income, cities and unit
count gave regret 0.0723 both ways. Substituting enemy siege and capture
gave 0.0781 both ways. Regional-only substitution gave 0.0898 with
clipping and 0.0977 without, with both paired intervals spanning zero.
The individual family comparisons are exploratory and use realized
future information. They identify what the reader could use if the
forecaster recovered it. No model weights changed during the audit.

The audit script and results are `audit_forecast_separation.py` and
`forecast_separation.json` in the continuation diagnostics directory.

#### Train signed strategic goal effects

Fitted a 24-hidden-unit correction to the retained update-340
forecast. It adjusts six fields across the three goals in each slate
while keeping the pre-clipping mean fixed. The fields are stars,
income, city count, unit count, enemy city siege, and confirmed enemy
city captures. It reads the frozen goal vector, initial observed
summary, local opportunities, first-turn order counts, and the base
forecast for those six fields. The actor, all original forecast and
encoding weights, the shortlist, and the exact value reader stayed
fixed. Verified zero-update forecast parity and checked that fields
outside the six were identical after training.

Matched the architectures and budgets across three arms. The first
regressed the mean exact gap for each same-start goal pair. The
second doubled squared-error weight when both opponents gave a
nonzero effect with the same sign, halved it for opposite signs,
and added a signed logistic penalty of weight 0.2 on agreement
cases. The third used the signed loss and permuted the whole pair
label between different maps within each named goal pair. The
permutation preserves the target distribution, including opponent
agreement. Verified same-pair map derangement on a small fixture.
All three used 768 starts from 268 maps, 1,569 supported live pairs,
and 400 updates with batches of 64 at learning rate 0.0003. The
original 96 validation starts selected checkpoints by regret, with
gap MSE as tie-breaker. Also fixed gap-MSE-selected checkpoints before
test. Those selected updates 0, 40, and 40, respectively.

The fresh test used 256 starts on 127 maps, with 1,054 Rust branches
per opponent and 542 supported goal pairs jointly live at the forecast
horizon. Collection took 70 seconds against Strategist and 87 seconds
against Greedy. Fitting and evaluation took 20.5 seconds, of which
1.1 seconds were the three fits. The primary selections gave:

| Forecast | Selected update | Validation regret | Fresh regret | Fresh goal-gap R² |
| --- | ---: | ---: | ---: | ---: |
| Frozen starting forecast | 0 | 0.0807 | 0.1055 | 0.0019 |
| Gap MSE | 20 | 0.0781 | 0.1055 | 0.0020 |
| Signed loss | 40 | 0.0755 | 0.1064 | 0.0036 |
| Signed loss with maps shuffled | 40 | 0.0755 | 0.1016 | 0.0029 |
| Exact gaps in the six fields | — | — | 0.0703 | — |
| Exact mean strategic summary | — | — | 0.0537 | — |

The fresh signed-minus-start regret delta was +0.0010 with a 95%
map-paired interval of −0.0020 to +0.0048. The delta against the
shuffled arm was +0.0049 (−0.0019 to +0.0147). Among pairs with
opponent agreement, star-gap sign accuracy rose from 59.3% to 63.1%,
with 62.2% under shuffled training. Siege sign accuracy was 60.0%
with both signed-loss arms on 20 agreement cases. Exact gaps in just
the six fields lowered regret by 0.0352 (paired 95% interval 0.0127
to 0.0586). This repeats the diagnostic headroom with fresh maps.

The signed training objective fell from 1.1840 to 1.1462. Validation
gap R² peaked at 0.0062 at update 40 and fell to −0.0102 by update
400. The small directional gains and validation regret did not
survive the shuffled control and fresh decision test. We paused this
loss experiment and kept the retained checkpoint. Histories, locked
weights and forks are under
`polyfish-rs/diagnostics/strategic_forecast_signed_20261210/`.

#### Test anti-collapse training on the 192-dimensional five-turn latent

Returned to the direct 192-dimensional spatial endpoint forecast at
its validation-selected update 200. Froze the true endpoint encoder,
critic, proposals, and actor. The training intervention updates the
full five-turn dynamics predictor. All arms continued the original
forecast loss on the same three-goal slates, with 64 starts per batch,
600 updates and fresh AdamW at 0.0003. The 768 training starts came
from 268 maps. There were 1,575 jointly live same-goal-pair matches
between different training maps. The 96 validation starts selected
the best regret and best geometry checkpoints separately before test.

Compared the baseline with VICReg variance and covariance terms on
the whole prediction, those terms on the board-dependent goal effects,
centered SIGReg on the same effects, and conditional VICReg plus exact
endpoint matching. To isolate the change due to the board, each
conditional example takes the difference between the same two goals
on two distinct maps. Additive board and goal effects cancel out.
Projection onto 24 axes and normalization use the frozen exact
training data. The variance target is 40% of exact standard deviation
to allow for reply uncertainty. The regularizer weight is 0.25.
The matching arm also minimizes smooth L1 error against the signed
exact double difference. A follow-up evaluated the same matching
objective on axes chosen by training-only agreement between Greedy
and Strategist instead of overall endpoint variance. This choice was
based on validation results before examining fresh test results.

On validation, conditional VICReg increased the predicted residual
RMS from 6.2% to 17.0% of the exact RMS. Its directional cosine rose
only from 0.017 to 0.030. Residual R² versus predicting the training
pair average fell from −0.0018 to −0.0186. Conditional SIGReg and
exact matching also increased spread and worsened residual error at
update 600. On the agreement-selected axes, the cosine of the two
opponents' actual residuals was only 0.10 on fresh maps. This measures
agreement for the two recorded continuation policies.

All six arms selected update zero for validation regret. The only
geometry selections beyond zero were baseline and global VICReg
at update 40. On 256 fresh starts from 128 maps, both gave regret
0.1113 compared with 0.1094 from the initial forecast. The selected
starting model recovered 5.9% of the magnitude of the exact
board-dependent goal effect over 545 supported live pairs, with
cosine 0.030. The same value head scored 0.0781 using exact-mean
embeddings, a paired reduction of 0.0313 (95% interval 0.0049 to
0.0578). Exact-mean numeric board readout MSE was 0.0125 compared
with 0.0465 from the forecast. This confirms usable information is
lost in the forecast, with modest ranking headroom for this particular
exact endpoint representation and critic on these maps.

Rust generated 1,077 branches per opponent in 71 seconds against
Strategist and 88 seconds against Greedy. The five primary model fits
took 19.5 seconds combined. After fixing the exact-score evaluation
call, the locked-checkpoint evaluation took 16.7 seconds including
data load. The agreement-selected repeat took 19.5 seconds including
data load, fitting and evaluation. Verified synthetic cancellation of
additive board and goal effects and recovery of common axes across
two noisy views. Manifests, checkpoints, and loss curves are under
`polyfish-rs/diagnostics/strategic_latent_anticollapse_20261210/`.

The regularizers adapt [VICReg](https://arxiv.org/abs/2105.04906)
and [Temporally Centered SIGReg](https://arxiv.org/html/2607.26924#S4).

#### Let the exact endpoint representation adapt during transition training

Tested whether changing the target embedding itself helps. The board
encoder remains frozen and a small adapter starts as the identity
on its 192-dimensional exact output. The adapter receives only the
exact state embedding. The predictor receives the start observation
and goal as before. Both train from the endpoint prediction loss.
The adapter also trains to preserve measured numeric board facts,
the starting latent coordinates and the frozen value readout. The
centered SIGReg arm applies the regularizer to board-dependent goal
effects in both the exact and predicted latents. Each arm used 400
updates on the same 768 starts, with learning rate 0.0003 for the
predictor and 0.0001 for the adapter.

Checkpoint selection requires exact-state numeric error within 5%
of the initial value, at least 90% of initial exact goal-effect
spread and at most 0.005 additional exact-state regret on validation.
Among those checkpoints, forecast regret decides with residual R² as
a tie-breaker. Both arms selected update zero. At update 400 their
exact goal-effect spreads still exceeded 99% of the starting value,
and numeric error improved from 0.01808 to 0.01762. Exact regret
increased from 0.0521 to 0.0599, crossing the guard, and forecast
residual R² deteriorated from −0.0018 to −0.0057 and −0.0072.

On a second fresh panel of 192 starts from 96 maps, the selected
forecast gave regret 0.1523 and the exact mean endpoint gave 0.0898.
Board-dependent predicted goal-effect RMS was 5.9% of exact and
the signed cosine was 0.026. This stage added 789 Rust branches per
opponent in 52 and 64 seconds. Joint training and evaluation took 20.2
seconds with data loading. The checkpoints, preserved-exact checks and
curves are under `joint_panel/fit/` in the anti-collapse diagnostics.

Use the direct five-turn latent as the unit of evaluation before a
compute increase. Require positive same-pair residual R² against the
training goal-pair mean and a matched board shuffle on fresh maps,
decoded board facts preserved, and lower regret with the frozen critic.
Repeat at larger data budgets on the laptop to establish a learning
curve. The current runs showed more spread and lower training loss
while failing those building-block checks. A scaling projection
still needs a held-out learning curve.

#### Locate the five-turn information gap with archived exact prefixes

Reused the 512 training starts, 96 validation starts and the 256-start
anti-collapse evaluation panel. Kept the same three goals, actor,
spatial endpoint encoder and frozen critic. Computed exact latent
differences between each goal pair at exchanges 1, 2, 4 and 5 for
both opponent policies. For each horizon and policy, subtracted the
training mean for that named pair to measure what changes with the
board. Used the same 543 supported and jointly live test pairs at
all four horizons.

Cross-policy cosine for the exact board-dependent effects was 0.79
at exchange 1, 0.42 at exchange 2, 0.14 at exchange 4 and 0.10 at
exchange 5. For a target consisting of one randomly drawn opponent
from these two policies, the mean of both known residuals is the
optimal shared prediction under squared error. The resulting oracle
explains 89.3%, 71.2%, 57.2% and 55.0% of individual realized residual
energy at the four horizons. These are policy-mixture results on
the archived hidden worlds. The 55.0% applies to predicting a
single unknown reply policy's realization, with its named-pair mean
removed. Predicting the two-policy mean and predicting outcomes
conditional on a particular policy are different targets.

Tested whether exact early states expose the final effect through a
simple readout. A linear ridge readout mapped exact earlier residuals to
exact five-exchange residuals. The validation split chose the ridge
strength. On the existing evaluation panel, effect R² over the
training pair mean was 0.0001, 0.0003 and 0.0150 when given the exact
prefix at exchange 1, 2 or 4. We restored the mapped effects around
the direct forecast's per-board mean and scored all three goals with
the original critic. Regret was 0.1172, 0.1123 and 0.0928 respectively.
The original direct forecast gave 0.1094. Applying the exact final
goal effects with the same predicted mean gave 0.0771, a map-paired
reduction of 0.0322 (95% interval 0.0077 to 0.0576). This measures the
information readily recoverable by a linear map of the given latent
differences. The prefix observations are available to the diagnostic
from exact forks. A production rollout would have to predict them.

The audit took 14.8 seconds and did not update existing model weights.
The script and report are `audit_exact_prefixes.py` and
`exact_prefix_audit.json` in the anti-collapse diagnostics directory.
The next building block is the own-turn transition, supervised by
actual ordered actions and state changes to named units, cities, and
resources before the reply. The archives already store executed
actions and pre-reply facts. Train and measure the opponent transition
separately before composing the two into a multi-exchange rollout.
Retain goal-conditioned outcomes per opponent scenario and evaluate
their calibration and goal regret along with signed effect recovery.

#### Decompose the board-and-goal forecast under strong replies

Kept the mid-horizon predictor conditioned on the observed board and
the proposed five-exchange goal. The actor executes the goal inside
the Rust fork used to produce supervision. Strategist supplies the
opposing moves from its own observation and serves as the fixed strong
reply proxy in this test. The same saved three-goal slates, frozen
actor and encoder are used throughout. The forecast receives zero
order-feature channels and has no opponent identity feature.

Compared a single goal-effect head with separate territory, economy,
and military heads over the same 38 strategic state fields. Both
use the same input features and the same common board forecast. The
three-head version has 34,690 trainable parameters versus 34,732.
Verified identical initialized forecasts and output field ordering.
Crossed architecture with labels from Strategist alone or the mean
of Strategist and Greedy. The mixed arm measures the effect of using
that earlier training target. All arms use the strong-reply scales,
same 768 turn starts on 268 maps, 1,575 jointly live training pairs,
batch size 64, and 400 forecast updates at learning rate 0.0006. A
single value reader trained on exact Strategist outcomes, selected
at update 100, stayed fixed across all forecast arms. Checkpoints were
selected on 96 validation starts before opening the fresh test.

The test contains 192 new starts on 96 maps, with 789 branches per
opponent and 415 supported goal pairs live through Strategist's
replies. Test scoring uses the Strategist outcome for all arms.

| Goal-effect head | Forecast labels | Selected update | Strategist regret | Goal effect R² |
| --- | --- | ---: | ---: | ---: |
| Shared | Mixed | 380 | 0.1120 | 0.0209 |
| Three components | Mixed | 400 | 0.0859 | 0.0186 |
| Shared | Strategist | 240 | 0.1068 | 0.0141 |
| Three components | Strategist | 400 | 0.1094 | 0.0129 |
| Exact strategic features | Strategist | — | 0.0599 | — |

The three-component change under the strong-only labels raised regret
by 0.0026 (95% map-paired interval −0.0263 to +0.0316). It lowered
regret by 0.0260 under mixed labels (interval −0.0529 to 0.0000),
alongside slightly lower overall goal-effect accuracy. The point
result merits independent confirmation before choosing a mixed target
for a strong-reply planner. Output splitting slightly reduced the
recovery of actual goal effects under both training targets.

Substituting only exact territory differences across goals while
preserving predicted board averages reduced the shared strong-only
forecast's regret from 0.1068 to 0.0651 (paired reduction 0.0417,
95% interval 0.0078 to 0.0769). Exact economy and military effects
gave 0.0833 and 0.0703 respectively, with wider intervals spanning
zero. The component substitutions use realized futures and are
exploratory. A local state forecast around specific cities and
contested areas is a distinct architecture with headroom on this
panel.

Rust collection took 52 seconds against Strategist and 64 against
Greedy. Fits and evaluation took 20.9 seconds including data loading.
Saved the locked weights and reports under
`polyfish-rs/diagnostics/strategic_forecast_strong_reply_20261210/`.

#### Remove the auxiliary goal-gap loss from the active forecast

Changed the board-and-goal component forecast's default to normalized
endpoint MSE on each goal's own five-exchange outcome against
Strategist. The old absolute-plus-gap objective is an explicit
comparison flag. Kept the same architecture, input features,
normalization, candidate slate and value reader across the comparison.
Matched training used 768 starts from 268 maps and 400 updates per
arm. Locked selection on the original 96 validation starts before
scoring 256 new starts from 128 maps. Verified that endpoint-only MSE
raises the prediction for a goal with target 12 and lowers it for a
goal with target 8 when both forecasts start at 10.

| Head | Loss | Selected update | Fresh regret | Board-specific effect R² |
| --- | --- | ---: | ---: | ---: |
| Shared | Endpoint MSE | 340 | 0.1543 | 0.0082 |
| Shared | Endpoint plus gap | 240 | 0.1543 | 0.0106 |
| Components | Endpoint MSE | 400 | 0.1426 | 0.0098 |
| Components | Endpoint plus gap | 400 | 0.1426 | 0.0116 |

The paired regret delta for removing the gap loss from the shared
head was 0.0000 with a 95% map interval of −0.0237 to +0.0235.
Exact strategic outcomes gave 0.0977 regret. Validation endpoint MSE
for the shared pure-MSE run fell from 0.2310 to 0.1246 by update 400.
After subtracting the slate anchor and training means for each named
goal pair, its conditional effect R² was 0.0195 on the training data
and 0.0082 on the fresh data at the regret-selected update. The
same-pair board shuffle reduced its matched test R² from 0.0081 to
−0.0099. There is a small genuine board-dependent signal. The fit
recovered little of the effect even on the boards it trained on.

The forecast adds the same baseline board change to each goal. A small
head learns the difference from a 256-dimensional pooled board vector,
50 board summary and opportunity values, and the 48-dimensional goal
embedding. The head's linear–ReLU–linear computation can express
board-dependent goal differences through changes in hidden activations.
The current data establish weak effect recovery with either loss. They
leave the relative roles of the pooled representation, the prediction
head, and the available data unresolved.

The old gap loss also used independently estimated pair means. The
forecast anchor projects those means onto a single consistent
three-goal slate. On complete slates the residual discrepancy adds a
constant loss. It can change gradients on incomplete slates. The
normalized discrepancy RMS on incomplete training slates was 0.0303,
against 0.9393 RMS for actual board-dependent effects. Those slates
accounted for 81 of 1,575 training pairs. The effect head continues
to center its predictions across the slate, which makes the output
for a fixed board and goal depend on its companion candidates.

Collected 1,070 branches per opponent in 68 seconds against Strategist
and 83 against Greedy. The fit and evaluation took 22.0 seconds.
Locked checkpoints, curves and paired results are under
`polyfish-rs/diagnostics/strategic_forecast_endpoint_mse_20261210/`.

#### Check access to the move clock in the mid-horizon forecast

Rust writes the current turn divided by 30 in the packed board
observation. Verified the scalar against the recorded turn on 512
training starts and 256 evaluation starts. The structured encoder's
input summary carries it into the 256-dimensional `units256` pooled
board vector. The strategic forecast receives the vector plus
summary and opportunity counts. Its 354 inputs contain no dedicated
clock field outside the pooled vector.

A linear probe fit on 512 starts from 172 maps read the turn from the
frozen pooled vector. Its mean absolute error was 0.42 turns on 256
starts from 128 disjoint maps (R² 0.974), versus 2.68 turns using the
training mean. Editing just the packed clock by ±5 turns shifted the
probe in the expected direction on all 256 positions, by 1.29 turns
on average. This verifies a direct clock path and high readout accuracy
on real boards. The edited positions are synthetic, and the probe
measures access to the clock independently of the trained forecast's
use of it. The model weights stayed frozen.

#### Compare width and depth of the goal-effect MLP

Compared the 32-unit head with a 128-unit single-hidden-layer head
and a two-hidden-layer head of widths 96 and 120. All use ReLU and
the same 354 board-and-goal inputs. The wider and deeper models
have 72,460 and 72,436 trainable parameters including the shared
board forecast, versus 34,732 in the control. Verified identical
initial predictions and shared-board weights at matched seeds.

Used normalized endpoint MSE, one Strategist target per goal, the
same 768 turn starts, the same sampled minibatches, and the same
frozen critic. Two initializations per architecture each ran 800
updates at learning rate 0.0006. Validation selected checkpoints by
recovery of the board-dependent goal effect, after subtracting the
projected prior and training means for the named goal pair. Regret
broke ties. The sealed test comprised 256 fresh starts on 127 maps.

| Goal-effect MLP | Train effect R² at update 800 | Fresh effect R² at selected checkpoints | Fresh regret |
| --- | ---: | ---: | ---: |
| 354 → 32 → 38 | 0.0345 | 0.00102 | 0.1074 |
| 354 → 128 → 38 | 0.0717 | 0.00135 | 0.1035 |
| 354 → 96 → 120 → 38 | 0.0761 | 0.00093 | 0.1133 |

Each row averages the two independent models and evaluates their
decisions separately. The wider model's regret delta versus the
control was −0.0039 (95% map-paired interval −0.0157 to +0.0079).
The deeper model's delta was +0.0059 (−0.0059 to +0.0187).
Validation chose updates 380–420 for the 32-unit models, 220–300
for the 128-unit models, and 160–220 for the two-layer models.
As training continued, validation effect R² fell to around −0.020
in the wider runs and around −0.072 in the deeper runs. The added
capacity improved fitting on seen data and did not improve fresh
effect recovery by a meaningful amount. The frozen critic's regret
using exact strategic states was 0.0547 on the same panel.

Generated 1,063 Rust branches per opponent in 70 and 87 seconds.
Fits and evaluation took 25.4 seconds including loading the forks.
The pilot keeps the 32-unit head as the reference. The experiment is
reproducible with the component forecast runner's `--compare-capacity`
flag. Checkpoints, learning curves and score intervals are under
`polyfish-rs/diagnostics/strategic_forecast_capacity_20261210/`.

#### Train the 128-unit head longer with ReLU and SiLU

Trained the same 354 → 128 → 38 goal-effect MLP from fresh starts
for 1,600 updates at learning rate 0.0006. Only the hidden activation
varied. ReLU and SiLU had identical initial weights at each of two
matched seeds and the same minibatch order. Both used endpoint MSE
on the 768 archived Strategist turn starts, the frozen state encoder
and value reader, and the same shared board forecast architecture.
Saved the predeclared checkpoints at updates 0, 200, 400, 800,
1,200 and 1,600. Selected a second checkpoint for each run by regret
on the original 96 validation starts before opening the test.

| Updates | ReLU validation regret | ReLU fresh regret | SiLU validation regret | SiLU fresh regret |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.1198 | 0.1230 | 0.1198 | 0.1230 |
| 200 | 0.1146 | 0.1230 | 0.1198 | 0.1230 |
| 400 | 0.1120 | 0.1299 | 0.1146 | 0.1406 |
| 800 | 0.1016 | 0.1504 | 0.1354 | 0.1533 |
| 1,200 | 0.0833 | 0.1611 | 0.1328 | 0.1494 |
| 1,600 | 0.0859 | 0.1758 | 0.0990 | 0.1631 |

The table averages decisions made by the two individual models per
activation. The fresh panel had 256 starts on 127 maps. Training
endpoint MSE fell from roughly 0.208 to 0.094 for both activations.
Fresh regret was already flat through update 200 and rose overall
after that. From update 400 to 1,600 ReLU fresh regret increased by
0.0459 (95% map-paired interval +0.0197 to +0.0768). The corresponding
SiLU increase was 0.0225 (−0.0039 to +0.0551). The validation-selected
checkpoints landed late, at 1,380–1,480. Their fresh regret was 0.1758
for ReLU and 0.1709 for SiLU (SiLU minus ReLU interval −0.0256 to
+0.0148). The frozen critic gave regret 0.0820 on exact summaries.

Both activations reached positive board-dependent effect R² on fresh
maps at update 200 (0.0064 and 0.0076). At update 1,600 it was −0.0978
and −0.1265, while training effect R² reached about 0.11. The widening
gap between fit and fresh goal effects is consistent with overfitting.
The validation regret dips did not carry to fresh boards. Paused the
128-unit training after this comparison and kept ReLU as the
reference activation.

Generated 1,060 Rust branches per opponent in 69 seconds against
Strategist and 88 seconds against Greedy. Fitting and evaluation took
30.8 seconds. The trainer's `--compare-activations` flag reproduces the
comparison. Saved locks, training histories, milestones, and the regret
plot under `polyfish-rs/diagnostics/strategic_forecast_activation_20261210/`.

#### Refresh the five-turn forecast corpus with 1,024 self-play games

The longer 128-unit experiment reused 768 roots. Generate two new batches
of 512 on 11×11 Drylands in Might mode with a 30-turn cap. Use the frozen
goal-free `actor_960.pt` in both seats at temperature 0.5. Run each batch
in four 128-game processes. This produces the starting boards for the
forecast experiment. Exact branches from those boards use the frozen
restricted actor, the fixed five-turn goal slate, and Strategist replies.

Preassign map seeds 96588000–96589023 to 819 training, 102 validation,
and 103 test games. Keep all turns and alternatives from a map together.
Sample eligible roots from turns 3 through 18, spread across maps.
Retain the complete traces and exact goal branches in compressed files.
The corpus builder stores compact 38-field forecast targets and checks
the checkpoint and split identities before handing them to the trainer.

The Metal smoke run collected eight complete games. Exact Rust replay of
four nonconsecutive seeds with their original tribe pairs yielded six
roots and 18 branches. The prepared tensors round-tripped and the updated
reader matched the saved shortlist, outcome, and context tensors on
the older two-opponent format.

Both self-play batches finished in 630.1 and 652.8 seconds and produced
37,799 turns and 292,717 actions. Lossless recompression reduced the
game archive from 929 MB to 561 MB. The split index links to the same
archives, avoiding duplicate copies of the traces.

| Split | Maps | Recorded turns | Fork starts | Exact goal futures | Starts with differing game results |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 819 | 30,229 | 1,638 | 4,914 | 528 |
| Validation | 102 | 3,585 | 204 | 612 | 50 |
| Test | 103 | 3,985 | 206 | 618 | 65 |

Rust verified identical starting observations and legal lists across
each set of alternative goals. The 17 label shards used 480.4 seconds
summed across concurrent workers. The abbreviated branches preserve
terminal outcomes when the game ends before the fifth exchange.
Otherwise, the snapshot follows the fifth opponent reply, and the
same Strategist continuation on both seats supplies the game result.

The ready-to-train files and split manifests are under
`polyfish-rs/diagnostics/strategic_self_play_1024_20261210/`. The
component trainer accepts the `prepared` directory through
`--prepared-corpus`. Verified all split counts, checkpoint hashes,
and zero shared map seeds across the three splits. A 128-unit,
endpoint-MSE update ran successfully on training data. The validation
and test sets remain unscored.

#### Fit the 128-unit predictor on the refreshed corpus

Ran two matched ReLU initializations for 1,600 updates at learning rate
0.0006. Both used endpoint MSE, a batch size of 64, and the same frozen
board encoder and goal embeddings. Fit the shared exact-state critic on
the new training split. Selected each forecast checkpoint by validation
regret and evaluated the locked choices on 206 starts from 103 test
maps. Saved the fit, histories, and Matplotlib plot under
`strategic_self_play_1024_20261210/fit_width128/`. Training and
evaluation took 5.5 seconds after the corpus had been prepared.

| Initialization | Selected update | Validation regret | Test endpoint MSE | Test regret | Test goal-effect R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| 127 | 560 | 0.0637 | 0.1104 | 0.1359 | 0.0096 |
| 811 | 1,300 | 0.0784 | 0.1051 | 0.1238 | −0.0117 |

Mean validation MSE fell from 0.1673 to 0.1002. Mean validation
goal-effect R² peaked near 0.006 and ended near −0.026. The exact-state
critic scored 0.0655 regret on the same test forks. The endpoint fit
continued to improve as goal-specific accuracy declined, so paused
further training. This run measures held-out behavior on the new
corpus. It does not isolate a corpus-size effect from the change in
maps and critic compared with the earlier activation experiment.

Removed 192 generated Stage B action-dependency feature tensors and
2,048 A1 self-play traces from rounds 01–04 of the December 8 continual
run after approval. Recovered about 3.9 GiB and retained the feature
metadata, checkpoints, and reports. Verified the new 1,024-game
corpus and its fit after cleanup.

#### Train the 128-unit forecast through the frozen critic

Compared endpoint MSE with expected terminal-outcome regret plus
0.1 times the same normalized endpoint MSE. Each slate's costs were
its best recorded outcome minus each goal's outcome. Took a softmax
over frozen critic logits at temperature 1 on the bounded predicted
summaries. The 528 training slates with distinct outcomes supplied
the decision gradient. Retained the endpoint loss for all 1,638
training starts.

Kept the 1,024-game corpus, critic, two initializations, 1,600
updates, batch size 64, learning rate 0.0006 and validation selection
rule fixed. The rerun reproduced the MSE controls' selected updates
and test scores and the previous critic's checkpoint hash. Checked
that tied slates have zero decision gradient and the frozen critic
still sends gradients to the forecast. Training and evaluation took
17.9 seconds.

| Objective | Selected updates | Validation regret | Test regret | Test endpoint MSE | Test goal-effect R² |
| --- | --- | ---: | ---: | ---: | ---: |
| Endpoint MSE | 560, 1,300 | 0.0711 | 0.1299 | 0.1078 | −0.0010 |
| Expected regret and endpoint MSE | 1,300, 1,520 | 0.1005 | 0.1032 | 0.1278 | −0.3206 |

On the reused holdout of 206 starts across 103 maps, the paired
test regret change was −0.0267 (95% map bootstrap interval −0.0595
to +0.0049). Across both initializations, 26 decisions improved
and 12 worsened. The frozen critic on exact states gave 0.0655
regret. Bounded test endpoint MSE rose from 0.1064 to 0.1231.
The critic's logit and probability argmax agreed on every test
start for all four checkpoints.

Mean training expected regret fell from 0.1396 to 0.0992 with the
decision loss. Validation expected regret went from 0.1065 to
0.1078. The test decision estimate favors the new loss, but the
interval includes zero and the forecast and validation regret both
regressed. Kept the endpoint-MSE reference and paused the decision
loss. Artifacts and curves are in `strategic_self_play_1024_20261210/
fit_expected_regret/`. The trainer's `--compare-decision-loss`
flag reproduces the comparison. The Python suite ran 187 tests
with one skip and no failures.

#### Increase the weight on five-turn forecast fidelity

Sweep weights 0.3, 1, 3 and 10 in expected regret plus weighted
endpoint MSE. Reuse the frozen critic and the previously reproduced
MSE-only checkpoints. Match the two initializations, 1,600 updates,
minibatch order and learning rate. On each initialization, prefer
checkpoints within 2% of the control's bounded endpoint MSE and
within 0.01 of its goal-effect R². Minimize greedy validation regret
within those bounds. Average the two decisions' regrets to pick a
single eligible weight. If none meets both fidelity bounds, take
the lowest-MSE arm as a diagnostic.

Lock the choice and checkpoint hashes before loading confirmation
labels. Reserve 256 new self-play maps, seeds 96590000–96590255, in
11×11 Drylands Might with the established tribe rotation and turn
limit. Produce two five-exchange fork starts per map with the frozen
actor and Strategist replies. Score the locked weight and MSE-only
control on the same fresh starts. Compare greedy regret with a
map-paired interval and report forecast fidelity on those starts.

| Endpoint MSE weight | Validation regret | Bounded endpoint MSE | Goal-effect R² |
| --- | ---: | ---: | ---: |
| MSE only | 0.0711 | 0.1014 | −0.0071 |
| 0.3 | 0.0956 | 0.1078 | −0.3522 |
| 1 | 0.0980 | 0.1031 | −0.2855 |
| 3 | 0.1005 | 0.1017 | −0.1457 |
| 10 | 0.1005 | 0.1041 | −0.0111 |

No larger weight met both validation fidelity checks across the
two initializations. The 3× arm had the closest endpoint MSE, so
locked it as the diagnostic choice under the fallback rule. The
10× arm nearly recovered baseline goal-effect R², with higher MSE
and regret. The sweep took 38.6 seconds.

Generated 256 fresh games in 303.8 and 356.9 seconds. Rust verified
512 fork starts and 1,536 exact goal continuations, with differing
game results at 151 starts. On those maps, regret was 0.1318 for
MSE alone and 0.1294 for 3×, a paired change of −0.0024 (95%
interval −0.0220 to +0.0171). Bounded MSE was 0.1135 versus
0.1125. Goal-effect R² was +0.0022 versus −0.1274. The exact-state
critic scored 0.0674 regret. Kept the MSE-only reference. Saved the
selection lock, validation plot and confirmation report under
`polyfish-rs/diagnostics/strategic_mse_weights_20261211/`.

#### Remove endpoint MSE from the five-turn scoring experiment

Ran a separate 0× MSE arm with the same critic, starts, update
budget and initializations. Select by greedy validation regret,
with lower expected validation regret breaking ties. Goal-effect
R² and endpoint error serve as diagnostics for this arm. The
selected runs averaged 0.1066 validation regret versus the
MSE-only control's 0.0711. Expected training regret fell from
0.1396 to 0.0951 by update 1,600. Mean validation expected regret
rose from 0.1065 to 0.1121. Bounded validation endpoint MSE was
1.1607 at the selected checkpoints. The fit took 9.3 seconds.
Paused after validation and saved checkpoints and histories in
`strategic_mse_weights_20261211/regret_only/`. The locked 256-map
confirmation evaluated the 3× arm and its control.

The one-turn world-model predictor still matches its forecast to
encoded observed successors with latent MSE. Its actor conditioning
uses the predicted strategic vector. The five-turn decision-only
ablation changes neither of those paths. The Python suite passed
with one skip across 187 tests.

#### Refresh self-play twice for regret-only overfitting

Generate two batches of 512 new 11×11 Drylands Might games using
the same frozen self-play actor, temperature 0.5 and 30-turn cap.
Reserve map seeds 96591000–96592023. In each batch, allocate 384
maps to training and 128 to sealed confirmation. Keep the original
102-map validation set for checkpoint selection across every fit.
Generate two five-exchange starts per map with the frozen planned
actor, Strategist replies and the existing candidate slate.

Compare pure regret fits on each round's newly generated examples
and on the original training set plus every fresh training round
to date. Start each fit from the same two initializations and use
1,600 updates at learning rate 0.0006 with batch size 64. Freeze the
critic, encoder and normalization and goal priors from the original
training data. Select on greedy validation regret with expected
validation regret as tiebreaker. Keep the original MSE-only and
regret-only checkpoints as controls.

Lock every model identity before scoring either fresh test block.
The primary comparison is round-two cumulative versus the original
regret-only fit on the pooled held-out roots. Compare fresh-only,
cumulative and MSE controls on those same roots, with map-paired
intervals. Record separate expected regret curves and greedy goal
choices to distinguish overfitting from a mismatch between the
training objective and greedy inference.

Cycle one supplied 768 training starts, with 245 starts having
different outcomes across goals. Its validation-selected fresh-only
fits reached 0.0831 expected regret at update 220 and ended at
0.1112. The cumulative fits reached 0.0870 at update 700 and ended
at 0.1043. Both selected 0.0711 greedy validation regret, matching
the MSE reference. The fixed starting validation expected regret
was 0.1065 in both arms. These are validation results. The two
confirmation blocks stay sealed until cycle two is locked.

The two batches generated 1,024 games, 37,007 turns and 285,587
actions in 2,832.6 seconds of self-play. Each batch yielded 768
training starts and 256 test starts. The largest pool had 1,587
training maps, 3,174 starts and 1,007 starts with differing game
results across goals. The eight matched fits took 36.0 seconds
in total. Verified the Python suite with 187 tests and one skip.

| Regret-only fit | Training starts | Selected updates | Selected validation expected regret | Validation expected regret at 1,600 | Selected greedy validation regret | Fresh greedy regret |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Original | 1,638 | 1,580, 1,340 | 0.1103 | 0.1121 | 0.1066 | 0.1240 |
| Cycle 1 fresh only | 768 | 220, 220 | 0.0831 | 0.1112 | 0.0711 | 0.1328 |
| Cycle 1 cumulative | 2,406 | 700, 700 | 0.0870 | 0.1043 | 0.0711 | 0.1328 |
| Cycle 2 fresh only | 768 | 360, 700 | 0.0905 | 0.0980 | 0.0870 | 0.1196 |
| Cycle 2 cumulative | 3,174 | 440, 380 | 0.0999 | 0.1094 | 0.0907 | 0.1211 |

The test covers 512 starts from 256 new maps, with 151 decisive
slates. MSE-only regret was 0.1382 and the same critic on exact
futures gave 0.0742. In the primary comparison, cycle-two
cumulative regret changed by −0.0029 versus original pure regret
(95% map-paired interval −0.0273 to +0.0210). Relative to MSE-only
the change was −0.0171 (−0.0391 to +0.0054). Cycle two fresh-only
and cumulative were within 0.0015 of one another. The two
initializations made their decisions separately before averaging.

The cycle-two cumulative arm reduced training expected regret
from 0.1390 to 0.1064 while validation rose from 0.1065 to 0.1094
by the final update. All four refreshed arms lost some validation
improvement between their selected checkpoints and the end of
training. Cycle-one arms chose only Expand and Defend Capital
on the held-out goals. Cycle-two cumulative changed 593 of 1,024
choices relative to the original regret-only model with nearly
flat regret. Additional same-policy data did not establish a
generalization gain, so paused further pure-regret training.
The archived corpus, validation locks, curve and confirmation
report are in
`polyfish-rs/diagnostics/strategic_fresh_cycles_20261211/`.

#### Audit the exact five-turn critic's input and capacity

The frozen critic scores each goal's exact 38-field T+5 summary
with a 38 → 32 → 1 MLP. Its input tensor for the 512 starts is
512 × 3 × 38. The final continuation results supply the 512 × 3
labels. The original critic reproduces 0.0742 regret, with 38
units of missed outcome across the panel.

Compared widening the hidden layer to 128, adding the 38
starting-board summary fields to that wider critic, and fitting
the original 32-unit architecture on the cumulative 3,174 starts.
Each new arm used seeds 251 and 811 and the original 240-update
BCE and live-pair ranking objective. The start channels used
scales from original training maps. All checkpoints were chosen
on the same original validation set before scoring archived
test forks. The test panel was used in the preceding experiment.

| Critic | Input fields | Validation regret | Archived exact regret | Paired change from reference (95% interval) |
| --- | ---: | ---: | ---: | --- |
| Frozen reference | 38 | 0.0343 | 0.0742 | |
| Wider | 38 | 0.0294 | 0.0752 | +0.0010 (−0.0088 to +0.0117) |
| Wider with start summary | 76 | 0.0331 | 0.0698 | −0.0044 (−0.0146 to +0.0054) |
| More data | 38 | 0.0319 | 0.0757 | +0.0015 (−0.0029 to +0.0059) |

Starting context gave the lowest point estimate. All three
paired intervals include zero. Kept the existing critic. The
experiment took 4.1 seconds. Checkpoints and reports are under
`polyfish-rs/diagnostics/exact_strategic_critic_20261211/`.
The Python suite ran 187 tests with one skip and no failures.

#### Locate the missed outcomes with the frozen exact critic

Replayed the archived critic on the two test splits under
`strategic_fresh_cycles_20261211/` and reproduced 38/512 regret.
Among 151 starts with different eventual results, the critic missed
a best result 43 times. There were 33 full-point and 10 half-point
misses. Only one miss had identical 38-field inputs for the chosen
goal and a better goal. Distinct inputs can still omit decisive facts.

| Gap between top two sigmoid scores | Starts with differing results | Misses | Outcome points missed |
| --- | ---: | ---: | ---: |
| Below 0.05 | 56 | 22 | 20 |
| 0.05 to below 0.15 | 41 | 12 | 11 |
| At least 0.15 | 54 | 9 | 7 |

On 120 starts where all three games were still live at exchange five
and final results differed, the critic missed 39 times for 34.5
points. These are descriptive checks on the previously scored panel.
No changes to the critic or planner.

#### Train the five-exchange critic on expected regret alone, December 12

Test whether replacing outcome BCE and live-pair ranking with expected
regret over the three goals lowers exact regret toward 0.05. Use the
same 38 → 32 → 1 critic, 240 AdamW updates, initializations 251 and
811, and the same 204 validation starts. Compare matched losses on
1,638 training starts and repeat on the cumulative 3,174. Select by
validation argmax regret with expected regret breaking ties. Keep all
frozen checkpoints intact. Score the archived 512 starts on 256 maps
using both realized summaries and the two frozen cycle-two cumulative
forecasts. Compare paired decisions by map and verify the historical
critic separately. These maps have already been examined.

The first pass selected checkpoints using sigmoid scores. On the
larger pool this rounded different logits to identical scores, changing
26 of 1,024 exact choices versus argmax on raw scores. Its raw-score
exact regret was 0.0693 and forecast regret was 0.1221. The smaller
pool reached 0.0684 and 0.1206. Recorded this 4.4-second audit in
`polyfish-rs/diagnostics/exact_critic_regret_20261212/`.

Reran both losses with raw scores for single-opponent selection and
evaluation. The control fits used the same validation criterion as
regret-only. Averaged the decisions from two initializations, crossing
each with both frozen forecasts. The original single-checkpoint
reference reproduced 0.0742 exact and 0.1211 forecast regret.

| Training starts | Input | Matched control | Regret only | Paired change by map, 95% interval |
| ---: | --- | ---: | ---: | --- |
| 1,638 | Exact | 0.0747 | 0.0684 | −0.0063 (−0.0215 to +0.0088) |
| 1,638 | Forecast | 0.1206 | 0.1206 | 0.0000 (−0.0137 to +0.0137) |
| 3,174 | Exact | 0.0757 | 0.0684 | −0.0073 (−0.0210 to +0.0063) |
| 3,174 | Forecast | 0.1218 | 0.1226 | +0.0007 (−0.0100 to +0.0117) |

The original pool selected regret-only updates 20 and 40, the larger
pool 20 and 240. Mean training expected regret on the larger pool
fell from 0.1482 to 0.0671 and validation expected regret from 0.1118
to 0.0424. Mean validation argmax regret was 0.0331 at the selected
checkpoints and 0.0368 at the end. Exact regret remained above 0.05,
the intervals include zero, and forecast decisions showed no gain.
Paused further training. Expected regret is now the default for new
38-field critic fits. The actor, predictors and deployed hierarchy
remain frozen. The final audit took 4.1 seconds. Checkpoints, validation
histories and comparisons are in
`polyfish-rs/diagnostics/exact_critic_regret_20261212_raw/`.
The Python suite ran 190 tests with one skip and no failures.

#### Test the decision turn, military balance and settlement risk, December 12

Keep the exact 38-field regret-only control, same two seeds, 240 updates,
1,638 starts for critic training and 204 for checkpoint selection. Compare
the current turn, then aggregate military balance, city value and
reinforcement-aware city risk. Also test an eight-dimensional learned
summary of the visible sites alongside the named inputs. No remaining
duration or target unit identities. Evaluate each arm on the same previously
scored 512 starts only after locking validation results. Aim for exact
regret below 0.05 and report map-paired changes from control. Hold the
forecaster, goal proposals and policies fixed.

Fit the separate city-loss probe on the two fresh-cycle training splits
only, disjoint from critic training, validation and evaluation. Compare
enemy proximity alone to pressure with and without friendly support on
the same observed cities, using subsequent ownership over two exchanges.
Use Brier error and check whether predicted danger decreases when we add
nearby relief in a controlled example. A better city forecast and better
goal choices are separate tests.

The first seven-arm comparison picked hybrid on validation. It missed the
test target. Turn plus army had the lowest test point estimate, so run an
exploratory transfer check on the same panel. Fit one small separate
two-output head per initialization for health-weighted friendly and visible
enemy army totals. Give it only current board inputs, turn and goal. Select
by validation error and pair each with the corresponding frozen 38-field
predictor. Reuse all locked critics. This follow-up cannot confirm a gain
on independent maps.

**Results.** The encoder already receives the turn, as verified by the
earlier clock probe. The additional field is the original decision turn
shared across goals, so earlier endings cannot reveal the outcome via
the clock. Army strength sums unit star cost times current HP fraction
on each side, using visible enemies only. The third military field is
the difference. No individual unit prediction is required.

For each observed settlement, use city level (one for a neutral site)
plus the count of other known targets within three tiles uniquely
served by this production site. Compute that number separately from
each side's observed holdings. For neutral importance use all nearby
observed sites. These are provisional weights, with no direct estimate
of the causal win benefit of keeping a particular city. The hybrid
also learns eight pooled values from per-site inputs, including level,
walls, ownership, capital status, both valuations, pressure and relief.
The extra inputs start with zero weight so the 38-field scores are
identical across variants at initialization.

| Exact critic inputs | Validation regret | Archived regret | Decisive, all live |
| --- | ---: | ---: | ---: |
| 38 fields | 0.0319 | 0.0684 | 0.2688 |
| Plus decision turn | 0.0319 | 0.0684 | 0.2688 |
| Turn and army | 0.0343 | 0.0645 | 0.2563 |
| Turn, settlements and risk | 0.0270 | 0.0757 | 0.3021 |
| Turn, army and settlements | 0.0270 | 0.0742 | 0.3000 |
| Turn, army, settlements and risk | 0.0270 | 0.0747 | 0.3021 |
| All features plus eight learned site dimensions | 0.0245 | 0.0718 | 0.2854 |

The validation-selected hybrid changed regret by +0.0034 versus the
control, with a map-paired 95% interval of −0.0122 to +0.0186. The
army arm changed it by −0.0039 (−0.0127 to +0.0044). Directly adding the
turn changed three of 1,024 exact choices, all with tied results.

The logistic city probe fitted 17,655 owned-city windows from the
separate 768 training maps, including 979 losses. A loss was a change
away from friendly ownership at either of the following two observed
replies, or up to earlier game end. The input snapshots were taken
after replies one and three. Estimate support from garrison durability,
walls and friendly attack power within geometric range, including
movement for Dash units. A monotonic constraint prevents additional
support at fixed pressure from increasing predicted danger. This does
not model path blocking, road movement or exact combat sequences.

On 5,796 archived test windows with 382 losses, probability MSE
(Brier) was 0.03032 using distance, 0.02786 with opposing pressure
and 0.02728 with friendly coverage. Bootstrapping 256 map seeds gave
95% intervals of −0.00465 to −0.00153 versus distance and −0.00134
to +0.00027 versus opposing pressure. On validation, pressure alone
scored 0.02676 versus 0.02756 with support. Already besieged cities
lost ownership in 196 of 208 test windows. In a synthetic position,
adding one catapult and two riders moved predicted risk from 31.5%
to 12.9% for an adjacent giant and from 99.0% to 94.8% with the
giant on the city. These illustrate model sensitivities only.

The military forecasters selected updates 200 and 240. Friendly and
visible enemy errors were 5.22 and 6.79 health-weighted stars versus
6.79 and 8.88 for carrying present strength forward. On 1,154 live
goal pairs, squared error fell by 24.7% and 0.5% versus zero effect.
Against the training average for the same pair of goals, changes were
6.3% better for friendly and 0.9% worse for visible enemy strength.
Forecast regret was 0.1206 for both control and turn, 0.1218 with
predicted military strength (+0.0012, paired 95% interval −0.0037
to +0.0061). Settlement and hybrid forecasts were not trained. Pause
at the gap between the auxiliary forecasts and the ranking task.
No deployed changes or arena claim.

Preparation took 10.5 seconds, critic comparison 7.2 seconds, military
transfer 6.1 seconds. Run `scripts/audit_strategic_sites.py` in stage
order `prepare`, `fit`, `army`, `verify` with the original 1,024-game
directory, the fresh-cycle directory and a new output directory.
Checkpoints, loss histories and results are under
`polyfish-rs/diagnostics/strategic_sites_20261212/`. Python ran 195
tests with one skip. The Rust unit table example compiled and ran.

### 2026-12-12 — Do the village scores capture development and capital access?

Checked the 1,638 training starts in `strategic_self_play_1024_20261210/forks.json`.
At 72 starts the player saw at least two neutral villages. Of 78 within-board
pairs, 27 tied on all three `strategic_site_features.py` value fields. Only
three tied pairs had all eight neighbors observed at both sites. These are
examples of missing distinctions, too few to estimate their effect on play.

* At `96588094:9:2`, tiles 30 and 74 each scored (1, 3, 3). Both were six
  tiles from capital 79 and three from center 60 by Chebyshev distance.
  The eight neighbors included three and six unclaimed forests respectively.
* At `96588322:12:1`, tiles 57 and 91 also scored (1, 3, 3). They were
  three and six tiles from capital 24 respectively.

Used the starting observations only, counting known forest tiles with no
owner in the adjacent ring. Those counts do not establish a legal growth
path or a preferred move. This check covers the three hand-built values.
There was no critic fit, game replay, or change to the live model.

#### Two-sided settlement values on exact five-exchange forks, December 12

Before fitting, fix the primary comparison to the richer settlement critic
versus the 38-field critic. Compare also with turn plus army, the earlier
hybrid, and the same richer architecture with explicit denial terms masked.
Use the archived 1,638 training starts, 204 validation starts, 240 full-batch
updates, seeds 251 and 811, expected regret only. Select each checkpoint by
validation argmax regret with expected regret as tiebreaker. Freeze selections
before scoring the previously used 512 starts on 256 held-out maps. Report
the paired change by map and check decisions with different outcomes where
all three futures are still live. Target regret below 0.05. Treat a gain as
exploratory until independently replicated. Keep the predictor and live
policies frozen. Check whether the two earlier village pairs separate.

**Experiment.** Each endpoint comes from the Rust continuation as observed
by the acting side after up to five exchanges. One shared 30 → 12 → 1 MLP
produces a positive internal score for each side at each visible site. Eight
pooled quantities capture holdings, loss exposure, neutral opportunities and
denial. Their contributions to the decision are learned from the same
terminal regret labels as the control. The masked arm removes the two
explicit denial terms and the opponent gain on a threatened city. It still
sees the opponent's actual holdings. Neither score is calibrated in wins.

Inputs include the decision clock, capital anchors, centrality, nearby
territory and roads, production coverage, observed access, level, walls,
development prospects and a population gap to a giant. Count visible
eligible neighbors in the first ring. Growth and distance are proxies,
without legal construction, travel or cost simulation. Restore the public
matchup from the split manifest after checking seat and packed tribe bits.
Use our tech graph, enemy starting tech and development evidence from
visible buildings. Buildings can change hands. Keep enemy research and
unrevealed resources out. Reuse the fitted city-loss probe only on our
held cities. The initial capital anchor stays fixed across branches.

| Exact critic | Selected updates | Validation regret | Archived regret | All live, decisive |
| --- | --- | ---: | ---: | ---: |
| 38 fields | 20, 40 | 0.0319 | 0.0684 | 0.2688 |
| Turn and army | 20, 100 | 0.0343 | 0.0645 | 0.2563 |
| Earlier hybrid | 240, 220 | 0.0245 | 0.0718 | 0.2854 |
| Rich settlement, explicit denial masked | 240, 240 | 0.0221 | 0.0796 | 0.3229 |
| Rich settlement, two-sided | 240, 140 | 0.0221 | 0.0776 | 0.3125 |

The original three arms reproduced their previous validation selections
and archived scores. The masked arm won the validation tiebreak. The
two-sided arm's mean training expected regret fell from 0.1488 to 0.0531
at update 240 and validation expected regret from 0.1118 to 0.0298.
Argmax regret for seed 811 rose from 0.0221 to 0.0270 after its selected
update despite this. On the archived panel the two-sided arm changed
regret by +0.0093 versus the control (map-paired 95% interval −0.0034 to
+0.0225), and −0.0020 versus masked (−0.0073 to +0.0034). Of 151 starts
with different outcomes, 120 had all three branches live at five exchanges.
Across both initializations, 16 choices improved and 28 worsened against
control. In 10 improvements and 23 regressions the two picks left us
holding identical sets of cities. Stop before forecast transfer.

**Diagnostic.** Both fits assigned the larger internal friendly score to
the six-forest site on 96588094. The two fits disagreed on the closer
site on 96588322. A score difference does not isolate a forest effect.
Of 1,638 training starts, 528 had different terminal labels and 465 had
a live pair with different labels. Among those pairs, 246 starts showed
different friendly holdings, 24 showed equal city counts with different
holdings and 35 showed opposite control of a village visible as neutral at
the start. Only 72 starts had two or more known neutrals. In just one
start did a branch hold A without B while another held B without A for
two such sites. That pair tied. Validation and test had no such swaps.
There is indirect supervision for settlements but no decisive comparison
of that particular tradeoff. The archive cannot establish why the richer
critic failed. Next collect matched priorities for A, B and delay at
starts with two contestable sites, retaining failed attempts.

Run `scripts/audit_settlement_value.py` from `polyfish-rs` with
`--original diagnostics/strategic_self_play_1024_20261210`,
`--cycles diagnostics/strategic_fresh_cycles_20261211`,
`--previous diagnostics/strategic_sites_20261212` and a new `--output`
directory. Repeat with `--diagnose` to count contrasts. This run took
65.4 seconds through evaluation. Checkpoints, histories, paired decisions,
report and signal counts are in `diagnostics/strategic_settlement_20261212/`.
Python ran 202 tests with one skip. No live policy changes or arena run.

#### Targeted village priorities on matched forks, December 12

Scanned 74,806 starts across 2,048 archived games. Select one start per
map from observations and legal lists only. Require two unoccupied
known neutral sites, a shared unit with distinct legal steps closer to
each and at most three tiles left after each step. Prefer unambiguous,
shorter routes. Root IDs replay through Rust. Keep failed pursuits,
early endings, both-site captures and ties. Never prohibit the second
village. Use the original map partitions (330 train, 21 validation,
73 test). No use of the fixed arena seeds.

Keep the same initial hierarchy choice in all three branches when
eligible, otherwise use the ordinary learned turn planner. In A and B,
reserve one legal first move per turn for the requested site while
neutral, starting with the same unit. Prefer the closest landing, with
the previous scout breaking ties. Match a compatible order when possible.
This is a controlled intervention on play, not free actor adherence.
Keep the actor frozen for the remaining decisions. C has no intervention.
Use Strategist replies, and after up to five exchanges use the existing
Strategist continuation on both seats through game end. The first 36
maps yielded seven direct swaps, three with differing terminal labels.

Resume the exact two-sided critic and the 38-field control for 240 updates
at 0.0003, seeds 251 and 811. Compare frozen weights, equal-budget replay,
and equal parts targeted and original starts. Select checkpoints by the
mean of validation regret on the targeted and general slates, breaking
ties with expected regret. The primary contrast is the two-sided mixed
arm versus continued replay on held-out targeted starts. Check general
regret separately on the usual 512 starts, with paired intervals by map.
Keep the forecast and live policies unchanged.

The first fit selected update zero for both mixed settlement models.
Village training regret fell, validation choices stayed flat and the
ordinary validation choices worsened. Repeated the identical 240-update
schedule to save the last weights as a diagnostic. That comparison showed
a possible gain on general maps despite worse village ranking. Before
checking further, freeze both final fits and compare them against replay
and frozen weights on the original corpus test maps, excluding all maps
selected for village forks and all previously scored fresh-cycle maps.
This is an exploratory check on archived data.

**Collection.** The scan found 2,039 starts with multiple neutrals through
turn 25 and 675 eligible starts on 424 maps. Replayed and checked the legal
lists and observations in the existing Rust engine. All 1,272 branches
finished. The selector took 19.7 s and the 14 compressed shards took 147.4 s
in total excluding process startup. Of 1,938 priority commands, 967 changed
the actor's first choice after assignment. Original strategy was the
hierarchy's preferred commitment when eligible (364 starts) and the
ordinary turn planner otherwise. None of the summaries use hidden resources
or technology as model inputs.

| Split | Starts | Any differing result | A vs B differs | Direct swaps | Swaps with different result |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 330 | 87 | 75 | 53 | 10 |
| Validation | 21 | 3 | 3 | 2 | 1 |
| Test | 73 | 20 | 17 | 11 | 1 |

At the fifth reply or earlier termination, we held the requested village
703/848 times (82.9%), versus 442/848 (52.1%) when prioritizing its
alternative and 582/848 (68.6%) in C. A direct swap requires A alone of
the two held in the A branch and B alone held in B. This estimates the
effect of pursuing a site, including the cost of the route and subsequent
choices. It does not isolate the causal value of ownership.

On held-out seed 96591781, seat two, turn two, the scout on 59 could
pursue 35 or center 60. At five exchanges both paths held two cities
earning seven stars per turn. The 35 path had six units but the enemy
held 60, and we lost to capital capture on turn 18. The 60 path had four
units, 35 remained neutral and we won by capital capture on turn 15.
The original strategy also held 60 and won. Both initial and final
two-sided fits picked 60. This was the only decisive direct test swap.

**Training.** Used 512 slates per update, 256 common replay examples
plus 256 more replay or 256 targeted examples. The mixed settlement
model's mean expected training regret on targeted positions went from
0.0511 to 0.0302 and argmax regret from 0.0477 to 0.0265. Corresponding
validation losses went from 0.0474 to 0.0481 with argmax regret stuck
at 0.0476. Validation selected updates 0/0 for mixed and 240/40 for
replay. Both selected arms matched frozen village regret of 0.0548.
On general starts they scored 0.0776 and 0.0781 respectively, compared
with frozen 0.0776. The 38-field baseline selected updates 240/20 for
mixed and 20/60 for replay. Both scored 0.0753 on villages and 0.0679
on general starts. The follow-up reproduced all selected model scores.

| Final weights at 240 updates | 73 village starts | 512 general starts | 174 separate general starts |
| --- | ---: | ---: | ---: |
| Two-sided, frozen | 0.0548 | 0.0776 | 0.0704 |
| Two-sided, continued replay | 0.0616 | 0.0791 | 0.0747 |
| Two-sided, mixed data | 0.0685 | 0.0674 | 0.0675 |
| 38 fields, frozen | 0.0616 | 0.0684 | 0.0675 |
| 38 fields, continued replay | 0.0890 | 0.0645 | 0.0661 |
| 38 fields, mixed data | 0.0753 | 0.0684 | 0.0675 |

At the final update mixed minus replay for the two-sided critic was
+0.0068 on villages (map-paired 95% interval 0 to +0.0205) and −0.0117
on general starts (−0.0215 to −0.0034). The latter was exploratory.
Of the original 103 test maps, 87 were outside the targeted panel and
the other general benchmark. The same comparison there was −0.0072
(−0.0172 to +0.0014). The simple frozen 38-field model matched the
final mixed settlement critic on that check. No demonstrated village
improvement. Pause for sparse validation and deteriorating generalization.
No production switch, learned forecast changes or arena evaluation.

Artifacts under `polyfish-rs/diagnostics/village_priorities_20261212/`
include `panel.json`, `forks/`, `fit/` and `fit_diagnostic/`. Run
`scripts/village_priority_panel.py`, `scripts/collect_village_priorities.py`
and `scripts/train_village_priorities.py` in order. Use the two earlier
archive directories with `--original` and `--cycles`, the settlement
experiment with `--previous`, and `--check-transfer` on the saved fit.
Training and evaluation took 16.2 s initially and 18.3 s in the diagnostic
repeat. The full Python suite ran 207 tests with one skip.

#### More independent village choices, December 12

The earlier **training** set had 182 starts with another friendly unit
adjacent to a candidate village. Three produced direct swaps and none
changed the final result on a swap. With the nearest other friendly two
tiles away the counts were 72, 21 and 2. At least three tiles away they
were 76, 29 and 8. Use this last constraint to collect more examples
before observing any continuation. A direct swap means we held only A
of the two sites when prioritizing A, and only B when prioritizing B,
at the fifth reply or earlier termination. A decisive swap additionally
requires different final win/draw/loss results.

Collect a separate corpus of Strategist openings in 30-turn, 11×11 Might
games with fog. Screen the first eligible observed position per seed
through turn 9 with two visible empty villages within four tiles of the
same scout. Require different legal approach moves and at most three
tiles remaining after either step. Discard a map if the first coarse
match fails this check. Hash map seeds to 80/10/10 partitions, stopping
each at 3,072/384/384. Keep the twelve rotating matchups. Exclude both
old corpora and the fixed arena. The change in opening policy and the
distance filter together make this a targeted set. The sampling rate
does not estimate how often the learned agent encounters this choice.

Recreate the position in Rust and verify the observed board and legal
list against the screening hash. Follow the earlier A/B/unmodified
protocol with the same frozen agents. Retain all three trajectories,
including missed captures and ties. Compare the same two exact critics,
initial checkpoints, seeds, 240 updates, batch composition, validation
selection and primary comparison as above. Also report the better of
A and B on decisive swaps alone, ignoring the unmodified option there.
Keep general validation and testing separate. Do not tune the predictor
or promote weights from this data check.

Reproduction from `polyfish-rs` with the training environment active
and the profiling build of `world_pilot` with `world-pilot,metal-eval`

```sh
python scripts/scan_village_openings.py --output diagnostics/village_expansion_20261212 --train 3072 --validation 384 --test 384
python scripts/collect_village_priorities.py --panel diagnostics/village_expansion_20261212/panel.json --output diagnostics/village_expansion_20261212/forks --lanes 5 --batch 48 --workers 2 --threads 1
python scripts/train_village_priorities.py --root diagnostics/village_expansion_20261212 --output diagnostics/village_expansion_20261212/fit --original diagnostics/strategic_self_play_1024_20261210 --cycles diagnostics/strategic_fresh_cycles_20261211 --previous diagnostics/strategic_settlement_20261212
```

**Collection.** Screened 52,224 seeds starting at 98,100,000 in 85.6 s.
All 3,840 matched starts replayed with identical observations and legal
lists. Completed and checked 11,520 branches in 80 gzip shards (108.9 MB).
Time from the collector config to the last shard was about 265 s,
or 43.5 completed branches/s. Of 21,009 priority moves, 9,005 differed
from the actor choice after order assignment. The requested site was
held 5,947/7,680 times, versus 1,938/7,680 when prioritizing the other.

| Split | Starts | Any differing result | A vs B differs | Direct swaps | Swaps with different result |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 3,072 | 988 | 871 | 986 | 299 |
| Validation | 384 | 138 | 117 | 124 | 43 |
| Test | 384 | 118 | 108 | 141 | 42 |

**Exact critic check.** The full reader and the compact reader gave
identical training tensors, outcomes and live masks for 70 archived starts.
Checked the checkpoint identities, split membership, compressed file hashes,
executed interventions and terminal results. Ran the matched fits in
46.2 s. The table shows the mean across initializations 251 and 811,
using each fit's validation-selected weights. Lower regret is better.
The 512 general starts come from 256 previously evaluated maps.

| Critic | Selected updates | 384 new village starts | 512 general starts | Correct A vs B on 42 decisive swaps by fit |
| --- | --- | ---: | ---: | --- |
| Two-sided, frozen | — | 0.0846 | 0.0776 | 28, 27 |
| Two-sided, replay | 40, 20 | 0.0846 | 0.0776 | 27, 26 |
| Two-sided, mixed | 240, 40 | 0.0781 | 0.0703 | 29, 26 |
| 38 fields, frozen | — | 0.0898 | 0.0684 | 26, 31 |
| 38 fields, replay | 40, 180 | 0.0807 | 0.0659 | 27, 29 |
| 38 fields, mixed | 40, 60 | 0.0814 | 0.0679 | 29, 29 |

The two-sided mixed critic reduced mean village regret by 0.0065
against matched replay (mixed minus replay map-paired 95% interval
−0.0137 to 0.0000). Across both fits there were eight better and two
worse selections. Three improvements and one regression came on the 42
decisive swaps. The other five improvements and one regression came on
the 66 other A/B disagreements. General regret fell by 0.0073 against
the same replay arm (−0.0146 to −0.0015), though the simpler 38-field
replay critic still did better there.

At 240 updates the mixed two-sided critic's village training loss went
from 0.0921 to 0.0829, validation loss from 0.1023 to 0.0893, and
validation argmax regret from 0.0938 to 0.0846. General validation loss
fell from 0.0326 to 0.0320 while argmax regret worsened from 0.0221 to
0.0294 and stayed there from update 60 on. At the final update, mixed
and replay village test regret were 0.0762 and 0.0794, respectively
(difference interval −0.0117 to +0.0052). Pause on that validation
divergence and weak evidence for direct swap gains. These are offline
rankings using real five-exchange futures. No live policy changes or
arena run. Tests passed for 48 Rust pilot cases with 10 ignored and
208 Python cases with one skipped.

Under `diagnostics/village_expansion_20261212/`, keep `panel.json`,
the screen cache, `forks/`, and `fit/` including checkpoints, traces in
`locked.json`, `report.json`, paired tensors and `village_breakdown.json`.

## 2026-12-30 — Recursive action prediction on the routed model

The archived source lacked its original weights. Rebuilt units256, spatial routing, settlement and combat transitions on fresh 11×11 Strategist games. Tested the same legal sequences without visibility changes or opponent handoffs. At depth three on the fresh 202-sequence panel, exact unit layout fell from 96.0% given the real previous state to 3.0% when the one-action model fed back its own predictions. Matched 800-update recursive fits reached 62.9% with latent targets and 75.2% with added board supervision. At ten actions they reached 36.6% and 36.1%. No arena or deployment change.

The combined training and validation losses fell from 0.653 and 0.754 at 400 updates to 0.477 and 0.620 at 800. Stopped at 1,000 after lower loss failed to improve validation unit layouts at two successive checks. Keep the 800-step weights. [Full diary, controls and reproduction](recursive_physics.md). Checkpoints, logs and fixed test inputs are in `polyfish-rs/diagnostics/recursive_physics/physics_bundle.zip`.

## 2026-12-31 — Live attack search

The [continued training run](recursive_hour.md) selected `long1`. In the [paired attack arena](recursive_search.md), the full model picked a best first attack on 81.1% of the 392 positions with a five-attack option. The combat component alone reached 94.6%. Against Strategist, full latent search won 495 of 960 games and Rust simulation won 494. Keep the faster Rust search for this workload. Production remains unchanged.

## 2026-12-31 — Goal-directed own-turn search

The [mixed-action executor](goal_executor.md) uses deterministic Strategist assignments, a new learned transition over 12 visible features and the frozen `long1` combat head. On 120 fresh maps played from both seats, Metal search met every new order on 97.7% of eligible turns. It won 89/240 games against Strategist, compared with 70 for the one-move policy, 109 for the engine beam and 115 for goal-bound Strategist. The batched game loop ran 1.62× as fast as the engine beam. Keep this experimental. The strength gap warrants a comparison of proposed endings on identical turn starts.

## 2026-12-31 — Full recursive scoring and matched plans

The [full predictor experiment](long_executor.md) ran the frozen `long1` spatial and global dynamics on goal-equivalent Metal finalists, with a trained position readout. Across 360 fresh maps from both seats it scored 40.14% against Strategist, compared with 34.38% for compact search, 41.94% for the engine beam and 47.50% for goal-bound Strategist. All new orders were completed on 98.03% of eligible turns. Rescoring cost about 3× the engine beam's game time. In the separate 36-map diagnostic, 659 of 766 shortfalls lacked a competitive finalist. Continuing actor training or fitting the readout for longer did not improve gameplay. Keep the first scoring checkpoint for research and prioritize better candidate coverage and earlier pruning decisions.

## 2026-12-31 — Inference optimization and post-combat summons

The [timing and pruning study](long_inference.md) reduced the median 240-game loop from 21.30 to 12.25 seconds with the same weights, horizon and beam. Eight of nine loops finished in under 14 seconds. All three repetitions matched all 720 archived game records. The optimized path is the research default.

An optional proposal rule lets the combat prediction free a city for a summon after an advance or attacker loss. It reduced searches without a competitive finalist from 659 to 577 on matched positions. Against Strategist, wins increased from 289 to 308 on the original 720 games and from 96 to 97 on 240 additional games. Keep the rule opt-in pending more evidence on new maps. Production remains unchanged.

## 2026-12-31 — Legal actions per retained branch

The [catalog experiment](long_catalog.md) regenerated legal continuations on each visible branch after actions one and two. This reduced searches without a competitive finalist from 659 to 423. Across 600 maps from both seats, wins rose from 467 to 510, completion of all new orders was 97.88%, and the median loop took 13.70 seconds per 240 games. Full-depth regeneration reduced misses to 225 and won 530 games at 16.44 seconds. Rust supplies legal options on CPU and Metal and MPS perform ranking. Use two refreshes for speed-sensitive experiments and nine as the coverage reference. The pruning controls gave no clear benefit. These modes are opt-in.

## 2026-12-31 — Learned GPU candidate generation

The [learned generator](long_generator.md) recovered 73.2% of full refresh’s net improvement in competitive plan coverage on 5,050 fresh searches. It won 287 of 720 reserved games against Strategist, compared with 264 for the fixed catalog and 299 for full refresh. All new goals were met on 98.06% of eligible turns. With the full recursive scorer and overlapping independent games, six 240-game batches on AC had medians of 11.22 seconds in the loop and 12.54 seconds for the full command. All six commands finished under 14 seconds. Battery runs in Low Power Mode missed the budget. Use the expanded continuation at 0.65 with `--overlap` in the next pruning tests. Pruning and production defaults are unchanged.

## 2026-12-31 — Pruning the learned candidate beam

The [pruning study](long_beam.md) kept the learned generator and recursive scorer frozen. Widening the Metal beam after all observed orders were met and discouraging repeated action sets raised competitive plan coverage from 92.84% to 94.49% across 6,356 new positions. Coverage for 7–10 actions rose from 69.16% to 77.03%. Against Strategist, wins rose from 510 to 524 in 1,200 games, a gain of 1.17 points with a paired 95% interval of −1.67 to +4.08. All new orders were completed on 97.79% of eligible turns vs 97.88% originally. Median time per 240 games was 12.06 seconds in the loop and 13.46 for the whole command. Every loop and three of five commands finished under 14 seconds. Always widening had the best coverage but lowered order completion by 0.25 points across 2,400 games. Keep conditional widening opt-in while checking which surviving plans get chosen and executed.

## 2026-12-31 — Action rank and regret on recorded games

The [rank audit](long_regret.md) reproduced 88,512 searches across 24,327 own turns in 1,200 conditional-widening games. Among 12,383 first-move decisions with unequal options and a rankable pick, the executor picked a best move 91.88% of the time. For full sequences this was 85.77% of 26,483 contested decisions. The engine beam beat our chosen plan in 7,397 searches. In 4,797 of these no competitive finalist survived, and the reference path first disappeared after the initial action in every case. Missing options accounted for 88.1% of the comparable score gap. The full scorer won 524 games against Strategist vs 450 using the engine tie-break on the same maps and seats. Keep the recursive scorer and test more diverse continuations. Use gameplay to check any improvements in engine-score regret.

## 2026-12-31 — Matched games against Full Strategist

The [fixed seed arena](long_seed_arena.md) played each executor against the deterministic Strategist planner and goal-bound actor on all 100 fixed tribe pairs in both seats. Under Might, the mirror went 99/2/99, goal-aware action MCTS 92/5/103, GPU root 74/6/120 and recursive latent search 88/4/108 (wins/draws/losses). The paired win-rate gain vs root was 9 points for MCTS (95% interval +2.5 to +15.5) and 7 points for latent (−0.5 to +14.5). The ranking was the same in a separate Domination check with Full Strategist. The new MCTS arm uses 100 simulations per contested decision with the shared goal rules, compact prior and observed engine transitions. No models or production defaults changed.

## 2026-12-31 — Matched MCTS branches on the latent player’s turns

The [branch comparison](long_branch_probe.md) replayed 13,025 GPU decisions and forked 3,552 complete turns through a Full Strategist reply. The earlier comparison of wins cannot establish superior trading. MCTS improved net kills on 191 turns, worsened them on 202 and tied on 3,159. Of 2,833 turns that diverged, 969 first diverged inside an already committed GPU plan. At the other 1,864 first differences the MCTS choice always entered the initial GPU beam, with 1,019 still represented at the final scorer. The one-action GPU control went 99/2/99 compared with 88/4/108 for up to three actions. The paired win interval for the change spans −1.5 to +12.5 points. The one-action engine beam went 94/4/102 and MCTS 92/5/103. No training or production changes. Test selective replanning and verified continuation labels on separate data.

## 2026-12-31 — Replanning and the value of remaining actions

The [archived-game audit](long_replanning.md) found that searching after every action ran at 10.21 vs 12.03 games/s in separate 200-game Might runs with Full Strategist. Power and background load were uncontrolled. Of 1,049 continuation decisions with a shared history, a split among eligible next actions marked 413 and covered 174 of 196 changes on fresh search. This measures changed choices, with no causal estimate of score gain. The current readout target tied all comparable one-destination alternatives in 3,041 of 3,051 eligible decisions. Test a continuation-aware common value, sequential elimination, commitment based on disagreement and verified GPU distillation on separate training maps. The audit used saved records only. No training, GPU evaluation or production changes.

## 2026-12-31 — Adaptive commitments and search supervision

The [adaptive study](long_adaptive.md) found 98 wins for each adaptive rule vs 88 for the three-action baseline on 200 familiar Might games against Full Strategist. On 600 fresh games with the same tribe pairings, baseline won 270, faster consensus 260 and energy 268. Goal completion stayed within 0.06 points. Skipping irrelevant reranking reduced consensus forecasting by 24.6% with all 720 executed games preserved. Its median loop took 13.36 s per 240 Domination games against ordinary Strategist vs 11.63 for baseline and 15.41 for energy. The distilled policy agreed more often with the teacher but had no demonstrated gameplay gain. Readiness counts added no clear value beyond correcting the existing state estimate. Offline halving improved agreement on complete plans while opening agreement fell. Keep the existing baseline and collect same-position continuation comparisons before another fit. No production changes.

## 2026-12-31 — Learning from alternate turns

The [shared training study](long_fork_study.md) used 1,296 fresh training maps, 101,931 positions with comparable replies and a frozen generator and predictor. Immediate opening regret fell 47% on verified alternatives. Only 900 of 2,455 changed opening decisions had both exact after-reply scores. Reply value won 336 versus 299 baseline games on the first 720 Might games against Full Strategist, then 302 versus 317 on an independent repeat. Anchored policy distillation won 329 and 327, with slightly lower goal completion and 20% more forecast edges than baseline on the speed panels. Its 14.71 s median missed the budget. The 18-block extension added two wins over that policy in 240 separate games. Both value variants stayed under 12 s on all three 240-game timing panels. Keep the three-action baseline. Compare the exact chosen continuations through an opponent reply and bound forecast work before another policy fit. No production changes.

## 2026-12-31 — Exact plan regret and compute-constrained distillation

The [two-track study](long_dual_study.md) kept the long1 predictor, generator and three-action commitment fixed. A policy trained to limit proposal breadth with a cap of 20 recursive transitions won 380 vs 327 and then 357 vs 314 on separate 720-game Might comparisons against Full Strategist. The same policy without the cap won 380 and 355. The cap saved 35.7% of forecast work relative to that policy. Median time per 240 was 11.94 s on the standard speed test and 13.73 s against Full Strategist, with three of six Full Strategist runs above 14 s. Complete goal adherence dropped from 95.45% to 94.77% across both comparisons. Exploration contributed most of the gap. Exact after-reply coverage of changed plans rose from 24.6% to 83.8% but the refitted value head won 19 fewer games than baseline across the two tests. Keep the baseline as default and retain the capped policy as the challenger. Check whether missed goals were achievable by replaying the same later turn starts. No production changes.

## 2026-12-31 — Exploration order replay

The [full-turn exploration audit](long_exploration_audit.md) revises how to interpret the prior adherence gap. Of 1,256 capped-policy misses, 871 were cut short by winning the game. Every missed Step could earn credit individually. Of the 385 on ordinary turns, 279 still had the entire targeted area revealed. This left 106 misses with fog remaining, compared with 108 for baseline. Verified alternatives preserved all previously achieved goals in 175 cases. Of 119 preserving continuations that began with the missed Step, the beam dropped 86 openings, 32 finished below the top goal score and one missed the shortlist. Across all verified prefixes, only one of 385 misses reached the learned final ranking with a valid alternative. Separate immediate wins, information gained and exact move compliance. Test nonredundant assignments and scoring the remaining opportunities after reveals before changing the generator or the final value head. Research diagnostics only.

## 2027-01-01 — Exploration assignment and reveal protection

The [reveal study](long_reveal_study.md) tested compatible exploration assignments, a two-slot GPU archive for reveals plus a visible-state estimate of remaining opportunities, and terminal-aware goal and fog metrics. All settings are opt-in. The combined variant raised complete open-order turns from 97.16% to 98.51% and reduced ordinary exploration misses leaving fog from 114 to 50. It won 724 games against 726 for the capped control on 1,440 paired Might games per variant. Both tests improved completion and coverage. The win effect reversed. Standard 240-game loops took 11.85–12.55 s, and five of six Full Strategist blocks were under 14 s. On the exact 368 old missed turns, protection alone recovered 98 of 385 literal orders, 96 while retaining all previous successes, and completely uncovered 67 of the 106 previously incomplete footprints. Assignment alone removed 208 missed orders. Prefer both for the next adherence experiment. No production settings or weights changed.
