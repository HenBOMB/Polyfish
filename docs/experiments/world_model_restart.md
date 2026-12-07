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

From `polyfish-rs`, activate the PyTorch 2.12 environment before building
the collector. Set `LIBTORCH_USE_PYTORCH=1` to link its TorchScript runtime.

```sh
cargo build --locked --features world-pilot,metal-eval --bin world_pilot --bin import_replays
.venv/bin/python scripts/smoke_world_collectors.py \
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
