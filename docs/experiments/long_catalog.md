# Generating legal continuations for each search branch

31 December 2026 · [Previous inference and pruning study](long_inference.md) · Apple M3 Max, eight Rust workers

**Use two refreshes for speed-sensitive experiments.** This covered the entire three-action execution window and gained 43 wins on 1,200 games. Refreshing after all nine possible prefixes gained 63 wins and provides a useful reference for future GPU proposals. These are opt-in research modes. Production, defaults and weights are unchanged.

## Why a fixed list misses actions

The [catalog](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/catalog.rs) enumerates legal root moves and adds speculative actions for selected unlocks. Its key is the action kind, source, target and option. If several paths unlock the same move, the first speculative entry keeps its prerequisite. The [Metal search](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/search.metal) filters this shared list after every action. It can reject moves that look impossible. It has no way to emit an action outside the list. An attack can vacate a city, a reward can finance research, and research can unlock a build. Which actions are possible depends on the entire sequence so far. The full recursive predictor receives surviving sequences only.

On 72 held-out Strategist games, **2,277 of 2,930 complete turns (77.7%)** used a move absent from the initial legal set. That was **6,561 of 20,270 non-pass actions (32.4%)** across eight kinds. We reconstructed each turn through EndTurn and excluded 70 partial or terminal turns. This measures how often the legal set changes in actual play, including reveals and replanning. The speculative catalog can already anticipate some of those actions. [Turn audit](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/turnover.json)

On a separate matched panel, 338 searches without a competitive finalist had a missing code *somewhere* along the engine path. Only 209 first lost the path there. Those losses spanned steps (71), summons (58), builds (44), rewards (13), research (11), harvests (7) and abilities (5). In another 118 cases an existing entry failed the prerequisite or conflict check. Both the list and the filter matter.

## What changed

1. After each of the first `N` actions, [advance the retained prefixes](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/refresh.rs) on copies of the acting player's fog-masked board. Use the engine's same-player simulation and legal move generator. Stop at EndTurn, a reveal, a root reward or a terminal position. Skip resignation and ambiguous follow-up codes.
2. Give each surviving prefix its own list of allowed action IDs. Reuse descriptors for known codes, append newly seen moves and keep those additions private to the prefix. After the configured depth the original catalog and filters resume. Known descriptors may still carry stale costs, unit features or goal estimates.
3. [Resume the beam on Metal](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/native.rs) using board-local indices. Keep the 12 slots, four proposals per parent after the root, ten own actions and goal-first ranking. The frozen `long1` scorer on MPS breaks ties among finalists with the same goal priority. Every committed move is checked against the live game, with replanning after at most three actions.
4. This is a hybrid. Rust simulates visible branches on CPU to generate legal choices and describe new moves. Metal and MPS compute proposal scores, pruning and the recursive ranking. Live ranking never receives the engine comparison path or its outcome score. There is no new training.

## Where the engine path first disappeared

The baseline compact policy drove the [paired panel](../../polyfish-rs/long_pruning.py) through identical positions on 36 maps from both seats, covering 1,405 turns and 4,693 searches. After the search, replay every finalist and compare it with a separate engine beam. A finalist qualifies if the entire sequence executes and its goal priority beats the reference, or ties it with at least the reference strength within 0.00001. An alternative sequence can qualify. This is coverage relative to a heuristic reference, with no claim of optimal play.

| Generator or pruning change | No competitive finalist | First loss from absent action | Affected turns |
|---|---:|---:|---:|
| [Original](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/stages_loss.json) | 659 | 209 | 455 |
| [One refresh](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/branch1_loss.json) | 508 | 155 | 342 |
| [Two refreshes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/fused2_loss.json) | 423 | 90 | 294 |
| [Nine refreshes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/fused9_loss.json) | 225 | 0 | 174 |

Two refreshes reduced misses by 35.8%. Nine reduced them by 65.9%. Of the 225 remaining first losses, **109** fell out of the shared beam, **70** were cut before filling the proposal slots and **46** hit the four-child cap. For 82 of those paths, a later action had no catalog entry because the prefix had already disappeared. The first loss is the actionable diagnosis. The top compact plan failed full replay on 198, 135 and zero positions for zero, two and nine refreshes respectively.

The [distinct-parent rule](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/both2_loss.json) prioritized separate parents within a goal tier through action three. With two refreshes it reduced misses from 423 to 418, but won [305 versus 313 on 720 games](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/both2_vs_branch2_final_verify_repeat.json). Removing the within-tier score cutoff after the root increased misses to [690 with two refreshes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/open2_loss.json) and [463 with nine](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/open9_loss.json). In the latter test shared-beam losses rose from 109 to 342. Keep both pruning changes disabled.

## Gameplay against ordinary Strategist

Each arm played the same 600 maps from both seats with deterministic Strategist goals, fog and full recursive scoring. The original 360 maps and 240 additional maps are reported separately because the former were used during development. Intervals use 10,000 paired bootstrap resamples of maps, keeping both seats together. Goal completion counts eligible turns on which every newly required order succeeded.

| Setting | Original 720 wins | Additional 480 wins | Combined rate | All new goals | Rejected follow-ups | Median loop per 240 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed catalog | 289 | 178 | 38.92% | 97.97% | 1,566 / 88,881 | 11.52 s |
| [Two refreshes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/fused2_vs_fast_final_verify_repeat_catalog_pruning.json) | 313 | 197 | 42.50% | 97.88% | 109 / 94,460 | 13.70 s |
| [Nine refreshes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/fused9_vs_fast_final_verify_repeat_catalog_pruning.json) | 327 | 203 | 44.17% | 97.96% | 106 / 94,754 | 16.44 s |

The two-refresh gain was 3.58 percentage points (95% interval +1.33 to +5.83). Nine gained 5.25 points (+3.00 to +7.58). On the additional maps alone the gains were [3.96 points](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/fused2_vs_fast_catalog_pruning.json) (+0.42 to +7.50) and [5.21 points](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/fused9_vs_fast_catalog_pruning.json) (+1.67 to +8.96). The [increment from two to nine](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/fused9_vs_fused2_final_verify_repeat_catalog_pruning.json) is uncertain at +1.67 points (−0.33 to +3.67). No arm lost a previously held order. Two refreshes changed completion by −0.09 points (−0.32 to +0.14).

Each loop timing includes the live recursive scorer. The two-refresh loops took 13.93, 12.45, 13.70, 13.79 and 13.27 seconds. The median full command including startup and serialization was 14.89 seconds. Nine refreshes took 16.22–17.29 seconds per loop. Timings are one trial per split and vary with machine load. The historical [repeated baseline](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/fast_fast2_fast3_vs_base_full.json) on the first three splits had a 12.25-second median.

The new GPU continuation and the earlier full replay gave byte-identical matched panel traces at both depths. For live games, [two refreshes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/fused2_vs_branch2.json) matched 1,198/1,200 complete records and [nine](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/fused9_vs_branch9.json) matched 718/720. The [disabled control replay](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/regression_vs_fast.json) matched 719/720. A few plans reordered actions, including two builds within one turn in the disabled control. All per-game summaries, goals and outcomes matched. A [second run on the affected split](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/replica_vs_fast.json) matched all 240 archived games. The difference is intermittent and its source is unresolved.

## Next GPU experiment

Use the branch generator as a teacher. Train a proposal model conditioned on the predicted board and action prefix to generate newly legal moves and remove stale moves. Include actions legal only for sibling branches as negatives. Preserve the exact root, goal priority and live legality checks. Measure recall of newly unlocked actions, false positives, competitive finalist coverage by depth, whole-turn completion, paired wins and game-loop time. For pruning, first test whether the compact scorer can predict which prefixes lead to a competitive continuation within the same goal tier. The ablations above show how expanding weak prefixes can consume the beam.

## Reproduction

Use the [research environment](long_inference.md) in `polyfish-rs`. The held-out panel requires the existing `base_panel` records. Pick unused run labels. Repeat gameplay on `verify`, `repeat`, `catalog` and `pruning`. Repeat the refresh runs with 9 for full-depth regeneration. The optional switches `--diverse 3` and `--open-margin` reproduce the two pruning controls.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python long_catalog.py
python long_executor.py hold panel --refresh 2 --label sample2
python long_pruning.py hold sample2
/usr/bin/time -p python long_executor.py final rank --rank full --label control
/usr/bin/time -p python long_executor.py final rank --rank full --refresh 2 --label sample2
python long_catalog.py --variant sample2 --control control --splits final verify repeat catalog pruning
```

The [Python suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/tests.log) ran 233 tests with one skipped. The [release Metal pilot](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/pilot.log) passed 53 tests with ten ignored. The [Rust regression suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/rust.log) passed 331 tests with nine ignored.
