# Which plans should the GPU executor keep playing?

31 December 2026 · Research worktree · Apple M3 Max on AC · [Earlier replanning audit](long_replanning.md)

**Keep the three-action baseline.** The five-point win increase on familiar maps disappeared on 300 fresh maps from both seats. Faster consensus stayed below 14 seconds in all three 240-game timing runs and preserved every executed move. Energy missed that budget. Learning to imitate the GPU teacher improved agreement without a gameplay gain. The strongest next test is to give the shared value model pairs of continuations from identical positions and evaluate the executed opening on fresh maps.

[Fixed game records](../../polyfish-rs/diagnostics/recursive_physics/executor/long/adaptive/might_games.csv) · [Fresh game records](../../polyfish-rs/diagnostics/recursive_physics/executor/long/adaptive/confirm1_confirm2_confirm3_games.csv) · [Speed benchmark](../../polyfish-rs/diagnostics/recursive_physics/executor/long/adaptive/optimized/guard1_guard2_guard3_summary.json)

## Decision rules

All live comparisons use the existing deterministic heuristic orders, frozen expanded generator at 0.65, guarded beam, full recursive `long1` scorer and original position readout. Search stops at the end of our own turn or ten actions. The goal key ranks ahead of predicted strength. The executor checks legality again before committing, stops on a reveal and never executes into the opponent’s turn. The implementation is opt-in. No production configuration, seed file or existing checkpoint was replaced.

- **Baseline** commits up to three actions. **Single** searches at every action. It needs full reranking only when eligible plans can disagree on action one.
- **Consensus** allows up to five. At each step it filters the top goal tier to plans matching the prefix already played. It replans before any disagreement on the next action. The executor also stops at a flagged uncertain transition or after an opening reward.
- **Energy** takes the same approach but will continue through a disagreement if the chosen action’s strongest plan beats the strongest plan with a different next action by more than 0.05. This threshold was set before the comparison. The gap uses existing scores and has no probability calibration. Both rules continue on an uncontested path, including a single survivor. Absence of alternatives can reflect pruning.
- **Student** changes only the compact policy readout, keeping baseline execution. It can affect which children enter the beam. The generator and the value layers stay frozen.

Baseline, consensus and energy ask for recursive scores on goal-equivalent lines whose first three positions differ and have a supported prefix. The model forecasts up to ten actions. If the reranker was bypassed, the gate uses compact scores and logs that separately. The gate requires no new neural forward pass between commitments. See the [executor](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/adaptive.rs) and [arena](../../polyfish-rs/long_adaptive_arena.py).

## Fixed Might games against Full Strategist

The [100 ordered tribe and seed pairings](../../polyfish-rs/tests/fixtures/eval_seeds.json) each run from both seats. All games use fog and a turn cap of 30. A win counts as one win and a draw as zero wins. The [full report](../../polyfish-rs/diagnostics/recursive_physics/executor/long/adaptive/might_summary.json) separately counts draws as half for game points. Goal completion is the fraction of eligible whole turns meeting **all** orders still open at the start. Intervals use 10,000 paired map resamples with both seats together. These intervals are per comparison, with no adjustment for multiple arms.

| Execution | W / D / L | Win rate | Win change vs baseline, 95% interval in points | Goals | Searches | Forecast edges | Loop for 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 88 / 4 / 108 | 44.0% | — | 95.94% | 13,025 | 122,704 | 11.84 s |
| Consensus | 98 / 3 / 99 | 49.0% | +5.0 [−2.0, +12.5] | 95.49% | 15,897 | 172,869 | 13.79 s |
| Energy | 98 / 0 / 102 | 49.0% | +5.0 [−2.0, +12.5] | 95.35% | 14,526 | 158,617 | 12.33 s |
| Single | 99 / 2 / 99 | 49.5% | +5.5 [−1.5, +12.5] | 95.18% | 24,976 | 169,776 | 12.46 s |
| Student | 87 / 1 / 112 | 43.5% | −0.5 [−7.5, +6.5] | 95.29% | 12,957 | 130,706 | 12.45 s |

Energy used 42% fewer searches than Single, but only 6.6% fewer distinct forecast edges. The number of root decisions overstates the compute saving. On 7,049 disputed continuations it stopped 5,720 times and continued 1,329 times. Of these disputes, 6,820 used reranked scores and 229 used compact scores. Energy played five actions on 579 searches, two on 3,329 and one on 8,291. Counts describe actual commitments, including plans ending early for ordinary game reasons.

The paired goal differences were −0.45 points [−1.28, +0.38] for consensus and −0.59 [−1.41, +0.22] for energy. No order already held at turn start was lost. On each game's first differing whole turn with identical history and open orders, neither rule changed the all-orders success indicator relative to baseline (104 consensus turns and 105 energy turns). Later aggregate rates reflect different trajectories and opportunities. Goal adherence remains a release criterion.

## Confirmation on fresh Might maps

After the first comparison, we kept the same ordered tribe pairings, assigned each pairing three fresh maps and played both seats against Full Strategist. Blocks begin at 98703000, 98704000 and 98705000. The [confirmation report](recursive_results/adaptive/confirm1_confirm2_confirm3_summary.json) checks for overlap with the original seed list, training, validation and earlier named splits. These runs used the optimized build described below. No gate settings were tuned on these maps.

| Rule | W / D / L | Win rate | Win change vs baseline, 95% interval in points | All new orders met | Median loop for 200 |
|---|---:|---:|---:|---:|---:|
| Baseline | 270 / 17 / 313 | 45.00% | — | 8,270 / 8,666 (95.43%) | 10.90 s |
| Faster consensus | 260 / 13 / 327 | 43.33% | −1.67 [−5.50, +2.17] | 7,976 / 8,356 (95.45%) | 12.52 s |
| Energy | 268 / 12 / 320 | 44.67% | −0.33 [−4.00, +3.33] | 8,124 / 8,518 (95.37%) | 13.57 s |

The intervals include zero for both comparisons and exclude a repeat of the +5 point estimate. The paired goal differences were +0.02 points [−0.52, +0.55] for consensus and −0.06 [−0.56, +0.45] for energy. No previously completed order was lost. On the first changed turn with open orders in each shared history, consensus tied baseline on all 309 such turns. Energy gained two and lost none over 313. This narrow comparison does not imply the same opportunities later in the game.

## Speed benchmark against ordinary Strategist

The [original three batches](../../polyfish-rs/diagnostics/recursive_physics/executor/long/adaptive/guard1_guard2_guard3_summary.json) use Domination, 120 maps from both seats per batch, eight Rust workers, four PyTorch threads and overlapping game preparation. These are the earlier guard1–3 maps. The arms rotated order. The loop includes both policies, communication, search and execution. Wall time below measures the call including setup and model loading, excluding Python startup and final file writing. Different modes and opponents make this a separate benchmark from fixed Might.

| Arm | Wins / 720 | Goals | Guard 1 / 2 / 3 loop seconds | Median loop | Median wall | Loops under 14 s |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 310 | 97.70% | 15.69 / 11.56 / 10.06 | 11.56 | 11.96 | 2 / 3 |
| Consensus | 320 | 97.67% | 16.12 / 16.52 / 14.85 | 16.12 | 16.53 | 0 / 3 |
| Energy | 320 | 97.78% | 15.53 / 15.62 / 13.51 | 15.53 | 15.90 | 1 / 3 |
| Single | 319 | 97.67% | 17.73 / 15.10 / 14.64 | 15.10 | 15.54 | 0 / 3 |
| Student | 311 | 97.32% | 14.89 / 14.41 / 13.52 | 14.41 | 14.82 | 1 / 3 |

The paired win change was +1.39 points for both rules, [−2.08, +4.86] for consensus and [−2.36, +5.14] for energy. Baseline timing varied even with the same search workload. In guard1 it took 15.69 s vs 13.09 s in the previous study, with 18,391 roots and 178,675 distinct forecast edges both times. On the [archived controls](../../polyfish-rs/diagnostics/recursive_physics/executor/long/adaptive/verification.json), all 400 Might traces matched. Two of 720 Domination traces changed (seeds 98621097 and 98622089, seat two). All goals and game outcomes matched. Timing on a shared machine is variable.

### Removing avoidable forecasts

The faster consensus path skips the recursive scorer when every top-tier line shares the same first action IDs and the first disagreement appears at action two or three with distinct semantic codes. Every line must reach that point. All possible winners execute the same moves up to the disagreement, where consensus always stops. If an earlier endpoint or an ambiguous ID disagreement defeats this argument, the standard decision rule applies. Energy still needs the scores to decide whether to proceed. The new path also avoids cloning a private memory gather twice and removes a per-row NumPy conversion. The old modes remain available.

The [repeated speed panel](../../polyfish-rs/diagnostics/recursive_physics/executor/long/adaptive/optimized/guard1_guard2_guard3_summary.json) reuses the same 720 games per arm. The original and faster consensus paths evaluated 768,948 and 579,564 distinct recurrent edges respectively, a 24.6% reduction. The exact wall-clock savings are less certain because the baseline also varied. Repeated games count once for strength.

| Arm | Guard 1 / 2 / 3 loop seconds | Median loop | Median wall | Loops under 14 s |
|---|---:|---:|---:|---:|
| Baseline | 13.03 / 11.63 / 10.28 | 11.63 | 11.99 | 3 / 3 |
| Faster consensus | 13.36 / 13.53 / 12.36 | 13.36 | 13.76 | 3 / 3 |
| Energy | 15.41 / 15.63 / 14.65 | 15.41 | 15.79 | 0 / 3 |

All 720 faster consensus games reproduced every executed move, whole-turn grade and game outcome. Only 25 full records were identical because the unplayed plan suffix can differ. This optimization is safe for the current consensus executor, which discards those suffixes. A future training exporter must keep the original full scores when producing supervisory targets. Baseline and energy reproduced all 720 complete records each.

## Distilling GPU search

The [dataset manifest](../../polyfish-rs/diagnostics/recursive_physics/executor/long/continuation_targets/prepared/manifest.json) records separate ranges starting at 98701000 for 72 training maps and 98702000 for 24 validation maps. Neither overlaps the fixed suite. After AC power was restored, the single-action GPU teacher played 192 Might games against Full Strategist. The replay matched the recorded games and rescored all 10,154 eligible roots using `long1`. Every chosen plan matched. The training exporter uses each visible pre-action state and the live legal set. It checks every own turn through EndTurn or game termination.

Out of 18,327 training roots and 6,453 validation roots, 5,482 and 1,952 respectively had useful preferences. The [converter](../../polyfish-rs/long_continuation_targets.py) keeps replayable, supported alternatives whose actual and predicted goal keys agree in the best tier. It takes the highest teacher score per first action, requires at least two actions and a spread above 0.00001, then normalizes the verified scores at temperature 0.1. Absent actions carry no target. There are no branch outcome labels. Replay excluded 19,730 unsupported training lines and 7,083 validation lines.

Only the 32-weight policy row could change. The [epoch 20 checkpoint](../../polyfish-rs/diagnostics/recursive_physics/executor/long/continuation_targets/student/actor.pt) re-exported byte for byte to the [live binary](../../polyfish-rs/diagnostics/recursive_physics/executor/long/continuation_targets/student/actor.f32). Exactly 29 of 106,059 floats changed, all in that row. The [epoch log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/continuation_targets/student/metrics.jsonl) reports means over maps. A match includes teacher ties within 0.00001. Regret is the gap to the best verified teacher score among supported first actions.

| Epoch | Train cross-entropy | Validation cross-entropy | Validation match | Validation regret |
|---|---:|---:|---:|---:|
| 0 | 1.16248 | 1.19705 | 36.92% | 0.02831 |
| 20 | 1.11029 | 1.13261 | 43.21% | 0.01713 |

Validation selected epoch 20 at the pilot budget. The independent game tests gave one fewer win on Might and one more win in 720 Domination games. Domination goal adherence fell 0.38 points. Pause this objective. More imitation of the same selected alternatives lacks a demonstrated gameplay benefit. No route-specific rule, new pruning network or predictor checkpoint was added.

## Can value see the moves still available?

The compact state already includes stars, income, own and visible opposing cities, unit counts, material and health, owned technology count and explored area. The [readiness exporter](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/school.rs) adds 16 counts from the observed position and legal set. They cover unspent movement and attacks, including knights, movement and attack sources and targets, captures, abilities, recruitment options and capacity, economic options and available research. They cannot represent the exact geometry of a knight chain.

The [value pilot](../../polyfish-rs/long_ready_value.py) keeps the compact value weights frozen and fits a zero-initialized, regularized linear correction with and without readiness. Its target is the acting seat’s observed game result (win 1, draw 0.5, loss 0). It gives equal weight to games, then whole own turns in each game, then roots in each turn. The pilot uses 56 maps for fitting, 16 for early stopping and the 24 validation maps for a final value check. Those 24 maps contain 48 games, 843 own turns and 6,453 decisions.

| Inputs | Selected epoch | Fit log loss | Early-stop log loss | Held-out log loss | Held-out Brier |
|---|---:|---:|---:|---:|---:|
| Original compact value | 0 | 0.54665 | 0.54853 | 0.63621 | 0.21220 |
| Corrected state | 6 | 0.51586 | 0.51824 | 0.58497 | 0.18378 |
| Corrected state and readiness | 3 | 0.51726 | 0.51672 | 0.59042 | 0.18659 |

The [training log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/continuation_targets/value/fit.jsonl) records the first early-stopping regressions at epochs 7 and 4. Both selected checkpoints reloaded successfully. The [20,000-resample paired report](../../polyfish-rs/diagnostics/recursive_physics/executor/long/continuation_targets/value/report.json) gives a Brier change of −0.02842 [−0.04524, −0.01219] from state correction and +0.00281 [−0.00102, +0.00682] from adding readiness. Lower is better. The extra counts showed no clear incremental benefit. These are exact observations from played games. One terminal label shared by all decisions in a game cannot tell us whether two continuations from the same state differ in value. Neither correction was deployed in latent search.

## Sequential elimination with one value model

The [allocation prototype](../../polyfish-rs/long_halving.py) uses the frozen recursive model and the same position readout for prefixes and complete plans. All openings receive an initial evaluation and a round of shared expansion before elimination. Later rounds drop half, rounded down, or a third, rounded up, of expandable opening groups by their strongest current prefix. Survivors share freed capacity. The control is a width-four global beam. EndTurn reuses the parent forecast. Every completed plan remains eligible for selection, ordered by estimated goal key and then value.

The [replay study](../../polyfish-rs/diagnostics/recursive_physics/executor/long/halving/summary.json) used archived turn starts on 91 maps. It charged each method the same number of transitions on each start, capped retrospectively at the minimum spent in the three uncapped schedules. All three spent 5,853 transitions. Counts below describe complete-turn plans within the archived proposal set.

| Measurement | Beam | Drop half | Drop a third |
|---|---:|---:|---:|
| Finished a turn, out of 504 | 447 | 477 | 476 |
| Found exhaustive model winner, out of 504 | 281 | 325 | 323 |
| Found that winner when all finished, out of 419 | 268 | 304 | 302 |
| Matched the winner’s opening on those 419 | 344 | 332 | 330 |
| Tied for best engine score on 204 decisive, fully replayed turns | 157 | 174 | 174 |

Halving improved complete-plan agreement by 8.59 points [4.07, 13.49] on the 419. Both elimination variants gained 8.33 points [3.30, 13.88] on the decisive engine subset. Opening agreement fell. Only five starts offered multiple estimated goal keys. The [methods and limitations](../../polyfish-rs/diagnostics/recursive_physics/executor/long/halving/README.md) detail the conditioning. The archive only contains surviving proposals. These results cannot establish a live GPU latency, goal protection or win gain. A live test would need all pre-pruning alternatives, equal budgets and separate reporting of the executed opening and the final line.

## Next assessment

Keep both commitment rules opt-in. Before another policy fit, collect complete same-start alternatives with the same orders on development maps. Compare a committed continuation with replanning, play both through EndTurn and one fixed opponent reply, and keep the result separate from the teacher’s own ranking. Use those differences to test whether shared value can rank the next opening correctly, especially when readiness differs. Continue to hold the generator fixed. Try the halving schedule in live GPU search only with tracked opening quality, strict order priority, fresh matched wins and a separate 240-game timing comparison.

## Reproducing the study

Run from the research worktree’s `polyfish-rs` directory in the existing PyTorch environment with the frozen checkpoints and archived panels. Use the existing raw results with `--report` for analysis. Collection and training intentionally reject occupied destinations. Use a fresh output tree for a new run, preserving the existing inputs. The first timing series predates the small Python inference optimizations. The second explicitly checks behavior against those raw games.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python -B long_halving_panel.py
python -B long_halving_report.py
python -B long_school.py collect train valid
python -B long_school.py replay train valid
python -B long_continuation_targets.py --train diagnostics/recursive_physics/executor/long/continuation_targets/train --valid diagnostics/recursive_physics/executor/long/continuation_targets/valid --output diagnostics/recursive_physics/executor/long/continuation_targets/prepared --reserved-seeds tests/fixtures/eval_seeds.json
python -B long_distill.py --data diagnostics/recursive_physics/executor/long/continuation_targets/prepared --output diagnostics/recursive_physics/executor/long/continuation_targets/student
python -B long_ready_value.py
python -B long_adaptive_arena.py might --arms base consensus energy single student
python -B long_adaptive_arena.py guard1 guard2 guard3 --arms base consensus energy single student
python -B long_adaptive_arena.py guard1 guard2 guard3 --arms base consensus_fast energy --speed-check
python -B long_adaptive_arena.py confirm1 confirm2 confirm3 --arms base consensus_fast energy
python -B long_adaptive_verify.py
```

Append `--report` to each arena command to recompute the corresponding summary. Each game is checked for its map, seat, mode, opponent, terminal outcome and complete sequence of own actions. The report checks build and weight identity within a comparison and active actor identity across splits. The [checkpoint and control audit](../../polyfish-rs/long_adaptive_verify.py) additionally compares with the earlier experiments and verifies the exported actor. The speed rerun counts a game as unchanged only if every executed turn, grade, result and outcome matches. Repeated games do not count as additional evidence of strength.

The final [Python suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/adaptive/python.log) ran 284 tests with one skip. [Release Rust pilot tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/adaptive/fast_tests.log) passed 63 with ten ignored. Ruff checks on touched Python files, Rust formatting on the executor module and `git diff --check` passed.
