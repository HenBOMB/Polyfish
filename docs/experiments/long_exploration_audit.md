# Where exploration orders are lost

2026-12-31 · Replay of the [two-track study](long_dual_study.md)

**All 1,256 missed orders were individually achievable.** Each exact Step was legal, available and earned credit when played first and followed through turn end. That answers a different question from whether all orders could be satisfied together, or whether the choice would make the position stronger.

The capped policy's 200 extra misses over baseline break down as 147 on winning turns and 53 on normal turns. In the latter group **the number of misses leaving any of the intended area hidden fell from 108 to 106**. This weakens the earlier inference that a lower adherence score meant less exploration. Comparing different histories cannot establish that the policy revealed more fog or that any missed order was strategically harmless.

## Which misses matter?

We replayed all six Might blocks, 720 maps with both seats, for the capped student (fan4c20), its uncapped counterpart (fan4), and the original policy (base). Each played 1,440 games against Full Strategist. The generator and long1 predictor were frozen. The counts below refer to individual orders except where specified.

| Measure | Baseline | Cost-trained policy | Cost-trained policy + cap |
|---|---:|---:|---:|
| Assigned exploration orders | 26,945 | 27,372 | 27,192 |
| Missed | 1,056 | 1,228 | 1,256 |
| Missed on a capital-capture win | 724 | 826 | 871 |
| Missed on a turn that reached EndTurn | 332 | 402 | 385 |
| Of those, all target fog revealed | 224 | 279 | 279 |
| Part of the area still hidden | 32 | 45 | 39 |
| Entire area still hidden | 76 | 78 | 67 |
| Found a path preserving all previously met and actually completed orders on normal turns | 167 | 189 | 175 |
| Found a path completing every order on normal turns | 163 | 179 | 170 |

**Winning turns.** The 871 misses occurred on 461 turns that ended in victory on capturing a capital. For every one we could play that Step before winning on the same turn. In 869 cases we also preserved all already fulfilled orders. A single legal sequence completed every assignment and won in 337 of those 461 turns. Executing a win immediately is desirable. Track these separately in future metrics.

**Ordinary turns.** Of 385 missed orders on 368 turns, 175 had a full legal continuation retaining every achieved order, including ones already held. In 170 of these, covering 168 turns, one route completed the entire list. Among the 210 without an observed preserving continuation, 207 could not all get independent credit using their original visibility areas and the required direct Steps. Of these, 205 duplicated the exact fog area of another order. Three additional cases remained unresolved. The overlap calculation assumes unchanged reveal ranges and full visibility of each Step’s original area. It is not a proof of impossibility over every legal intervention.

The [grade](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/main.rs) requires the named source-to-target Step while it can still reveal something, plus visibility of at least one tile from the initially hidden area by turn end. A different unit can uncover the entire area without earning credit for the assignment. The [goal picker](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/orders.rs) checks source and target collisions, leaving room for two distinct moves assigned the same hidden tiles. Across the 385 misses, 279 areas were fully revealed, including all 207 cases with an identical area somewhere else in the order list. The 39 partial and 67 untouched areas are the remaining 106. Of these, 105 had a demonstrated preserving route. These counts compare missed orders only. A successful order requires one tile revealed, so total exploration coverage needs a separate measure over **all** orders.

Removing turns truncated by victory changes all-order completion from 95.45% vs 94.77% to **97.54% vs 97.21%** (baseline vs capped challenger). The remaining difference was −0.33 percentage points [−0.62, −0.04]. Considering only the exploration component on turns with an open exploration order gives 97.98% vs 97.63%, a difference of −0.34 points [−0.66, −0.03]. Each interval resamples 720 whole maps 10,000 times, preserving both seats and pairing models. These are descriptive conditional comparisons. [Turn counts and intervals](recursive_results/dual/exploration/inventory.json)

## Where search lost the routes

We replayed all searches on normally ended missed turns. For each order, take the last search at which playing the assigned Step immediately would still earn credit. Examine **every retained parent** at every search depth. Among paths that the engine confirmed would deliver the Step without crossing an earlier reveal or game end, record the furthest stage reached by any such path. The unit of observation is a missed order. A surviving alternate prefix can move the diagnosis later than the loss of the simplest direct opening.

| Furthest stage reached before loss | Baseline | Uncapped | Capped | Capped, 175 with a preserving route |
|---|---:|---:|---:|---:|
| Missing action or rejected by the learned generator | 0 | 0 | 0 | 0 |
| Proposal list full | 0 | 0 | 1 | 1 |
| Beam removed a previously retained reveal | 25 | 30 | 39 | 36 |
| Finalist below the top goal score | 304 | 370 | 344 | 137 |
| 20-transition cap | 0 | 0 | 0 | 0 |
| A valid rival reached the learned final ranking | 3 | 2 | 1 | 1 |
| Total | 332 | 402 | 385 | 175 |

The last column conditions on the existence of a separate preserving full-turn witness. A route receiving credit for the single Step might still fail other goals. We also traced specific openings of demonstrated preserving routes below.

- **Generation.** The opening catalog contains engine-legal moves. The learned generator only filters later actions. Every missed Step could open its turn. The zero count does not rule out a missing, better multi-action setup.
- **Pruning.** The [Metal search](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/search.metal) closes a plan at a predicted reveal. That protects against forecasting through new information. Its goal score then stays fixed while other plans can accumulate further orders. Among the 385 direct openings at the last opportunity, 128 survived initially and were pruned later, 256 survived below the top goal score and one missed the shortlist. In 89 of those 128 pruning cases an alternate prefix still reached the finalists. Looking only at immediate Steps overstates total route loss.
- **Goal priority.** Of 344 cases below the top goal score, 288 lost on the fixed ordering of equally numerous completed goals, 46 on the number of goals, and ten on the overlap penalty. The learned value readout can only break ties at the highest score. A higher-scoring route can spend the exploring unit even though a full-turn alternative fulfills more goals.
- **Ranking and execution.** Only one case had a verified alternative eligible for the learned scorer. Even there the selected sequence intended to explore. An earlier attack revealed its last tile and interrupted the sequence. No verified alternative was lost solely to the transition cap. Restricting the search to hits within the three-action commitment changes the split to 340 below the top score, 43 beam losses, one proposal and one ranking. Across the full turn, the furthest-stage counts match the last-opportunity counts. In 104 cases the opportunity expired on the second or third action of a commitment.

### Which failures were recoverable without losing another goal?

Of the 175 preserving continuations, 119 started with the missed Step. Tracing **those exact first moves at turn start**, 86 entered the beam and fell out later, 32 finished below the top goal score and one missed the shortlist. Among the 118 that also completed every goal, the counts were 85, 32 and one. For the other 56 preserving cases, the demonstrated plan required earlier actions before the Step. A reveal can lead to a new search. We do not assume the rest of the counterfactual would have been chosen autonomously.

In 143 of 175 preserving cases an attack was the last action to take away the opportunity. In 118 the attack used the assigned unit itself. In 132 of 175 the demonstrated alternative omitted or changed at least one recorded attack command. This is a trade-off worth testing with downstream outcomes. A higher goal count alone cannot establish that the change would improve gameplay.

## Whole-turn examples

The [complete recorded turns and verified alternatives](recursive_results/dual/exploration/diagnosis_examples.json) include action codes, order lists, fog areas, actual commands, replan points and alternative grades. Tile indices use the engine's numbering. These examples illustrate the mechanisms.

- **Competing assignments, seed 99005009, seat 1, turn 29.** Both 20 → 31 and 63 → 53 targeted the same hidden tile, 43. The first Step revealed it. The player then moved 63 → 74 and 79 → 80 and ended the turn. Opening with 63 → 53 earned the second assignment instead. Both moves were legal choices, but only one could reveal tile 43 first.
- **A recoverable opening, seed 99003058, seat 1, turn 5.** The player researched, moved 28 → 29 to defend, then 52 → 63 to approach. The rest of the turn included a capture action, rewards and builds. The engine accepted 28 → 38 first, then the research, 52 → 63 and the same remaining commands through EndTurn. Tile 48 was revealed and all four goals were met. The direct reveal survived two layers and fell out at depth three. A different approach to the same exploration Step survived with a lower goal score.
- **Goal ordering, seed 99005007, seat 1, turn 12.** The selected attack 75 → 85 followed by 61 → 51 took priority over attacking from 95 and exploring 75 → 86. Both plans had the same predicted count. Completing the earlier-listed exploration order won the tie. Playing the missed Step first, then exploring with 61 and rerouting the attack through 96 completed all six goals in a legal alternative. The remaining economy and combat choices changed.
- **Learned selection, seed 99005049, seat 2, turn 11.** The chosen plan attacked from 58 to 46 before 36 → 35. The attack revealed tile 45, ending the commitment. The new search took a different exploration move and later used an ability from 36. A plan attacking from 49 first could still earn the credit. Switching the scorer may change that one choice, but the result gives no evidence that the game would improve.

## Recommended next experiment

Track immediate victory, actual fog coverage, and literal unit compliance separately. Prevent assigning multiple exploration orders that cannot each reveal a new tile under the initial ranges. Then keep a small number of promising reveal endpoints alive through pruning and compare the value of the remaining turn after the reveal, including which units can still act. Test on new maps, checking goal completion, attacks retained, wins and runtime. These are diagnostic results. No policy, game rule, inference setting or checkpoint was promoted or retrained.

## Audit and reproduction

[Inventory](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/exploration/inventory.jsonl) · [Counts](recursive_results/dual/exploration/diagnosis.json) · [Per-order evidence](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/exploration/diagnosis.jsonl) · [Capped replay files](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/exploration/verified/fan4c20) · [Baseline files](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/exploration/verified/base) · [Uncapped files](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/exploration/verified/fan4)

[Engine replay](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/explore.rs) · [Legal alternatives](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/witness.rs) · [Metal trace reader](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/explore_stages.rs) · [Inventory code](../../polyfish-rs/long_explore_inventory.py) · [Replay checks](../../polyfish-rs/long_explore_replay.py) · [Stage analysis](../../polyfish-rs/long_explore_report.py)

- Replayed 4,320 games and matched complete turn records, goals, outcomes and summaries. The independent inventory matched all 3,540 missed orders. Traced 7,006 searches on ordinary missed turns, including 2,514 for the capped model. The saved plan was present in the regenerated eligible set after applying the original host limit for every search. We used the recorded winner, so this check does not require reproducing floating-point reranker scores.
- The [witness search](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/witness.rs) starts at the same observed position and exact underlying game. It tries the direct Step, reorderings of visibility areas, replay of compatible actions, insertion into the original action list, and a Strategist finish. The engine commits legal moves and grades at EndTurn or terminal. A mandatory reward must be resolved before ending. Replays use the recorded opponent history up to that turn. We do not play the remaining game on alternative branches.
- We replayed proposed paths through the target Step in the real engine. A path that already ended the game, hit another reveal before the Step, or lost its credit did not qualify. Reports include a second cut restricted to the three-action commitment. This localizes where the current search stopped carrying an observed opportunity. It cannot assess ungenerated alternatives requiring other enabling moves or prove a causal change in win rate.
- [Rust test log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/exploration/tests3.log) records 69 passing tests and ten ignored. [Python test log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/exploration/python_final.log) records 347 passing tests and one skipped. Scoped Ruff, rustfmt and whitespace checks passed.

Run from the research worktree’s `polyfish-rs` in the project PyTorch environment. To recompute the analysis from the saved replays, use the last command with a fresh tag. The replay runner verifies binary, source and fixture hashes for existing results. Use a fresh output directory for a different build.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python -B long_explore_inventory.py
python -B long_explore_replay.py
python -B long_explore_report.py --tag recheck
```
