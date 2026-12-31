# Exact plan regret and compute-constrained distillation

2026-12-31 · Frozen recursive search · Research worktree

**Keep the cost-trained policy with the 20-transition cap as the challenger. Keep the existing executor as the default.** The challenger won 96 additional games out of 1,440 against Full Strategist. The gain held on new maps, as did a small drop in completing assigned goals. The trained value readout did not improve on the original. The candidate generator and the full recursive model stayed frozen.

- **Strength.** With the cap, the new policy gained 7.36 percentage points in the first test and 5.97 in the independent repeat. It won more games in each of the six blocks. Uncapped, it gained 7.36 and 5.69. Almost all of the improvement was present before limiting search.
- **Compute.** The cap removed 35.7% of the trained policy's recursive transitions in Might, with two more wins. In the standard speed test the capped policy finished all three runs below 14 seconds per 240 games. Full Strategist in Might was slower and more variable.
- **Goal adherence.** Turns meeting all open goals fell from 95.45% to 94.77% of eligible turns. Turns with an unmet exploration order account for 0.59 of the 0.67 percentage point gap. The uncapped policy had nearly the same shortfall.
- **Value learning.** Exact replay covered 83.8% of changed choices on held-out maps, up from 24.6%. Improvements were about twice as common as setbacks but half as large on average. The net score gain was indistinguishable from zero. The new readout won ten fewer games than baseline in the first test and nine fewer in the repeat.

## Playing against Full Strategist

We ran identical maps and both seats for each model, in three blocks of 240 Might games. Each test covers 360 distinct maps. After seeing the first test, we specified [five arms for replication](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/repeat_protocol.json) on 360 more maps with the same tribe schedule. We did no further fitting. Treat that second test as the check of the first result. Each interval below is a marginal 95% paired percentile interval from 10,000 resamples of entire maps, holding both seats together. The intervals have no correction for testing multiple variants. Draws count as zero wins.

Goal completion means the fraction of turns with at least one open order where every open order was achieved. This uses all actions through the end of the turn. Different play changes which orders arise later and how many turns are eligible. The first turn where actions differ but both variants start from the same history and orders gives a narrower comparison.

### First 720 games per model

| Arm | W / D / L | Wins | Win change, pp [95% interval] | All open orders | Goal change, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| Baseline | 327 / 12 / 381 | 45.42% | — | 95.53% | — |
| Baseline + cap | 321 / 14 / 385 | 44.58% | −0.83 [−3.47, +1.67] | 95.37% | −0.16 [−0.52, +0.20] |
| Prior policy | 334 / 22 / 364 | 46.39% | +0.97 [−2.50, +4.58] | 95.30% | −0.22 [−0.72, +0.27] |
| Prior policy + cap | 336 / 15 / 369 | 46.67% | +1.25 [−2.50, +5.00] | 95.06% | −0.46 [−0.94, +0.01] |
| Immediate value | 325 / 8 / 387 | 45.14% | −0.28 [−4.17, +3.61] | 95.35% | −0.18 [−0.67, +0.31] |
| Targeted regret | 317 / 13 / 390 | 44.03% | −1.39 [−4.58, +1.94] | 95.34% | −0.18 [−0.64, +0.26] |
| Cost-trained policy | 380 / 8 / 332 | 52.78% | +7.36 [+3.89, +10.83] | 94.91% | −0.61 [−1.08, −0.16] |
| Cost-trained policy + cap | 380 / 15 / 325 | 52.78% | +7.36 [+3.75, +10.97] | 94.88% | −0.65 [−1.11, −0.19] |
| Both fits + cap | 367 / 11 / 342 | 50.97% | +5.56 [+2.08, +8.89] | 94.97% | −0.56 [−1.06, −0.08] |

[Game records](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/match1-match2-match3__base-anchored-own-cap20-fan4-fan4c20-r2-fan4c20r2-base20.csv) · [Paired effects](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/primary_effects.json) · [Turn audit](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/primary_audit.json)

The cost-trained policy with the limit gained 44 wins over the previous policy with the same limit (+6.11 pp, 95% interval +2.22 to +10.00). The limit alone on the baseline cost six wins. Adding the targeted readout to the cost-trained policy with the limit cost 13 wins (−1.81 pp, −4.58 to +0.97). The latter comparison leaves a small gain possible. The combined variant has no clear case for deployment.

### Independent repeat of 720 games per model

| Arm | W / D / L | Wins | Win change, pp [95% interval] | All open orders | Goal change, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| Baseline | 314 / 16 / 390 | 43.61% | — | 95.37% | — |
| Prior policy | 331 / 10 / 379 | 45.97% | +2.36 [−1.39, +6.25] | 95.14% | −0.22 [−0.71, +0.29] |
| Targeted regret | 305 / 15 / 400 | 42.36% | −1.25 [−4.31, +1.67] | 95.47% | +0.11 [−0.28, +0.49] |
| Cost-trained policy | 355 / 12 / 353 | 49.31% | +5.69 [+2.08, +9.31] | 94.69% | −0.67 [−1.18, −0.16] |
| Cost-trained policy + cap | 357 / 10 / 353 | 49.58% | +5.97 [+2.36, +9.58] | 94.66% | −0.70 [−1.19, −0.21] |

[Game records](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/match4-match5-match6__base-anchored-fan4-fan4c20-r2.csv) · [Paired effects](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/repeat_effects.json) · [Turn audit](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/repeat_audit.json)

Against the same new policy without the cap, the capped model changed wins by 0.00 pp [−2.36, +2.50] on the first test and +0.28 pp [−2.08, +2.64] on the repeat. Its changes in goal completion were −0.04 and −0.03 pp. The measured savings are substantial. A small playing cost remains possible.

### Both sets together, descriptive only

| Arm | W / D / L | Wins | All open orders | Incomplete / eligible turns | Exploration misses, alone / mixed¹ | Forecast edges | Edges per turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 641 / 28 / 771 | 44.51% | 95.45% | 941 / 20,664 | 623 / 91 | 899,627 | 35.02 |
| Prior policy | 665 / 32 / 743 | 46.18% | 95.22% | 1,011 / 21,153 | 671 / 99 | 1,066,607 | 40.83 |
| Cost-trained policy | 735 / 20 / 685 | 51.04% | 94.80% | 1,064 / 20,474 | 711 / 108 | 953,071 | 37.67 |
| Cost-trained policy + cap | 737 / 25 / 678 | 51.18% | 94.77% | 1,070 / 20,468 | 725 / 104 | 612,477 | 24.29 |
| Targeted regret | 622 / 28 / 790 | 43.19% | 95.41% | 945 / 20,571 | 628 / 92 | 894,959 | 34.76 |

¹ Counts of turns where exploration was the only type of missed order or one of several types. [Game records](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/match1-match2-match3-match4-match5-match6__base-anchored-fan4-fan4c20-r2.csv) · [Combined counts and timings](recursive_results/dual/combined_effects.json)

The differences in incomplete turns per 100 eligible turns break down into +0.527 with only exploration missing, +0.068 with exploration and other orders missing, and +0.079 with only other orders missing. Of the 1,256 missed individual exploration orders under the capped policy, 1,189 had no matching direct step in the turn. The baseline also had many such cases (999 of 1,056). This count cannot tell whether that step was legal or whether another action could have completed the order.

| Order type | Missed / assigned, baseline | Missed / assigned, cost-trained policy + cap |
|---|---:|---:|
| Explore | 1,056 / 26,945 (3.92%) | 1,256 / 27,192 (4.62%) |
| Attack | 155 / 7,814 (1.98%) | 172 / 8,263 (2.08%) |
| Save for tech | 144 / 1,926 (7.48%) | 161 / 2,056 (7.83%) |
| Defend | 13 / 867 (1.50%) | 19 / 712 (2.67%) |
| Approach | 14 / 1,749 (0.80%) | 13 / 1,851 (0.70%) |
| Capture | 6 / 2,448 (0.25%) | 3 / 2,623 (0.11%) |

No initially completed order was lost by the capped policy. In the 668 eligible first turns where its played sequence differed from baseline, neither side gained or lost a fully completed turn relative to the other. The gap appears in the later, diverged histories. That leaves open whether the policy passed up attainable orders, made later orders harder to achieve or encountered different orders. It would be premature to penalize the policy for every miss.

## Throughput

The established speed test is a serial 240-game Domination loop against ordinary Strategist on Apple GPU (MPS). Each run uses different maps with both seats. The wall column includes process startup. All times are seconds. Work counts cover all 720 speed games. The scorer timer runs inside search.

| Arm | Loops for 240 | Median | Median wall | Searches | Forecast edges | Edges per turn | Scorer time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 13.09 / 11.72 / 9.96 | 11.72 | 12.14 | 53,390 | 510,538 | 34.66 | 20.31 |
| Baseline + cap | 11.93 / 10.76 / 9.85 | 10.76 | 11.14 | 52,664 | 331,030 | 22.60 | 17.14 |
| Prior policy | 15.46 / 15.16 / 13.81 | 15.16 | 15.63 | 56,529 | 612,867 | 41.20 | 22.03 |
| Prior policy + cap | 13.90 / 13.59 / 13.77 | 13.77 | 14.13 | 57,707 | 401,303 | 26.73 | 18.33 |
| Immediate value | 11.04 / 11.86 / 10.36 | 11.04 | 11.41 | 54,876 | 523,280 | 35.41 | 19.35 |
| Targeted regret | 11.59 / 11.22 / 10.17 | 11.22 | 11.58 | 52,598 | 507,130 | 35.01 | 18.73 |
| Cost-trained policy | 12.48 / 13.63 / 13.07 | 13.07 | 13.43 | 55,109 | 529,836 | 36.60 | 19.78 |
| Cost-trained policy + cap | 11.51 / 12.86 / 11.94 | 11.94 | 12.31 | 55,157 | 346,269 | 23.78 | 16.71 |
| Both fits + cap | 11.69 / 14.32 / 13.88 | 13.88 | 14.25 | 55,345 | 347,612 | 23.92 | 19.08 |

[Speed game records](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/guard1-guard2-guard3__base-anchored-own-cap20-fan4-fan4c20-r2-fan4c20r2-base20.csv) · [Paired effects and timings](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/timing_effects.json) · [Audit](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/timing_audit.json)

The cap reduced the trained policy’s speed-test forecast work by 34.6%. It saved 3.07 seconds of scorer time across three runs. Compared with baseline, the capped policy spent 3.60 seconds less in the scorer and 3.45 seconds more in preparation. It also made 1,767 more searches. The difference in median elapsed time versus baseline was +0.22 seconds per 240. Fewer scored edges alone do not guarantee faster play.

Might against Full Strategist is a separate workload. The capped policy ran in 13.45, 14.09 and 14.63 seconds on the first test and 11.94, 11.42 and 14.01 on the repeat. Only three of the six runs cleared 14 seconds. Its median loop took 13.73 seconds (14.10 with startup) compared with 14.21 uncapped and 12.49 for baseline. Some Might runs overlapped CPU analysis. Use the separate speed test to evaluate the established budget.

## What changed

We ran two training tracks in parallel, reusing verified full games from the [previous study](long_fork_study.md). The action generator, long1 recursive predictor, deterministic heuristic goals, 10-action horizon and three-action commitment stayed fixed. All optional reranking operates inside the highest goal tier and checks legality at execution. We only simulate the other player to label training and evaluation data. Live search stays within our turn.

We pinned the prior live binary separately from the Rust replay build to avoid changing engine versions during the comparison. The [protocol](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/protocol.json) separates training, validation, development games and tests. The [selection](recursive_results/dual/selection.json) records the checkpoint and artifact hashes before the tests. The two unused shards named train19 and train20 were reserved as test data throughout. The new teacher played 288 games on 144 maps. We verified all 38,195 recorded decisions and scored 16,015 reranked positions. These games are separate from all live arena maps. All history checks reconstruct turns by game, seat and turn number.

### Learning from the exact selected plans

The earlier replay scored one continuation per opening action. It could not compare two plans that differed after the first move. The new [targeted replay](../../polyfish-rs/long_target_cache.py) takes the recorded original plan and the actual highest-scoring plans from the immediate c4 and reply c2 readouts over all tied finalists. It deduplicates whole sequences. The [Rust replay](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/target.rs) forks the real game at that decision, plays each selected sequence through EndTurn and plays one fixed Full Strategist response. It checks the original trajectory and starting goals on return. A comparison requires fully legal explicit plans, a complete reply, no terminal result, no fallback finish and equal realized goal completion. Outcomes are scored using the frozen compact actor’s 12 visible state features. The score is a proxy for position strength.

Across six training batches, 19,362 of 46,740 reranked positions had conflicting plans. In 5,773 of the disagreements **all three readouts picked the same opening**. The fit used 16,130 verified disagreements on 432 maps after filtering. The [shared readout](../../polyfish-rs/long_target_fit.py) learns centered same-position errors against the after-reply values, with a penalty for changing other predictions. Validation uses exhaustive replay of every surviving finalist, including newly selected plans, on a separate 72 maps. The selection rule rewards measured strength gains averaged by map and limits drift, unsupported changes and immediate regret. Unsupported results are tracked separately and give no credit.

| Start and run | Fit maps | Epoch selected / last | Train loss | Validation loss | Verified changed plans | Development wins vs parent |
|---|---:|---:|---:|---:|---:|---:|
| Immediate c4 → r1a | 144 | 1 / 4 | 0.015025 | 0.014406 | 388 / 441 | 136 vs 141 |
| Original → r1b_ref | 144 | 1 / 4 | 0.013766 | 0.012767 | 277 / 323 | 118 vs 116 |
| r1b_ref → r2 | 432 | 4 / 7 | 0.012920 | 0.012606 | 638 / 745 vs original | 117 vs 118 |

The r1b pilot initially used the wrong reference because its parent was supplied as a relative path. The corrected r1b_ref run resolves that path and compares to the original. We retained [r2](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/target/r2/readout.pt) for evaluation because its exact validation gain over the original increased and validation loss decreased. Gameplay stalled on the 288 development games. We stopped after the six-block fit. [Training history](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/target/r2/metrics.jsonl) · [Validation](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/target/r2/assessment.json) · [Held-out results](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/target/r2/held.json)

#### What the old labels missed

On the new held-out maps, r2 chose 1,351 different sequences from baseline in 1,054 whole turns. Of those choices, 533 began with the same move. The old sampling scheme covered 333 of the changed pairs (24.6%). The exact replay verified 1,132 (83.8%) across 915 turns. The new checks exclude five pairs the old scheme accepted. The remaining 219 changed choices are unverified.

- **199 better, 97 worse, 836 tied.** The average improvement was 0.0438 visible score units. The average setback was 0.0916, about twice as large. Over 12,715 comparable positions including agreements, the paired mean gain was −0.000013 [−0.000485, +0.000414]. The share of good changes alone is misleading.
- **The previous immediate-value result depended on the sampled alternatives.** For c4 vs original, the 1,372 changed pairs covered by both methods averaged +0.00307 [−0.00232, +0.00880]. The 3,469 additional pairs verified only by the new method averaged −0.00913 [−0.01336, −0.00469]. On the full comparable sample, r2 beat c4 by 0.00211 [0.00066, 0.00351]. This explains why better scores on a restricted choice set did not reliably translate to better live decisions.
- **The score has blind spots.** Eleven negative decisions changed only the visible opponent features. One loss appears on adjacent decisions within the same turn after the player took an extra step and saw another enemy. The largest negative case also lost income, resources and material. A newly visible unit can lower this estimate without demonstrating an actual loss of strategic strength. Repeated positions are correlated. The intervals cluster both seats and all their decisions by map. [Whole-turn examples](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/target/r2/tails.json)

### Teaching the policy to spend less compute

We trained just the 32 weights that score compact action proposals. The loss combines teacher cross-entropy, a penalty for moving away from the previous anchored policy on the whole legal set, an EndTurn drift penalty and a differentiable estimate of the number of moves near the proposal threshold. EndTurn is excluded from that count. The proposal estimate correlates with forecast work on the validation trajectories, but its correlation falls from 0.756 to 0.343 after controlling for the number of searches per turn. Actual game work and timing remain the test.

The [selected policy](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/budget/fan4/policy/actor.pt) used 51,041 teacher preferences on 648 maps. It selected epoch 6 with training cross-entropy 1.14123 and validation 1.13209, validation agreement 44.33% and regret 0.013565. A stricter follow-up used all 1,296 maps. It reduced development work below baseline but hurt goal completion. A further pilot protected the parent’s distribution on moves ready to fulfill an open order. It reduced local drift, yet did not recover whole-turn performance. The goal pilot’s settings were reconstructed after fitting and checked against the parent and data hashes. [Fit notes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/budget/fit_notes.md) · [Selected training history](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/budget/fan4/metrics.jsonl)

| Development variant | Wins / 288 | All open orders | Forecast edges |
|---|---:|---:|---:|
| Original | 116 | 96.22% | 178,120 |
| Prior anchored policy | 137 | 95.28% | 204,605 |
| Prior policy with a 20-edge limit | 123 | 95.80% | 138,099 |
| Cost-trained policy, fan4 | 143 | 94.94% | 193,017 |
| Further cost pressure, fan10 | 143 | 94.56% | 170,880 |
| Goal protection, goal2 | 140 | 94.78% | 184,464 |
| Cost-trained policy with a 20-edge limit | 142 | 94.86% | 118,961 |

We chose fan4 over fan10 because the same number of wins came with better goal completion and less teacher regret. Cost pressure alone left too many forecast edges. The 20-edge limit on fan4 took another 38.4% off its work for one fewer development win. With more pressure, exploration contributed most of the additional misses. Development games guided this choice and are excluded from final tests.

On [11,586 held-out choices](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/budget/assessment/results.json) the estimated proposals per turn fell from 24.57 for the prior policy to 17.16. Top-choice agreement changed from 44.46% to 44.72%. Teacher regret changed by +0.000145 [−0.000505, +0.000783]. Teacher cross-entropy worsened by 0.03865 [0.03489, 0.04242]. The training achieved its proxy objective at a cost in probability accuracy.

### Hard compute limit

The [optional cap](../../polyfish-rs/long_edge_budget.py) counts unique recurrent transitions within each tied goal tier. It always keeps the original compact winner, covers distinct opening actions first, then fills remaining capacity in compact order. Shared prefixes count only once. The limit preserves each retained path at full depth. If all retained lines agree for the entire commitment, the executor can skip that ranking call. The filter runs on the host before the batched GPU forecast. It does not bound total game length, GPU padding or total wall time. It is disabled for adaptive commitments that require scores for all finalists.

In the [validation replay](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/caps.json), the 20-edge cap saved 28.8% of transitions and changed 355 openings in 297 of 2,519 complete turns. A cap of 24 saved 21.4% and changed 264 openings. This calibration used one-action commitments on fixed teacher states. The live test uses three-action commitments and allows the resulting histories to diverge.


## Decision and next measurement

Use [fan4](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/budget/fan4/policy/actor.pt) with the original value readout and a cap of 20 as the research challenger. Keep the existing default. Stop training r2 on this score. Further increasing pressure on proposal count also stopped helping on development games.

The next comparison should replay both policies from the same **later turn starts** with identical open orders. For each miss, replay a legal line that completes the order if one exists, then measure its effect after the reply. Count separately cases with no demonstrated way to complete, a missing proposal, an early prune and a reachable plan passed over in final scoring. This would test whether recovering exploration requires better proposals, stronger preservation during search, or changes to how goals are assigned. Use new development games for tuning and keep both completed test sets out of training.

## Reproducing and auditing the study

Run the following inside `polyfish-rs` in the research worktree. The original PyTorch environment is at `/Users/verdi/Development/Polyfish/polyfish-rs/.venv`. The [arm definitions](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/arms.json) reference local checkpoint paths. Use the existing [pinned game runner](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/arena_pilot) for this comparison. It has the same SHA-256 as the previous study’s release pilot. The separately built Rust target-replay binary is only needed for new labels.

[Exact regret diary and commands](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/target/diary.md) · [Policy fit recipes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/budget/fit_notes.md) · [Checkpoint selection](recursive_results/dual/selection.json) · [Replication plan](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/repeat_protocol.json)

The frozen actor check allows exactly one compact policy row to change. Replaying a report verifies the recorded actor, predictor, readout, generator, binary, configuration and map identities. The additional audit independently reconstructs complete turns and paired outcome transitions, checks cap accounting and records the first divergent turn. The effects script checks the game CSV against the complete turn totals and computes paired intervals against each reference. Its output path must be fresh.

```sh
python -B long_dual_lock.py --arms base anchored own cap20 fan4 fan4c20 r2 fan4c20r2 base20 --policy fan4 --head r2
python -B long_dual_arena.py match1 match2 match3 --report --arms base anchored own cap20 fan4 fan4c20 r2 fan4c20r2 base20
python -B long_dual_arena.py guard1 guard2 guard3 --report --arms base anchored own cap20 fan4 fan4c20 r2 fan4c20r2 base20
python -B long_dual_arena.py match4 match5 match6 --report --arms base anchored fan4 fan4c20 r2
python -B long_dual_audit.py match1 match2 match3 --arms base anchored own cap20 fan4 fan4c20 r2 fan4c20r2 base20 --output dual_audit_copy.json
python -B long_dual_effects.py match1 match2 match3 --output dual_effects_copy.json
```

For another run use a new output directory and new disjoint maps. The training scripts reject occupied directories. The two held-out shards were generated with `long_fork_data.py train19 train20` and `long_fork_cycle.py cache train19 train20` using the previous frozen teacher. The extra anchored fit used `long_budget_goals.py goal2 --end 40`. We chose `fan4` before `long_budget_assess.py fan4` opened the new test labels. All phases used the same observation features as the previous study. Local checkpoint directories and caches are research artifacts. The generator and live production settings are unchanged.


## Verification

The [Python suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/final_tests.log) passed 343 tests with one skip. The [release Rust world_pilot suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/dual/rust_suite.log) passed 65 with ten ignored. Scoped Ruff, rustfmt and whitespace checks passed. The [turn audit](../../polyfish-rs/long_dual_audit.py) ran separately on all 6,480 initial Might games, 3,600 repeated Might games and 6,480 standard timing games. The [paired analysis](../../polyfish-rs/long_dual_effects.py) verified recorded identities and the paired outcome counts. These totals exclude pilot and training games.
