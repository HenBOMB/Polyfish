# Which move did the executor choose?

December 31, 2026

**The largest measured shortfall occurs while building continuations.** Of 7,397 searches where the chosen plan fell short of the bounded engine search, 4,797 had no surviving plan that matched it. In all 4,797 the first action of the reference plan survived the initial expansion. More variety on the first move alone would miss this problem.

There is an important limit to the scoring rule. On these 600 maps from both seats, letting the engine choose between finalists produced 450 wins against Strategist. The full recursive scorer won 524. Improving agreement with the engine heuristic could hurt gameplay.

[Audit and per-split results](../../polyfish-rs/diagnostics/recursive_physics/executor/long/bmguard_regret_guard1_guard2_guard3_guard4_guard5.json) · [Pruning and benchmark settings](long_beam.md) · [Earlier readout validation](long_executor.md)

## Measuring action regret

I reconstructed all 88,512 searches from 24,327 own turns in the 1,200 recorded conditional-widening games (`bmguard`, `guard1` through `guard5`). The generator table, weights, Strategist and search limits stayed fixed. The [offline replay](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/panel.rs) requires the recorded plan to appear in the eligible tier and follows that plan. It advances by the actions actually taken, including early stops. The [replay driver](../../polyfish-rs/long_regret_replay.py) checked every game history, action count, number of plans, accepted actions and reveals against the archive. All matched. In contrast, the earlier coverage panels followed a common compact policy for matched comparisons.

For each observation, the engine replays each finalist under fog of war. A line is fully replayable if the engine can follow it to its planned endpoint. The executor can still play a legal prefix of a line that fails later. No rank is assigned if the chosen option has no complete continuation. Priority follows the goal key, including held objectives, completed orders, setup, funding and reserves. Among equal keys, a higher linear change in position strength wins. Differences of at most 0.00001 count as ties.

The [rank audit](../../polyfish-rs/long_regret.py) groups the eligible top goal tier by distinct first move, using all four semantic action fields. A move earns the score of its best fully replayable continuation in that tier. This gives credit for a good start even if the chosen continuation was weak. I repeated the calculation for the prefix up to the number of moves actually played (one to three) and for the chosen full sequence. Prefix ranks compare plans at that length. They cannot establish how many moves an alternate line would actually commit.

**Rank equals one plus the number of strictly better options.** Co-best choices share first. The table excludes forced choices, entirely tied groups and unrankable picks separately for each row. Each row has its own denominator.

| Choice | Contested | 1st | 2nd | 3rd | 4th or lower | Top three |
|---|---:|---:|---:|---:|---:|---:|
| First move | 12,383 | 91.88% | 5.70% | 1.20% | 1.21% | 98.79% |
| First move, unique best available | 7,657 | 90.44% | 9.22% | 0.31% | 0.03% | 99.97% |
| First move, at least four distinct options | 4,247 | 92.65% | 2.43% | 1.39% | 3.53% | 96.47% |
| Prefix played | 22,139 | 87.71% | 4.96% | 2.36% | 4.96% | 95.04% |
| Full sequence | 26,483 | 85.77% | 3.78% | 2.45% | 8.00% | 92.00% |
| First move, 7–10 reference actions | 1,116 | 86.47% | 10.66% | 2.15% | 0.72% | 99.28% |
| Full sequence, 7–10 reference actions | 4,987 | 82.39% | 2.05% | 2.89% | 12.67% | 87.33% |

The first-move counts were 11,378, 706, 149 and 150. There were 4,453 co-best picks. The other searches had one rankable move and that move was chosen (55,114), all rankable moves tied (20,207), or no complete continuation for the chosen move (808). Different action sets were present in 19,203 of the 20,207 entirely tied groups. Equal scores often cover genuinely different moves. They say little about future play.

The full scorer was invoked in 46,231 searches on 414,888 candidates. The audit matched both numbers and all five totals for changed first actions (15,654 overall). Restricting to those invocations, first-move rank one was 11,327/12,316 (91.97%) and full-plan rank one was 21,915/25,505 (85.92%) among contested choices.

**Regret** is the best available strength minus the chosen strength, at the same goal priority. Value gaps below the tie tolerance count as zero. A lower goal key is reported separately. Among 12,383 contested first moves, 10 lost goal priority. The remaining 12,373 averaged 0.00445 logit units of regret, including zeroes. For the 995 positive differences the median was 0.01812 and the 90th percentile was 0.16076. Full sequences averaged 0.00702 over 26,472 same-priority comparisons. These units do not translate directly to win probability.

## Selection versus missing options

A second test uses an independent engine beam with fresh legal actions and the same observation. Any fully executable line meeting or beating its goal key and strength qualifies. A line that outranks every other finalist can still miss that reference. The reference itself is bounded, so the results cannot establish optimal play.

| Outcome | All searches | 7–10 reference actions |
|---|---:|---:|
| Chosen plan matched or beat the reference | 81,115 | 8,613 |
| No matching plan in any final slot | 4,797 | 3,002 |
| Better continuation available after the same first action | 1,733 | 318 |
| A different first move was needed among eligible plans | 765 | 73 |
| A match survived but the scorer was skipped | 102 | 62 |
| Matching plans only outside the top goal tier | 0 | 0 |

Missing options account for 64.85% of all 7,397 shortfalls and 86.89% of the 3,455 on longer plans. Of the 2,600 shortfalls with a competitive finalist, 681 could match the reference while retaining the entire prefix played. In those cases, changing the intended suffix alone may have no effect before replanning. At least one shortfall occurred in 5,639 turns. A matching finalist was absent at least once on 3,798 turns.

Of the 4,797 missing cases, 2,767 already played the engine's first move. Another 810 retained it in a different finalist. The remaining 1,220 lost all lines starting with it by the end. The recorded first point of divergence from the exact reference was after action one in **all 4,797 cases**.

| First loss of reference path | All missing | Long missing |
|---|---:|---:|
| Shared beam | 1,986 | 1,525 |
| Within-goal proposal cutoff | 900 | 477 |
| Per-parent cap | 494 | 380 |
| Completed plan dropped | 203 | 8 |
| Generator filter | 611 | 313 |
| Outside vocabulary | 603 | 299 |

These are first divergences under the existing search limits. Changing one cutoff could expose a later restriction. There is no guarantee that recovering the reference would improve gameplay.

For the 6,180 shortfalls with a complete chosen plan and comparable goal keys, I split the score gap at the best available finalist, capped at the reference. Of 1,088.33 total logit units, 958.38 (88.1%) were still missing after picking the best available finalist. The other 129.94 (11.9%) were recoverable through selection. The remaining 1,199 incomplete choices and 18 different-priority choices have no comparable strength gap. On long plans the unavailable share of the comparable gap was 93.8%.

## Gameplay check

I replayed the same 600 maps from both seats against the same Strategist using the existing [engine tie-break control](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/panel.rs). It takes the highest strength among complete finalists that reproduce the predicted top goal key, keeping the compact choice when none qualify. It can inspect tied options even when the live scorer would skip them. It uses the same generation and pruning rules. Once moves diverge, later positions and candidate sets also differ.

| Method | guard1 | guard2 | guard3 | guard4 | guard5 | Wins | All new orders met |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full recursive scorer | 105 | 101 | 104 | 104 | 110 | 524/1,200 (43.67%) | 97.79% |
| Engine tie-break | 102 | 86 | 88 | 87 | 87 | 450/1,200 (37.50%) | 97.86% |

The full scorer's advantage was 6.17 percentage points (paired 95% interval +2.92 to +9.25, 10,000 map resamples with both seats together). The difference in completing all new orders was −0.07 points (−0.37 to +0.22). This tests a particular replacement rule. It cannot say which individual move maximizes win probability or how much better a different learned selector could be.

For the next experiment, preserve more distinct continuation states in the intermediate beam with goal priority held fixed. Measure paired wins and goal completion directly. For a win-based assessment of selection, branch from the same observation at selected decisions and play alternatives through to the end under fixed follow-up policies, with enough independent outcomes to quantify uncertainty.

## Reproduction

Use the [research environment and original gameplay files](long_beam.md) from `polyfish-rs`. The two replay commands create new files and refuse to overwrite previous runs. If the outputs already exist, run the final command to regenerate the report.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python long_regret_replay.py guard1 guard2 guard3 guard4 guard5
python long_regret_replay.py guard1 guard2 guard3 guard4 guard5 --reference
python long_regret.py guard1 guard2 guard3 guard4 guard5 --reference
```

[Metal and executor tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beam/pilot_regret.log) · [Python tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beam/tests_regret.log) · [Rust regression tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beam/rust_regret.log)
