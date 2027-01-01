# Exploration orders after a reveal

**Use the combined setting for the next goal-adherence experiment.** On 720 fresh maps played from both seats against Full Strategist, completing all open orders rose from 97.16% to 98.51% of eligible ordinary turns. Exploration misses that left fog fell from 114 to 50. The win count moved from 726 to 724 in 1,440 games. Both adherence and requested-area coverage improved in the repeat. Winning more games remains unproven.

The combined setting is `unique_exploration=true` and `reveal_budget=2` on fan4c20. Set `fog_audit=true` for the additional metrics. All settings are opt-in. No production defaults or weights changed.

## What changed

The [earlier replay](long_exploration_audit.md) found that 871 of 1,256 missed exploration orders occurred on immediate victories. Of the 385 other misses, 279 still uncovered the entire assigned area. This experiment separates three effects.

1. **Assignment.** Keep teacher priority and the existing per-unit threshold. A set of proposed Steps can all earn fresh exploration credit under initial vision ranges only if there is a possible last Step with a private hidden tile. Remove one such Step and repeat. If that process gets stuck, drop the lower-priority conflict and try to refill the slot from compatible teacher-approved Steps. Keep the existing combat, defense, capture and funding orders. This check is exact for fixed footprints. Combat, blocked paths and changing vision can still make a particular execution fail.
2. **Search.** Each Metal pruning pass can save up to two distinct exploration endpoints per board before the global beam cut. A small Rust pass uses the returned batch to estimate which other open orders could still be served after the reveal. It checks root-legal actions, disjoint units and destinations, held goals, available stars, technology funding and overlapping vision. It allows at most one combat. It merges at most two alternatives into the existing finalist budget. A visible, immediately winning capital capture takes precedence. The existing recursive long1 model reranks within the highest goal tier on MPS. Only the prefix through the reveal can be executed. The executor checks legality and replans after gaining information. The estimate can misjudge combat consequences and cannot credit new options hidden by fog.
3. **Measurement.** Read every executed action through EndTurn or a terminal action. Report winning actions separately. Literal completion uses the engine’s order grades. Coverage counts the distinct initially hidden tiles in the union of the **original** exploration targets that were revealed by any action before turn end. The report also includes the revised target union, total new tiles, attack counts, held goals and the old metric including terminal turns. Comparing original areas avoids giving the assignment change credit for shrinking its denominator within a turn. Different games still visit different positions.

All three options default off. The candidate generator, long1 predictor, readout and compact policy stayed frozen. Every factorial arm uses the same deterministic heuristic goals before repair, ten-action horizon, up to three executed actions per search, and at most 20 distinct recursive transitions per scored root. The archive operates on actions already proposed by the GPU. It does not expand the candidate catalog or add an inference round.

## Design

[Protocol](recursive_results/reveal/protocol.json) · [Frozen settings and hashes](recursive_results/reveal/r1/frozen.json) · [Smoke test](recursive_results/reveal/r1/smoke.json) · [Pilot](recursive_results/reveal/r1/pilot.json)

We locked separate maps for the 24-game parity check, 96-game pilot, 720-game first test and 720-game repeat. Each test used 360 fresh Might maps played from both seats against Full Strategist, with tribe pairings rotated from the seed JSON. A win counts as one and a draw as zero. The primary comparison was the combined variant against the capped control. We sampled entire maps with replacement 10,000 times, preserving both seats and all arms together. Intervals are marginal 95% percentile intervals, without adjustment for multiple outcomes.

With only the new audit active, all actions, grades and outcomes matched the earlier executable in 24 of 24 games. The pilot increased full completion from 96.62% to 98.20% and reduced misses with fog remaining from eight to four. It cost one win. Pilot and parity maps are excluded below. No settings changed between tests.

## First test against Full Strategist

“Complete turns” counts ordinary turns on which every initially open order was fulfilled, among ordinary turns with at least one open order. “Explore orders” counts individual orders. The last two columns use all ordinary turns. Each row covers 720 games. [Counts and paired estimates](recursive_results/reveal/r1/primary.json) · [First changed turns](recursive_results/reveal/r1/primary_pairs2.json)

| Variant | W / D / L | Wins | Complete turns | Explore orders | Original area covered | New tiles / turn | Attacks / turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Capped control | 360 / 18 / 342 | 50.00% | 97.15% | 98.60% | 99.600% | 3.874 | 1.323 |
| Assignment | 360 / 17 / 343 | 50.00% | 97.96% | 99.29% | 99.617% | 3.871 | 1.332 |
| Reveal protection | 367 / 11 / 342 | 50.97% | 97.56% | 98.95% | 99.857% | 3.896 | 1.320 |
| Combined | 366 / 11 / 343 | 50.83% | 98.44% | 99.67% | 99.860% | 3.878 | 1.337 |
| Earlier uncapped executor | 323 / 11 / 386 | 44.86% | 97.42% | 98.58% | 99.630% | 3.730 | 1.211 |

| Change vs control in pp | Wins | Complete turns | Explore orders | Original area covered |
|---|---:|---:|---:|---:|
| Assignment | 0.00 [-0.83, +0.83] | +0.81 [+0.61, +1.03] | +0.70 [+0.54, +0.87] | +0.017 [+0.001, +0.044] |
| Reveal protection | +0.97 [-0.56, +2.50] | +0.40 [+0.19, +0.62] | +0.36 [+0.19, +0.53] | +0.258 [+0.153, +0.381] |
| Combined | +0.83 [-0.83, +2.50] | +1.29 [+1.03, +1.56] | +1.07 [+0.87, +1.30] | +0.260 [+0.154, +0.383] |
| Earlier uncapped executor | -5.14 [-8.89, -1.25] | +0.27 [-0.19, +0.71] | -0.02 [-0.34, +0.30] | +0.030 [-0.141, +0.209] |

Assignment removed 96 orders net and found two substitutes in 90 ordinary turns. Protection alone kept the teacher's assignment rule intact. It reduced individual exploration misses leaving any fog from 57 to 22. The combined variant also left 22. The corresponding counts of **hidden tiles** were 143, 51 and 50. Multiple orders can point at the same hidden tile.

In 75 games the first change from assignment alone occurred on a turn that ended normally in both versions. All-order completion improved on 68 of these turns and original area coverage changed on none. The combined variant’s first ordinary change was often only a reordering of the same moves (633 of 657). The first observed change is an imperfect guide to how later play differs.

## Repeat on new maps

[Repeat results](recursive_results/reveal/r1/repeat.json) · [First changed turns](recursive_results/reveal/r1/repeat_pairs2.json)

| Variant | W / D / L | Wins | Complete turns | Explore orders | Original area covered | New tiles / turn | Attacks / turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Capped control | 366 / 15 / 339 | 50.83% | 97.16% | 98.41% | 99.686% | 3.910 | 1.289 |
| Assignment | 364 / 13 / 343 | 50.56% | 98.14% | 99.19% | 99.703% | 3.918 | 1.285 |
| Reveal protection | 358 / 18 / 344 | 49.72% | 97.64% | 98.82% | 99.843% | 3.911 | 1.281 |
| Combined | 358 / 16 / 346 | 49.72% | 98.58% | 99.57% | 99.851% | 3.911 | 1.274 |

| Change vs control in pp | Wins | Complete turns | Explore orders | Original area covered |
|---|---:|---:|---:|---:|
| Assignment | -0.28 [-1.11, +0.56] | +0.98 [+0.78, +1.20] | +0.78 [+0.62, +0.94] | +0.017 [-0.008, +0.053] |
| Reveal protection | -1.11 [-3.06, +0.83] | +0.48 [+0.28, +0.69] | +0.41 [+0.26, +0.57] | +0.156 [+0.061, +0.252] |
| Combined | -1.11 [-3.19, +0.83] | +1.42 [+1.15, +1.69] | +1.16 [+0.96, +1.38] | +0.165 [+0.072, +0.261] |

The completion and original-area gains held up. The six-win edge became an eight-win deficit. The repeat rules out neither a small improvement nor a small loss in strength.

## Both tests together

[All game counts and intervals](recursive_results/reveal/r1/combined.json) · [Paired first changes](recursive_results/reveal/r1/combined_pairs2.json)

| Variant | W / D / L | Wins | Complete turns | Explore orders | Original area covered | New tiles / turn | Attacks / turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Capped control | 726 / 33 / 681 | 50.42% | 97.16% | 98.50% | 99.643% | 3.892 | 1.306 |
| Assignment | 724 / 30 / 686 | 50.28% | 98.05% | 99.24% | 99.660% | 3.894 | 1.309 |
| Reveal protection | 725 / 29 / 686 | 50.35% | 97.60% | 98.89% | 99.850% | 3.903 | 1.300 |
| Combined | 724 / 27 / 689 | 50.28% | 98.51% | 99.62% | 99.856% | 3.894 | 1.306 |

| Change vs control in pp | Wins | Complete turns | Explore orders | Original area covered |
|---|---:|---:|---:|---:|
| Assignment | -0.14 [-0.76, +0.49] | +0.89 [+0.75, +1.04] | +0.74 [+0.63, +0.85] | +0.017 [+0.000, +0.039] |
| Reveal protection | -0.07 [-1.32, +1.18] | +0.44 [+0.29, +0.59] | +0.39 [+0.27, +0.50] | +0.207 [+0.135, +0.283] |
| Combined | -0.14 [-1.46, +1.18] | +1.35 [+1.16, +1.54] | +1.12 [+0.97, +1.27] | +0.213 [+0.141, +0.289] |

| Ordinary exploration results | Control | Assignment | Protection | Combined |
|---|---:|---:|---:|---:|
| Unfulfilled orders | 392 | 197 | 290 | 98 |
| Entire target area revealed anyway | 278 | 86 | 240 | 48 |
| Some target fog remained | 114 | 111 | 50 | 50 |
| Hidden tiles left across original target unions | 255 | 243 | 107 | 103 |
| Incompatible turns after assignment | 188 | 0 | 184 | 0 |
| Misses on immediate victories, counted separately | 861 | 840 | 854 | 838 |

- **Assignment** accounts for most of the literal compliance improvement. In the combined arm, it repaired 186 ordinary turns, substituting six orders and reducing total assignments by 188 on those turns. Removing a conflicting task makes the assignment easier. Protection alone reproduces most of the area gain with the original assignment rule.
- **Protection** archived at least one reveal at 27,680 of 97,115 combined searches. In 13,917 it found a compatible continuation. In 10,307 the projected goal score strictly exceeded the original best. These count estimates before the final choice. The combined arm used 600,747 recursive transitions against 606,925 for control. There were 724 immediate winning captures.
- **Concentration of scouting.** The combined arm raised the fraction of turns completing every exploration order from 97.55% to 99.36%. The change in all newly revealed tiles per ordinary turn was +0.003 [−0.025, +0.030]. The change in attacks per ordinary turn was −0.0004 [−0.0176, +0.0172]. The model covers requested areas more reliably. We found no evidence it sees more of the map overall.
- **Other goals.** The combined arm kept all 3,153 previously satisfied orders. Completion of open non-exploration orders moved from 98.68% to 98.64%, a change of −0.041 pp [−0.121, +0.039]. The old full-completion metric including winning turns went from 94.76% to 95.82%. Excluding victory changes the level, and the gain persists under either definition.
- **Strength.** The combined arm gained 46 wins and lost 48 on paired games. Its difference against control was −0.14 pp [−1.46, +1.18]. This result does not establish a win improvement or prove equal strength.

## Returning to the original 385 missed orders

[Recovery counts and file hashes](recursive_results/reveal/r1/recovery/summary.json) · [Branch records](../../polyfish-rs/diagnostics/recursive_physics/executor/long/reveal/r1/recovery) · [Earlier diagnoses](../../polyfish-rs/diagnostics/recursive_physics/executor/long/reveal/../dual/exploration/diagnosis.jsonl)

We replayed the prior 1,440 capped games against their recorded actions and checked full grades and summaries. For each of 368 ordinary turns containing a miss, the engine forked the exact game and Strategist history before assignment. Each variant played one whole turn from that point, with no opponent reply. Control reproduced all 368 turns exactly, including plans, commitments and order grades. This sample was selected for failures. It estimates recovery on those cases, not the frequency of new failures in fresh games.

| Measure | Control | Assignment | Protection | Combined |
|---|---:|---:|---:|---:|
| Original misses no longer assigned, of 385 | 0 | 208 | 0 | 208 |
| Original misses now fulfilled literally | 0 | 1 | 98 | 97 |
| Also preserved every other original success | 0 | 1 | 96 | 95 |
| Original missed areas now fully seen, of 106 incomplete | 0 | 0 | 67 | 67 |
| Previous fully seen areas lost, of 279 | 0 | 0 | 0 | 0 |
| Original target tiles covered, of 1,882 | 1,641 | 1,639 | 1,789 | 1,789 |
| Turns completing the original list, of 368 | 0 | 0 | 91 | 91 |
| Turns completing the issued list, of 368 | 0 | 191 | 91 | 283 |
| Attack commands | 1,096 | 1,080 | 1,079 | 1,064 |
| Identical original attack commands retained | 1,096 | 1,028 | 936 | 874 |

A removed order never counts as recovered. Preservation here requires every previously completed order to remain assigned and fulfilled. The area metric credits any action, even when the exact move never happens. Individual areas can overlap. The original target union includes all exploration assignments on these turns.

**What search actually recovered.** With the exact goal list fixed, protection recovered 83 of 344 orders previously ranked below the best goal tier, 13 of 39 dropped after a reveal, the single proposal-limit miss and the single final-selection miss. It recovered 95 of the 175 cases with a previously demonstrated preserving route and kept the other successes in 93 of them. Of 119 cases whose demonstrated preserving route started with the missed Step, it recovered 55, keeping the other successes in 53. It also found three preserving recoveries beyond the earlier bounded witness search. These counts describe the old failure point, even when the new policy solved the turn via a different route.

**What it traded.** The combined arm made 32 fewer attacks on these selected turns and retained 874 of the 1,096 original commands. Some attacks were redirected to other units or targets. Full-game attack frequency was essentially unchanged. This replay cannot tell us whether any single change improved the eventual game outcome.

### Whole-turn examples

The [five comparisons](recursive_results/reveal/r1/recovery/examples.json) include every executed command grouped by search. Tile numbers are engine indices. See the [earlier audit](long_exploration_audit.md) for the legal alternatives that informed these tests.

- **Rerouting combat, seed 99003050, seat 1, turn 10.** The control attacked 71 → 84, spending the unit assigned to explore 71 → 72. It revealed one of nine requested tiles. The combined version moved 58 → 59, moved 70 → 82, attacked 82 → 84, then explored 71 → 72. By EndTurn it had all four orders, all nine tiles and the same number of attacks.
- **Six orders, 99005007, seat 1, turn 12.** Control began with 75 → 85 to attack and lost the exploration assignment for 75. Both versions with reveal protection explored 61 → 51 and 75 → 86, then satisfied the attack order on 85. The combined version attacked from 95 and 86, attacked 51 → 39 and finished with all six orders.
- **The earlier ranking miss, 99005049, seat 2, turn 11.** The combined version attacked 49 → 46 and moved 36 → 35 in its first commitment. It met all three orders through EndTurn. A different prefix fixed this without changing the model weights.
- **Duplicate assignments, 99005009, seat 1, turn 29.** The combined version kept just 20 → 31 for tile 43. The entire sequence of moves was identical to control. This improvement is solely in the assignment.
- **Still missed, 99003058, seat 1, turn 5.** All variants researched, moved 28 → 29, then 52 → 63 and finished with three of four goals. None found the legal 28 → 38 opening that would have revealed tile 48 and allowed all four. An optimistic estimate of untouched actions cannot guarantee recovery of every legal route.

## Timing

The [standard speed test](recursive_results/reveal/r1/speed.json) used the same three 240-game Domination blocks against ordinary Strategist as the previous experiments. The full fog audit was off. The first three variants ran in rotating order. Protection alone ran separately after the other three. Wall time includes runner and model setup. The benchmark target applies to the game loop.

| Variant | Three loops in seconds | Median loop | Median wall |
|---|---:|---:|---:|
| Capped control | 12.69 / 12.61 / 12.00 | 12.61 | 12.98 |
| Assignment | 12.06 / 12.64 / 12.21 | 12.21 | 12.54 |
| Combined | 11.85 / 12.55 / 12.18 | 12.18 | 12.53 |
| Reveal protection | 12.90 / 12.42 / 12.38 | 12.42 | 12.80 |

In the Full Strategist Might study with audit enabled, median loop times were 13.41 s for control, 13.61 s for assignment, 13.08 s for protection and 13.37 s combined. The six combined runs were 14.46, 13.58, 13.27, 12.63, 12.41 and 13.48 s. Five of six cleared 14 s. Median combined wall time was 13.75 s. These observations are machine-specific. The speed test and the Full Strategist study differ in opponent, game mode, maps and auditing.

The [release test log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/reveal/tests2.log) shows 80 passing tests and ten ignored, including a real Metal mixed batch. The [Python test log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/reveal/python_final.log) shows 355 passing tests and one skipped. The [final build comparison](recursive_results/reveal/finalcheck/parity.json) matched all 24 game records in each of four variants after adding the focused replay hooks. [Arena recheck](../../polyfish-rs/diagnostics/recursive_physics/executor/long/reveal/verify.log) · [Speed log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/reveal/speed.log) · [Protection speed log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/reveal/speed_protect.log)

The new Python files passed Ruff checks and formatting. The executor and added Rust modules passed rustfmt. The pre-existing `village::opening` line wrap in the parent portfolio module remains outside this change. Git whitespace checks passed.

## Reproduction

[Assignment](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/explore_assignment.rs) · [Measurements](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/explore_metrics.rs) · [Metal pruning](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/search.metal) · [Opportunity estimate](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/reveal.rs) · [Branch replay](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/explore.rs) · [Arena](../../polyfish-rs/long_reveal_arena.py) · [Turn counts](../../polyfish-rs/long_reveal_metrics.py) · [Paired intervals](../../polyfish-rs/long_reveal_report.py) · [First differences](../../polyfish-rs/long_reveal_pairs.py) · [Recovery audit](../../polyfish-rs/long_reveal_recovery.py)

Run from `polyfish-rs` in the project PyTorch environment on Apple silicon. Both workflows require the [local study archive](recursive_results/README.md), including the frozen models, dual study and seed lists.

### Check the historical records

The original control smoke test compares all 24 games with the earlier dual-study engine. The focused replay uses a separate build and the original missed turns. These commands validate the saved data against the matching binaries.

```sh
python -B long_reveal_arena.py smoke --run r1 --report --binary diagnostics/recursive_physics/executor/long/reveal/r1/world_pilot
python -B long_reveal_recovery.py --run r1 --report --binary diagnostics/recursive_physics/executor/long/reveal/r1/recovery/world_pilot
```

### Compare variants on the current engine

Use an unused run name throughout. The map generator changed, so the same seeds can give different boards. Run the combined variant alone for a quick smoke test. The pilot and match panels then compare all requested variants, including control, on the same build. Keep the historical control parity and missed-turn checks above separate from these new games.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python -B long_reveal_arena.py smoke --arms both --run fresh
python -B long_reveal_arena.py pilot --run fresh
python -B long_reveal_arena.py match1 match2 match3 --arms control assign protect both original --run fresh
python -B long_reveal_arena.py guard1 guard2 guard3 --arms control assign both --run fresh
python -B long_reveal_arena.py guard1 guard2 guard3 --arms protect --run fresh
python -B long_reveal_arena.py match4 match5 match6 --run fresh
python -B long_reveal_report.py primary --arms control assign protect both original --run fresh
python -B long_reveal_report.py repeat --run fresh
python -B long_reveal_report.py combined --run fresh
python -B long_reveal_report.py speed --run fresh
python -B long_reveal_pairs.py primary --run fresh
python -B long_reveal_pairs.py combined --run fresh
```
