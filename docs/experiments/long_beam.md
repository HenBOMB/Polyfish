# GPU pruning with the candidate generator frozen

December 31, 2026

**Widening the search after the Strategist's orders were met cut missed plans from 455 to 350 on the second panel.** On plans of seven to ten actions, coverage rose from 69.16% to 77.03%. In 1,200 separate games this version won 14 more games than the control. That difference is too small to establish a win-rate gain. All five 240-game loops took under 14 seconds. Two commands exceeded the budget when including startup and writing results.

Use conditional widening for follow-up experiments. Always widening preserved slightly more plans but reduced order completion across the two gameplay sets. Production defaults stay unchanged.

## Method

The deterministic Strategist chose orders for each turn. The executor searched up to ten own actions under fog of war, with a legality check before committing each of up to three moves. Opponent actions occur in actual games only. The original observation, root choices, strict goal priority, frozen full `long1` MPS scorer and its readout were kept fixed. No weights were trained. The candidate generator used the [expanded continuation at 0.65](long_generator.md) throughout the pruning comparisons. Its [table](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/continued/p65.f32) has SHA-256 `b02b6f596dcc95b43462dd48e5d4ac0a3054adfcf3cfa8722ffe347ec7013ed8`. The [runner](../../polyfish-rs/long_executor.py) checks this when enabling the pruning experiments. The paired report also checks both arms' digests and generator settings.

The previous shared beam repeatedly filled slots with permutations of a small number of moves. In the [development control](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmcheck_loss.json), 78 of 105 positions first lost at the beam had at least two finalists with all three of the following properties. They executed successfully, contained the same actions with the same multiplicities and reached exactly the same engine goal key and strength. On plans with 7–10 reference actions those repeated slots accounted for 2,586 of 6,540 finalists.

The [Metal change](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/search.metal) works within equal goal priority. An order-independent 32-bit signature sums a token for each board-local action ID. After selecting a prefix, the beam subtracts a temporary cost from competing prefixes with the same goal key and signature. They can still fill spare slots. This is a diversity heuristic. Different orderings can change the game state, and signatures can collide. The search keeps separate states and leaves the stored strength unchanged.

The first selected setting (`bmmax`) keeps the original 12 root choices, then permits six proposals per open parent and 24 intermediate slots. From action two through nine, it allows a 1.10 logit gap instead of 0.75 within the original goal rule and charges 1.0 for a repeated action set. The last action uses the original margin, with no diversity penalty, and the original strength ranking selects up to 12 finalists. Only the highest goal tier goes to the full recursive scorer. The [native runner](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/native.rs) sizes kernels and buffers together. The original four-child control still drives diagnostic panels even if the experimental fanout differs.

## Independent coverage

A separate compact policy drove all comparisons through the same 1,905 whole turns on 48 new maps from both seats. Each evaluation replayed every finalist with the engine after the search. Coverage is the share of searches with at least one fully executable plan beating the separate engine beam on goal priority, or matching it with strength at least as high within 0.00001. A different sequence can qualify. This bounded engine heuristic is only a reference. The engine's path, replay labels and scores stay out of live selection.

| Reference length | Searches | [Original pruning](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beamprobe/bmorig_loss.json) | [Selected pruning](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beamprobe/bmmax_loss.json) | [Full refresh with original pruning](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beamprobe/fused9_loss.json) |
|---|---:|---:|---:|---:|
| 1–3 | 4,230 | 99.36% | 99.53% | 99.57% |
| 4–6 | 1,333 | 87.70% | 91.30% | 91.00% |
| 7–10 | 658 | 66.87% | 76.60% | 73.86% |
| All | 6,221 | 93.43% | 95.34% | 95.02% |

There were 119 fewer misses (409 to 290, a 29.1% reduction). The paired gain was 1.91 percentage points with a 95% map bootstrap interval of +1.28 to +2.61. Full refresh is a separate reference with its original search limits. Its 310 misses are close to the selected result. At least one miss occurred in 324 turns with original pruning, 250 with the selected setting and 247 with full refresh.

| First point where a missed reference plan disappeared | Original | Selected |
|---|---:|---:|
| Outside vocabulary | 42 | 40 |
| Learned generator filter | 39 | 33 |
| Proposal margin or priority cutoff | 118 | 60 |
| Per-parent cap | 49 | 22 |
| Shared beam | 157 | 122 |
| Completed plan dropped later | 4 | 13 |

Repeated slots with equal replay results fell from 3,114/7,734 to 829/7,812 on long plans. The best compact line failed full replay in 76 positions versus 74 before. These counts locate the first divergence from the exact reference path. They do not attribute individual wins to each change.

## First held-out games

The [paired gameplay report](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/bmmax_vs_bmorig_beam1_beam2_beam3_beam4_beam5.json) covers five new sets of 120 maps from both seats. Each arm played ordinary Strategist. The game loop includes both policies, CPU setup per search, GPU generation, pruning, full recursive scoring, communication and execution. Command timing also includes Python startup, loading the models, opening setup and writing results. All measurements used AC power and `--overlap`. Trials ran sequentially, alternating which arm went first. Each 95% interval resamples 10,000 sets of map seeds with both seats together.

| Split | Original wins | Wide wins | Original loop | Wide loop | Original command | Wide command |
|---|---:|---:|---:|---:|---:|---:|
| beam1 | 91 | 105 | 11.13 | 12.51 | 12.30 | 13.68 |
| beam2 | 101 | 112 | 12.16 | 12.45 | 13.35 | 13.75 |
| beam3 | 102 | 105 | 11.23 | 12.58 | 12.52 | 13.92 |
| beam4 | 100 | 94 | 11.78 | 12.20 | 13.11 | 13.49 |
| beam5 | 101 | 103 | 11.40 | 11.77 | 12.69 | 12.93 |

The wide arm won 519/1,200 (43.25%) versus 495/1,200 (41.25%). The estimated gain of 2.00 percentage points had a 95% interval of −0.92 to +4.92. All five wide commands finished below 14 seconds. Median game-loop time rose from 11.40 to 12.45 seconds. Median command time rose from 12.69 to 13.68 seconds.

All new orders were completed in 18,635 of 19,077 eligible turns (97.68%) versus 18,714 of 19,070 (98.13%), a drop of 0.45 points with a 95% interval of −0.73 to −0.18. Neither arm lost any previously held order. Across complete turns, 350 of 23,662 scouting orders failed versus 270 of 23,081. Technology misses rose to 101/1,813 from 86/1,907. Games took different trajectories, so direct causation cannot be inferred for any individual order. Rejected follow-ups fell to 243/95,335 from 288/92,780. The adherence decline motivated a separate test of widening only after orders are complete.

## Following the orders first

I then added `--prune-after-goals` (`bmguard`). On every actual search root the executor checks the current observed order-completion mask. With any order outstanding, it keeps the original width, fanout, cutoff and ranking for that whole search. On a subsequent search where all orders are fulfilled, including turns with no orders, it uses the wide settings. Simulated completion alone cannot activate the change. Both modes can run in a single Metal batch. The learned generator and both scorers are the same in all cases. This cannot guarantee identical goals or outcomes in later turns, since earlier actions change which orders arise.

An integration test compares both modes in a mixed GPU batch with their standalone results. The full wide search produced byte-identical JSONL records on all 6,221 positions after adding the conditional mode. On this first panel the [conditional setting](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beamprobe/bmguard_loss.json) missed 306 positions. I set aside a second panel and a separate group of 600 paired maps to check the tradeoff independently.

On the second panel of 1,886 turns from 48 new maps, conditional widening reduced misses from 455 to 350. Its paired coverage improvement was 1.65 points (95% interval +1.07 to +2.26). Always widening reduced misses to 327, a gain of 2.01 points (+1.36 to +2.70). Of the conditional setting’s 350 misses, the first divergence from the engine path was a missing action for 44, the generator filter for 61, the early cutoff for 59, the child cap for 32, the shared beam for 142 and loss of a completed plan for 12.

| Reference length | Positions | [Original](../../polyfish-rs/diagnostics/recursive_physics/executor/long/guardprobe/bmorig_loss.json) | [After orders](../../polyfish-rs/diagnostics/recursive_physics/executor/long/guardprobe/bmguard_loss.json) | [Always wide](../../polyfish-rs/diagnostics/recursive_physics/executor/long/guardprobe/bmmax_loss.json) |
|---|---:|---:|---:|---:|
| 1–3 | 4,176 | 99.16% | 99.38% | 99.38% |
| 4–6 | 1,366 | 87.63% | 89.97% | 90.41% |
| 7–10 | 814 | 69.16% | 77.03% | 79.12% |
| All | 6,356 | 92.84% | 94.49% | 94.86% |

## Second held-out games

All three arms faced the same ordinary Strategist on the same 600 new maps in both seats. I rotated the run order across the five batches. Each timing is in seconds per 240 games. The paired reports compare [after orders vs original](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/bmguard_vs_bmorig_guard1_guard2_guard3_guard4_guard5.json), [wide vs original](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/bmmax_vs_bmorig_guard1_guard2_guard3_guard4_guard5.json) and [after orders vs wide](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/bmguard_vs_bmmax_guard1_guard2_guard3_guard4_guard5.json).

| Pruning | Wins | Win rate | All new orders completed | Follow-ups rejected | Median loop | Median command |
|---|---:|---:|---:|---:|---:|---:|
| Original | 510 | 42.50% | 18,456 / 18,856 (97.88%) | 302 / 91,505 | 11.55 | 12.95 |
| After orders | 524 | 43.67% | 18,417 / 18,834 (97.79%) | 256 / 93,397 | 12.06 | 13.46 |
| Always wide | 510 | 42.50% | 18,525 / 18,936 (97.83%) | 277 / 93,761 | 12.12 | 13.42 |

| Split | Original wins | After orders wins | Wide wins | Original loop | After orders loop | Wide loop | Original command | After orders command | Wide command |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| guard1 | 105 | 105 | 105 | 11.55 | 13.09 | 13.07 | 12.85 | 14.49 | 14.53 |
| guard2 | 109 | 101 | 98 | 12.06 | 12.82 | 12.86 | 13.52 | 14.11 | 14.16 |
| guard3 | 95 | 104 | 102 | 11.00 | 11.19 | 11.04 | 12.45 | 12.59 | 12.54 |
| guard4 | 102 | 104 | 100 | 12.04 | 12.06 | 12.12 | 13.50 | 13.46 | 13.42 |
| guard5 | 99 | 110 | 105 | 11.41 | 11.80 | 11.65 | 12.95 | 13.06 | 12.92 |

Conditional widening gained 1.17 percentage points in wins relative to the original (paired 95% interval −1.67 to +4.08) and 1.17 relative to always widening (−0.25 to +2.58). Its change in completing all new orders was −0.09 points vs original (−0.37 to +0.17). No arm lost an order that was already held at turn start. The results leave both a small loss and a gain in playing strength plausible. Goal completion also remains uncertain within a few tenths of a point. The first set's clear decline for always widening did not repeat at the same size on this set.

Only the original and always-wide settings ran on both gameplay sets. In the [combined comparison](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/bmmax_vs_bmorig_beam1_beam2_beam3_beam4_beam5_guard1_guard2_guard3_guard4_guard5.json), always widening won 1,029 of 2,400 games (42.88%) vs 1,005 (41.88%), a gain of 1.00 point (−1.08 to +3.04). Completion of all new orders fell from 98.01% to 97.76% (−0.25 points, −0.45 to −0.05). All ten widened loops finished below 14 seconds and eight full commands did. Median times were 12.32 seconds and 13.59 seconds respectively.

The next diagnostic is to distinguish plans that survive pruning from plans the full scorer actually selects and the executor carries out. A larger pool of competitive plans alone has yet to produce a reliable win-rate lift.

## Development experiments

All tuning used the previous `hold` panel of 4,693 searches across 1,405 turns. Of those searches, 553 had reference plans of 7–10 actions. The scores below count positions lacking a competitive finalist. The last column counts first-ranked compact plans that failed full engine replay. These are development diagnostics, including all attempted settings. The unmodified setting (`bmcheck`) reproduced the previous [generator panel](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/gencont_loss.json) byte for byte in the JSONL records.

The prior coefficient multiplies the cumulative actor logit in intermediate ranking. The margin, repeat cost and prior adjustments begin after the root and run through the listed action number. The beam and child limits apply throughout expansion after the root. Finalist scores and priority remain unchanged.

| Run | Slots | Children | Margin | Reorder cost | Prior | Through | Misses | Long misses | Incomplete first plans |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [bmcheck](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmcheck_loss.json) | 12 | 4 | 0.75 | 0 | 0 | 9 | 299 | 173 | 54 |
| [bmsoft](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmsoft_loss.json) | 12 | 4 | 0.75 | 0.02 | 0 | 9 | 277 | 156 | 55 |
| [bmwide](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmwide_loss.json) | 20 | 4 | 0.75 | 0 | 0 | 9 | 281 | 157 | 56 |
| [bmprior](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmprior_loss.json) | 12 | 4 | 0.75 | 0 | 0.002 | 4 | 301 | 173 | 55 |
| [bmunique](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmunique_loss.json) | 12 | 4 | 0.75 | 1 | 0 | 9 | 261 | 147 | 57 |
| [bmcombo](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmcombo_loss.json) | 20 | 4 | 0.75 | 0.02 | 0 | 9 | 270 | 144 | 57 |
| [bmbound](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmbound_loss.json) | 20 | 4 | 0.9 | 0.1 | 0 | 9 | 234 | 126 | 58 |
| [bmtight](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmtight_loss.json) | 12 | 4 | 0.65 | 0.1 | 0 | 9 | 324 | 168 | 54 |
| [bmmix](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmmix_loss.json) | 12 | 4 | 0.75 | 0.1 | 0.01 | 9 | 256 | 141 | 57 |
| [bmclose](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmclose_loss.json) | 12 | 4 | 0.9 | 0.1 | 0 | 9 | 245 | 140 | 59 |
| [bmsmall](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmsmall_loss.json) | 12 | 4 | 0.75 | 0.002 | 0 | 9 | 290 | 165 | 54 |
| [bmearly](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmearly_loss.json) | 12 | 4 | 0.75 | 0.1 | 0 | 4 | 282 | 164 | 56 |
| [bmfan](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmfan_loss.json) | 20 | 6 | 0.9 | 0.1 | 0 | 9 | 245 | 136 | 59 |
| [bmfast](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmfast_loss.json) | 12 | 6 | 1.1 | 0.1 | 0 | 9 | 248 | 140 | 58 |
| [bmmax](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmmax_loss.json) | 24 | 6 | 1.1 | 1 | 0 | 9 | 208 | 117 | 57 |
| [bmmid](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmmid_loss.json) | 16 | 4 | 1.1 | 0.1 | 0 | 9 | 220 | 122 | 59 |
| [bmloose](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmloose_loss.json) | 12 | 4 | 1.3 | 1 | 0 | 9 | 214 | 122 | 63 |
| [bmlight](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmlight_loss.json) | 12 | 4 | 1.1 | 0.1 | 0 | 9 | 236 | 137 | 58 |
| [bmcombined](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmcombined_loss.json) | 20 | 6 | 1.1 | 0.1 | 0.01 | 9 | 209 | 113 | 57 |
| [bmupper](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmupper_loss.json) | 24 | 6 | 1.3 | 1 | 0 | 9 | 195 | 110 | 58 |
| [bmlean](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmlean_loss.json) | 16 | 6 | 1.1 | 1 | 0 | 5 | 243 | 145 | 58 |
| [bmdepth](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmdepth_loss.json) | 24 | 6 | 1.1 | 1 | 0 | 4 | 246 | 143 | 56 |
| [bmflat](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/bmflat_loss.json) | 16 | 6 | 1.1 | 1 | 0 | 9 | 220 | 125 | 56 |

A small diversity penalty at unchanged width reduced misses to 277 and widening alone reached 281. Combining more intermediate slots, a larger child cap, a stronger penalty and moderate margin relief yielded 208. The loosest tested wide setting reached 195 misses. I chose the 208-miss variant for its stronger development gameplay, adherence and timing.

| Development arm | Wins vs Strategist / 720 | All new orders | Follow-ups rejected |
|---|---:|---:|---:|
| Original pruning | 314 | 97.91% | 164 / 55,203 |
| [12 slots, 4 children, margin 1.30](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/bmloose_vs_bmorig_final_verify_repeat.json) | 314 | 97.57% | 163 / 58,154 |
| [24 slots, 6 children, margin 1.10](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/bmmax_vs_bmorig_final_verify_repeat.json) | 328 | 97.92% | 157 / 58,266 |
| [24 slots, 6 children, margin 1.30](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/bmupper_vs_bmorig_final_verify_repeat.json) | 324 | 97.60% | 177 / 59,138 |

Two additional settings were screened only on the first 240 development games. The [20-slot prior mix](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beam/bmcombined_final.log) won 105, and the [repeat penalty alone](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beam/bmunique_final.log) won 103. The original won 108.

Regression tests overlapped part of the development run. In that block the first control and selected loops took 21.73 and 19.90 s. After the tests finished, [control](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beam/bmquiet_final.log) and [selected](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beam/bmquietmax_final.log) reruns took 11.34 and 12.36 s. The control matched every record. For the selected setting, 239 records matched and one game diverged on turn 11 (seed 98306091, seat one). All 240 win/loss results matched. The cause of the changed trajectory is unresolved. The original trials count once for gameplay. The separate reserved comparison is the timing test.

## Reproduction

Use the [research environment](long_generator.md) in `polyfish-rs`. The table and its neighboring training manifest are required. The runner rejects existing game labels. Use an unused label consistently when rerunning.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python long_executor.py beamprobe panel --label base_panel
python long_executor.py beamprobe panel --label bmorig --generator diagnostics/recursive_physics/executor/long/generator/continued/p65.f32
python long_executor.py beamprobe panel --label bmmax --generator diagnostics/recursive_physics/executor/long/generator/continued/p65.f32 --prune-beam 24 --prune-children 6 --prune-margin 1.1 --prune-reorder 1
python long_executor.py beamprobe panel --label fused9 --refresh 9
python long_pruning.py beamprobe bmorig
python long_pruning.py beamprobe bmmax --reference bmorig
python long_pruning.py beamprobe fused9 --reference bmorig
/usr/bin/time -p python long_executor.py beam1 rank --rank full --overlap --label bmorig --generator diagnostics/recursive_physics/executor/long/generator/continued/p65.f32
/usr/bin/time -p python long_executor.py beam1 rank --rank full --overlap --label bmmax --generator diagnostics/recursive_physics/executor/long/generator/continued/p65.f32 --prune-beam 24 --prune-children 6 --prune-margin 1.1 --prune-reorder 1
```

For the second comparison, use `guardprobe` for the panel and `guard1` through `guard5` for gameplay. Include all three arms. Use the same command as `bmmax` with `--prune-after-goals` added and `--label bmguard` for the third arm. The control drives all panel trajectories. The separate full-refresh panel was only run for `beamprobe`. New map blocks start at 98610000 for the first panel, 98611000 through 98615000 for gameplay, 98620000 for the second panel and 98621000 through 98625000 for its gameplay, with 1,000 between blocks.

Repeat gameplay for `beam2` through `beam5` alternating which arm starts. Save the timing output for each arm in `diagnostics/recursive_physics/executor/long/beam/{label}_{split}.log`.

```sh
python long_catalog.py --variant bmmax --control bmorig --splits beam1 beam2 beam3 beam4 beam5
python long_catalog.py --variant bmmax --control bmorig --splits guard1 guard2 guard3 guard4 guard5
python long_catalog.py --variant bmguard --control bmorig --splits guard1 guard2 guard3 guard4 guard5
python long_catalog.py --variant bmguard --control bmmax --splits guard1 guard2 guard3 guard4 guard5
```

The [release Metal tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beam/pilot_guard.log) passed 57 with ten ignored. They cover separate boards, wider intermediate pruning, order diversity, final limits and strict goal priority. The [Rust regression suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beam/rust.log) passed 331 with nine ignored. The [Python suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/beam/tests_guard.log) ran 238 with one skipped, including digest and paired panel checks.
