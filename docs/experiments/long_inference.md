# Full recursive scoring below 14 seconds per 240 games

31 December 2026 · [Original experiment](long_executor.md) · Apple M3 Max, PyTorch 2.12.1, eight Rust workers

**Decision** — Keep the optimized inference path as the research default. The separate combat vacancy rule improves candidate coverage. Its gameplay effect on new maps is still uncertain. Production remains unchanged.

## Timings and gameplay parity

The benchmark uses the original 360 maps and both seats, ordinary Strategist opposition, fog of war, deterministic Strategist orders and the same frozen `long1` and epoch 2 position readout. Each split has 240 games. The game loop includes the live round trip to the scorer. The full command also includes Python startup, model loading, map setup, the opening opponent turn for seat two and output serialization. The comparison uses the archived game-loop times and three new runs of each split. The same seeds across trials count only once for gameplay.

**The median game loop fell from 21.30 to 12.25 seconds**, a 1.74× speedup. Eight of nine loops finished under 14 s. The median full command took 13.41 s, with five of nine under 14 s. This meets the median target and leaves some tail latency. The median time inside the scorer fell from 15.30 to 7.34 s.

| Split | Old loop | New loop trials | Median full command |
|---|---:|---:|---:|
| final | 21.30 | 11.52, 12.25, 13.34 | 13.41 |
| verify | 20.20 | 11.12, 10.67, 11.86 | 12.22 |
| repeat | 22.81 | 14.38, 12.84, 13.43 | 14.87 |

Every trial matched the archived game records exactly, including all planned lines, the number of committed actions, full-turn grades, outcomes and search workload counters. The unprofiled results include the slowest run. Full command times ranged from 11.74 to 15.96 seconds.

[All trial timings and differences](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/fast_fast2_fast3_vs_base_full.json) · [Benchmark verifier](../../polyfish-rs/long_benchmark.py)

The reference workload contains 230,153 tied finalists and 475,444 distinct recursive transitions per 720 games. It wins 289 games and completes all new orders on 10,970 of 11,190 eligible turns. At up to 10 actions the CPU checkpoint parity check on 32 sequences stayed within the existing tolerance. The game loop remains slower than the 7.04 s engine beam on the same maps.

Repetition matters for very close choices. Earlier runs swapped the order of two builds in turn 11 of seed 98309113, seat one. The final state of the turn, orders and game outcome matched. Replaying the same batch 24 times per scorer showed both orders with both the synchronous and optimized implementations, with less than 0.000001 separating their scores. [Repeated choice log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/tie.log) (`False` denotes the synchronous path). The decision rule was left alone.

## What changed in inference

The old scorer spent 6.35 s in PyTorch tensor transfers and associated waits in the profiled 240-game block. The JSON and base64 decoders accounted for another 1.50 s. Those numbers include synchronization and profiling overhead. The direct game times above come from unprofiled runs.

- The [live bridge](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/panel.rs) sends observed frames and eligible lines in binary. The same float16 input rounding, float32 economy and original path order are preserved. Engine replay data stays in offline panels.
- [Batched inference](../../polyfish-rs/long_spatial.py) retains asynchronous upload buffers until the CPU reads the final scores. An early attempt released temporary tensors too soon and produced nonfinite scores. It was discarded. Prefix sharing uses a parent index and action code. Branches from separate roots remain distinct.
- The root graph reuses tile categories and spreads zero-valued messages for missing edges across graph slots. A [Metal kernel](../../polyfish-rs/long_inference.metal) fetches action embeddings and local features once per edge. Another copies unchanged feedback planes and re-encodes just the source and destination from the updated board. Metal also gathers endpoint states and subtracts root features. The learned layers, loadable weights and ranking rules are unchanged. Some work remains on CPU, including the sparse edit model, balances, game engine and search preparation.

The model is still a finalist scorer. A compact Metal beam proposes four children per continuing branch and retains up to 12 plans. Only lines tied on the strongest goal priority reach the full model, and only when their next three actions can differ. The full model rolls out the supported prefix up to ten own actions. The game checks every committed move against the live legal set. No trained weights were changed.

## Where the beam loses strong continuations

The offline Metal trace captures which actions pass the guard, which are proposed and which survive each pruning step. It never receives the engine winner. After search, the diagnostic compares that winner with the retained semantic prefixes. All 4,693 original observations, plans and replay labels matched the earlier compact-policy panel across 1,405 complete turns and 72 games.

The compact winner fell short of the engine beam in 766 searches. In 107, an equally prioritized finalist already matched or beat the engine's outcome. In the remaining 659 the first disappearance of the engine path was as follows.

| First loss | Searches |
|---|---:|
| Required action missing from the catalog | 209 |
| Proposed child dropped from the shared beam | 141 |
| Conflict or unmet prerequisite | 118 |
| Proposal score below the margin | 74 |
| Parent filled its proposal slots | 58 |
| Finished line later lost | 30 |
| Reward gate | 29 |

A later unavailable action can obscure an earlier pruning decision. Of 338 engine paths containing a missing code, only 209 first failed there. Steps two and three accounted for 450 of the 659 first losses. These counts describe individual searches grouped by complete turns on the compact policy's trajectory. [Detailed trace counts](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/stages_loss.json)

## Summoning from a city vacated in combat

Of the 118 conflict or prerequisite losses, 93 blocked a summon after an attack from that same city. The old guard only recognized a prior move leaving the city. The optional [combat vacancy rule](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/search.metal) also accepts the existing battle model's prediction that the attacker advances or dies. Staying in place and killing without advancing leave the tile occupied. A predicted vacancy can still be wrong.

In a [matched replay](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/shadow_loss.json) the original compact policy drove each game. We separately scored the new candidate set at those exact positions. Missing competitive finalists fell from **659 to 577** across 4,693 searches, with the affected turn count falling from 455 to 385. The compact winner matched or beat the engine beam in 4,005 searches, up from 3,927. Incomplete winner replays increased from 198 to 200. The remaining largest categories were 201 unavailable actions and 143 beam cuts.

## Gameplay with the optional change

The same full predictor and first readout played both seats against Strategist with and without the new proposal rule. Each confidence interval uses 10,000 paired resamples of maps with seats kept together. No training or checkpoint selection was performed.

| Map set | Ordinary proposals | Combat vacancies | Change in game score, 95% interval | All new orders met |
|---|---:|---:|---:|---:|
| [360 prior benchmark maps](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/vacancies_vs_fast.json) | 289/720 | 308/720 | +2.64 points [+0.83, +4.58] | 98.03% → 97.98% |
| [120 additional maps](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/vacancies_vs_fast_fresh.json) | 96/240 | 97/240 | +0.42 points [−3.33, +4.17] | 97.81% → 97.91% |

Both arms retained every initially met order in both sets. The goal-completion difference on the original maps was −0.055 percentage points [−0.254, +0.145]. The new rule produced 497,235 distinct recurrent transitions across the original maps, up from 475,444. Its three game-loop times were 13.55, 12.93 and 13.53 s. The additional map set gave only one more win. Keep this rule opt-in while testing whether the improvement generalizes.

## Reproduction

Run in the research worktree’s `polyfish-rs` directory with the [existing checkpoints and PyTorch environment](long_executor.md). Benchmark the release binary with no other workload. The instrumentation uses the `panel` arm only. The binary bridge is the default for `rank`. The `--baseline` switch retains the earlier synchronous PyTorch path and JSON bridge. Use new labels to avoid overwriting archived game records.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python long_spatial.py
/usr/bin/time -p python long_executor.py final rank --rank full --label rerun
/usr/bin/time -p python long_executor.py final rank --rank full --combat-vacancies --label experiment
```

Repeat both gameplay commands for `verify`, `repeat` and `fresh`. The original speed comparison uses the first three splits. For multiple trials use new labels and pass the additional labels to `long_benchmark.py` with `--trials`. The default check fails on any changed record. `--report-differences` permits trace differences while still checking per-game summaries. The separate `fresh` maps start at 98311000.

```sh
python long_benchmark.py rerun
python long_report.py --vacancies --control rerun --variant experiment
python long_report.py --vacancies --control rerun --variant experiment --fresh
python long_executor.py hold panel --label traced
python long_pruning.py hold traced
python long_executor.py hold panel --combat-vacancies --label shadow_replay
python long_pruning.py hold shadow_replay
```

[Python tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/tests.log) ran 231 cases with one skipped. [Release pilot tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/pilot.log) passed 52 cases with ten ignored. The unrelated Gumbel noise test failed on the [first Rust run](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/rust.log). It passed in isolation and the [complete Rust retry](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/rust_retry.log) passed without edits to Gumbel search or its tests.
