# Full recursive prediction in goal-directed search

31 December 2026 · Research worktree based on `61f52cff` · [Previous compact executor](goal_executor.md)

**Decision** — Keep the first trained position readout with the frozen `long1` predictor for research. The combined system gained 5.76 percentage points against the compact baseline without a detectable change in turn adherence. Its game loop cost about three times as much as the engine beam. The second training cycle did not improve gameplay. Production remains unchanged.

**Follow-up** — [Inference optimization and candidate coverage](long_inference.md) reduced the median game loop from 21.30 to 12.25 seconds per 240 games. The original measurements below remain the baseline.

## Why the first version missed this test

The released [action predictor](../../polyfish-rs/diagnostics/recursive_physics/hour/release/README.md) takes a visible starting observation and supplied actions. It has no move generator, legal-action guarantee or trained win evaluator for competing plans. The prior Metal experiment addressed those needs by using an imitation policy and a compact 12-feature forecast, importing only the combat network from `long1`. Its 37.1% game score therefore did not measure the trained spatial predictor.

This experiment keeps the old proposal pass and uses the full checkpoint to forecast competing continuations. This isolates what a better evaluator can recover after pruning. The full predictor does not participate in every expansion. We trained a position readout on its outputs, so the win-rate difference measures that combination.

## Paired gameplay

Each arm played the same 360 new 11×11 Domination maps from both seats against ordinary Strategist. Each of three disjoint sets contributed 120 maps and 240 games. Fog of war was enabled, with the established 30-turn setting, elimination and score tiebreak rules. The player chose deterministic Strategist assignments for its own observed position. Every turn was reconstructed from committed actions through handoff or terminal state. An eligible turn has at least one initially unmet order. Its score is one only when all new orders are completed before handoff.

| Executor | Wins / draws / losses | Game points | All new orders met | Median seconds per 240 games |
|---|---:|---:|---:|---:|
| Compact Metal | 247 / 1 / 472 | 34.38% | 10,110 / 10,308 (98.08%) | 4.72 |
| Continued compact actor | 246 / 0 / 474 | 34.17% | 10,492 / 10,650 (98.52%) | 4.95 |
| Metal finalists rescored by the engine | 248 / 0 / 472 | 34.44% | 9,961 / 10,162 (98.02%) | 5.66 |
| **Metal finalists rescored by long1** | **289 / 0 / 431** | **40.14%** | **10,970 / 11,190 (98.03%)** | **21.30** |
| long1 with a second readout fit | 276 / 0 / 444 | 38.33% | 10,862 / 11,077 (98.06%) | 21.87 |
| Engine beam with fresh legal actions | 302 / 0 / 418 | 41.94% | 10,229 / 10,401 (98.35%) | 7.04 |
| Goal-bound Strategist | 342 / 0 / 378 | 47.50% | 10,984 / 11,498 (95.53%) | 6.66 |

Game points count a draw as half a win. The first long1 readout preserved all 1,928 initially satisfied orders. Compared with compact search the change in all-new-order completion was −0.05 points (95% interval −0.44 to +0.35). The paired game-score changes were +5.76 points against compact search (+1.81 to +9.72) and −1.81 points against the engine beam (−5.97 to +2.36). The latter comparison leaves a meaningful gap possible in either direction. Intervals use 10,000 paired map-level bootstrap samples with both seats together. These are exploratory comparisons. Further training used fresh data after the first gameplay block, so the second fit's gameplay results are follow-up evidence.

| Test seed block | Compact points | First long1 fit | Second fit | Engine beam |
|---|---:|---:|---:|---:|
| 98306000 | 89.5 | 99 | 94 | 108 |
| 98309000 | 74 | 87 | 85 | 84 |
| 98310000 | 84 | 103 | 97 | 110 |

[Full results, confidence intervals and throughput](../../polyfish-rs/diagnostics/recursive_physics/executor/long/report.json) · [Paired reporting code](../../polyfish-rs/long_report.py)

## Where does the engine's preferred plan disappear?

On 36 separate maps, we recorded all 4,693 search decisions in 1,405 completed own turns. Both searches received the same observation, orders and actor weights at each decision on the compact trajectory. The engine generated its own sequence. A separate replay of the GPU finalists used a copy of the player's observed board. It reconstructed the engine goal key and change in the same linear outcome score, stopping at handoff, reveal, uncertain event, terminal state or invalid continuation. If the engine's exact sequence appeared, the replayed key and strength agreed in all 3,372 occurrences. A separate 24-game pilot reproduced all committed histories with diagnostics on and off.

We credited any legal alternative with an equal or better goal rank and strength, using the goal rank first. We counted a truncated plan as incomplete. This is a local proxy for the decision under the engine's scoring rule. It cannot attribute a game loss to an individual action.

| Outcome | Decisions | Share of 766 shortfalls |
|---|---:|---:|
| Chosen line matched or exceeded engine score | 3,927 | — |
| Engine line required a missing action code and no equivalent survived | 338 | 44.1% |
| All codes present, no equivalent survived | 321 | 41.9% |
| Competitive finalist available for rescoring | 107 | 14.0% |

At turn start alone, 182 of 196 shortfalls lacked a competitive finalist. Across all decisions, 895 of 1,405 turns had no shortfall. In the 107 recoverable cases, 94 selected a weaker ending and 13 selected an incomplete line. The first missing codes were movement (119), recruitment (79), building (72), reward (33), research (14), harvesting (12) and abilities (9). For the 321 cases with all codes present, the audit cannot distinguish dynamic legality, the proposal cutoff, an inaccurate intermediate prediction or beam pruning. A code being present does not establish that the sequence was reachable.

The engine-rescoring control replayed the same goal-tied Metal finalists and picked the highest observed score among complete legal lines with the same goal key. It preserved the original choice when no qualifying line existed. Its game result changed by only +0.07 points against compact (95% interval −2.57 to +2.64). Allowing the engine to generate fresh legal actions and update intermediate features throughout search gained 7.50 points over rescoring alone (+3.89 to +11.11). This supports investigating candidate generation and intermediate pruning next. The learned readout can outperform exact reproduction of a limited position heuristic, since that heuristic is only a proxy for winning.

[Held-out coverage breakdown](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/coverage.json) · [Same-position replay](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/panel.rs) · [Turn reconstruction and classification](../../polyfish-rs/long_match.py)

## What ran on the GPU

The native Metal pass still proposes and prunes mixed sequences up to ten own actions at width 12, expanding up to four continuations per parent after the first action. Rust validates and commits at most three moves, replanning on changes. Opponent actions occur only during real play. The GPU returns surviving paths, the strict goal priority and the cumulative compact score at each step. An independent live process receives only the packed observation and finalists tied at the highest priority, with no future labels. Rust rejects choices outside that tier.

For each choice that could change the committed prefix, the [spatial scorer](../../polyfish-rs/long_spatial.py) encodes the root, shares common prefixes, and recursively advances the actual `long1` spatial and global latents with routing, edit feedback and financial correction. The encoder, recurrent spatial network, neural decoders and trained position head run on Apple MPS. Local table edits, the two-unit combat subnetwork within this forecast, balance rules, serialization and orchestration use the CPU. The initial Metal proposal pass also runs its own combat kernel.

The 469 input features to the new readout are differences from the root of the global latent, spatial means and second moments, and soft decoded economy, technology, city, unit, health and resource summaries. The head replaces the compact strength change over the supported prefix. Only action types 1–8 enter the recurrent model. It stops before flagged reveals, ruin captures, rewards or EndTurn. Any unmodeled suffix retains its compact score. The learned predictor assumes legal supplied moves. A hypothetical sequence can violate this assumption even though the game engine checks every action before committing it.

Across the 720 games of the first fit, 26,852 of 51,364 searches needed neural rescoring. This evaluated 230,153 candidates with 475,444 distinct prefix transitions, including 4,573 at depth ten. The new readout changed 18,138 selected plans and 9,692 first actions. The 32-branch release fixture matched unit types, ownership and balances at all ten steps. The largest absolute deviation against the reference was below 0.00007 for the spatial latent and 0.000002 for the global latent. Bucketing MPS batches reproduced identical game traces on 24 pilot games and cut their loop time from 20.21 to 8.86 seconds.

The reported times are for the batched game loop on an Apple M3 Max with eight Rust workers, including the live Python round trip. They exclude process startup, checkpoint loading, map setup, the opening opponent turn for seat two and final result serialization. A batch includes up to 240 live boards. The median full run took about 4.5 times as long as compact search. This remains a research path.

## Training diary

**Compact actor.** Continued from the selected epoch 28 with 288 new teacher self-play games starting at seed 98301000 (88,773 decisions) and 48 separate validation games starting at 98302000 (14,899 decisions). Validation loss went from 1.84133 to 1.83173 at continuation epoch 11 with training loss 1.77548. Action match went from 58.50% to 58.96%. Validation stalled for four epochs. On 60 development maps from 98303000 the original scored 48/120, the continuation 45, the engine and goal-bound Strategist 54 each. The continuation raised all-order adherence slightly on the larger panel but did not improve game score. We retained the original weights for the main comparison.

**First scoring head.** Kept the complete released long1 predictor frozen. On 72 additional maps starting at 98304000 the compact actor generated 42,514 candidate rows from 4,999 contested decisions. We fit a 469→96→32→1 network with SiLU activations to observed position change and within-root pair differences using smooth L1. Only supported replayable prefixes supplied labels. The 36 maps from 98305000 selected a checkpoint by average regret plus 0.1 times validation loss, with a five-epoch patience limit. On 120 development games it scored 50 points. Pilot maps starting at 98307000 were separate.

**Continuation.** Resumed the head from epoch 2 with 67,810 additional candidate rows generated on 120 new maps from 98308000. The best validation objective came after the first additional epoch. Later losses fell while regret worsened. The new fit earned 13 fewer wins in 720 games (−1.81 points, interval −5.14 to +1.53). Keep the first fit and pause training on these unchanged targets.

| Readout | Train loss | Validation loss | Prefix MAE | MAE at depth 5–10 | Best score chosen | Mean regret |
|---|---:|---:|---:|---:|---:|---:|
| Compact | — | — | 0.09238 | 0.14764 | 87.29% | 0.00767 |
| First, epoch 2 | 0.04244 | 0.03879 | 0.05023 | 0.07049 | 85.84% | 0.00576 |
| Continued, epoch 0 | 0.04268 | 0.03681 | 0.04810 | 0.06707 | 87.38% | 0.00555 |

MAE is measured in changes to the engine heuristic's outcome logit over 19,383 replayable nonempty prefixes, including 5,630 with at least five modeled steps. Best-choice and regret use the 1,109 groups with distinct outcomes and at least two valid, goal-equivalent endings. Training loss includes a pair term and validation loss measures individual predictions. The first readout made fewer costly errors even though it selected the exact best score less often. Neither metric is board reconstruction accuracy.

[Compact training log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/continuation.jsonl) · [First readout](../../polyfish-rs/diagnostics/recursive_physics/executor/long/readout.pt) · [First fit log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/readout.jsonl) · [Continued fit log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/readout2.jsonl) · [Training code](../../polyfish-rs/long_rank_train.py)

## Reproduction and verification

Run in the research worktree's `polyfish-rs` directory with the PyTorch environment active and the previously selected [actor](../../polyfish-rs/diagnostics/recursive_physics/executor/actor.pt) and [predictor](../../polyfish-rs/diagnostics/recursive_physics/hour/release/predictor.pt) available. The tested build used PyTorch 2.12.1 and the local libtorch version-check override. The commands below check the saved data. They do not generate new games or train weights.

```sh
python long_spatial.py
python long_match.py
python long_report.py
```

For a new gameplay smoke test, use a unique output label. The driver preserves existing named results.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python long_executor.py pilot rank --rank full --label rerun
```

For a clean experiment directory, `long_executor_train.py` collects fresh demonstrations and resumes the compact actor. Generate panels with `long_executor.py SPLIT panel` for `pilot`, `panel`, `hold` and `extra`. Run `long_rank_train.py` for the first readout and `long_rank_train.py --continue` for the continuation. In each of `final`, `verify` and `repeat`, use the gameplay driver with `metal`, `metal --actor resume`, `reference`, `exact`, `bound`, `rank --rank full` and `rank --rank full2`. The report also checks pilot histories from `pilot metal`, the original unpadded `pilot rank --rank full`, and the equivalent padded `pilot rank --rank full --label bucket`. The current scorer uses the padded implementation.

[Metal test log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/pilot.log) · [Python test log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/tests.log) · [Rust regression log](../../polyfish-rs/diagnostics/recursive_physics/executor/long/rust.log)
