# Recursive search and exploration orders

The research binary searches up to ten actions on the current turn. It prioritizes the Strategist's orders, then ranks comparable plans by predicted position quality. The game engine executes the moves. The predictor receives the real starting observation and the proposed action sequence. It cannot infer newly uncovered terrain or random outcomes with certainty.

## What we learned

These measurements used the previous map generator. Identical seed numbers can now produce different maps. Compare candidates and controls on the same engine revision.

- On 144 held-out Strategist games, the selected predictor reproduced the direct board layout after five supplied actions on 96.6% of 1,734 eligible sequences and after ten on 94.4% of 305. The two samples differ. The evaluation stops before new visibility, randomness or a turn handoff. At five actions, requiring the structured layout, technology and economy to match reduced accuracy to 87.6%.
- In 1,440 games per variant against Full Strategist, both seats on 720 maps, completing all open orders on eligible ordinary turns rose from 97.16% to 98.51%. Assignment can drop conflicting exploration orders. Misses leaving fog in the requested area fell from 114 to 50. Wins went from 726 to 724. The experiment established better goal adherence, with no demonstrated win-rate gain.
- Across three 240-game Domination batches against ordinary Strategist, the combined setting took a median 12.18 seconds in the game loop and 12.53 seconds overall. The audited Full Strategist Might study took a median 13.37 seconds in the loop, with one of six batches above 14 seconds. These timings depend on the machine.

The [predictor diary](https://github.com/HenBOMB/Polyfish/blob/fa1cc4fc28965d228dc84ea9344d31d0c95eaa46/docs/experiments/recursive_hour.md) and [exploration study](https://github.com/HenBOMB/Polyfish/blob/fa1cc4fc28965d228dc84ea9344d31d0c95eaa46/docs/experiments/long_reveal_study.md) preserve the historical protocols. The pre-rebase engine was at `649fc701`. Exact historical replay also needs the original binaries, checkpoints and traces.

## Run from `polyfish-rs`

Use Apple silicon and the project Python environment with PyTorch and safetensors. The collector smoke test creates disposable weights. It checks replay parity, native inference and resumed updates without requiring the research checkpoints.

```sh
cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot --bin import_replays
python -m latent_search.smoke --collector target/release/world_pilot --importer target/release/import_replays
python -m unittest discover -s tests -p 'test_latent_*.py'
```

Rust uses Metal directly. Only the Python training and inference tools require PyTorch. Keep experiment outputs in ignored `diagnostics/` directories. Choose a new output directory for each run.

### Compare policies

The Full Strategist mirror works without learned weights. Run `python -m latent_search.arena strategist --smoke --output diagnostics/mirror` on a fresh build.

The trained arena reads local files under `diagnostics/recursive_physics/`. The base policy uses `executor/actor.f32`. Recursive search adds `hour/release/predictor.pt`, `executor/long/readout.pt` and the frozen `executor/long/generator/continued/p65.f32`. Exploration variants also use `executor/long/dual/budget/fan4/policy/actor.f32`. None of the weights ship in Git.

```sh
python -m latent_search.arena strategist mcts root latent --smoke --output diagnostics/comparison
python -m latent_search.arena control assign protect both --smoke --output diagnostics/exploration
```

The first variant is the paired baseline. Each variant plays both seats against Full Strategist. The exploration variants share a distilled actor and a 20-edge forecast budget. `assign` filters conflicting orders. `protect` preserves up to two reveal endpoints during pruning. `both` enables both changes. The default game mode is Might. Use `--mode domination` to change it.

Omit `--smoke` for the fixed [evaluation panel](../../polyfish-rs/tests/fixtures/eval_seeds.json), or pass `--seed-file` with that schema. Read `summary.wdl` for wins, draws and losses, `paired_wdl` for better, equal and worse results by seat, and `map_wdl` for the same comparison summed over both seats. Audit orders over whole turns.

### Compare goals from the same position

Run `python -m latent_search.arena strategist --smoke --goal-forks 4 --output diagnostics/goal-forks` to collect paired examples without weights. For larger runs, replace `--smoke` with a fresh `--seed-file` outside the fixed evaluation panel. Keep both seats and all branches of each map in the same data split.

The arena samples at most one position per seat per map. A seeded draw sets the earliest turn from 3 through 12. On the first eligible turn it clones the current game and Strategist memory. Branch zero repeats the original orders. Each alternative adds one observed candidate or replaces the single order it conflicts with. The sampler skips edits that would displace multiple orders or exceed seven. It samples up to four alternatives without replacement.

Full Strategist executes every branch through the turn and plays both sides to the end. Only the original game continues in the arena. The collector checks that the control reproduces the live orders, executed moves, completion flags and result.

In `strategist.json`, `games[].goal_fork` contains the visible root, candidates and branches. Decode `before` and each branch's `after` with `latent_search.spatial.unpack`. The endpoint is immediately before EndTurn, or immediately after a game-ending action when `terminal_action` is true. Use the visible root and proposed orders as predictor inputs. Keep subsequent moves, endpoints and final results as labels.

`summary.goal_forks` reports how often another plan improved the result and how many alternatives changed the action sequence. These hindsight counts measure opportunity.

### Forecast a turn from orders

`latent_search.goals` freezes the released action encoder and represents the full ordered set of assignments, including saving for technology. A spatial network predicts corrections to a simple baseline that moves assigned units to their targets. Inputs are the visible starting observation and orders. The network has to infer the executor's moves and any discoveries.

For a fresh experiment, use separate output directories and reserve the last quarter of maps for a single confirmation. Keep the same collection and encoder when resuming from a checkpoint with `--resume`. The following commands show a single training cycle.

```sh
python -m latent_search.goals --data diagnostics/goal_search/data --collect 3072 --seed 4135087
python -m latent_search.goals --data diagnostics/goal_search/data --output diagnostics/goal_search/fit --epochs 14 --symmetry
python -m latent_search.goals --data diagnostics/goal_search/data --test diagnostics/goal_search/fit/selector.pt --output diagnostics/goal_search/test
```

#### First paired experiment

We collected 27,452 turn endpoints on 3,072 Might maps with seed 4135087, separate from the fixed evaluation panel. Both seats stayed together. Training used 1,920 maps (3,695 positions, 17,106 endpoints), validation used 384 (744, 3,446) and the blind test used 768 (1,483, 6,900). Of 1,536 test games, 53 had no eligible comparison.

We resumed from the lowest validation loss in each cycle. Training grew through 336, 720, 960, 1,152 and 1,920 maps, then continued on all training maps. Selected epochs were 7/7, 11/12, 2/6, 9/10, 14/14 and 8/8. After the third cycle stalled, the last three used rotations and reflections. The objective changed during development. Final train, validation and test losses were 1.5294, 1.7600 and 1.6646. Local run `diagnostics/goal_search/run01/` contains per-epoch logs and checkpoints. We froze `final/selector.pt` before opening the test split.

**Turn forecasts.** The test averaged 7.73 actions per branch. 6,511 endpoints included newly visible tiles and 50 ended with a terminal action. These results include discoveries, unlike the action-sequence experiment above.

| Test measure | Copy starting board | Route assigned units | Goal predictor |
| --- | ---: | ---: | ---: |
| Exact unit types and owners on all visible tiles | 1.04% | 6.91% | 9.51% |
| Correctly recovered changes on 48,280 unit tiles | 0% | 47.15% | 66.82% |
| Precision of predicted unit changes | — | 85.16% | 80.74% |
| Exact visible layout across seven fields | 0.19% | 0.22% | 0.83% |

Layout covers terrain, structures, units, unit owners, city ownership, resources and roads on tiles visible at the endpoint. City ownership alone matched on 94.17% of branches. Technology matched on 66.17%. Average absolute error fell from 7.65 to 2.02 stars and from 1.05 to 0.75 income. On the 11,589 mutually visible tiles where an alternative actually changed unit type or owner versus the original plan, the network got 80.17% right and routing got 81.70%. Better overall forecasts still leave room to improve the predictions that distinguish plans.

**Goal choice.** We fit a ridge regression on predicted positions to estimate differences in final game points within each training position. Validation selected a zero margin, keeping Strategist on ties. Reversing candidate order and stripping labels reproduced all 744 validation choices. The auxiliary neural score alone helped 91 test games and hurt 103. The frozen position scorer helped 95, tied 1,313 and hurt 75, switching plans 1,081 times.

| One decision per eligible game | Wins | Draws | Losses | Best or tied best when outcomes differed |
| --- | ---: | ---: | ---: | ---: |
| Full Strategist | 739 | 16 | 728 | 261/510 |
| Forecast selector | 756 | 21 | 706 | 277/510 |

The selector captured 95 of 249 available improvements (38.2%). Counting a draw as half a point, the gain was 19.5 points across 1,483 games, or +1.31 percentage points (95% paired bootstrap by map from −0.10 to +2.75). The interval includes zero. Keep Full Strategist as the default. This tests one change with a fixed executor and Strategist continuation. Repeated goal search over an entire game remains untested.

#### Paired forecast and regret experiment

The next cycle reused the original fitting partitions and encoder. We held out a fresh 1,536 maps with seed 4135090 for confirmation, excluded all 3,072 original map keys, and froze four selectors before evaluating them. Each used a zero switch margin chosen on validation. No training used the fixed arena panel.

- **Training control.** With symmetry and learning rate 0.0002, the unchanged objective stopped after four epochs. Training loss fell from 1.5376 to 1.5137 but validation went from 1.7600 to 1.7648. Epoch zero remained best.
- **Paired prediction.** On tiles visible under both plans where the actual occupant changed, we added unit type and owner cross-entropy for both endpoints after correcting the routing bias. At weight 0.25 and the same learning rate, epoch 5 of 6 gave training, validation and fresh test losses of 1.7670, 2.0088 and 1.9673. The total includes the extra term. A further five epochs also supervising unrealized route differences cut false differences on validation from 1,371 to 1,282 (loss 1.7423 train, 2.0190 validation). Paired recall fell from 61.70% to 60.27% and game score declined. We stopped that branch.
- **Regret.** We trained the linear value head on predicted positions with a pairwise logistic loss weighted by the game points lost by reversing each pair. The existing regularized regression still anchors tied outcomes. All pairs stay within a position. The combined selector earned +1.48 points per 100 validation games versus +1.34 for the original. We chose the combined selector before confirmation.

On 13,783 fresh endpoints the paired predictor recovered 67.59% of changed unit squares versus 66.63% originally. Exact visible units rose from 10.22% to 10.48%. Of 23,063 tiles where the two plans produced different units or owners, it got **both** endpoints right on 60.72% versus 59.05%. Precision of these paired predictions fell from 71.29% to 69.43%, with false differences increasing from 4,781 to 5,430.

| One intervention on 2,977 eligible games | Better | Equal | Worse | Score change vs Strategist |
| --- | ---: | ---: | ---: | ---: |
| Original | 185 | 2,629 | 163 | +0.71 pp |
| Paired prediction only | 171 | 2,649 | 157 | +0.35 pp |
| Regret only | 174 | 2,645 | 158 | +0.50 pp |
| Both | 172 | 2,649 | 156 | +0.44 pp |

The combined model found 172 of 498 possible improvements. Its paired 95% map bootstrap interval was −0.57 to +1.48 pp against Strategist and −0.77 to +0.25 pp against the original selector. There is no demonstrated gain from either training change.

To train from the first experiment's local files and run a paired arena, use the commands below. Set `--epochs 0 --regret` on a frozen forecast checkpoint to refit just its position scorer. A fresh `--holdout` collection needs the same collector binary and configuration as training. Use a new seed disjoint from the original maps.

```sh
python -m latent_search.goals --data diagnostics/goal_search/run01/data --resume diagnostics/goal_search/run01/final/selector.pt --output diagnostics/goal_search/paired_fit --symmetry --lr 0.0002 --epochs 6 --contrast 0.25 --regret
python -m latent_search.arena strategist goals --selector diagnostics/goal_search/paired_fit/selector.pt --output diagnostics/goal_search/live
```

#### Repeated goal selection

The fixed panel used both seats on 100 maps. A separate 480-map panel used seed 5148900 and four 120-map batches. The same goal-bound executor played all three variants against Full Strategist. The batched scorer saw the visible position and at most five order sets at each eligible own turn. Candidate sampling used the turn and visible candidate list. Forced choices were logged too.

| Selector | Fixed score | Additional score | Combined W/D/L | Combined score | All open orders met on ordinary eligible turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Strategist | 50.00% | 50.00% | 574/12/574 | 50.00% | 95.35% |
| Original | 46.75% | 48.85% | 553/19/588 | 48.49% | 95.06% |
| Paired prediction and regret | 44.50% | 49.58% | 558/14/588 | 48.71% | 95.27% |

Counting a draw as half a point, the combined model scored −1.29 pp versus Strategist (95% paired bootstrap by map from −3.79 to +1.03 pp) and +0.22 pp versus the original selector (−2.16 to +2.54 pp). Median game-loop time per 240 games was 17.30 s with the combined model and 8.58 s with Strategist, above the 14 s target for the learned selector. These are local timings with auditing enabled.

The combined model changed 11,833 of 18,448 eligible decisions (median 10 per game). In 9,275 changes the new order was exploration. Only 14 of 3,695 training positions fell outside turns 3–12, but 4,218 live changes did (35.6%). This suggests testing broader turn coverage and a more selective switch rule. It does not isolate a cause. Keep Full Strategist as the default.

Frozen checkpoint hashes, epoch logs, test scores and the paired live summaries are local under `diagnostics/goal_search/run02/`. The collector used the same binary as the first experiment. Replaying all 744 validation choices through the live scorer gave identical decisions. Always choosing the control reproduced 24 complete smoke-game records.

#### Forecasting what a change of orders achieves

We compared two training signals starting from the previous paired predictor. The auxiliary head learns the presence of action kinds and options and which squares are sources and targets for each kind over the entire turn. It excludes EndTurn and retains terminal moves. The live model never reads those labels. The second loss compares each alternative to the original plan at the same position. Prediction errors common to both cancel.

We measured mean squared error across 11 changes in the visible end position. These include friendly and enemy unit and city counts, tiles seen, units on opposing cities in each direction, friendly units on known villages, stars, income and tech count. Five stars or five visible tiles count as one unit of error. The other quantities use their natural units. We count visibility once for a unit on a city. The older value head retains the features it was fitted on.

The original training panel showed little transfer from action supervision to paired unit F1. For confirmation we generated 1,536 disjoint maps (seed 50012030), including 960 training, 192 validation and 384 blind test maps. All 405 branches on 48 replayed original maps matched after rebuilding the collector. Each run started from the same weights and used symmetry, paired loss weight 0.25, learning rate 0.00012, up to eight epochs and selection by validation error on the 11 changes. Action and effect weights were 0.2 and 1 when enabled. We calibrated the position scorer on training maps, and validation chose a switch margin of 0.01 for all four arms.

| Training | Best epoch | Last train / validation total | Validation change MSE at best | Test change MSE |
| --- | ---: | ---: | ---: | ---: |
| Extra training only | 0 | 1.8643 / 1.8753 | 0.10318 | 0.10919 |
| Action supervision | 0 | 1.9517 / 1.9622 | 0.10318 | 0.10919 |
| Predict changes | 8 | 1.9429 / 1.9707 | 0.09500 | 0.10182 |
| Both | 8 | 2.0151 / 2.0439 | 0.09508 | 0.10185 |

Totals include different training terms. Action validation loss fell from 1.737 to 0.435, yet both first rows retained their starting predictor after four epochs. Four more epochs from the best change predictor at half the learning rate failed to improve validation change MSE. All checkpoint hashes were frozen before confirmation. The local verification manifest corrects preliminary validation numbers in the initial summary. The selected checkpoint and all hashes are unchanged.

Across 751 held-out decisions and 3,485 endpoints, predicting changes directly reduced MSE by **6.76%** against the matched control (95% paired bootstrap by map, 5.05% to 8.62%). Predicting no effect scored 0.13656. Error fell 3.67% on quantities that actually changed and 22.14% on quantities that stayed the same. Exact visible unit layouts fell from 11.10% to 10.36%. Paired unit F1 rose from 63.99% to 64.54%.

With one intervention per game, the new selector improved 15 outcomes and worsened 12 versus Strategist. The matched control improved 16 and worsened 14. They earned equal total game points with draws counted as half. The live scorer reproduced all 751 offline choices using only observations and orders. Keep this checkpoint for forecasting research. Full Strategist remains the default.

Local artifacts live under `diagnostics/goal_search/run03/`. Use `matched_effect/best.pt` to continue training or `matched_effect/selector.pt` for inference. For a fresh disjoint dataset, use `--init` and verify collector parity before supplying the prior binary digest with `--compatible-collector` if it changed. The selected run used `--symmetry --contrast 0.25 --regret --epochs 8 --lr 0.00012 --effect-weight 1 --select-by effect`. Use `--actor-weight 0.2` to add action supervision. Resume a trained action head from `best.pt`.

### Continue training

These commands start from the local released predictor. Evaluation also needs `legality.pt` under `diagnostics/recursive_physics/`. Use an unused seed range disjoint from prior training and evaluation. Select checkpoints on validation and reserve test games for the final comparison.

```sh
python -m latent_search.data --output diagnostics/games --seed 99560000
python -m latent_search.training --data diagnostics/games --joint --tune-heads --output diagnostics/fit
python -m latent_search.evaluate --data diagnostics/games --checkpoint diagnostics/recursive_physics/hour/release/predictor.pt diagnostics/fit/predictor.pt --output diagnostics/comparison.json
```

The arena stays pinned to the released predictor and generator. Measure a new predictor offline before recalibrating the ranker or changing the arena. The `actor`, `generator` and `ranking` modules train the compact policy, continuation proposals and position scorer respectively. `distill` fits the policy from existing fork-study caches and the anchored actor. The earlier data collection sweeps and analysis scripts are available at [the research snapshot](https://github.com/HenBOMB/Polyfish/tree/fa1cc4fc28965d228dc84ea9344d31d0c95eaa46/polyfish-rs).
