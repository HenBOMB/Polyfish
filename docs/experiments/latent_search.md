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

### Continue training

These commands start from the local released predictor. Evaluation also needs `legality.pt` under `diagnostics/recursive_physics/`. Use an unused seed range disjoint from prior training and evaluation. Select checkpoints on validation and reserve test games for the final comparison.

```sh
python -m latent_search.data --output diagnostics/games --seed 99560000
python -m latent_search.training --data diagnostics/games --joint --tune-heads --output diagnostics/fit
python -m latent_search.evaluate --data diagnostics/games --checkpoint diagnostics/recursive_physics/hour/release/predictor.pt diagnostics/fit/predictor.pt --output diagnostics/comparison.json
```

The arena stays pinned to the released predictor and generator. Measure a new predictor offline before recalibrating the ranker or changing the arena. The `actor`, `generator` and `ranking` modules train the compact policy, continuation proposals and position scorer respectively. `distill` fits the policy from existing fork-study caches and the anchored actor. The earlier data collection sweeps and analysis scripts are available at [the research snapshot](https://github.com/HenBOMB/Polyfish/tree/fa1cc4fc28965d228dc84ea9344d31d0c95eaa46/polyfish-rs).
