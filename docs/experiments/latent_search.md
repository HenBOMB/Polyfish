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

`summary.goal_forks` reports how often another plan improved the result and how many alternatives changed the action sequence. These hindsight counts measure opportunity. To test a selector, predict endpoints on unseen maps, compare rankings against the recorded outcomes, then run a new paired arena with the executor fixed. The older graph model accepts a single goal. The current executor takes an ordered set of assignments, so a predictor needs to represent the entire set before it can replace this control.

### Continue training

These commands start from the local released predictor. Evaluation also needs `legality.pt` under `diagnostics/recursive_physics/`. Use an unused seed range disjoint from prior training and evaluation. Select checkpoints on validation and reserve test games for the final comparison.

```sh
python -m latent_search.data --output diagnostics/games --seed 99560000
python -m latent_search.training --data diagnostics/games --joint --tune-heads --output diagnostics/fit
python -m latent_search.evaluate --data diagnostics/games --checkpoint diagnostics/recursive_physics/hour/release/predictor.pt diagnostics/fit/predictor.pt --output diagnostics/comparison.json
```

The arena stays pinned to the released predictor and generator. Measure a new predictor offline before recalibrating the ranker or changing the arena. The `actor`, `generator` and `ranking` modules train the compact policy, continuation proposals and position scorer respectively. `distill` fits the policy from existing fork-study caches and the anchored actor. The earlier data collection sweeps and analysis scripts are available at [the research snapshot](https://github.com/HenBOMB/Polyfish/tree/fa1cc4fc28965d228dc84ea9344d31d0c95eaa46/polyfish-rs).
