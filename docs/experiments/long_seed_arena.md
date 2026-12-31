# Four executors against Full Strategist on the fixed seed suite

December 31, 2026

[Explore results, orders and played moves](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/games.html) · [Paired Might games](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/might/paired.csv) · [Paired Domination games](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/domination/paired.csv)

**Action search recovered much of the gap between the root policy and Full Strategist.** On the primary Might benchmark, MCTS won 18 more games than the GPU root policy. Recursive latent search won 14 more. The four-win difference between the two search approaches is small relative to uncertainty across maps.

## Protocol

The [active seed file](../../polyfish-rs/tests/fixtures/eval_seeds.json) is byte-identical to the main checkout's `polyfish-rs/eval_seeds.json` (SHA-256 `1a605ec09898fc6dee46fb705b8e18b60625da962bb70ccc169e9012eb864d39`). All four arms used the 100 maps in file order with the original tribe assignments. Agents swapped seats on each map. Each mode contains 800 game records. The deterministic mirror contributes two perspectives on each of 100 distinct games.

I used the [Full Strategist protocol](world_model_restart.md#promoted-six-goal-agent-against-full-strategist), with the six order types and the deterministic goal-bound Strategist actor on the opponent side. The primary mode is Might. Both sides see 11×11 Drylands through fog of war, with a 30-turn cap. Under Might the cap yields a draw. I also ran Domination, the ruleset from the recent pruning study, keeping Full Strategist as the opponent. Earlier results against plain Strategist are a different matchup. The two modes reuse maps and should be read separately.

Every challenger has the same deterministic Strategist turn planner. The [report](../../polyfish-rs/long_seed_report.py) checked that turn numbers, orders and initially fulfilled orders matched at all shared turn starts until histories diverged. Later orders respond to the position each executor reached. Both seat runs of the mirror matched exactly on the terminal outcome and each player's action count, order counts and turn count. All game records have the same seed manifest, binary and model digests. No training or weight selection used these games.

| Arm | How the executor plays |
|---|---|
| Full Strategist | The same turn planner and goal-bound Strategist action selection as the opponent. |
| MCTS | New [goal-aware UCT executor](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/mcts.rs) using [observed engine transitions](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/exact.rs). It shares the compact action prior and strength weights with the GPU experiments. It considers up to 12 root proposals and four per deeper node, with a 0.75 within-tier margin and a ten-action own-turn horizon. At each multi-proposal root it runs 100 simulations, the default iteration count from the arena. It visits each proposal before using UCT (exploration 0.6). It backs up the best goal priority and the mean of tanh(0.5 × change in strength logit) for that priority. It selects by visits among the highest achieved goal tier, breaks ties on mean, plays one action and replans. A sole proposal goes straight to execution. |
| GPU root | Existing [Metal policy](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/native.rs) evaluates the current legal actions, prioritizes the orders and chooses by the actor prior. Depth and width one. |
| Recursive latent | [Conditional widening](long_beam.md) on Metal with the frozen 0.65 continuation generator and the first full long1 readout on MPS. Up to ten own actions, up to 12 finalists and up to three revalidated actions committed per search. The intermediate beam widens after observed orders are complete. |

The earlier engine beam does not run MCTS. I added a tree-search control because the general heuristic MCTS does not understand these portfolio orders. The comparison measures complete executors. Each has its own search budget and play frequency. The root policy and latent arm differ in both planning and how many actions can be played before replanning.

## Might

[Detailed results and paired intervals](recursive_results/fixed_seeds/might/summary.json)

| Executor | W / D / L | Win rate | Score | Seat 1 wins | Seat 2 wins | All new orders met | Game loop, 200 games |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Strategist | 99 / 2 / 99 | 49.5% | 50.00% | 54 | 45 | 92.70% | 12.33 s |
| MCTS | 92 / 5 / 103 | 46.0% | 47.25% | 52 | 40 | 95.40% | 15.03 s |
| GPU root | 74 / 6 / 120 | 37.0% | 38.50% | 46 | 28 | 95.88% | 9.77 s |
| Recursive latent | 88 / 4 / 108 | 44.0% | 45.00% | 46 | 42 | 95.94% | 16.62 s |

Win rate uses wins alone. Score gives half credit to a draw. Order completion is the percentage of turns on which every order requiring new work was fulfilled, among turns with at least one such order. The counts in table order were 2,615/2,821, 2,507/2,628, 2,443/2,548 and 2,740/2,856. All four arms retained every order already met at turn start.

| Difference | Raw win rate change, pp (95% interval) | Score change, pp (95% interval) |
|---|---:|---:|
| MCTS minus root | +9.0 [+2.5, +15.5] | +8.75 [+2.50, +15.00] |
| Latent minus root | +7.0 [−0.5, +14.5] | +6.50 [−0.75, +13.75] |
| Latent minus MCTS | −2.0 [−9.0, +5.0] | −2.25 [−8.76, +4.50] |
| Latent minus mirror | −5.5 [−11.5, +0.5] | −5.00 [−10.75, +1.00] |
| MCTS minus mirror | −3.5 [−9.0, +2.0] | −2.75 [−8.00, +2.50] |

Each interval uses 10,000 paired bootstrap resamples of the 100 maps, keeping both seats together. These are individual intervals. The suite has been used for earlier research. Differences measure performance against a common opponent, without a direct latent versus MCTS match.

Latent improved the score on 38 map-seat pairs, tied on 138 and fell behind on 24 relative to root. It turned 32 losses into wins and 20 wins into losses. The remaining movements involved draws. The net 14 extra wins came from the second seat. The first-seat totals were both 46. This seat breakdown is exploratory.

MCTS ran 1,265,400 simulations over 12,654 searches with a choice and had 10,645 single-proposal roots. The longest path reached depth ten. The latent arm made 13,025 searches. It sent 60,761 eligible plans across 6,701 searches to the recursive scorer, which changed 4,674 plan choices and 2,367 first moves relative to the compact ordering. These counters and per-game details are in the raw [Strategist](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/might/strategist.json), [MCTS](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/might/mcts.json), [root](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/might/root.json) and [latent](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/might/latent.json) logs.

### What wins looked like

Every Might win came from capturing the capital. The following averages include only wins by the measured player. The kill ratio pools kills and casualties. Army production counts nominal unit value, including units received from ruins and rewards.

| Winning executor | End turn | Neutral villages | Enemy cities taken | Giants produced | Army produced, stars | Kills per casualty |
|---|---:|---:|---:|---:|---:|---:|
| Full Strategist | 16.40 | 1.65 | 2.01 | 2.12 | 64.22 | 1.32 |
| MCTS | 15.53 | 1.42 | 1.80 | 1.29 | 58.47 | 1.49 |
| GPU root | 15.31 | 1.41 | 1.70 | 1.12 | 47.28 | 1.28 |
| Recursive latent | 16.82 | 1.38 | 1.91 | 1.84 | 70.19 | 1.25 |

The latent arm's wins tended to last longer and involve larger armies. MCTS traded units more efficiently in its wins. These comparisons describe different subsets of games and cannot explain the cause of the wins. Across all games, the latent executor produced 1.20 Giants per game vs 0.78 for root and took 1.08 enemy cities vs 0.84. Their goal-completion rates differed by only 0.06 points.

## Domination check

[Details](recursive_results/fixed_seeds/domination/summary.json)

| Executor | W / D / L | Win rate | Seat 1 wins | Seat 2 wins | Wins by elimination / by score | Game loop, 200 games |
|---|---:|---:|---:|---:|---:|---:|
| Full Strategist | 100 / 0 / 100 | 50.0% | 57 | 43 | 97 / 3 | 15.09 s |
| MCTS | 96 / 0 / 104 | 48.0% | 54 | 42 | 87 / 9 | 17.47 s |
| GPU root | 75 / 0 / 125 | 37.5% | 46 | 29 | 67 / 8 | 11.40 s |
| Recursive latent | 86 / 0 / 114 | 43.0% | 45 | 41 | 83 / 3 | 19.18 s |

Latent gained 5.5 percentage points against root (paired 95% interval −2.0 to +13.0), and MCTS gained 10.5 (+4.0 to +17.0). Both comparisons use Full Strategist on the opposite side. The cap uses the game score under these rules.

## Reproduction

The [driver](../../polyfish-rs/long_seed_arena.py) uses the explicit seed-file path in both the ordinary Rust runner and the Python scoring bridge. It rejects existing match files. In an existing results directory, the final command rechecks both sets of records and rebuilds the summaries, CSV files and interactive viewer.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python long_seed_arena.py strategist root latent mcts
python long_seed_arena.py strategist root latent mcts --mode domination
python long_seed_view.py
```

Timings are individual game-loop observations on AC with eight workers, including the opponent and event tracking, excluding process startup, board initialization and output. Machine load varied and the Domination batch overlapped test compilation. Latent missed the earlier 14-second budget even at 200 games here. The old 240-game benchmark had a different opponent and logging workload.

The [release executor tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/pilot.log) passed 59, with 10 ignored. The [Rust regression suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/rust.log) passed 331, with nine ignored. The [Python suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/python.log) ran 246, with one skipped. A headless browser smoke test checked both modes, filtering by seed, seat and result, and opening and closing a game's turn log.
