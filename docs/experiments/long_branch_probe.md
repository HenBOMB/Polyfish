# Where MCTS and recursive GPU search diverge

31 December 2026 · [Fixed Might arena](long_seed_arena.md) · [Measurements](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/branches/summary.json) · [Paired turns](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/branches/exchanges.jsonl)

**The earlier trade advantage came from comparing different sets of wins.** From the same 3,552 observed turn starts, MCTS and the recursive GPU executor had similar unit exchanges through a Full Strategist reply. The main measurable differences were which units moved where, how many units were recruited, and when each executor reconsidered its plan. The data do not establish which of these determines the winner.

## Does GPU search learn from MCTS?

The current goal-bound executor has no feedback path from the tree’s search policy into its first-action or continuation preferences. This finding applies to the [goal executor](goal_executor.md) in this arena. Polyfish’s separate AlphaZero training loop uses a different model.

- The [compact actor](../../polyfish-rs/goal_executor_train.py) learns the goal-bound Strategist action by cross-entropy, changes in observed position features and final game outcomes. MCTS and Metal use the same frozen compact weights.
- The [continuation generator](long_generator.md) learns observed engine legality after hypothetical moves. The root already has the engine’s legal actions. A legal continuation can still be a poor move.
- The [long1 readout](long_executor.md) learns position change and within-position score differences on replayable candidate prefixes. The full recursive predictor stays frozen. It sees eligible finalists after cheaper pruning. It cannot restore a discarded line.

None of these targets tells the actor which branch attracted visits or which quiet setup led to a strong continuation.

## A matched test of unit trading

The Might win subsets had 1.49 MCTS versus 1.25 latent kills per casualty. Across all games these ratios were 0.953 and 0.901, with a paired difference of +0.052 and a 95% map bootstrap interval of −0.043 to +0.148. Both comparisons still mix different positions and game lengths.

The [probe](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/probe.rs) followed all 13,025 archived latent decisions exactly. At every turn start it cloned the position, orders, funding intent and Strategist memory. Each alternative played through handoff or terminal state, replanning after each action. Full Strategist then played a complete deterministic reply if the game continued. Searches only saw the observation under fog. Neither searched the reply. The factual exchange ends at the next recorded turn start or terminal outcome.

| Per 100 matched turns unless indicated | GPU up to 3 | MCTS | MCTS minus GPU, paired 95% interval |
|---|---:|---:|---:|
| Net kills | −6.17 | −6.45 | −0.28 [−1.61, +1.07] |
| Enemy army stars lost minus own | −25.87 | −22.83 | +3.04 [−1.36, +7.57] |
| Attacks | 116.58 | 116.53 | −0.06 [−1.20, +1.14] |
| Moves | 287.53 | 276.77 | −10.75 [−14.26, −7.49] |
| Recruits | 75.99 | 70.10 | −5.88 [−7.18, −4.62] |
| Research | 29.45 | 31.08 | +1.63 [+0.30, +2.97] |
| Harvest | 20.64 | 22.44 | +1.80 [+0.69, +2.97] |
| All initially unmet orders completed, eligible turns | 95.94% | 95.59% | −0.35 pp [−0.65, −0.07] |

MCTS improved net kills on 191 turns, worsened them on 202 and tied on 3,159. By army value the counts were 212, 218 and 3,122. No fork changed whether the game was won or lost by the end of the ensuing reply. This is a short-horizon comparison on positions the latent executor reached. Later strategic gains remain unmeasured.

## What happens at the first difference?

Of the 3,552 turns, 719 had the same complete action list. Of the 2,833 differing turns, 261 just changed the ordering of the same actions. Another 941 had the same set of attacks, 886 had no attacks by either executor and 745 changed the set of attacks. The first difference was move versus move on 1,270 turns. On 1,861 turns the players agreed on the opening before diverging.

| First difference in a complete turn | Turns | MCTS better / worse net kills |
|---|---:|---:|
| GPU scorer had a line with the MCTS action and chose a different opening | 1,019 | 47 / 48 |
| GPU continued its prior plan without a fresh search | 969 | 60 / 65 |
| GPU dropped all lines beginning with the MCTS action | 488 | 49 / 58 |
| Opening survived at lower predicted goal priority | 346 | 35 / 31 |
| Scorer bypassed | 11 | 0 / 0 |

For 1,864 differences both sides searched the same decision. Every MCTS choice survived the GPU’s initial expansion and every GPU choice was present among the MCTS proposals. An opening might survive with an entirely different suffix. Only 643 times was the entire preferred visited MCTS prefix present in the eligible set, counting short prefixes too.

Across all 13,025 matched decisions, including later points on the latent trajectory, 7,381 had multiple MCTS proposals. The two searches disagreed 3,672 times. All 3,672 MCTS choices were in the first GPU expansion. In 2,051 of those cases an eligible GPU finalist still started with the MCTS choice. These are counts of disagreement, **not estimates of regret**.

### Why some continuations disappear

[Goal-aware MCTS](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/mcts.rs) uses [engine simulation](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/exact.rs) on the visible position. It updates damage, occupation, budget, actions and goal progress at each expanded node. It tries each retained child once, then revisits branches in the highest achieved goal tier using UCT. It can revisit an unpromising-looking action if its goal tier is competitive. It uses up to 12 root choices, four deeper choices, 100 simulations on contested decisions and a ten-action own-turn horizon. Visits decide play within the highest tier, then mean strength, then the original ordering.

The [Metal search](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/search.metal) uses cheap forecasts and learned legality to extend all live lines, then compares them across parents. Intermediate widths are 12 or 24, with four or six proposals per parent according to outstanding goals. The last layer retains up to 12. Expanding one opening into several promising continuations can crowd out another opening entirely.

At the first shared decision where the turns diverged, 1,371 MCTS preferred paths had at least two actions. These are paths through visited children, recomputing the play rule at each node. The executor commits just the first action and can change its mind. Of those paths, 756 were still present at their own depth. For the other 615 the first failure was global beam pruning 396 times, the local goal or prior margin 122, the local proposal cap 45, the generator 37 and a missing vocabulary entry 15. The most common adjacent actions at the cut were move → move (125), attack → move (96), move → recruit (53) and attack → attack (41). These are counts, without adjustment for how often each pattern arises.

MCTS also has blind spots. Of the 1,864 shared first differences, 676 favored a higher achieved goal tier, and the alternative selected by the GPU received only one visit in those 676. Another 426 tied exactly on goal, visits and mean, so proposal order decided. Visit counts can overstate confidence when the goal signal appears earlier on one path. An apparent MCTS discovery can be an unexplored alternative or an arbitrary tie.

### Two examples from the matched forks

- **Selection, seed 1701507404, seat 1, turn 19.** Both lines defended tile 27. MCTS moved 95 → 83 and recovered at 27. The GPU attacked 95 → 84 and recovered at 27. The GPU had both full lines among its four top-tier finalists. Their compact scores favored attacking (+0.124 vs +0.080), while the engine replay favored moving (+0.067 vs −0.324). MCTS gave moving 54 visits and attacking 12. The moving side lost no unit through the reply. The attacking side lost a unit valued at 10 stars. Neither side scored a kill.
- **Pruning, seed 375267399, seat 2, turn 10.** MCTS moved 104 → 103, moved 84 → 72, then recruited a Warrior at 84. The GPU had four continuations from the first move after layer two and none after layer three. It instead moved 84 → 94, recruited at 84 and moved 104 → 92. The MCTS turn lost one unit after the reply and the GPU turn lost two. Across the 488 such pruned openings MCTS had worse net kills more often than better. These examples illustrate mechanisms, without establishing superior play.

## Whole-game controls

Same ordered seed JSON, 100 maps, swapped seats, Full Strategist opposition and shared deterministic planner. No training, weight selection or deployment. All intervals resample 100 maps with replacement 10,000 times, preserving both seats and all turns within a map. The comparisons are exploratory.

| Executor | Wins / draws / losses | All new orders met | Win difference from original GPU |
|---|---:|---:|---:|
| Recursive GPU, up to three actions | 88 / 4 / 108 | 95.94% | — |
| MCTS, one action | 92 / 5 / 103 | 95.40% | +2.0 pp [−5.0, +9.0] |
| Engine beam, one action | 94 / 4 / 102 | 96.22% | +3.0 pp [−4.5, +10.5] |
| Recursive GPU, one action | 99 / 2 / 99 | 95.18% | +5.5 pp [−1.5, +12.5] |

The engine beam shares expansion and strength features with MCTS. It retains the best 12 lines by priority, strength and prior instead of allocating visits. The MCTS minus engine beam win difference was −1.0 pp [−6.5, +4.5]. The GPU control changed only the burst length, which also affects when a tied set needs rescoring. Its tally coincides with the earlier mirror. It used the real frozen MPS predictor. This run did not test the 14-second budget.

**Next experiment.** On separate training maps, label competing prefixes by goal achievement and strength after verified continuations. Preserve ties, test alternatives with comparable search effort, and downweight one-visit comparisons. Train the cheap proposal or pruning scorer on those labels. Separately test a learned trigger for replanning after the first or second move. Compare full-turn goal adherence, held-out wins and throughput before changing defaults.

## Reproduction and checks

Use the [arena](long_seed_arena.md) build and original Might logs in the recursive-physics worktree. The [driver](../../polyfish-rs/long_branch_probe.py) verifies the original weights and seed digest. It refuses to overwrite an existing run. The [report](../../polyfish-rs/long_branch_report.py) can be rerun independently.

```sh
python long_branch_probe.py follow single beam
python long_branch_report.py
```

All original game records and decision counts matched. Complete forked turns matched the standalone MCTS and engine beam games at 256 and 259 shared starts respectively, including each first diverging turn. Identical action lists reproduced identical outcomes through the reply. Release world pilot tests passed 59 with 10 ignored. The Python suite ran 250 with one skipped.
