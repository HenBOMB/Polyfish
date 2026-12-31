# Which moves are worth searching again?

[Offline audit](../../polyfish-rs/long_replanning.py) · [Measurements](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fixed_seeds/branches/replanning.json) · [Matched turns](long_branch_probe.md)

The saved runs show that disagreement about the next action predicts replanning changes. The recurrent evaluator's training target also ties many moves that lead to different positions. Both findings motivate testing a common, continuation-aware value estimate for intermediate search, final choice and the decision to replan. No new matches, network inference, fitting or deployment were performed for this audit.

## Cost on the fixed Might games

Both archived GPU runs use the same 100 seed and tribe entries, both seats, Full Strategist opponent, eight workers, generator, beam, recursive predictor and readout. The executor checks legality before every committed move and replans after a reveal. Both runs include game and trajectory logging. The control changed the maximum commitment from three actions to one. This can also change when scoring a set of tied paths is necessary.

| Metric across the recorded games | Up to three | Every action |
|---|---:|---:|
| Game loop for 200 games | 16.62 s | 19.59 s |
| Games per second | 12.03 | 10.21 |
| Own actions per second, including handoff | 1,595 | 1,275 |
| Own actions | 26,514 | 24,976 |
| Fresh search decisions | 13,025 | 24,976 |
| Decisions reaching recursive scoring | 6,701 | 10,238 |
| Distinct recursive steps within scoring batches | 122,704 | 169,776 |
| Scorer time, overlaps game loop | 9.12 s | 13.84 s |
| Wins / draws / losses | 88 / 4 / 108 | 99 / 2 / 99 |
| All new orders completed | 95.94% | 95.18% |

These were two separate runs under different power and background load conditions. The recorded difference is +17.8% loop time, −15.1% games/s and −20.1% own actions/s. Treat those ratios as descriptive. The number of recursive steps grew 38.4% even though the one-action games used fewer total actions. The prior [paired win interval](long_branch_probe.md) for the +5.5 percentage point difference spans −1.5 to +12.5. The 240-game benchmark used ordinary Strategist and a different logging workload. It requires its own controlled timing comparison.

## Exact order versus reused decisions

The one-action run contains 3,398 complete own turns, including terminal turns. Reconstruct each one and compare every proposed action list with the moves subsequently played from that observation. Agreement uses exact action codes, including source, destination and option. Each turn ends at handoff or a terminal state. Windows within a turn overlap.

| Question | Count | Share |
|---|---:|---:|
| Was the next planned action retained, including EndTurn? | 11,326 / 16,254 | 69.7% |
| Was the next planned action retained when the plan called for a non-EndTurn action? | 8,625 / 13,207 | 65.3% |
| Were three planned non-EndTurn actions played in that order? | 3,531 / 9,698 | 36.4% |
| Were five planned non-EndTurn actions played in that order? | 386 / 5,180 | 7.5% |

For the five-action windows the opening is executed by definition. Exactly one planned action survived on 2,461 windows, two on 1,380, three on 666, four on 287 and all five on 386. A changed order need not change the result. In 2,192 of the 4,928 next-action disagreements the originally planned action was seen later in the same turn, including handoffs. Some changes reflect reveals or stale plans. The per-action log lacks reveal flags.

An optimistic bound uses dynamic programming to cover each observed turn with the fewest exactly matching prefixes among its recorded plans. With perfect knowledge of future choices, a maximum commitment of three requires at least 14,704 searches and five requires at least 13,489, versus 24,976 for one. The bound ignores reveal stops and assumes the same plans are available on a fresh search. It is not a predicted speedup.

## A signal available before a new search

Pair the original and one-action games only up to the **first differing move** per game. Verify shared orders and the same played prefix. Count decisions where the original actually committed a legal second or third action. There were 1,049 such decisions from 625 common turn starts, with 113 first differences on action two, 83 on action three, and four games identical throughout. This selection favors early positions.

For each choice, restrict the original finalists to the top goal tier and the exact prefix already played. Consider the next action of each surviving continuation.

| Remaining lines | Changed on fresh search | Change rate |
|---|---:|---:|
| Different next actions | 174 / 413 | 42.1% |
| Multiple lines, same next action | 10 / 128 | 7.8% |
| One line with a next action | 12 / 508 | 2.4% |

Flagging a split marked 39.4% of these decisions and covered 88.8% of the observed changes. Excluding planned EndTurn, it marked 327/692 and covered 112/130 changes. Across **all** 13,489 original continuation actions, including positions after the histories diverged, 5,665 had a split (42.0%). This is a retrospective flag count. Executing a different action changes future searches, and a single survivor may reflect poor coverage.

The archived panel includes the compact scores before recursive rescoring. Within the 413 split decisions, compare the highest compact score for the planned action with the highest score for a different action, using a tie tolerance of 0.00001. A fresh search switched 75/107 times when the compact score favored the alternative, 56/139 on ties and 43/167 when it favored the selected action. These scores are a proxy. The archives do not include the full recursive margins. Changing the action is distinct from improving the outcome.

## What the value target can distinguish

The [observation](../../polyfish-rs/src/bin/world_pilot/features.rs) and [graph encoder](../../polyfish-rs/world_pilot_graph_input.py) include moved and attacked bits. The [spatial rollout](../../polyfish-rs/long_spatial.py) carries local edits, stars and tech information. Its 469-feature endpoint-minus-root readout has no explicit inventory of all remaining legal actions. The [candidate generator](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/generator.metal) separately estimates eligibility.

The [replay target](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/panel.rs) for [readout training](../../polyfish-rs/long_rank_train.py) is the change in the compact win logit. Its [12 features](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/features.rs) are own stars, income, technology count, explored tile count and each side's city count, unit count, health-weighted army cost and HP. Two states with equal totals give exactly the same strength target even when readiness and positioning differ. Goal priority remains separate.

Use only reranking-eligible decisions with multiple fully replayable top-tier lines whose priorities match engine replay and whose non-EndTurn moves all have supported recursive targets. Of 4,775 such decisions, 2,268 had tied labels across all qualifying paths. At 3,051 decisions, two paths could differ only in one unit's destination. At 3,041 of those, all such within-group comparisons tied. In 1,075 of 1,080 decisions with an otherwise identical line containing one extra move, every such comparison tied. These findings describe labels, not the network's numerical predictions or the causal effect of readiness.

For 203 turn starts, both distinct MCTS and GPU turns appeared in this restricted set. Of 141 ties, eight changed the army-value exchange through Full Strategist's reply. On seed 260515238, seat 2, turn 6 both recruited an Archer at 29 and attacked tile 52 with the unit at 30. The route via 42 and the route via 41 both met the defense order and scored +0.31404. Through the reply the first route traded evenly and the second came out two stars ahead. Neither executor searched that reply.

## Proposed experiment after power is available

1. **One central value.** Given the observed or predicted state, include the current side, per-unit remaining action rights, spatial reach and attack opportunities, spendable stars, relevant technology and recruitment capacity. Where possible use the same status and eligibility logic already needed for candidate generation. Validate predictive inputs on real and recursively forecast states. Keep goal fulfillment the first ranking criterion.
2. **Teach the value of continuing.** On training seeds take comparable intermediate positions and finish the turn under a common continuation budget. Grade through a fixed reply and use longer outcomes as a check. Include paired ready and spent situations and equal-material positions. Measure ranking accuracy on held-out choices, then paired win rate and goal adherence. A fresh recruit starts exhausted under [summon_unit](../../polyfish-rs/src/actions/units.rs). Use an existing ready Knight for the immediate counterattack test.
3. **Sequential elimination.** Within the goal rules protect distinct first actions through an equal initial evaluation budget. Compare halving with dropping about one third per round, and with the current global beam. Spend freed evaluations on deeper continuations of survivors. Reuse shared prefix computations. Match total evaluated edges and measure actual latency. The [existing Gumbel MCTS](../../polyfish-rs/src/ai/gumbel_mcts.rs) uses round-robin visits and a noisy prior. This proposed executor borrows its resource allocation while staying deterministic.
4. **Adaptive commitment.** Define energy as negative central value within a goal tier. After a given prefix, group comparable paths by their next action. Log the gap between the best two distinct actions, their stability under deeper evaluation and observed versus predicted state changes. A single surviving option gives no margin estimate. Replan on invalid moves, reveals, changed goals or material surprises. Otherwise test committing until the first disputed move, up to five. Calibrate extra search against its actual gain relative to continuing the plan, including cases with low regret despite a changed action.
5. **Distillation.** Use verified higher-budget GPU alternatives on separate training maps to supervise action preferences and intermediate value estimates. If a smaller implementation is needed, train it to approximate the same continuation value. Avoid independent keep/drop labels. Reserve the fixed suite for evaluation. Compare one, three and adaptive commitments on whole-turn goals, matched wins and time on the original 240-game workload.

Run `python -B long_replanning.py` from the research worktree's `polyfish-rs` directory with the archived [arena](long_seed_arena.md) and [branch study](long_branch_probe.md) results in place. The audit uses only the standard library.
