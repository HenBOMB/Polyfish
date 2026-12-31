# Goal-directed search within our turn

31 December 2026 · Research worktree based on `61f52cff` · [Earlier attack experiment](recursive_search.md)

**Decision** — Keep the production player unchanged. Metal search follows the assigned orders well and improves the learned executor's win rate by 7.9 percentage points. The existing goal-bound Strategist still wins more games. The remaining strength gap also shows up against the engine-backed version of the same search.

## Held-out results

Each arm played the same 120 previously unused 11×11 Domination maps from both seats against ordinary Strategist. The game used fog of war, a turn limit of 30 and the existing elimination and score tiebreak rules. There were no draws. Each player receives orders from the same deterministic Strategist planner on its own turn-start observation. Different actions lead to different future boards and assignments.

The primary measure is the fraction of turns that finish **every order requiring new work**, among turns with at least one such order. The existing Rust grader checks the actual state before EndTurn or at game end. A turn gets zero credit here if it misses even one required order. The next column counts each required order separately.

| Executor | All required orders that turn | Individual required orders | Wins against Strategist |
|---|---:|---:|---:|
| Goal-bound Strategist | 3,621 / 3,802 (95.2%) | 97.3% | 115 / 240 (47.9%) |
| Learned policy with the same goal rules | 3,453 / 3,496 (98.8%) | 99.3% | 70 / 240 (29.2%) |
| Engine beam | 3,514 / 3,565 (98.6%) | 99.2% | 109 / 240 (45.4%) |
| Metal beam | 3,386 / 3,465 (97.7%) | 98.8% | 89 / 240 (37.1%) |
| Metal beam with orders hidden | 616 / 3,857 (16.0%) | 29.5% | 65 / 240 (27.1%) |

The Metal beam kept all 564 initially satisfied orders. It met 268/268 captures, 286/286 approaches, 4,131/4,187 explorations, 728/728 defenses, 300/323 technology goals and 1,318/1,320 attacks. Of the 56 missed explorations, 14 included the requested step but failed the reveal or service check. All 23 missed technology goals had a funding gap at turn start. With four or more new orders together, 246 of 284 turns succeeded (86.6%). The headline average hides that drop.

The paired 95% bootstrap intervals resample 120 map seeds 10,000 times and keep both seats together. Against the one-move policy, Metal's game result changed by +7.9 points (+2.5 to +13.8) and its whole-turn completion by −1.05 points (−1.70 to −0.43). Compared with the engine beam its win rate was 8.3 points lower (1.7 to 15.0 lower). Compared with goal-bound Strategist it won 10.8 points less often (3.3 to 18.3 lower).

**Do orders steer play?** We compared complete turns while the two runs still shared the same seed, seat, preceding action histories and turn-start assignments. We included the first turn where their actions differed and stopped there. Across 275 eligible turns, visible orders changed 239 action sequences. With orders visible the executor fulfilled every required order in 275 turns, compared with 63 when masked. This sample favors early turns. The full-game masked arm continues to grade against the real planner after the histories diverge.

## Search and throughput

The [native executor](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/) uses up to 12 first actions, then four continuations per surviving branch and a beam of 12. It looks ahead at most ten of our actions, including EndTurn. Opponent moves only occur during real game advancement. The learned one-move control uses one proposal at depth one. The engine control regenerates moves and updates exact mechanics in a copy of the player's observation, with the same width, horizon, policy and outcome weights. It has no access to the hidden world.

* First protect satisfied holding orders, then maximize completions. Among equal counts, account for overlapping reveals, assignment order, attack setup and technology progress including reserves. If an immediate improvement is available, remove proposals that would spend a move without advancing the orders. Without immediate improvement, retain candidates close to the best policy logit in their goal tier (margin 0.75).
* Among candidates with equal goal rank, maximize predicted position strength. The outcome readout estimates the change in win logit from visible state features. Combat also uses the frozen combat head's predicted health exchange. Policy breaks any remaining ties. The proposal filter and beam width can discard a good line before its benefits appear.
* The GPU starts with every legal action except resignation. It also prepares possible Dash attacks, follow-on research, technology-dependent builds, harvests and recruits, recruitment after leaving a city, and growth rewards. The inner loop updates resource, order, occupancy and action-use constraints and feeds predicted feature changes back into subsequent scores. It stops at handoff and replans after reveals or uncertain events. Every move is validated against fresh legal actions before play. A stale or ambiguous continuation is discarded. At most three actions are committed from one search.
* The model is a compact learned transition over 12 observed features plus explicit constraints, with the frozen `long1` combat network. The full recurrent spatial `h,z` predictor is absent from this benchmark. Its supplied-sequence fidelity measurements do not transfer to this executor. Coverage of future unlocks and board changes is approximate.

The [Metal kernels](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/search.metal) embed the action rows, evaluate combat, propose and prune in one command buffer per batch, with one readback after all levels. Rust handles planning, visible input generation, root legality, validation, grading and the real game. On an Apple M3 Max with eight native workers, Metal averaged 118 active boards per batch.

| Median of three runs | Metal | Engine |
|---|---:|---:|
| Search decisions per second, excluding board preparation | 27,224 | 4,706 |
| Seconds for the game loop, 240 games | 4.76 | 7.70 |
| Games per second | 50.4 | 31.2 |

All three runs of each arm reproduced the same complete game records. The 5.8× search throughput ratio falls to 1.62× for gameplay. In the first Metal run, 3.44 of 5.02 seconds went to CPU preparation including planning, observations and feature construction. Timings exclude startup, initial map creation, the initial opponent turn for seat two, pipeline compilation and final JSON serialization. These are batched throughput measurements. The two searches visit different positions, generate different continuations and play different numbers of moves. The earlier CPU attack-only arena is a different workload.

Of 16,319 Metal searches, 7,842 mixed multiple action categories before handoff. Mean returned length was 3.19 and 637 plans reached ten actions. The engine accepted 16,666 of 16,971 attempted continuations (98.2%). That figure only covers actions two and three when actually attempted. It says nothing about tenth-action fidelity. There were 2,368 committed moves unavailable at their search root, including 835 attacks, 689 recruits, 26 harvests, 7 builds, 30 research actions and 781 rewards. The engine beam executed 4,021 such moves, including 664 newly available steps. The first Metal catalog could only choose steps already available at the root.

## Follow-up on newly available steps

After inspecting the test results we implemented an optional `--vacancies` rule. At the root, compute which friendly destinations each unit could reach if their current occupants moved out. In each GPU branch, enable such a step only after the occupant leaves. Revalidate it normally before execution.

On a separate 120 paired maps starting at 98241000 this enabled 144 new steps. Whole-turn adherence was 3,198/3,261 (98.1%) compared with 3,260/3,321 (98.2%) without the rule. Wins changed from 75/240 to 70/240, a paired difference of −2.1 points (95% interval −4.6 to +0.4). Leave this disabled by default. [Separate follow-up results](../../polyfish-rs/diagnostics/recursive_physics/executor/follow/summary.json)

The next useful diagnostic is to freeze identical turn starts and goals, replay each executor's proposed sequence on the same observed board, and compare goal-equivalent endings. Measure separately whether the engine's preferred ending was available to the GPU and whether the position readout ranked it correctly. This distinguishes missing continuations from prediction and scoring errors without changing the planner.

## Training and development diary

The prior portfolio actor weights were unavailable. We generated 192 fresh games of goal-bound Strategist self-play (seeds starting at 98201000), recording the actual legal options, selected action and resulting observed state for 59,533 decisions. A separate 36 maps starting at 98211000 supplied 11,417 validation decisions. The actor has 48 inputs, 32 hidden units, a move-option embedding, a policy output and 12 successor feature deltas. A linear readout predicts the final outcome. The training objective sums policy cross entropy, four times the smooth L1 transition loss, and binary outcome cross entropy. We used AdamW and selected the lowest validation loss.

| Epoch | Train loss | Validation loss | Validation policy / transition / outcome losses | Exact action match | Outcome sign match |
|---|---:|---:|---:|---:|---:|
| 0 | – | 4.2527 | 2.9000 / 0.16348 / 0.6988 | 25.1% | 46.2% |
| 28, selected | 1.7919 | 1.7799 | 1.2882 / 0.01780 / 0.4204 | 59.8% | 76.6% |
| 30 | 1.7910 | 1.7866 | 1.2952 / 0.01777 / 0.4203 | 59.7% | 76.6% |

Validation stopped improving. We kept epoch 28 and diagnosed whole-turn behavior. On 24 development maps starting at 98221000, the first beam completed 86.8% of required turns and won 7/48. Prioritizing immediately available orders and limiting low-prior alternatives raised completion to 95.2% and wins to 16/48. Preserving distinct scout reveals raised completion to 97.7% and wins to 17/48. Replanning every move won 13/48 and reusing up to ten moves won 12/48. We fixed the three-action limit before opening the test maps starting at 98231000. The collector uses the teacher's exact setup test. The search uses observed Dash, range and target features to avoid simulating moves in the GPU preparation path.

[Training curves](../../polyfish-rs/diagnostics/recursive_physics/executor/fit.jsonl) · [Selected checkpoint](../../polyfish-rs/diagnostics/recursive_physics/executor/actor.pt) · [Export](../../polyfish-rs/diagnostics/recursive_physics/executor/actor.f32) · [Summary and intervals](recursive_results/executor/test/summary.json) · [Complete game logs](../../polyfish-rs/diagnostics/recursive_physics/executor/test/)

## Verification

The [Rust library, integration and self-play suite](../../polyfish-rs/diagnostics/recursive_physics/executor/rust.log) passed. The [release world pilot tests](../../polyfish-rs/diagnostics/recursive_physics/executor/pilot.log) passed 52 with 10 ignored, including GPU tests for assignment changes, position tiebreaks, reveal boundaries, funding, newly available actions and stopping at EndTurn. The [Python suite](../../polyfish-rs/diagnostics/recursive_physics/executor/tests.log) ran 226 with one skipped. The [report](../../polyfish-rs/goal_executor_report.py) reconstructs complete turns from committed prefixes and cross-checks the native counts, action categories, seat pairing and repeat histories.

## Reproduction

Run in the research worktree's `polyfish-rs` directory on macOS with the PyTorch environment active and the [frozen predictor](../../polyfish-rs/diagnostics/recursive_physics/hour/release/predictor.pt) present. This run used PyTorch 2.12.1 with the local tch version check bypassed. The trainer writes the research checkpoint and training log under `diagnostics/recursive_physics/executor`. The collector reuses complete manifests.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python goal_executor.py collect
python goal_executor_train.py
python goal_executor.py bound --split test --audit
python goal_executor.py policy --split test --audit
python goal_executor.py metal --split test --audit
python goal_executor.py metal --split test --audit --blind --label blind
python goal_executor.py exact --split test --audit
python goal_executor.py exact --split test --audit --label exact_2
python goal_executor.py metal --split test --audit --label metal_2
python goal_executor.py metal --split test --audit --label metal_3
python goal_executor.py exact --split test --audit --label exact_3
python goal_executor.py metal --label baseline --audit --split follow
python goal_executor.py metal --label vacancies --audit --split follow --vacancies
python goal_executor_report.py
```
