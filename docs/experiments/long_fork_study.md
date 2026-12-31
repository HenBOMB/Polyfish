# Learning from alternate turns against Full Strategist

31 December 2026 · Research worktree · Apple M3 Max on AC · [Earlier adaptive study](long_adaptive.md)

**Keep the three-action baseline.** The most promising change is distillation with a penalty for changing the full legal action distribution. It won 30 extra games in the first 720 and 10 extra in a separate 720. The repeat alone is inconclusive, and completing every open goal fell slightly in both samples. Training the shared value head improved its ranking on verified alternatives. Its best initial live result reversed in the repeat. Production settings, the generator, recursive predictor and earlier checkpoints are unchanged.

## Live gameplay

All Might games use fog, the same deterministic heuristic goals, a ten-action own-turn horizon, guarded Metal search with up to three committed actions, full recursive scoring and Full Strategist on the other side. Goal priority stays ahead of position strength. The two value variants replace the final shared latent readout. Policy variants alter only the compact actor’s policy row, which affects the routes entering search. The live comparison holds both replanning and pruning fixed to isolate the learned weights.

We run each seed in both seats. A draw counts as zero wins. Goal adherence is the share of whole turns that satisfy **every** order initially open, among turns with open orders. Each comparison uses 10,000 paired map resamples with both seats together. Changes are percentage points against baseline. Intervals are per comparison, with no multiple-comparison adjustment.

### Initial comparison, 360 fresh maps

[Protocol](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/protocol.json) · [Per-game records](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/arena/match1-match2-match3__base-prior-c1_policy-anchored_policy-c4_own-c2_reply-anchored_policy+c2_reply.csv) · [Arm and panel summaries](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/arena/match1-match2-match3__base-prior-c1_policy-anchored_policy-c4_own-c2_reply-anchored_policy+c2_reply.json)

| Arm | W / D / L | Win rate | Win change, pp [95% interval] | All open orders | Goal change, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| Baseline | 299 / 12 / 409 | 41.53% | — | 95.41% | — |
| Prior student | 299 / 18 / 403 | 41.53% | 0.00 [−3.75, +3.75] | 95.50% | +0.08 [−0.36, +0.52] |
| Further distillation | 302 / 15 / 403 | 41.94% | +0.42 [−3.75, +4.58] | 95.61% | +0.20 [−0.32, +0.73] |
| Anchored policy | 329 / 13 / 378 | 45.69% | +4.17 [+0.42, +7.78] | 95.20% | −0.22 [−0.75, +0.31] |
| Immediate value | 312 / 17 / 391 | 43.33% | +1.81 [−2.08, +5.69] | 95.50% | +0.08 [−0.45, +0.62] |
| Reply value | 336 / 13 / 371 | 46.67% | +5.14 [+0.83, +9.31] | 95.03% | −0.38 [−0.91, +0.14] |
| Anchored + reply | 327 / 18 / 375 | 45.42% | +3.89 [−0.28, +7.92] | 95.39% | −0.03 [−0.58, +0.52] |

The original student had one fewer win on the earlier fixed suite. That was a policy experiment. Here the student and baseline tied for wins. Anchoring the policy beat the earlier student by 4.17 points [0.83, 7.50] on this initial screen. Combining the two leaders produced no additional lift over either alone.

### Independent repeat, 360 new maps

After screening the arms we named reply value as the primary and anchored policy as the secondary comparison. We used the same ordered tribe pairings, different seeds and identical checkpoints. [Repeat plan](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/replication.json) · [Results](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/arena/match6-match7-match8__base-c2_reply-anchored_policy.json) · [Pairing and checkpoint checks](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/audit.json)

| Arm | W / D / L | Win rate | Win change, pp [95% interval] | All open orders | Goal change, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| Baseline | 317 / 19 / 384 | 44.03% | — | 95.63% | — |
| Reply value | 302 / 27 / 391 | 41.94% | −2.08 [−5.83, +1.53] | 95.70% | +0.06 [−0.43, +0.55] |
| Anchored policy | 327 / 18 / 375 | 45.42% | +1.39 [−2.08, +4.86] | 95.33% | −0.30 [−0.77, +0.18] |

The reply head went from +10, +3 and +24 wins in the first three blocks to −3, −8 and −4 in the repeat. The anchored policy went from +18, −4 and +16 to +8, −4 and +6. The [pooled totals](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/arena/match1-match2-match3-match6-match7-match8__base-c2_reply-anchored_policy.json) are descriptive because the first sample selected the finalists. The independent repeat is the better test of the apparent gain.

| Arm | W / D / L | Win rate | Win change, pp [95% interval] | All open orders | Goal change, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| Baseline | 616 / 31 / 793 | 42.78% | — | 95.53% | — |
| Reply value | 638 / 40 / 762 | 44.31% | +1.53 [−1.25, +4.38] | 95.36% | −0.16 [−0.52, +0.21] |
| Anchored policy | 656 / 31 / 753 | 45.56% | +2.78 [+0.28, +5.35] | 95.26% | −0.26 [−0.62, +0.09] |

Across these six blocks, on the first turn where play diverged with identical starting orders, neither finalist changed whether the whole goal set was met. Neither lost any already-held order. Later turns can start with different goals and positions. The small differences in overall adherence include those effects.

### Original seed file, 100 familiar maps

[Seed file](../../polyfish-rs/tests/fixtures/eval_seeds.json) · [Results](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/arena/fixed__base-prior-c1_policy-anchored_policy-c4_own-c2_reply-anchored_policy+c2_reply.json) · [Game rows](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/arena/fixed__base-prior-c1_policy-anchored_policy-c4_own-c2_reply-anchored_policy+c2_reply.csv)

| Arm | W / D / L | Win rate | Win change, pp [95% interval] | All open orders | Goal change, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| Baseline | 88 / 4 / 108 | 44.00% | — | 95.94% | — |
| Prior student | 87 / 1 / 112 | 43.50% | −0.50 [−7.50, +6.50] | 95.29% | −0.65 [−1.48, +0.17] |
| Further distillation | 87 / 7 / 106 | 43.50% | −0.50 [−8.50, +7.50] | 95.30% | −0.64 [−1.56, +0.26] |
| Anchored policy | 93 / 3 / 104 | 46.50% | +2.50 [−4.50, +9.50] | 94.82% | −1.12 [−2.04, −0.21] |
| Immediate value | 94 / 4 / 102 | 47.00% | +3.00 [−4.50, +11.00] | 95.53% | −0.41 [−1.27, +0.40] |
| Reply value | 96 / 2 / 102 | 48.00% | +4.00 [−2.50, +10.50] | 94.90% | −1.03 [−1.89, −0.18] |
| Anchored + reply | 98 / 4 / 98 | 49.00% | +5.00 [−2.00, +12.00] | 95.36% | −0.57 [−1.39, +0.25] |

Both controls reproduced all 200 earlier games each, including actions, turn details and results. These maps have been used in earlier experiments. We keep them outside the fresh estimates.

### Follow-up on the full training split

The 18-block policy cleared the validation gate. On its [separate 240-game panel](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/arena/match4__base-anchored_policy-extended_policy.json), it won two more games than its 432-map parent. The head-to-head difference in wins against the common opponent was +0.83 points [−3.76, +5.42]. Goal completion fell another 0.19 points against that parent. There is no clear case for more epochs on this objective alone.

| Arm | W / D / L | Win rate | Win change, pp [95% interval] | All open orders | Goal change, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| Baseline | 108 / 2 / 130 | 45.00% | — | 95.95% | — |
| Anchored policy | 114 / 4 / 122 | 47.50% | +2.50 [−4.58, +9.58] | 95.27% | −0.68 [−1.49, +0.12] |
| Extended policy | 116 / 8 / 116 | 48.33% | +3.33 [−3.33, +10.00] | 95.08% | −0.87 [−1.78, +0.03] |

[Extended policy checkpoint](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/extended/policy/actor.pt) · [Validation history](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/extended/policy/metrics.jsonl)

## Throughput and adaptive replanning

The [timing panels](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/speed/base-c2_reply-anchored_policy-c4_own-extended_policy.json) each contain 240 Domination games against ordinary Strategist. We ran the four main arms serially and rotated their order. The extended policy ran afterwards on the same panels. The table reports seconds in the game loop, median wall time including startup, and work summed over all 720 games. We do not use overlapping training and Might game timings for the speed target.

| Arm | Loop seconds on panels 1 / 2 / 3 | Median loop | Median wall | Under 14 s in loop | Own moves | Searches | Forecast edges |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 12.65 / 11.64 / 9.97 | 11.64 | 12.00 | 3 / 3 | 109,778 | 53,392 | 510,695 |
| Reply value | 11.00 / 11.23 / 10.65 | 11.00 | 11.36 | 3 / 3 | 111,767 | 54,253 | 520,047 |
| Anchored policy | 15.11 / 14.71 / 13.98 | 14.71 | 15.07 | 1 / 3 | 118,777 | 56,529 | 612,867 |
| Immediate value | 10.93 / 11.47 / 10.39 | 10.93 | 11.30 | 3 / 3 | 112,979 | 54,876 | 523,280 |
| Extended policy | 15.99 / 15.14 / 13.67 | 15.14 | 15.52 | 1 / 3 | 119,941 | 56,980 | 623,911 |

The anchored policy generated 8.2% more moves, 5.9% more searches and 20.0% more forecast edges than baseline. It reranked 30,468 roots against 27,997. This is measured extra work, though it does not explain every second of wall time. Neither value change adds an inference pass. We have three timing samples per arm, enough to check this budget locally and too few to claim a speedup.

The [control audit](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/audit.json) matched 719 of 720 game records from the most recent optimized speed run. Seed 98623084, seat one, diverged at zero-based search 8 and still lost. The cause is unresolved. The older guard reference differs on one game per block. The controls on the original Might suite matched exactly.

The [previous adaptive study](long_adaptive.md) eliminated 24.6% of consensus forecasts, retaining the same executed play in all 720 games. Faster consensus used 579,564 edges and 13.36 s median per 240. The three-action baseline at that time used 510,776 and 11.63 s. The optimization is useful within adaptive search. It still costs about 13.5% more forecast work than three-action commitments.

## Shared data and training

We collected fresh paired games with the frozen recursive GPU teacher playing one action per search against Full Strategist. Each recorded search starts from the observation available to the player. We replay the entire game and check that all recorded turns and results are unchanged. During replay the [engine](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/downstream.rs) follows up to four supported openings from the same top goal tier. The recorded choice gets priority. The remaining openings use the earliest supported line for each distinct first move. We complete the current turn, play one deterministic Full Strategist response, then measure the change in actor-visible position strength. The score uses the frozen compact actor’s weights over 12 state features. **This is a proxy for future strength.** A reply can be simulated for training without simulating an opponent in live search.

The [ledger](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/ledger.json) checks panel identity, seat order, complete histories and selected readouts. All splits use different seeds. Validation chooses checkpoints and test estimates held-out performance. The same 72 validation maps were consulted repeatedly. A separate 144-game development arena helped diagnose behavior and contributes no games to the reported comparisons.

| Split | Maps | Games | Own turns | Decisions | Reranked | Multiple reply choices | Decisive replies | Policy examples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 1,296 | 2,592 | 46,272 | 340,787 | 140,114 | 101,931 | 47,279 | 103,314 |
| Validation | 72 | 144 | 2,519 | 19,367 | 8,128 | 5,866 | 2,732 | 5,940 |
| Held out | 96 | 192 | 3,286 | 23,816 | 9,698 | 7,091 | 3,169 | 7,196 |

Training yielded 296,710 branches. Of 292,722 comparable reply labels, 2,544 used the deterministic fallback to finish our own turn. We exclude illegal branches, terminal outcomes and lower realized goal keys from reply ranking. For each comparison we keep at least two distinct openings. The strict diagnosis below excludes fallback completions entirely. Neither the engine label nor the opponent’s response enters inference features.

We staggered collection, replay, CPU fits and live tests. The training splits alone used 209 s of game loops and 979 s of replay and feature preparation, with some overlap. The eight main readout fits including validation took about 64 s combined. The roughly half-hour budget covers the end-to-end experiment. Holding the generator and recursive predictor frozen made the fits short. We stopped regressing runs and saved the selected parameters, including unchanged parents. Per-epoch logs and weights live alongside the [selection hashes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/held_out/selection.json).

### Same-position value learning

The shared readout scores predicted latent endpoints relative to their root. The immediate target is verified visible strength at the supported end of our plan, which can be a prefix. The reply target measures strength after the opponent acts. For each position we subtract the average sibling prediction error, apply smooth L1 to the remaining errors, then add 0.2 times an absolute calibration loss for the immediate target. This lets the model learn which branch is better from the same start. The [training code](../../polyfish-rs/long_fork_value.py) selects the lowest average of opening and plan regret on the target horizon. Regret is the gap to the best measured alternative. An opening gets credit for its best verified continuation. Reply labels have one sampled continuation per opening, so both measures coincide.

We resumed c2 from c1 and c3 from c2. In c3 lower losses failed to improve validation choices. We restarted c4 at the best c2 weights and weighted training choices by the parent's regret, increasing to four times the original weight at the 75th percentile of positive gaps, then normalizing. Validation remained unweighted. The extra examples, learning rate and weighting changed together, so c4 does not isolate a causal effect of the weights.

| Fit | Training maps | Selected / last epoch | Train loss | Validation loss | Validation opening regret | Validation plan regret |
|---|---:|---:|---:|---:|---:|---:|
| c1 own | 144 | 5 / 8 | 0.005145 | 0.005230 | 0.001348 | 0.001555 |
| c1 reply | 144 | 2 / 5 | 0.034083 | 0.030923 | 0.061048 | 0.061048 |
| c2 own | 432 | 1 / 4 | 0.005084 | 0.004903 | 0.001376 | 0.001509 |
| c2 reply | 432 | 2 / 5 | 0.031602 | 0.030436 | 0.060644 | 0.060644 |
| c3 own | 864 | 0 / 3 | 0.005284 | 0.004903 | 0.001376 | 0.001509 |
| c3 reply | 864 | 0 / 3 | 0.032009 | 0.030436 | 0.060644 | 0.060644 |
| c4 own | 1296 | 2 / 5 | 0.005164 | 0.004700 | 0.001353 | 0.001447 |
| c4 reply | 1296 | 0 / 3 | 0.032348 | 0.030436 | 0.060644 | 0.060644 |

[Immediate checkpoint](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/c4/own/readout.pt) · [Reply checkpoint](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/c2/reply/readout.pt) · [Full learning curves for final immediate fit](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/c4/own/metrics.jsonl)

### What the held-out decisions say

We compare only measured legal siblings on decisive decisions and average within each map before averaging maps. The [held-out scores](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/held_out/values/test.json) cover 4,193 immediate plans, 2,665 contested immediate openings and 3,169 reply comparisons. Each hit counts a tie for best within 0.00001. These are decision metrics from fully reconstructed turns, separate from win rate and goal completion.

| Readout | Best plan | Plan regret | Best opening | Opening regret | Best after reply | Reply regret |
|---|---:|---:|---:|---:|---:|---:|
| Original | 86.42% | 0.002672 | 91.43% | 0.001553 | 71.55% | 0.055300 |
| Immediate c4 | 93.20% | 0.001132 | 95.24% | 0.000821 | 77.36% | 0.052067 |
| Reply c2 | 91.55% | 0.001299 | 94.99% | 0.000855 | 76.27% | 0.053059 |

Immediate c4 reduced immediate opening regret by 47.1% (absolute change −0.000732, paired 95% interval −0.001146 to −0.000416). Its after-reply regret also improved by 0.00323 [0.00028, 0.00644]. Reply c2 reduced after-reply regret by 0.00224 [−0.00044, 0.00519]. The two sets of targets have different scales.

**This test covers a subset of real choices.** When all finalists could compete, c4 changed 2,455 of 9,698 reranked openings across 1,581 own turns. Only 900 of those decisions had both exact lines scored through the reply. For c2 the counts were 2,286 changes across 1,510 turns and 829 measured pairs. The [coverage audit](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/held_out/coverage.json) shows why the restricted ranking scores cannot be read as live accuracy. Sampling one continuation per opening misses many alternate action orders.

The [strict reply audit](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/held_out/signal.json) found 7,033 comparable decisions over 2,654 turns. A reply broke 533 of 4,389 immediate ties across 368 turns. Of 2,613 decisions decisive at both horizons, 296 had no shared best opening, affecting 229 turns. An immediate winner could incur positive after-reply regret in 567 turns. There is real information in the reply, even though we only tried one opponent and one completion per opening.

### Distilling the GPU search

The teacher assigns each verified first move its best top-tier long1 score and applies softmax at temperature 0.1. The student learns these preferences over moves with measured support. Only the 32 weights in the compact actor’s policy row can change. This is different from the engine’s after-reply target. We kept both signals separate so we could evaluate what each one added.

On 144 training maps, additional distillation improved held-out teacher agreement. It also moved the full distribution over legal actions by 0.138 mean total variation on validation and changed the most likely legal action 9.65% of the time. Many legal actions had no teacher preference. We trained from the prior student again on 432 maps, adding a KL penalty on **all** legal options. This brought validation drift down to 0.028 and the change in most likely action to 4.31%. [Drift diagnosis](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/anchored/diagnosis.json) · [Anchored checkpoint](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/anchored/policy/actor.pt)

| Policy | Train examples | Selected / last epoch | Train loss | Validation loss | Validation regret | Test loss | Test agreement | Test regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | — | — | — | — | — | 1.16383 | 38.87% | 0.027793 |
| Prior student | — | — | — | — | — | 1.11423 | 43.95% | 0.014717 |
| Further distillation | 11,313 | 14 / 14 | 1.08472 | 1.07977 | 0.013844 | 1.08535 | 44.51% | 0.013968 |
| Anchored | 34,292 | 6 / 10 | 1.10360 | 1.09710 | 0.013782 | 1.10418 | 43.87% | 0.014036 |
| Extended from anchored | 103,314 | 12 / 12 | 1.09830 | 1.09065 | 0.013308 | — | — | — |

The test covers 7,196 decisions across 96 maps. Relative to the prior student, the anchored row reduced test regret by 0.000681 [0.000192, 0.001205] despite essentially unchanged top-choice agreement. It made less costly mistakes in teacher score units. [Test metrics](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/held_out/anchored_policy.json) · [Paired deltas](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/audit.json)

We continued the anchored row on all 18 shards as a separate follow-up with a lower learning rate and a 0.025 total variation limit relative to its parent. It improved both validation loss and regret. The original held-out suite stayed closed. We reserved another 120 maps for this [extension](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/extended/decision.json). It reached the 12-epoch budget at its best validation score.

### Does remaining action capacity add information?

This was a separate outcome-prediction diagnostic. We added a linear correction to the compact value first using 12 visible state features, then including 16 readiness features. We weighted games equally, then whole turns equally within games, then decisions equally within turns. We used the c2 pair with the lowest average validation log loss. The state-only correction selected epoch 4 with train/validation log loss 0.51219/0.54811. The readiness fit chose epoch 2 with 0.51182/0.54670.

On the [test games](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/held_out/ready.json), original log loss was 0.51721, state-only 0.49626 and state plus readiness 0.49431. The extra readiness change was −0.00195 [−0.00537, +0.00147]. State recalibration helped. We have no clear evidence of an incremental gain from these counts. They may miss specific combinations such as funding an unspent unit that can reach several targets. These diagnostic fits never controlled live play.

### Backing up regret and pruning

A [pairwise ranking pilot](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/r1/reply/summary.json) weighted comparisons by the after-reply gap and penalized drift more heavily for unlabelled lines. It retained the original readout. Three [prefix experiments](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/backup_pilots.md) propagated the best sampled downstream strength to earlier equal-depth prefixes and reused the same value network. They covered 144, 432 and 864 maps. All retained epoch zero. A smaller regression loss failed to improve validation opening regret.

The [equal-budget replay](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/held_out/halving/summary.json) used 302 eligible whole-turn starts from 892 reranked starts. It charged each schedule the same 3,856 prefix edges in total, versus 7,294 for exhaustive scoring. On the 148 fully verified, decisive starts where all methods finished, the c2 reply readout found a co-best engine line 97 times with beam search, 121 with halving and 120 when dropping a third. The corresponding engine opening counts were 133, 141 and 140.

In the smaller [common sample with opponent responses](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/held_out/halving/opening.json), only 79 starts across 55 maps could be compared under every rule. The c2 reply head picked a best measured opening after reply 53 times with beam search and 51 with either elimination rule. Mean regret increased from 0.07073 to 0.08127. These tests replay already-surviving alternatives. An online pruning change still needs to see branches before elimination and demonstrate wins, adherence and speed.

## Next decision

Keep the anchored policy as an experimental candidate. Before further distillation, constrain the number of unique forecast edges spent per root and compare goal completion and win rate at the same compute budget. For value learning, replay the **exact continuations selected by the baseline and challenger** when they disagree, including different lines with the same opening. This closes the largest measurement gap in the current regret target. Reserve new paired maps for assessment.

## Verification and reproduction

[Python tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/verified_tests.log) ran 313 tests with one skip. [Release Rust pilot tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/final_rust.log) passed 65 with ten ignored. Ruff checks for the study Python files, Rust formatting for the executor and the Git whitespace check passed. The Python and Rust additions are experiment tools in the research worktree. No main training checkpoint or default production path was replaced.

Use the PyTorch environment in the research worktree’s `polyfish-rs` directory. Keep the existing outputs. To audit the saved panels, use the commands below. The arena uses paired seats, verifies the active model and generator hashes and rechecks every game. The report option reads existing game records.

```sh
python -B long_fork_ledger.py --blocks 18 c1 c2 c3 c4
python -B long_fork_arena.py match1 match2 match3 --report --arms base prior c1_policy anchored_policy c4_own c2_reply anchored_policy+c2_reply
python -B long_fork_arena.py fixed --report --arms base prior c1_policy anchored_policy c4_own c2_reply anchored_policy+c2_reply
python -B long_fork_arena.py match6 match7 match8 --report --arms base c2_reply anchored_policy
python -B long_fork_arena.py match1 match2 match3 match6 match7 match8 --report --arms base c2_reply anchored_policy
python -B long_fork_arena.py match4 --report --arms base anchored_policy extended_policy
python -B long_fork_speed.py --report --arms base c2_reply anchored_policy c4_own extended_policy
python -B long_fork_verify.py
```

For a new study, use a fresh output tree and preserve the original frozen checkpoints. Keep the uninstrumented release pilot in `fork_study/teacher_pilot` for generation and build the instrumented pilot with the world-pilot and metal-eval features for replay. The collection and cache scripts reject occupied destinations. These commands show the data and training sequence in a shell with brace expansion.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python -B long_fork_data.py smoke valid train{01..18} test
python -B long_fork_cycle.py cache smoke valid train{01..18} test
python -B long_fork_cycle.py cycle c1 2
python -B long_fork_cycle.py cycle c2 6 --own c1 --reply c1 --arms own reply ready --lr 0.00006
python -B long_fork_cycle.py cycle c3 12 --own c2 --reply c2 --arms own reply ready --lr 0.000035
python -B long_fork_cycle.py cycle c4 18 --own c2 --reply c2 --arms own reply ready --lr 0.00002 --mistakes --epochs 10
```

For the anchored fit, run `long_fork_anchor.py cache` for train01 through train06 and valid with the prior student’s actor, then use the recorded [fit arguments](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/anchored/fit_command.json) with paths adjusted to the new tree. See the [prefix recipes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/fork_study/backup_pilots.md) and [pairwise rank pilot](../../polyfish-rs/long_fork_rank.py) for the diagnostic variants. After validation selection, the original evaluation was `python -B long_fork_assess.py --values c4_own c2_reply --ready c2`. It locks the held-out model identities. The [extended fit](../../polyfish-rs/long_fork_extend.py) uses the anchored actor and all 18 shards. Run the corresponding arena and speed commands without `--report` to play games.
