# Strategist v2 qualification

7 December 2026 · opt-in fixed opponent · [Implementation and reproduction](strategist-v2.md)

## Playing strength

V2 won **2,055 of 4,096** games against the frozen incumbent. The 50.17% win rate is consistent with equal strength. The ordinary 95% interval was 49.44–50.90%. The prespecified 97.5% interval for the first of at most two looks was **49.34–51.03%**. Its lower endpoint exceeded 48%, so no second stage was needed. The bootstrap resampled complete seat pairs within each of eight tribe matchups, with 10,000 replicates and RNG seed 708.

| Player and opponent | Games | Elimination W/L | Score W/L | Draws | Win rate | Mean turns |
|---|---:|---:|---:|---:|---:|---:|
| V2 vs frozen | 4,096 | 2,002 / 1,987 | 53 / 54 | 0 | 50.17% | 21.64 |
| Frozen vs matched Greedy | 512 | 471 / 11 | 9 / 21 | 0 | 93.75% | 19.45 |
| V2 vs matched Greedy | 512 | 473 / 11 | 6 / 22 | 0 | 93.55% | 19.35 |
| Frozen vs early learner | 512 | 502 / 2 | 1 / 7 | 0 | 98.24% | 16.22 |
| V2 vs early learner | 512 | 498 / 2 | 4 / 8 | 0 | 98.05% | 16.38 |

Matched Greedy uses the same observation, legal-action intersection and tie order. The two Strategists faced identical maps and reversed seats. The final evaluation used fresh seed bases 2410001 for Greedy, 2510001 for direct play and 2710001 for learned play. Against Greedy, V2 gained three games and lost four when aligned by map, tribe and player seat. Both revisions used the corrected version-115 engine. A preliminary run exposed an engine bug that exhausted Knights on kill advances. Its results are excluded. The previous 95.1% Greedy result used a different map sample.

The compatible learner had only one smoke-training iteration. The 169-channel models from the other checkout were incompatible with this worktree's 142-channel input. Both revisions faced the same early checkpoint on CPU, Gumbel with four simulations and two candidates. These results offer little discrimination against a mature learner.

## Development and counters

| Against matched Greedy | Frozen | V2 |
|---|---:|---:|
| Turn-ten cities | 2.672 | 2.673 |
| Turn-ten income | 10.287 | 10.347 |
| Turn-ten units | 5.854 | 5.826 |
| Giants produced | 921 | 940 |
| First neutral village captured, games | 456 | 456 |
| Archers / Defenders | 512 / 144 | 565 / 149 |
| Catapults / Swordsmen / Knights | 767 / 8 / 0 | 663 / 80 / 9 |
| Research purchases | 2,939 | 3,006 |

Turn-ten statistics cover 494 frozen and 495 V2 games still running at the snapshot. Giant counts cover all games. Cities, income and Giants cleared the 5% economic limits. In direct games, V2 and the incumbent averaged 2.389 and 2.394 cities at turn ten. Both reached three cities in 1,683 of 4,043 observed games. The data support maintained expansion. They do not establish faster capture.

When a recruiting city saw at least two Riders comprising at least half of nearby opponents, Swordsman choices against Greedy rose from 4 of 357 to 7 of 351. Defender choices fell from 138 to 129. Neither player recruited a Catapult there. In direct games Swordsmen were 89 of 1,555 decisions for V2 and 40 of 1,651 for the incumbent. These are conditional frequencies in different evolving positions. The broader increase in Swordsmen also reflects economic research and subsequent use in other positions.

### Research utilization

The table counts purchases on turns completed through EndTurn against matched Greedy. A use requires a later committed action. A Forge or Swordsman can credit Smithery and a Sawmill or Catapult can credit Mathematics, once per purchase. Delay is measured in own turns among purchases with a recorded use. A game ending or a capture can prevent a use.

| Path | Frozen used / bought | V2 used / bought | V2 used by next turn | Mean delay, frozen → V2 |
|---|---:|---:|---:|---:|
| Forestry | 454 / 463 | 452 / 457 | 401 | 0.72 → 0.70 |
| Archery | 159 / 166 | 161 / 167 | 152 | 0.33 → 0.30 |
| Mathematics | 369 / 389 | 365 / 377 | 347 | 0.82 → 0.63 |
| Smithery | 30 / 34 | 62 / 67 | 61 | 0.43 → 0.32 |
| Chivalry | 0 / 1 | 5 / 5 | 4 | – → 0.40 |

Of the 62 Smithery uses, 32 first built a Forge and 30 first recruited a Swordsman. V2 spent more often on Smithery and Chivalry while buying Mathematics less often. Unit count and growth at turn ten measure possible displacement of other spending. A causal star cost for each forgone action was not estimated.

### Knight execution

In eight orientations of one controlled position, a Knight could take an isolated Archer or move into a group. V2 achieved a three-kill turn in 8/8 orientations and the frozen policy in 0/8. These orientations test tie order and geometry, not eight independent samples. Negative fixtures cover blocked approaches, inadequate health, lethal exposure and dispersed targets.

In direct games, purchased Knights alone produced these results.

| Measure | Frozen | V2 |
|---|---:|---:|
| Recruited | 17 | 60 |
| Recorded useful action | 11 | 40 |
| Lost before a useful action | 6 | 13 |
| Two-kill turns | 2 | 10 |
| Three-or-more-kill turns | 3 | 16 |
| Eliminations | 16 | 104 |
| Enemy unit star cost eliminated | 53 | 614 |
| Enemy star cost eliminated per recruit | 3.12 | 10.23 |

A review found that changing home cities on capture split a Knight’s record. We reran all 4,096 direct games and both 512-game Greedy comparisons using the original code at `b089d189` with the tracker correction from `4b1f61d5`. All recorded fields outside timing and Knight tracking matched game by game. The correction credited three more eliminations worth 14 stars to V2 recruits in direct play. Multi-kill counts stayed the same. The tracker also closes a turn when the game ends before EndTurn.

An action counts as useful if it caused damage, eliminated a unit, captured a target or healed. A surviving unused Knight is counted separately from a loss. Killed star cost uses unit prices, excludes research, and undervalues free units. It is not net economic return. The 26 V2 multi-kill turns came from 23 recruits in 22 games. A chain groups a single Knight's kills within one completed player turn, even with other actions between attacks.

The estimator also evaluated Knights received for free. Including these, 79 of 83 V2 step or attack decisions forecasting at least two remaining eliminations realized at least two. Several forecasts can describe the same chain. No Knight identities were ambiguous in the direct set. Seed 2517079, Bardur vs Oumaji, unswapped, shows three eliminations on turn 21 and four on turn 34. Against Greedy, V2 recruited nine Knights, six contributed and one was lost before contributing. They eliminated 17 units worth 49 stars in total, less than their 72-star recruitment bill. Knight research should remain selective.

## Development sequence

Each stage played 256 games against matched Greedy, starting at 1610001. E5 activates the last component and E6 repeats the complete configuration as a consistency check.

| Configuration | Wins | Giants | Swordsmen | Knights |
|---|---:|---:|---:|---:|
| E0 frozen | 235 | 500 | 4 | 0 |
| E1 observe only | 235 | 500 | 4 | 0 |
| E2 recruitment | 234 | 501 | 3 | 0 |
| E3 investment planning | 235 | 493 | 48 | 0 |
| E4 Knight decisions | 235 | 493 | 48 | 6 |
| E5 autonomous saving | 234 | 485 | 44 | 6 |
| E6 complete repeat | 234 | 485 | 44 | 6 |

For the observation-only comparison, 256 development games and 512 separate forecast games matched the frozen policy on outcomes, scores, action counts, decision counts, research, recruitment, Giant turns and recorded matchup sequences after matching actual seats. The ledger omits some movement commands. Full command replay is checked separately in deterministic tests.

### Pressure predictions

The evaluator fits smoothed frequencies on the development games and tests on seed base 1710001. It compares current end-of-turn counts with counts augmented by distinct turns of evidence from peak observations. These are proxies for the information content of history. They are separate from the policy's integer confidence scores. Lower Brier score and lower ten-bin calibration error are better.

| Target | Samples | Brier, current → history | Calibration error, current → history |
|---|---:|---:|---:|
| Next mobile presence | 8,451 | .11465 → .10666 | .02098 → .01854 |
| Next ranged presence | 8,451 | .01972 → .01746 | .00203 → .00337 |
| Next infantry presence | 8,451 | .13194 → .12846 | .02125 → .01802 |
| Repeated Rider recruitment | 8,419 | .10742 → .10714 | .01574 → .01641 |
| Repeated ranged recruitment | 8,419 | .00439 → .00432 | .00209 → .00159 |
| Enemy returns near city | 20,191 | .13676 → .13326 | .00909 → .01349 |
| Change of dominant class | 6,200 | .12552 → .12535 | .01005 → .01708 |

History was most useful for anticipating visible units. The gains on actual recruitment and class transitions were small, and calibration worsened on several tasks. Expensive counters still require a relevant visible opportunity. Only offline evaluation used actual future recruitment.

## Goals, savings and safeguards

The normal Rust suite passed 319 tests with nine ignored. Three additional goal diagnostics passed. Six Python study tests and the CLI contract check passed. Tests include equal observations over twelve player turns despite altered roads under fog, full command replay, independent frontiers, directed play, overcoverage, progression, blocked and unaffordable routes, and complete advanced recruit turns.

* On 32 opening seeds per requested technology, all 96 directed Riding, Forestry and Mathematics purchases completed. There were no missed affordable turn endings.
* Directed complete-turn checks reached 110/110 eligible expansion, 4/4 attack and 938/938 defense targets. These cases require an already held or directly reachable target. The attack sample is very small.
* With one star of explicit saving per turn, 31/32 games recruited before the target and 30 of those also purchased it. One game ended before the purchase. With two stars per turn all 17 games that recruited early also bought the target. Unpaced explicit saving recruited nothing before the target.
* On seed 1633006, Hoodrick vs Yadakk, the autonomous plan set turn 13 as its deadline on turn 9. The protected floor progressed through 0, 2, 7 and 12. On turn 12 the policy spent two of 16 stars on a Warrior, leaving 14. On turn 13 it repriced and switched to a Farm, Construction and Windmill route. This demonstrates surplus recruitment and reconsideration, not guaranteed completion of a specific autonomous technology.

All 6,144 final match games completed. No illegal actions, missing pairs or unexplained mismatches were observed in the checked runs. Tests probe hidden-state invariance and replay determinism on sampled histories. They cannot prove all possible games safe.

## CPU and self-play

Timing used a release build on Apple silicon. Each pair ran on the same machine. Arrows run from frozen to V2. The decision benchmark alternates the first policy, warms up once, resets both seats per game and replays consecutive observations. It includes legal move generation, the fogged view, filtering, scoring and action conversion. It excludes dataset construction, the outer position copy and diagnostic serialization.

| Corpus | Decisions per policy | Mean CPU, µs | CPU change | Wall p95, µs |
|---|---:|---:|---:|---:|
| Fixed positions | 25,000 | 85.22 → 81.57 | -4.27% | 266.21 → 270.63 |
| Complete histories | 52,521 | 93.30 → 90.18 | -3.34% | 266.75 → 266.83 |

The fixed corpus covered 2,500 positions over 10 passes. The second corpus covered 7,503 positions from 12 complete control games over 7 passes. Counting fog windows with a summed-area table offset the added work from memory and investment scoring. P95 is elapsed latency. The 3% gate applies to mean decision CPU.

| Self-play workload | Paired blocks | Learner rows/s | Paired ratio | Games/hour | CPU s/1,000 rows | Mean peak RSS, MiB |
|---|---:|---:|---:|---:|---:|---:|
| 10 turns, 25% fixed | 10 | 76.97 → 76.70 | 99.64% | 3994 → 3973 | 25.16 → 25.24 | 161.6 → 163.0 |
| 10 turns, 100% fixed | 2 | 73.78 → 74.97 | 101.58% | 5919 → 6014 | 26.22 → 25.92 | 116.0 → 117.5 |
| 45 turns, 25% fixed | 2 | 94.84 → 94.42 | 99.56% | 797 → 794 | 20.67 → 20.76 | 817.7 → 819.9 |
| 45 turns, 100% fixed | 2 | 78.49 → 77.92 | 99.21% | 4788 → 4450 | 24.88 → 24.91 | 144.3 → 155.3 |

The primary 25% mixed, ten-turn workload retained **99.64%** of learner throughput. Its paired 95% interval was 98.88–100.40%. The gate was 97%. Each block ran eight games per binary in alternating order. Rates use end-to-end process wall time. The paired ratio is the geometric mean of within-block ratios. The remaining three workloads were short stress checks with only two blocks each. All 256 timed games completed. Saved tensor row counts agreed with learner metrics, and the score checks found no drift. In the all-fixed long games V2 produced fewer games per hour and used more peak memory. The learner rows per second stayed above the target.

## Recommendation

Keep v2 available as the single opt-in Strategist. The evidence supports improved counters with comparable playing strength and expansion. The throughput gate was tested on the ten-turn mixed workload. The two longer mixed blocks are exploratory and do not establish a 45-turn throughput pass. The head-to-head results do not show an overall win-rate improvement. No curriculum or network change follows from this study.

The [machine-readable measurements](strategist-v2-metrics.json) include Git tree identifiers, executable and learner hashes, per-matchup scores, calibration, timing and recruited-only Knight outcomes. The frozen policy comes from commit `bd80f1a8`. Both builds include the shared Persist fix at `7df4df42`. The qualification results above apply to the production policy at `d48dc460`.

PR review through `c7e6a891` tightened Knight recruitment under consecutive attacks, transport kills, stale orders, ability spending, embassy handling and arena reporting. A separate 256-game check against the frozen incumbent (16 seeds per matchup starting at 1,610,001, both seats) finished with 127 wins, 129 losses and no draws. This smaller check does not repeat the strength or throughput qualification.
