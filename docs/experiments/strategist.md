# Strategist

Strategist is an opt-in, deterministic, model-free opponent for Polyfish. The goal is to take and hold territory, turn city growth into income and Giants, and recruit for the local matchup at a CPU cost suitable for self-play. The study targeted fogged 1v1 Domination on Tiny Drylands. The fixed seat plays from its own observations and the intersection with live legal actions. It contributes replay moves while learner seats contribute the training rows.

Use `--fixed-opponent strategist` in arena or self-play. With no goal, Strategist plans autonomously. The optional `--fixed-goal '{"stance":"arm","orders":[["defend",12]]}'` applies a spending preference and a tile order. Orders can expand, attack or defend. A technology-only Save goal buys prerequisites as soon as they are affordable and releases the reserve when the plan finishes. For example, use `--fixed-goal '{"stance":"save","save_target":{"tech":"Mathematics"}}'` and optionally add `--fixed-save-per-turn 2` to allow recruitment with surplus stars. For changing targets, pass the current goal to `strategist_input::select_with_goal` on each decision.

In Rust, create one `Strategist::new()` per player per game. Use `choose` for autonomous play or `choose_with_goal` for a directed decision. Pass every decision, including forced moves, to maintain observation history.

## Historical v1 results

Matched Greedy used the same fogged input, live-action intersection, direct maximum and tie order. All main model-free comparisons used eight standard tribe pairings, symmetric Tiny Drylands, Domination, fog, both seats per map and a 45-turn cap. Seeds advance by 1,000 per matchup. The paired intervals resample complete map pairs within each matchup.

| Comparison | Sample | Result |
|---|---:|---|
| Initial policy vs matched Greedy | 512 games, seed base 1,010,001 | 426 wins (83.2%), paired 95% interval 79.9–86.5% |
| Initial policy vs movement-only baseline | Same 256 maps and seats | 299 wins (58.4%), paired 95% interval 54.3–62.3% |
| Movement-only baseline vs matched Greedy | Same 256 maps and seats | 349 wins and 2 draws (68.4% of points), paired 95% interval 64.4–72.3% |
| Autonomous research and growth update vs matched Greedy | 512 games per build, fresh seed base 1,210,001 | 416 → 476 wins and 253 → 905 Giants. Paired gain +11.7 percentage points (95% interval +8.8 to +14.6) |
| Local counter update vs matched Greedy | 512 games per build, fresh seed base 1,410,001 | 484 → 487 wins and 909 Giants from each build. Paired gain +0.59 points (95% interval −0.59 to +1.76) |

In the initial matched Greedy games, Strategist averaged 2.76 cities at turn ten versus 1.75 for the control. Median first village capture was turn 5 versus turn 7, with missed captures counted as turn 46. In the growth holdout, mean income rose from 8.52 to 10.80 stars per turn while mean units fell from 6.25 to 6.01. The local counter update cut Catapult recruits from 87/347 to 0/378 when at least two visible Riders accounted for at least half the enemies within four tiles of the recruiting city. Defender recruits rose from 0/347 to 145/378 in that situation. The counter results show a change in choices. The win-rate interval includes zero.

The first release timing measured 65.2 µs CPU per decision against 69.0 µs for matched Greedy over five passes of 2,501 positions. After the local counter update the corresponding figures were 65.7 and 66.7 µs. The initial 25%-fixed, ten-turn CPU study measured 106.89 versus 106.87 learner rows/s over five paired eight-game blocks. Its paired 95% interval was 99.67–100.27% of control throughput. The 45-turn and all-fixed checks used one block each. A small 16-game-per-arm learned check recorded 12 wins for Strategist, 15 for matched Greedy and 16 for movement only against the same one-iteration learner.

In the 32-map Imperius–Bardur goal test, each of Riding, Forestry and Mathematics reached 32/32 directed purchases by own turn 15. Autonomous play reached 21, 31 and 24 respectively. Mathematics was purchased in 32/32 games with strict saving or a two-star pace and in 31/32 at one star per turn. The two paced arms recruited before purchase or game end in 18 and 31 games respectively. Immediate expansion, attack and defense orders reached 104/104, 5/5 and 936/936 eligible targets by EndTurn. These fixtures measure short-range adherence and cover few attacks.

## Historical v2 results

This round added observation history, joint research and investment choices, and Knight tactics, with an autonomous reserve that can fund a planned purchase while allowing surplus spending. The frozen incumbent was the final v1 policy. The candidate was v2. Both policies used the corrected version-115 engine, which restores Persist after a kill advance. The preliminary run that exposed the engine bug is excluded.

| Comparison | Games | Wins / draws / losses | Seed base |
|---|---:|---:|---:|
| Candidate vs frozen incumbent | 4,096 | 2,055 / 0 / 2,041 | 2,510,001 |
| Frozen incumbent vs matched Greedy | 512 | 480 / 0 / 32 | 2,410,001 |
| Candidate vs matched Greedy | 512 | 479 / 0 / 33 | 2,410,001 |
| Frozen incumbent vs early learner | 512 | 503 / 0 / 9 | 2,710,001 |
| Candidate vs early learner | 512 | 502 / 0 / 10 | 2,710,001 |

The candidate won 50.17% head-to-head. Its paired 95% interval was 49.44–50.90%. The prespecified 97.5% interval was 49.34–51.03%, clearing the 48% lower bound at the first look. The result supports comparable strength. The earlier 95.1% against matched Greedy was on different maps. The 512-game learned checks used one compatible smoke-training iteration, CPU Gumbel, four simulations and two candidates. They provide limited evidence about mature learners.

| Development against matched Greedy | Frozen incumbent | Candidate |
|---|---:|---:|
| Mean cities at turn ten | 2.672 | 2.673 |
| Mean stars per turn at turn ten | 10.287 | 10.347 |
| Mean units at turn ten | 5.854 | 5.826 |
| Giants produced | 921 | 940 |
| Games capturing a neutral village | 456 | 456 |
| Catapult / Swordsman / Knight recruits | 767 / 8 / 0 | 663 / 80 / 9 |

The snapshots cover 494 incumbent and 495 candidate games. Direct games also showed similar expansion. Each reached three cities at turn ten in 1,683 of 4,043 observed games. Against Greedy, 62 of 67 completed-turn Smithery purchases led to a Forge or Swordsman, with 61 used by the end of the next own turn. Held-out pressure forecasts showed their largest gains when estimating which units would become visible next. Improvements were small for future recruitment and changes of dominant class, and calibration worsened for some targets.

| Recruited Knights in direct games | Frozen incumbent | Candidate |
|---|---:|---:|
| Recruited / made a useful action | 17 / 11 | 60 / 40 |
| Lost before making a useful action | 6 | 13 |
| Two-kill / three-or-more-kill turns | 2 / 3 | 10 / 16 |
| Unit kills / star cost eliminated | 16 / 53 | 104 / 614 |

The tracker now follows a recruited Knight when a capture changes its home city and closes a turn that ends the game. A rerun of 4,096 direct and 1,024 Greedy games with the correction added three kills worth 14 stars to candidate recruits, with identical match outcomes and multi-kill counts. The 26 candidate multi-kill turns came from 23 recruits across 22 games. Star cost eliminated is the price of defeated units and excludes research, so it is a limited measure of return. The nine Knights recruited in Greedy games cost 72 stars and eliminated units worth 49. An eight-orientation fixture produced eight three-kill turns for the candidate and zero for the incumbent. That fixture exercises one board layout.

The goal diagnostics reached all 96 requested technology purchases and 110/110 expansion, 4/4 attack and 938/938 defense targets in directly reachable or already held positions. The 6,144 qualification matches finished without observed illegal moves or missing pairs. The production-policy qualification used commit `d48dc460` against the frozen policy from `bd80f1a8`. A separate post-review check through `c7e6a891` finished 127–129 over 256 games against that incumbent. This check measured head-to-head results on a smaller sample.

| CPU benchmark | Decisions per policy | Mean CPU, frozen → candidate | Elapsed p95, frozen → candidate |
|---|---:|---:|---:|
| 2,500 fixed positions, ten passes | 25,000 | 85.22 → 81.57 µs | 266.21 → 270.63 µs |
| 7,503 positions from 12 complete games, seven passes | 52,521 | 93.30 → 90.18 µs | 266.75 → 266.83 µs |

| Self-play workload | Paired eight-game blocks | Learner rows/s, frozen → candidate | Candidate throughput ratio |
|---|---:|---:|---:|
| 10 turns, 25% fixed | 10 | 76.97 → 76.70 | 99.64% |
| 10 turns, 100% fixed | 2 | 73.78 → 74.97 | 101.58% |
| 45 turns, 25% fixed | 2 | 94.84 → 94.42 | 99.56% |
| 45 turns, 100% fixed | 2 | 78.49 → 77.92 | 99.21% |

The archived decision benchmark could reset policy memory midgame when a ruin reward changed the random seed. The current benchmark tracks each game with a stable identifier. The timings above predate that correction.

The release timings were measured on Apple silicon. Decision CPU includes observation and legality work. Self-play rates include process startup and data writes. The paired 95% interval for ten-turn, 25%-fixed throughput was 98.88–100.40%, clearing the 97% gate. The other workloads used two blocks each and leave long-run throughput uncertain. At 45 turns and 100% fixed, games per hour fell from 4,788 to 4,450 and mean peak RSS rose from 144.3 to 155.3 MiB. All 256 timed games completed, with learner tensor row counts matching the metrics.

The experiments support keeping Strategist opt-in as an opponent. They measured decisions, match play and learner throughput. An equal-budget training comparison is still needed to measure learning gains. The [machine-readable results](strategist-metrics.json) include the detailed metrics, identifiers and hashes.

## Post-review checks

Earlier technology diagnostics shared an agent between seats, resetting its history on player changes. With a separate agent per seat on seeds 801–832, Strategist bought all 96 requested technologies by turn 15. Autonomous purchases were 22/32 for Riding, 30/32 for Forestry and 21/32 for Mathematics. With a two-star saving pace it recruited before buying Mathematics in 17 games and bought it in all 32. With a one-star pace it recruited early in 31 games and bought Mathematics in 31, doing both in 30.

The Knight safety check now accounts for distinct open firing tiles after a one-step Dash and considers attackers beyond the four used for ordinary recruitment scoring. It checks attack orders in groups of up to eight, carrying damage forward. Longer Dash routes remain estimates.

The interface cleanup and subsequent Knight fixes through `552aa069` were checked on 256 games against matched Greedy across eight pairings, 16 seeds per pairing starting at 1,880,001 and both seats. All 76,465 committed actions, including 9,833 EndTurns, and every gameplay outcome matched the pre-cleanup build. Strategist won 240 games. This check measured replay equivalence.

## Reproduce the study

Run from `polyfish-rs/`. The current model-free study command needs a new output directory and runs both seats.

```sh
cargo build --locked --release --features strategist-study --example strategist_study --example strategist_bench
python3 -B scripts/strategist_study.py strategist greedy strategist_runs/strategist-greedy --seed-start 2410001 --seeds 32
cargo test --locked --no-default-features --test strategist -- --ignored --nocapture
```

For the historical paired qualification and frozen benchmark, start from the archived qualification harness and apply the tracker correction before building. The archived instructions cover the initial study and the later paired model-free games, CPU benchmarking and throughput. The learned comparisons require the same compatible 142-channel checkpoint for both builds. Its SHA-256 and the seed bases are in the metrics file. [Initial study commands](https://github.com/HenBOMB/Polyfish/blob/9e4a09cbcdbd978e4852699303e9ee2a75ecd4c9/docs/experiments/strategist-results.md#reproduce-the-study) · [Paired study commands](https://github.com/HenBOMB/Polyfish/blob/b089d18980eafab11b75288b2023af2fd6bd5236/docs/experiments/strategist-v2.md#reproduce-the-evaluation) · [Qualification harness](https://github.com/HenBOMB/Polyfish/commit/b089d18980eafab11b75288b2023af2fd6bd5236) · [Tracker correction](https://github.com/HenBOMB/Polyfish/commit/4b1f61d5f0c0de21540e63f78dcb04f27c82e958)

Use full-turn traces to examine tactical changes. The historical Bardur vs Oumaji game at seed 2,517,079 includes a three-kill Knight turn on turn 21 and a four-kill Knight turn on turn 34.
