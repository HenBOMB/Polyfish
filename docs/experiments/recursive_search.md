# Recursive attack search in live games

31 December 2026 · Research worktree based on `61f52cff` · [Training and prior replay tests](recursive_hour.md)

**Decision.** Keep Rust simulation for this workload. Looking ahead improved the first attack chosen by the frozen `long1` predictor, especially when several units could attack. The full model and Rust produced very similar game scores, and the full model took about 13 times as long for the same number of games. The combat component alone came closest to Rust's attack choices. This was an inference experiment. No weights, production policy, or strategic predictor changed.

![First attack quality by search depth and paired game scores](../../polyfish-rs/diagnostics/recursive_physics/search/98121000_480/search.png)

## How much did deeper search help?

We recorded complete games where Strategist played both seats. The comparisons below all use the same positions and candidate plans. A first attack counts as best if any prefix starting with it attains the best discounted score in the Rust search up to depth five, including ties. This tests the decision that actually gets executed. It does not require the entire predicted plan to match, nor does it measure reconstruction accuracy.

Of 10,856 choices in 6,724 turns, 392 had a candidate sequence with five legal attacks on the observed board. On those 392 positions the percentage choosing a best first attack was

| Maximum attacks considered | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Full latent readout | 47.7% | 59.2% | 69.1% | 73.7% | **81.1%** |
| Learned combat component | 48.2% | 60.5% | 72.2% | 82.1% | **94.6%** |
| Rust on the observation | 49.7% | 62.0% | 75.0% | 86.5% | 100% by definition |

The full model chose a best first attack on 318 of those 392 positions at depth five. It picked the exact same first action as Rust on 78.3%, rising to 81.1% with ties. Only 143 of the 392 positions had a five-attack plan selected by Rust. Within that narrower subset, 79.0% of the full model's first attacks and 94.4% of the combat model's were best. These descriptive rates depend on the sampled positions and scoring rule.

**Independent check against actual moves.** After predictions were locked, we replayed every candidate on a separate copy of the real game. This preserves discoveries and opponent information hidden from the searches. On the 392 positions, the depth-five first choices retained a best real continuation 80.9% of the time for the full model, 93.9% for the combat component and 96.2% for Rust on the observation. Moving from four to five changed 52 of the full model's choices. The best replayed continuation improved in 39 and worsened in 13.

Across all 10,856 positions, the full model improved from 87.8% at depth one to 92.9% at depth five by the observed Rust criterion. The combat component improved from 89.2% to 97.5%. On complete baseline turns containing at least one such decision, all eligible decisions were best on 84.0% and 89.8% of turns for the full model at depths one and five respectively. The combat component went from 86.0% to 96.4%. These turn metrics follow the baseline trajectory. The live games below let choices change the trajectory.

The longest legal plan at each position contained one attack in 2,467 cases, two in 5,228, three in 2,006, four in 763, and five in 392. The full model's own selected prefix averaged 1.66 attacks. Its planned suffix could not be completed in 17 real replays. In 3.95% of choices the plan extended past a fog reveal. Replanning after each executed action avoids committing those speculative suffixes.

## Game results

We used 480 fresh 11×11 Drylands maps (98,121,000 through 98,121,479), the collector's 12 rotating tribe pairs, fog enabled, and both seats against Strategist. Each comparison played 960 games. Domination ends by elimination or score at the 30-turn limit. Draws count half. Both baseline seat runs reproduced the same game on each map. A separate 12-map development run is excluded.

| Controller when multiple attacks are available | W–D–L | Score | Games with changed actions | Seconds for 960 games |
|---|---:|---:|---:|---:|
| Strategist | 480–0–480 | 50.00% | 0 | Audits included |
| Rust, one attack | 491–0–469 | 51.15% | 672 | 4.38 |
| Rust, up to five | 494–0–466 | 51.46% | 713 | 4.63 |
| Full model, one attack | 483–1–476 | 50.36% | 763 | 26.86 |
| Full model, up to five | 495–0–465 | 51.56% | 775 | 60.33 |
| Combat component, one attack | 495–0–465 | 51.56% | 698 | 6.91 |
| Combat component, up to five | 490–0–470 | 51.04% | 736 | 7.60 |

The full model at depth five gained **0.10 percentage points** over Rust at depth five (95% paired interval −1.25 to +1.36). It gained **1.20 points** over its own one-attack version (−0.10 to +2.55). Neither comparison establishes a win-rate advantage. Compared with unchanged Strategist it scored 1.56 points higher (+0.10 to +3.12). These intervals use 10,000 bootstrap resamples of whole maps, keeping both seats together. They are exploratory and unadjusted for multiple comparisons.

The timing includes live play, observation encoding, communication, and inference, excluding checkpoint loading and saving the result file. The Rust arena used eight workers. Learned variants added a Python CPU process using four PyTorch threads and batches of up to 32 roots. On identical baseline positions, measured search work per decision averaged 5.08 ms for the full model, 0.23 ms for combat only and 0.26 ms for Rust. These are summed Rust worker times or batched Python times divided by positions, excluding interprocess traffic. The timings describe these implementations, with different batching and hardware utilization. The combat-only speed in the search loop did not translate into a faster end-to-end arena.

## What was searched

- Strategist chose when to attack and made all other decisions. If its choice was an attack and there were alternatives, the search considered its choice first and up to 11 other legal attacks, in stable order. Both live players operated under fog of war.
- At most 12 candidate orders used distinct attackers and only moves already legal at the root. Orders rotate the opening attack and vary the remaining order and target priority. Search evaluates every valid prefix up to five attacks. It cannot propose newly opened attacks, set up attacks by moving, make economic plans, or simulate opponent replies.
- The common score values a surviving unit at one point plus its remaining health fraction, rounded to the nearest twentieth. Each attack scores the net friendly material change minus enemy material change on its two tiles. Future changes are discounted by 0.9 per attack. This deliberately simple score omits unit price, city threats, and positional value. Ties take the first listed prefix. The complete game result is the independent strength measure.
- Rust simulates validated actions on a fog-filtered copy. The full predictor starts from the same observation and advances the whole forecast, including its recurrent tensors and unit memory. Its scores and follow-up checks read owner and health from the direct latent decoder. The combat-only control uses the checkpoint's learned local updates on structured records alone. It bypasses the recurrent encoder and decoder. Predicted branches stop if the source is no longer friendly or the target is no longer hostile. No engine successor or future legal list goes to either learned search.
- Only the first move is executed from the current real legal list. Every subsequent decision starts from a fresh observation. The approach measures attack ordering inside a fixed controller. It does not establish a general replacement for game-tree search.

## Reproduction and checks

Use the research worktree's `polyfish-rs` directory and its PyTorch environment. The local release build used the repository's `world-pilot,metal-eval` features and PyTorch libtorch. The run used PyTorch 2.12.1 with the local tch version check bypassed. All learned inference in this test ran on CPU.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python recursive_search.py --base 98121000 --n 480
python recursive_search_report.py 98121000_480
python recursive_search_depth.py 98121000_480
python recursive_search_figure.py 98121000_480
```

The [Rust arena](../../polyfish-rs/src/bin/world_pilot/graph_pilot/attack_arena.rs) records every action from turn start through handoff or game end. The [Python planner](../../polyfish-rs/recursive_search.py) uses the frozen [predictor](../../polyfish-rs/diagnostics/recursive_physics/hour/release/predictor.pt). The [report](../../polyfish-rs/recursive_search_report.py) checks seed disjointness, seat pairing, complete action histories, chosen move indices, first-choice reproduction and agreement between Rust and Python prefix scoring. The separate [depth sweep](../../polyfish-rs/recursive_search_depth.py) reproduced all 10,856 baseline decisions, scores, audits, one- and five-step controls and complete histories before computing intermediate horizons.

[Summary and paired intervals](recursive_results/search/98121000_480/summary.json) · [Depth results](../../polyfish-rs/diagnostics/recursive_physics/search/98121000_480/horizons/metrics.json) · [Local raw logs](../../polyfish-rs/diagnostics/recursive_physics/search/98121000_480/)

The no-default-features Rust library, integration and self-play suite passed. The world pilot release tests passed 50 with 10 ignored. The Python suite ran 223 with one skip.
