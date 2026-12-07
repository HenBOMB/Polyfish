# Strategist v1

**7 December 2026 · based on main at `7a9746f6` · experimental opponent**

Use `--fixed-opponent strategist` in an isolated arena or self-play study. Greedy, the training defaults, the ladder and the neural policy targets keep their existing behavior. The new opponent produces no training rows of its own. Remove the study flags to return to the normal path.

## Territory and counter choices

Autonomous research is deterministic. Visible resources, ownership, improvements, population deficits and the cost of the prerequisites determine which growth routes qualify. One controlled test changes an empty field to a forest, then changes its owner. Only the owned forest makes Hunting worthwhile as the first step toward Forestry. The planner can also investigate mountains before it knows whether they contain metal. A research purchase alone does not establish why the policy made it.

[Recruitment](../../polyfish-rs/src/ai/strategist/recruitment.rs) now counts visible opponents within four tiles of each city. When at least two fast melee units make up half or more of the group, the score puts more weight on surviving two hits and retaliating. [Research](../../polyfish-rs/src/ai/strategist/growth.rs) compares the same scores against units already available. The policy can choose Strategy for Defenders while still valuing Mathematics for a Sawmill. It considers Archery when slow, durable enemies are nearby, adjacent friendly units can cover an Archer, there is no nearby fast melee threat, and the city can train one with available funds after research.

These are local estimates. The policy does not remember unseen armies or simulate the next enemy turn. A single Rider or a group seen only far from the recruiting city can still coincide with a Catapult purchase. Explicit saving and orders continue to use the same optional goal input.

### Verification against matched Greedy

On the original 512 games, Catapult choices near Rider groups fell from 81/337 to 0/366 and both builds won 476 games. A separate check used fresh maps starting at seed 1,410,001 with the same eight pairings, both seats, fog and 45-turn limit described below. All 512 games completed for each build.

| Fresh games | Before | After |
|---|---:|---:|
| Wins | 484/512 | 487/512 |
| Giants produced | 909 | 909 |
| Catapults near Rider groups | 87/347 | 0/378 |
| Defenders near Rider groups | 0/347 | 145/378 |
| Catapults with any Rider within three tiles | 149/831 | 84/849 |
| Paid Archery purchases | 0 | 182 |
| Paid Strategy purchases | 0 | 67 |

A Rider group means at least two visible Riders making up at least half the enemies within four tiles of the recruiting city. The denominator is all recruits in those circumstances. The updated build also chose 231 Warriors and two Swordsmen in that group. Across the entire visible map, even far from the recruiting city, Rider groups coincided with 158 Catapults in 993 recruitments. The paired win-rate difference was +0.59 percentage points (95% interval −0.59 to +1.76, 10,000 paired map resamples within matchups). The evidence supports a shift in behavior. A strength gain remains uncertain.

The [study summary](../../polyfish-rs/scripts/strategist_study.py) measures the first matching action after each purchase in completed own turns, excluding unfinished final turns. Intervening actions are allowed. It does not award credit for a starting or free technology. Losing a city or ending a game can cut a plan short.

| Purchase → action | By end of next own turn | Ever observed |
|---|---:|---:|
| Forestry → Lumber Hut | 403/471 | 453/471 |
| Farming → Farm | 206/261 | 256/261 |
| Mining → Mine | 81/88 | 85/88 |
| Mathematics → Sawmill | 306/390 | 361/390 |
| Archery → Archer | 167/182 | 170/182 |
| Strategy → Defender | 51/67 | 52/67 |

The release benchmark measured 65.7 µs of CPU time per complete decision for Strategist and 66.7 µs for matched Greedy on 2,501 fixed positions repeated five times. This does not measure training throughput. The local archive `strategist_runs/matchup-audit.zip` contains game records, summaries, paired analysis and timing. The comparisons below predate the counter update.

## Autonomous research and giant production

Without an input goal, [Strategist](../../polyfish-rs/src/ai/strategist/growth.rs) now uses visible resources and adjacency bonuses to price city upgrades and the next super unit. It compares short research paths, checks whether the required improvements fit within current stars plus two turns of income, and protects recruitment when troops are scarce. It considers Climbing when several mountains could help a city and checks the local value of counter units. This earlier build did not target Archery. Existing explicit orders and strict technology saving still take precedence while active.

The [study](../../polyfish-rs/examples/strategist_study.rs) counts committed research commands and verifies a Giant at the reward city after a SuperUnit choice. Starting technologies, free discoveries, captured cities and changes of ownership receive no purchase credit. All eight matchups use standard tribes whose super unit is a Giant. The matched Greedy opponent uses the same fogged input, filtering and tie-breaking as Strategist.

### Paired results

We compared both builds against matched Greedy on the same fresh 256 maps in both seats (512 games per build). The maps were symmetric Tiny Drylands with fog, Domination and a 45-turn cap. The eight tribe pairings used 32 seeds each, beginning at 1,210,001 plus 1,000 times the pair index. All games completed. The final opponent column is Greedy in the updated games.

| Metric | Previous Strategist | Updated Strategist | Matched Greedy |
|---|---:|---:|---:|
| Wins | 416 (81.3%) | 476 (93.0%) | 36 (7.0%) |
| Giants produced | 253 | 905 | 157 |
| Games producing a Giant | 152 | 387 | 99 |
| Games producing a Giant in the first ten turns | 30 | 126 | 32 |
| Paid technologies besides Riding | 730 | 2,406 | 2,808 |
| Riding | 401 | 322 | 406 |
| Hunting | 0 | 414 | 384 |
| Forestry | 77 | 469 | 373 |
| Mathematics | 0 | 408 | 41 |
| Construction | 0 | 182 | 2 |
| Mean cities after ten turns | 2.75 | 2.77 | 1.70 |
| Mean units after ten turns | 6.25 | 6.01 | 3.78 |
| Mean income after ten turns | 8.52 | 10.80 | 5.64 |

The paired win-rate gain was 11.7 percentage points (95% interval 8.8–14.6). Each of 10,000 bootstrap draws resampled complete map pairs within each matchup using seed 708. All eight pairings improved. Turn-ten snapshots cover 495 previous and 503 updated games that reached that point. Mean unit count dipped slightly as research expanded. The updated policy recruited 1,027 Catapults and 1,420 Riders, versus 1 and 2,815 previously. These changes were evaluated together. The results do not isolate the effect of individual technologies or establish learner improvement.

The original 512-game comparison starting at 1,010,001 improved from 426 to 483 wins (83.2% to 94.3%). We used a separate tuning set starting at 1,110,001, with 16 seeds per matchup. On that set stronger early recruitment raised turn-ten unit count from 5.46 to 5.73 versus the first draft while retaining 240 wins in 256 games. On the fixed 2,501-position corpus, the final build used 69.2 µs CPU per decision versus 70.5 for matched Greedy. The previous release averaged 66.1 µs in a separate run. This local measurement excludes training and move execution.

```sh
python3 scripts/strategist_study.py full control strategist_runs/updated-holdout --seed-start 1210001
```

The local evidence archive `strategist_runs/autonomous-growth.zip` contains complete game records, summary files and timing. The folders `heldold` and `heldnew` contain the fresh comparison. The folders `old` and `repeatnew` cover the original comparison. The earlier evaluation and throughput tables lower on this page describe the previous build.

## How it plays

- The [input adapter](../../polyfish-rs/src/ai/strategist_input.rs) intersects actions generated under fog with the live decision's non-resign actions. The policy sees the observation and common commands in a stable semantic order. Ambiguous identities fail the study. It makes a direct choice without sampling.
- [Movement](../../polyfish-rs/src/ai/strategist/analysis.rs) distinguishes friendly city centers from open villages. It assigns units to distinct targets using up to four distance fields over known passable terrain, considers newly visible tiles, reinforces exposed cities and frees safe recruitment tiles. The fields approximate travel time. Legal movement still comes from the engine.
- [Economy](../../polyfish-rs/src/ai/strategist/economy.rs) uses remaining level progress, checks up to four growth inputs and six pairs per city, and can save stars for next turn. It may buy useful research before a capture raises its cost. It recomputes priorities after each action.
- [Recruitment](../../polyfish-rs/src/ai/strategist/recruitment.rs) compares affordable units against up to four nearby visible enemies per city. It estimates reach, damage, survival and cost. In one paired fixture, changing just the enemy from an Archer to a Defender changes the recruit from a Rider to an Archer. This is evidence of responsiveness. The match study does not isolate the win-rate effect of counter selection.
- [Selection](../../polyfish-rs/src/ai/strategist/mod.rs) reuses per-agent buffers and the existing scorer for other actions. There are no rollouts, network calls, wall-clock cutoffs or cross-game caches. The [observation builder](../../polyfish-rs/src/research.rs) skips copying history that the fogged view immediately discarded.

## Optional goal input

There is one Strategist. Pass `Option<&MacroGoal>` to `Strategist::choose_with_goal` or the live adapter `strategist_input::select_with_goal`. The existing `choose` and `select` calls pass `None`. A supplied goal applies to the current decision, so pass it again on each move until the order changes or ends. Comparison baselines ignore the optional input.

```rust
let mut agent = FixedOpponent::Strategist.agent();
let goal = MacroGoal {
    orders: vec![(OrderKind::Defend, capital)],
    stance: Stance::Arm,
    ..Default::default()
};
let selected = strategist_input::select_with_goal(&mut agent, &decision, Some(&goal))?;
```

- Orders identify map tile indices. Expand approaches and captures a village or ruin, Attack concentrates on a hostile target, and Defend occupies and holds a friendly city. The caller can provide several orders. Uncommitted units continue ordinary play. A preparation target can draw spare units toward an enemy city.
- Orders take priority over ordinary spending preferences. By default a technology-only Save goal takes precedence over paid orders. Grow favors city development, Arm favors recruiting and upgrades, and Unlock favors research. These preferences fall back to ordinary play when the relevant action is unavailable. Save blocks unrelated spending below a named reserve and permits purchases advancing that plan. Without a named purchase it banks all stars, subject to explicit defense. Mandatory choices still resolve.
- The same fog and legal-action checks apply. An unseen coordinate can guide exploration. A visibly stale or out-of-bounds order is skipped. The remaining orders and spending stance still apply. The default stance on a supplied goal is Grow. Omit the goal entirely for autonomous play.
- For a constant goal throughout an arena or self-play study, append `--fixed-opponent strategist --fixed-goal '{"stance":"arm","orders":[["defend",12]]}'`. The CLI uses the same tile indices on every map. For changing goals or map-dependent targets, supply them at the Rust call site. The CLI records the supplied goal alongside the opponent. No learner goal is inferred or injected.

### Saving for a specific technology

Use `MacroGoal::save_for_technology(TechnologyType::Mathematics)` in Rust or pass the following options to arena or self-play.

```sh
--fixed-opponent strategist --fixed-goal '{"stance":"save","save_target":{"tech":"Mathematics"}}'
```

The input accepts a case-insensitive technology name or a numeric ID. No price or building is needed. Strategist follows the shortest accessible research chain for its tribe. It buys the next step as soon as legal, before a capture can raise its price. It banks stars between purchases and continues free actions. This strict budget can delay recruitment even under a defense order. Once the tribe owns the target or cannot reach it, normal spending resumes. Separate tile orders still apply. An explicit structure in the target retains the original combined technology and construction plan.

The [technology diagnostic](../../polyfish-rs/tests/strategist/tech_saving.rs) compares Imperius against autonomous Bardur on 32 Tiny Drylands maps with fog (seeds 801–832). Each map has one autonomous game and three separate directed games. Each goal runs from the opening through purchase or the fifteenth own turn. Turns below count the opening as turn 1.

| Target | Autonomous purchases by turn 15 | Directed purchases by turn 15 | Median directed purchase turn |
|---|---:|---:|---:|
| Riding | 21/32 | 32/32 | 1 |
| Forestry | 31/32 | 32/32 | 4 |
| Mathematics | 24/32 | 32/32 | 6 |

While the goal was pending, no directed run ended a turn with enough stars for its next research purchase. All 96 purchases were research commands. No target was obtained free. The earlier manually priced reserve also reached all 96 targets but kept withholding stars after purchase. The new input releases the reserve automatically. These results measure adherence for this opening and matchup. They do not establish a win-rate benefit.

Before the autonomous update, the technology change averaged 66.5 µs CPU per decision with Mathematics and 66.1 µs without a goal in separate local runs. All 512 autonomous results still matched. In a paired self-play smoke run (seed 822007), the saved Bardur replay showed Forestry on its second turn and Mathematics on its fifth, followed by spending on units and development.

```sh
cargo test --locked --no-default-features --test strategist report_technology_saving -- --ignored --nocapture
target/release/examples/strategist_bench --positions 2500 --repeats 5 --max-turns 45 --seeds 48 --goal '{"stance":"save","save_target":{"tech":"Mathematics"}}'
```

### Recruiting while saving

The default named technology goal protects every star. To bank a chosen amount per own turn and allow useful recruits above that balance, add a pace in arena or self-play.

```sh
--fixed-opponent strategist --fixed-goal '{"stance":"save","save_target":{"tech":"Mathematics"}}' --fixed-save-per-turn 8
```

The budget grows once per own turn, limited by available stars. Research and prerequisites debit the reserve at their current prices. Strategist buys the next required technology as soon as it is legal. A controlled six-city test with ten new stars per turn and a 22-star target recruits a two-star Warrior on each of the first two turns, protects 8 and then 16 stars, and buys the target on turn three. A pace above income can still leave no room for recruits.

For dynamic goals create a fresh `TechnologyBudget` per game and player, call `goal_for_decision` for each decision and debit successful research via `record_research`. Reset the budget on cancellation. A caller that already manages its own savings may instead provide `reserve_stars` as an absolute floor on the technology goal. The two inputs are mutually exclusive in studies.

For Mathematics on the 32 opening maps above, the following results use actual research purchases through turn 15. The median counts only games with a purchase.

| Savings policy | Games with recruits before purchase or game end | Purchased | Median purchase turn |
|---|---:|---:|---:|
| Strict | 0/32 | 32/32 | 6 |
| Bank two per turn | 18/32 | 32/32 | 6 |
| Bank one per turn | 31/32 | 31/32 | 8 |

The one-star run on seed 831 ended before research completed. A separate paired self-play check at one star per turn (seed 827178) recorded a Bardur recruit on its first turn, Forestry on turn three and Mathematics on turn six. The replay and metrics contain the pace.

```sh
cargo test --locked --no-default-features --test strategist report_paced_saving -- --ignored --nocapture
```

### Goal checks

Before the autonomous update, the optional goal input reproduced all 18,897 commands from 64 autonomous games (seeds 601–664, up to 30 turns). All 512 paired games against matched Greedy also reproduced every recorded non-timing field.

The [whole-turn diagnostic](../../polyfish-rs/tests/strategist.rs) forks up to 50 player turns on each of 32 Imperius–Bardur maps (seeds 801–832). For each order type it selects the first eligible tile in stable command order, then compares the autonomous turn to the same turn with that order and Grow. At the end of the turn it checks for a friendly unit on the tile or ownership gained. Defend requires a friendly occupant. Turns on the same map are correlated.

| Situation at turn start | Autonomous | Directed |
|---|---:|---:|
| Neutral village reachable in one step | 98/104 | 104/104 |
| Friendly city occupied by a unit that could leave | 680/936 | 936/936 |
| Enemy city reachable in one step | 2/5 | 5/5 |

These checks cover immediate opportunities. Five attack cases are insufficient to estimate attack reliability. A separate regression checks capture on the next turn after an uncontested approach. Contested, long-range orders and learning gains remain unmeasured.

Before the autonomous update, the release build averaged 65.6 µs of CPU per decision without a goal and 65.8 µs with the sample goal below. Policy-only elapsed means were 9.5 and 11.2 µs. These are separate local runs. The small end-to-end difference is within ordinary timing variation, and static tile orders do not stay valid on every position.

```sh
cargo test --locked --no-default-features --test strategist report_goal_adherence -- --ignored --nocapture
target/release/examples/strategist_bench --positions 2500 --repeats 5 --max-turns 45 --seeds 48
target/release/examples/strategist_bench --positions 2500 --repeats 5 --max-turns 45 --seeds 48 --goal '{"stance":"arm","orders":[["expand",13],["attack",109],["defend",24]]}'
```

## Previous paired evaluation

All 1,536 games finished. Each comparison used the same 256 previously unused symmetric Tiny Drylands maps with fog and Domination, both seats per seed, and a 45-turn cap. Tribes stayed with seats. The [runner](../../polyfish-rs/scripts/strategist_study.py) assigns 32 consecutive seeds to each of eight tribe pairs, starting at 1,010,001 plus 1,000 times the pair index. Intervals resample whole seed pairs within each matchup 10,000 times. Draws earn half a point. Eliminations are listed from the first policy's perspective.

| Match | W / D / L | Points | Paired 95% interval | Eliminations for / against |
|---|---:|---:|---:|---:|
| Strategist vs matched Greedy | 426 / 0 / 86 | 83.2% | 79.9–86.5% | 417 / 25 |
| Strategist vs movement only | 299 / 0 / 213 | 58.4% | 54.3–62.3% | 278 / 76 |
| Movement only vs matched Greedy | 349 / 2 / 161 | 68.4% | 64.4–72.3% | 270 / 87 |

The matched control uses the existing Greedy scores with the same observation, eligibility filter, direct maximum and tie order as Strategist. Legacy Greedy uses a different view and probability selection. It agreed with the control on 1,930 of 2,501 fixed positions and chose one action outside the common input. An exploratory legacy arena run dropped one of four games. The table measures the matched comparison. No dropped game was removed from the reported study.

Strategist beat the control in all eight pairings, ranging from 70.3% to 92.2%. Against movement only it scored 42.2% in the Imperius mirror and 42.2% in Luxidoor vs Quetzali. The corresponding overall 97.5% intervals were 79.5–86.9% against the control and 53.7–63.1% against movement only.

| After ten turns | Strategist | Matched Greedy |
|---|---:|---:|
| Cities | 2.76 | 1.75 |
| Units | 6.27 | 3.97 |
| Stars per turn | 8.55 | 5.87 |
| Upgrade levels held above level one | 3.04 | 2.06 |
| Games with at least three cities | 280 | 85 |

The snapshot covers 496 games. Strategist won all 16 games that ended earlier. Of all 512 games, Strategist captured a neutral village in 464 and the control in 328. Median first capture was turn 5 versus turn 7, counting missed events as turn 46. Median first city reward was turn 2 for both. Strategist collected 2,791 city rewards over all games versus 1,745. Levels held include captured cities. Warriors and Riders still made up 7,368 of 7,579 Strategist recruits.

A control mirror split 16–16. Repeating 32 games with one worker instead of four matched every non-timing field. During development a city-center lookup missed spawn tiles excluded from territory lists. An explicit center mapping and a regression test cover that case. An earlier combined build scored 421/512 and 344/512 on a different seed manifest. After correcting a bare-mountain research assumption and distinguishing mobile responses to ranged units, we used fresh seeds for the table above.

## Previous CPU cost

Release build on this Mac, single process, five repetitions of 2,501 identical pre-action positions from complete control turns. Order rotates. Timing includes live move generation, observation, filtering, scoring and conversion to a command. It excludes the corpus copy and move execution.

| Policy | Mean CPU per choice | Median elapsed | p95 elapsed | p95 from turn 20 |
|---|---:|---:|---:|---:|
| Legacy Greedy | 102.9 µs | 59.7 µs | 367.5 µs | 619.8 µs |
| Matched Greedy | 69.0 µs | 29.3 µs | 283.8 µs | 520.5 µs |
| Movement only | 69.4 µs | 29.3 µs | 284.5 µs | 525.7 µs |
| Strategist | 65.2 µs | 33.8 µs | 248.4 µs | 448.9 µs |

Strategist used 5.5% less mean CPU than the matched control. Its median latency rose by 4.5 µs while its p95 fell by 35.4 µs. Legacy Greedy copies history as part of its search view, so the comparison with the matched control better isolates policy cost.

## Previous self-play throughput

The [paired CPU runner](../../polyfish-rs/scripts/strategist_throughput.py) alternates opponent order across five blocks. Each arm played eight games per block on Imperius vs Bardur at the ten-turn curriculum cap. Two games per block used the fixed opponent, with the learner on opposite seats. The other six used learner self-play. The frozen learner used Candle on CPU, two actors, one evaluation server, four Gumbel simulations and top-k two. Wall time includes startup and saving data. CPU time is child process user plus system time.

| Five isolated blocks, 40 games per arm | Matched Greedy | Strategist | Strategist / control, paired 95% interval |
|---|---:|---:|---:|
| Learner rows written | 2,882 | 2,892 | |
| Learner rows/s | 106.87 | 106.89 | 99.67–100.27% |
| CPU seconds per 1,000 rows | 17.709 | 17.715 | 99.88–100.19% |
| Valid games/hour | 5,340 | 5,322 | 99.15–100.19% |
| CPU seconds per game | 1.276 | 1.281 | 99.95–100.82% |
| Moves/game | 112.18 | 112.73 | |

Intervals use all 3,125 ordered resamples of the five paired blocks. The block seeds were 821001 through 821401 in steps of 100. The earlier five blocks starting at 820001 overlapped with tests and gave 78.16 versus 78.73 rows/s. They are recorded separately. The isolated short run met the [proposed thresholds](strategist-implementation-plan.md#proposed-release-criteria) on this machine.

In one eight-game block per arm at the 45-turn cap, the same 25% mix yielded 128.21 rows/s for the control and 129.50 for Strategist. CPU time was 14.43 and 14.19 seconds per 1,000 rows. Strategist's batch averaged 512 actions per game versus 652, and wrote 3,150 versus 3,484 rows. In a separate eight-game block per arm with 100% fixed opponents and a ten-turn cap, throughput was 102.10 and 103.51 rows/s. These single blocks are smoke checks. They do not establish steady-state production throughput.

Against a frozen one-iteration learner, Strategist won **12 of 16**, matched Greedy **15 of 16** and movement only **16 of 16**. Each arm used the same eight Imperius mirror seeds starting at 870001, both seats and a 20-turn cap. The learner used Gumbel at four simulations. All games completed. This small reversal warrants a larger evaluation against mature checkpoints before adoption. Keep the new policy opt-in.

The local evidence archive at `polyfish-rs/strategist_runs/strategist-v1-evidence.zip` contains the game ledgers, summaries, benchmark, neural arena records, timing logs and the original failure logs. It omits model weights and training shards. Every tensor in the 28 recorded post-fix self-play batches had the reported learner row count. All 224 games in those batches completed with no recorded score drift. These include repeat checks of the same seeds.

## Reproduce the study

Run from `polyfish-rs/`. Each script creates a new output directory and refuses to overwrite an existing one. The model-free evaluation and benchmark require no weights.

```sh
cargo build --locked --release --no-default-features --example strategist_study --example strategist_bench --bin arena --bin self_play
python3 scripts/strategist_study.py full control strategist_runs/against-control --seed-start 1010001
python3 scripts/strategist_study.py full movement strategist_runs/against-movement --seed-start 1010001
python3 scripts/strategist_study.py movement control strategist_runs/movement-baseline --seed-start 1010001
target/release/examples/strategist_bench --positions 2500 --repeats 5 --max-turns 45 --seeds 48
```

The study runner also accepts `expansion` and `economy` for development. All comparisons use both seats. The 2,000-action guard reports an incomplete game as a failure. A 500-action cutoff would have affected 98 of 512 games against the control.

For a neural opponent, supply a compatible main-branch model at `model.safetensors`. The local checkpoint used here came from one smoke-training iteration. Its SHA-256 was `114c705ad9fed09809323b5c2d13221c6773fc70f0cdb04e2dbd82bc3ea5db32`. The existing 169-channel checkpoints from the other worktree are incompatible with this revision's 142 channels.

```sh
target/release/arena --model1 model.safetensors --backend1 gumbel --mcts 4 --gumbel-k 2 --games 8 --max-turns 20 --workers 2 --seed 870001 --fixed-opponent strategist
target/release/self_play --num-games 8 --iteration 1 --search-backend gumbel --mcts-iters 4 --gumbel-k 2 --actors 2 --eval-servers 1 --fixed-opponent strategist --fixed-share 0.25 --study-seed 820001 --tribe1 Imperius --tribe2 Bardur --symmetric=true
python3 scripts/strategist_throughput.py model.safetensors strategist_runs/timing --seed 821001
python3 scripts/strategist_throughput.py model.safetensors strategist_runs/late --seed 830001 --iteration 31 --blocks 1
python3 scripts/strategist_throughput.py model.safetensors strategist_runs/stress --seed 840001 --share 1 --blocks 1
```

`--fixed-opponent` accepts `greedy` (matched control), `movement` and `strategist`. In self-play, the default fixed share is 100% when enabled. Assignment rounds down to whole mirror pairs. Unassigned pairs play learner against learner. Both players appear in replays. Fixed seats skip opening resampling, feature encoding and policy rows. Their non-forced positions still count in the mirror-label time axis. Output shards, metrics and best replays go under `strategist_runs/` outside the training loop's input glob. Checkpoint opponents, presets, anchor mixing and village traces cannot be combined with this mode.

The first mixed and all-fixed tests exposed two learner-side moves that the engine rejected under fog. Study-mode Gumbel now intersects its observed root moves with live commands before evaluating the root policy and revalidates reused tree children against the same set. The failing seed blocks 820101 and 840001 subsequently completed. This change is specific to Gumbel studies. Other learner backends retain their original root handling. An incomplete self-play batch fails before writing a training shard.

## Verification

- Rust library, integration and self-play suites, targeted policy and adapter tests, and the CI Clippy correctness check.
- Python discovery with the training environment, CLI contract check and isolated end-to-end training smoke including the ladder freeze and audit branch.
- Tests cover fog equivalence, live command intersection, repeatability across complete turns, mandatory rewards, city-center recruitment, water barriers, target reassignment, progress and savings, local counter choices, root masks, replay consistency and mirror-label indexing.

See the [implementation plan](strategist-implementation-plan.md) for promotion criteria and follow-up experiments. A stronger fixed opponent does not establish that training against it improves the resulting learner. An equal-budget training comparison and a representative production-hardware throughput run remain separate promotion checks.
