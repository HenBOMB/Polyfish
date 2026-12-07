# Strategist implementation plan

**Draft for Polyfish at `7a9746f6` · 7 December 2026**

Build a deterministic, model-free opponent that expands faster, grows cities sooner and fields units suited to the local situation. Keep Greedy available under its existing name and preserve its training behavior. The first release targets fogged 1v1 Domination on Tiny Drylands, the self-play workload. Other maps, simulator presets and a change to the default teacher are separate decisions.

**First decision point.** Test whether correcting the incentive to return home is enough. Build the measurement harness and this one rule first. Keep that version as the opponent every more elaborate version must justify beating. If it meets the strength and speed targets, it can enter an opt-in pilot while the remaining ideas compete against it.

## What we know

A preliminary experiment removed the 43-point village movement bonus on friendly city centers. In 128 games on seeds 101–132, playing both seats of Imperius vs Bardur and Oumaji vs Xin-Xi, the trial won 89 games, including 68 eliminations. After ten turns, in the 126 games with both snapshots, the trial averaged 2.39 cities, 6.54 units and 7.98 stars per turn. Greedy averaged 1.79, 4.31 and 6.71.

Treat this as a lead. The trial used a direct maximum while Greedy maximized softmax probabilities. The harness reranked unavailable moves in 25 games. Keeping only the 42 complete pairs without reranking gave 59 wins in 84 games, a sensitivity check subject to selection bias. Sixty games passed the normal arena's 500-action cutoff. The experiment measured neither release CPU cost nor training throughput. Reproduce it with matched selectors and legality before assigning the gain to a single rule.

A separate Greedy mirror sample covered 1,536 complete player turns on seeds 1–32, turns 0–11. Of 362 selected harvests awarded a completion bonus, 186 left that city at the same level immediately afterward. Warriors and Riders accounted for 716 of 724 recruits. The mix alone cannot tell us whether a better counter was affordable. Log available alternatives, local threats and subsequent outcomes.

| Finding in this checkout | Consequence for the design |
|---|---|
| [Map generation](../../polyfish-rs/src/mapgen.rs#L1576) uses `Village` for capitals too. [Step scoring](../../polyfish-rs/src/ai/scoring.rs#L555) branches on structure before ownership. | Classify the destination by owner first. A return home needs a defensive or other concrete reason. |
| [Growth scoring](../../polyfish-rs/src/ai/scoring.rs#L522) reads lifetime population. [The engine](../../polyfish-rs/src/actions/city.rs#L43) consumes progress at each level. | Use `level + 1 - progress` and verify the predicted reward against actual transitions. |
| [Greedy](../../polyfish-rs/src/ai/heuristic_mcts.rs#L133) drops EndTurn when alternatives exist. [Research](../../polyfish-rs/src/ai/scoring.rs#L674) scores at most 23 against 99.8 for a village capture. | Explicitly compare spending with saving. Order purchases before captures only when the purchase already makes sense. |
| [Recruitment](../../polyfish-rs/src/ai/scoring.rs#L289) uses an empire-wide threat flag and friendly composition. [Expansion](../../polyfish-rs/src/ai/scoring.rs#L934) searches for a nearby target per step. | Identify the job at each city and allocate distinct objectives to units. Reuse the work across candidates. |

## Proposed release criteria

These are engineering targets to freeze before tuning. No CPU baseline has been measured yet.

| Question | Proposed passing result |
|---|---|
| Is it correct? | Zero illegal commits, hidden-information failures, skipped mandatory rewards, unexplained replay differences, dropped games or unfinished pairs in the acceptance run. |
| Is it stronger? | At least 60% match points against the frozen Greedy scorer under the common eligibility rules on held-out maps, with the lower 95% confidence bound above 50%. Wins count 1, draws ½. Report eliminations separately from score decisions. |
| Is extra complexity earning its cost? | For the full version, require a positive head-to-head result against the movement-only version with the lower 95% bound above 50%. Otherwise ship the cheaper qualifying version. Check both against a frozen learned opponent for exploitation of Greedy-specific mistakes. |
| Is decision work cheap enough? | Target equal or lower mean CPU time on identical positions. Allow at most 1.10× Greedy mean and 1.25× p95 elapsed latency for the full decision path. Inspect late-game results separately. |
| Does it preserve throughput? | At the representative mixed workload, retain at least 97% of matched-control learner samples per second and stay within 5% of CPU seconds per 1,000 learner samples. Also require at least 95% of valid games/hour and at most 1.10× CPU seconds per valid game. Report moves per turn and memory alongside both. |

Use the simplest candidate passing all gates. If confidence intervals straddle a gate, mark the result inconclusive and run the predeclared extension on fresh seeds or timing blocks. Keep the incumbent while uncertainty remains. A tactical gain cannot compensate for a missed throughput gate.

## Decision architecture

Sol owns implementation in `polyfish-rs/src/ai/strategist/`. Start with `mod.rs`, an input adapter and tests. Add focused files for board analysis, movement, economy and recruitment as each change earns a place. Keep the shared [Gumbel scoring path](../../polyfish-rs/src/ai/gumbel_mcts.rs#L320) and existing Greedy untouched. Reuse pure facts such as costs, progress and combat previews. Keep ranking policy separate. Avoid copying the entire legacy scorer.

1. **Establish the legal input.** The caller owns one [Decision](../../polyfish-rs/src/game/decision.rs#L87). Build one acting-player observation and intersect its actions with the decision's live commands. Use [research observation](../../polyfish-rs/src/research.rs#L229) and [legal action filtering](../../polyfish-rs/src/research.rs#L443) as the correctness reference. Reuse the existing decision list instead of regenerating the authoritative list. Keep full state inside the adapter. Give the policy only the view, allowed actions and opaque handles. Count one authoritative and at most one observation-side move generation, including the cost of each.
2. **Use stable identities.** Derive compact, typed keys equivalent to [live replay commands](../../polyfish-rs/src/replay/command.rs#L222), including upgrade vs summon, source, target, choice and ability. Verify key equivalence exhaustively on fixtures. Avoid JSON strings, quadratic list matching and legal-list indices as tie breakers. Exclude resign. Reject an ambiguous match or empty intersection in a live game with a diagnostic. Commit the selected handle through the same Decision.
3. **Resolve forced choices first.** A single allowed action needs no scoring. Return no action only in a terminal state. If the engine offers only city rewards, rank the available rewards and resolve them before normal play. Never synthesize EndTurn. A legal EndTurn competes with optional actions once the saving rule is enabled.
4. **Build a small board summary.** Index visible ownership, occupants, city links, threats, available recruits, population options and unexplored boundaries by tile. Compute unit roles and city needs once per decision. Accumulate candidate-specific facts only when that move family exists. Keep local aggregates in reusable, per-agent buffers. No shared locks, parallelism within a game, neural inference or per-candidate game clones.
5. **Choose one action.** Rank forced outcomes and immediate threats first. For optional actions first require a useful job and check the budget, then rank the eligible actions. Do not subtract stars directly from legacy score bands. Give each benefit one owner so a completed upgrade or capture is counted once. Use a streaming maximum, deterministic integer or quantized scores and a fixed semantic key for ties. Break ties before truncating any shortlist, including equal-distance goals. Reject non-finite scores. EndTurn wins a zero-benefit tie. The played move never depends on elapsed time, a random draw or tracing.
6. **Reassess after every action.** Execute one move, then read the new observation. Reuse immutable geometry and allocated storage first. Rebuild dynamic facts until profiling proves caching necessary. If later retaining assignments, invalidate on changed visibility, occupancy, unit eligibility, capture, resources, rewards, player change or new game. Test cached and uncached decisions for exact equality.

**Cost model.** Aim for one scan of visible tiles, units, cities and legal moves, plus bounded local work. On 11×11 boards, a tile-indexed array is small. Precompute neighboring indices once per geometry. Use a fixed shortlist per unit, a bounded number of distance fields and local threat radii. Count field builds, inspected candidates, allocations and simulations. Avoid a full board or full army scan per step, exhaustive unit–objective permutations and sorting the entire move list. A reference implementation may temporarily call the old scorer for the controlled experiment. Profile and replace its repeated scans before promotion. Only collect detailed explanations in diagnostic runs. Preserve an explicit fallback score for each supported move type. Any unsupported game mode must be reported at configuration time.

## Implementation sequence

Each stage ships as an isolated reviewable change with a switch or frozen comparison binary for the study. Record the behavior it should change, a counterexample where it should stay quiet, the head-to-head result and its CPU cost. Remove losing variants from the shipping path.

### 0. Freeze the baseline and make comparisons trustworthy

- Build a release-only evaluation driver around the existing engine, reusing [arena](../../polyfish-rs/src/bin/arena.rs#L248) seat swaps and outcome rules. Give it separate output files. Preserve the ladder's names, parser and 500-action behavior. In the study, play through the configured turn limit with a 2,000-action safety stop. Treat safety stops as incomplete, never as score wins.
- Record two anchors. Run unmodified Greedy for compatibility and report any rejected choices separately. For causal comparisons also run a Greedy-equivalent control on the same filtered input, with the same direct maximum, tie key, EndTurn suppression and scorer as the trial. Count discrepancies between these policies on identical states. Attribute observation, action filtering, tie handling and scoring changes separately.
- Use the eligibility-controlled matches as the primary strength test. Filter commands for both seats before ranking. In the compatibility run log an unavailable selection as a failed match and keep it out of the primary estimate. Publish both result sets and failed-seed counts. Preserve any failing turn as a fixture. Do not silently replace an illegal commit or discard the less favorable seat.
- Save a fixed corpus of at least 2,000 pre-action positions balanced across opening, expansion, contested and late turns. Include mandatory choices, high branching, blocked training, partial upgrades, city threats and sparse positions. Store full-turn boundaries and sufficient state to replay them. Exclude fixture loading and serialization from timing.

**Exit check.** A zero-adjustment trial and its matched control produce the same command sequence on each seat. Greedy's recorded reference traces remain unchanged. Establish the CPU breakdown before adding features.

### 1. Correct movement and establish the minimum challenger

1. Remove only the friendly-center bonus. Retain the opportunity to defend a threatened home city. Compare directly with the zero-adjustment control on the original map set.
2. In a separate change classify neutral villages, enemy cities, enemy capitals, ruins and friendly centers explicitly. Test the enemy-city branch independently because village-backed enemy centers currently enter the generic branch too.
3. Add cases for moving out to make room for a recruit, returning to protect an exposed capital, and staying put when a move would abandon a capture. Measure home returns that actually close a recruiting opportunity, first recruit, first and third city timing, city retention and wins.

Freeze the cheapest passing movement policy as **M1**. If the effect disappears under matched selection, inspect divergent whole turns before adding weights.

### 2. Coordinate expansion without a search tree

- Give a unit already positioned to capture first claim on its objective. Reserve cover for threatened cities and compare the cost of vacating a defender with its expansion value. Assign remaining mobile units to reachable neutral villages, then to distinct promising frontier regions. Score ruins separately.
- Start with up to four objectives per unit and at most four shared distance fields per decision. Select objectives deterministically by urgency and travel estimate. Prefer legal steps advancing a claim. Use known terrain and movement constraints, mark unknown travel as uncertain and let actual legal actions decide reachability. Resolve contested claims by urgency, ETA, opportunity cost and stable keys. Permit extra support only when contested.
- Penalize redundant movement and repeated reversals only when the visible situation is unchanged. Verify that a new threat or discovery can reverse the assignment immediately. Include a blocked route, two scouts chasing one village, a remote safe ruin and a city that needs its only defender.

**Exit check.** Reduce duplicate pursuits and time to the next retained city without increasing early capital losses. Report captures per surviving player and early eliminations separately. Drop a distance field or simplify matching if it costs more than it wins.

### 3. Finish useful upgrades and save deliberately

- Index growth moves by owning city. Calculate remaining progress, star cost, reward and income timing. For each city keep its four best distinct inputs and compare singles and compatible pairs, at most six pairs. Reject double use of a tile, resource or reward. Check outcomes against the engine, including overflow and special starting reward slots.
- Compare completing an upgrade, funding a purposeful recruit, and reserving enough for a specific next-turn purchase. Reserve only the shortfall after reliable next-turn income. Release the reserve when the objective disappears or defense becomes urgent. Free useful actions can still proceed. End the turn when no legal action beats keeping the current position and budget.
- For a technology with a concrete use, price it before and after a pending capture using the engine's cost rules. Prefer buying first only when the price falls, the plan stays affordable and the capture remains safe. Never delay a winning capture for speculative research.
- Test two cheap harvests versus scattered growth, a level-two city with zero progress, saving over a low-value road or clearing, an urgent recruit that breaks the reserve, and a reward that changes the remaining budget.

**Exit check.** On supported exact growth cases, predicted completions must match the engine. Track time to levels two and three from acquisition, income after five and ten turns, unspent stars used as planned next turn, and avoidable missed recruits. Watch for repeated idle turns and plans that never pay off.

### 4. Recruit for a specific job and respond to opponents

- For each eligible city, identify unmet needs for expansion, defense, reinforcement or pressure. Estimate arrival time, local friendly coverage, available capacity, nearby visible enemy reach and the value of keeping the center clear. Avoid paying for the same need at multiple cities.
- Rank affordable units by useful contribution per star. Start with at most four locally relevant enemies per city, selected by threat and stable key. Use existing combat previews for legal attacks and a small table derived from unit settings for hypothetical recruits. Include mobility, range, survival, retaliation and follow-up support. Avoid evaluating every recruit against every enemy. Never assume the opponent's hidden resources or technologies.
- Pair scenarios with identical friendly positions and different visible opponents. Check a local defensive response versus a distant threat, a mobile response to exposed ranged units, and a need for ranged support versus a durable defender. Allow the same choice when the alternative is unavailable or too late.

**Exit check.** Track turns with an unmet role and an affordable recruit, time to reinforcement, threatened cities retained through the opponent's reply, unit losses and pressure on income. Higher unit count or diversity alone is insufficient.

### 5. Add short action sequences only if a measured failure remains

Use whole-turn traces to identify recurring losses such as blocking a summon or buying a technology without enough stars to use it. First encode the ordering constraint directly. If this fails, test up to three candidate sequences of two actions once per own turn, with a hard ceiling of six simulated actions. Use [Game::simulate](../../polyfish-rs/src/game/decision.rs#L100) with explicit `TurnRotation::SamePlayer` on a private observed state. Count forced rewards against the same cap, stop before EndTurn, random rewards or new information, undo in reverse, then execute only the first validated action. Never consult the hidden board to score future reveals. Keep simulation off by default and delete it if the cheaper policy matches its strength.


## How to measure strength and CPU cost

### Strength protocol

1. **Development.** Reuse seeds 1–32 for fixtures and 101–132 for reproduction. Use disjoint development maps for tuning. Run both seats of each map and keep tribes attached to seats. Use the pilot's 30-turn cap for reproduction and the actual [self-play curriculum](../../polyfish-rs/src/bin/self_play.rs#L182) for workload checks.
2. **Acceptance.** Before tuning, reserve a manifest of 256 fresh map seeds, split evenly across eight tribe pairings covering all 12 regular tribes. Include the two pilot pairs, an Imperius mirror and varied mobility and economy openings. Each head-to-head comparison has 512 games. Freeze the build, weights, opponents, map generator, fog, mode, symmetry and turn cap before revealing results. Use the mature 45-turn cap for the primary test. Keep a second disjoint manifest for a single inconclusive extension. For tests that allow two looks, use 97.5% intervals at both decisions to account for the extra look and also publish the nominal 95% intervals. Never retune on either.
3. **Comparisons.** Test M1 against the controlled Greedy baseline, the selected full candidate against that baseline and M1, then each finalist against the same frozen learned checkpoint at a fixed search budget. Record a version or hash for every opponent. Screen for tribe-specific collapse and distinguish quick eliminations from score wins. Treat a material reversal against the learned opponent as a reason to investigate before rollout.
4. **Analysis.** Group by map seed, preserving both seats and all associated results. Bootstrap paired seed groups within each tribe pairing for 95% intervals. Predetermine weights and report by seat and matchup. Inspect every rejected or incomplete game. Review complete player turns through EndTurn, plus the reply for claims about counters or survival. Report snapshot denominators and early winners and losers. For time-to-capture include the uncaptured fraction and a capped time statistic.

### CPU and throughput protocol

| Measurement | What to run | What to record |
|---|---|---|
| Fixed-state replay | Release build, one worker, same positions and action masks. Compare Greedy, the matched control, M1 and each candidate. Alternate order after warming caches. | Batch CPU time per decision, elapsed p50/p95/p99, allocation bytes, move count and branching. Separate legal generation, observation, filtering, board analysis, scoring and target creation. |
| Complete games | Run paired CPU-only games at one worker and the production actor count. Time from Decision creation through commit, with tracing off. | CPU seconds per completed turn and game, moves per player-turn, total game length, games/hour, peak memory and truncations. Explain whether extra cost comes from more decisions or slower decisions. |
| Real self-play | Use the same frozen model, evaluator backend, search settings, actor count, batch sizes, map and search seed schedule, curriculum and output policy. Test zero opponent games, a fixed 25% paired mix (the [loop's starting share](../../polyfish-rs/run_training_loop.sh#L415) before decay) and a 100% opponent stress run. | Completed games, learner decisions actually written per second, CPU seconds per 1,000 learner rows, all rows per second, moves/second, evaluation batch utilization, aborted games and peak memory. Include output time separately. |

Use aggregate process CPU time divided by valid games for concurrent batches. Do not sum overlapping wall timers. Use at least five alternating paired timing blocks after warm-up, long enough to reach steady state. Repeat on the intended training hardware. Compare ratios within matched blocks and report uncertainty. Use 10-turn and 45-turn workloads for the main mixed-mode gate and smoke-test the intermediate 15- and 20-turn schedules. If uncertainty overlaps the limit, double the blocks once. Record actual opponent share. A faster selector can still yield fewer games per hour when it fields more units. If performance misses the gate, rank the measured costs, remove the largest repeated work and rerun the same corpus before changing behavior.

The existing [arena timer](../../polyfish-rs/src/bin/arena.rs#L329) starts after fog cloning. [Actor ceiling](../../polyfish-rs/src/bin/actor_ceiling.rs#L40) uses a dummy evaluator, a different curriculum and Perfection. Use both for diagnosis only. [Self-play](../../polyfish-rs/src/bin/self_play.rs#L1560) derives its base seed from the clock, and [search RNG assignment](../../polyfish-rs/src/ai/mcts_common.rs#L873) depends on creation order. Add study-only seed injection keyed by game, seat and purpose. Keep the existing production RNG behavior intact. Verify deterministic policy choices separately from stochastic learner trajectories.

## Self-play integration and rollback

**Opponent first.** Introduce a study driver with an explicit opponent choice, then expose the same adapter to an opt-in self-play experiment. Propose `--fixed-opponent greedy|strategist` with a separate study share, disabled by default and mutually exclusive with checkpoint, preset and anchor mixing. Select seats by mirror pair. Reject a sample-producing Strategist backend until it has a teacher contract. Do not make a global search-backend change that also changes the learner. Keep the [paired seat schedule](../../polyfish-rs/src/bin/self_play.rs#L1862) and Domination rules. The [preset branch](../../polyfish-rs/src/bin/self_play.rs#L656) switches to Might, so reuse its learner-only recording pattern without that mode change.

- Compare a Greedy opponent-only control and Strategist opponent-only at the same fixed share. Both skip opponent tensors, visit distributions and [opening resampling](../../polyfish-rs/src/bin/self_play.rs#L897). Both write the learner's samples and both players' replay actions. Also measure the unchanged production configuration separately so reduced data collection cannot masquerade as faster policy selection.
- Preserve the learner's time axis for [mirror labels](../../polyfish-rs/src/bin/self_play.rs#L2281) using lightweight positions for both sides' otherwise recordable decisions. Filtering opponent rows changes the global interpolation denominator. Check equivalence to an interleaved reference for the same trajectory. Test forced moves, unequal turn lengths, missing partners, both seats, draws, terminal steps, and [TD and income shaping](../../polyfish-rs/src/bin/self_play.rs#L274).
- Keep all experimental records, replay files, match ledgers, game shards and checkpoints in isolated output directories. Record algorithm version, opponent share, sampling mode and seed manifest. Leave `.anchor_state.json`, Greedy's graduation statistics, [the scheduled gauge](../../polyfish-rs/run_training_loop.sh#L642), opening behavior and existing command defaults intact.
- **Teacher later.** First compare learners trained from the same checkpoint against the two opponent-only arms, matching optimizer settings and evaluating at equal compute and equal valid-game budgets. Check the resulting learners against frozen opponents. A harder training opponent alone does not establish learning progress. Only after the opponent pilot succeeds, run a separate equal-budget teacher comparison. Define how to generate normalized legal move weights for the [existing mapper](../../polyfish-rs/src/ai/mapper.rs#L252) without sampling the played action. Check that forced moves, unavailable options and missing root values have the intended semantics. Compare against current Greedy teacher data at matched time and matched learner rows. Evaluate resulting checkpoints against independent opponents. Keep network, tensor and checkpoint formats unchanged.
- Disable the experimental opponent to revert. No data migration or model reset should be necessary. If the full policy misses a gate, use the fastest qualifying earlier stage. If none qualifies, retain Greedy.

## Delivery and review

| Review | Owner and evidence required |
|---|---|
| Measurement and controls | Terra audits the seed manifest, trace reconstruction and timing boundaries. Sol implements the harness and verifies zero-adjustment parity. |
| Movement baseline | Sol submits the isolated behavior change, paired outcomes, replay fixtures and CPU profile. Astra decides whether M1 is ready for the pilot. |
| Additional behavior | Sol delivers expansion, economy and recruitment separately. Terra checks counterexamples and regressions. Astra decides what to keep from each comparison. |
| Integration | Sol implements the opt-in opponent and label tests. Terra verifies sample counts and reporting. Astra reviews the held-out evidence, production compatibility and rollback before any default change. |

For each review, provide the commit, exact configuration, commands, seed manifest, per-game results, CPU profile, failure list and representative whole turns. Keep the experiment log separate from historical ladder data.

Run the Rust checks from `polyfish-rs/` after policy or integration changes.

```sh
cargo test --locked --no-default-features --lib --tests --bin self_play
cargo build --locked --release --no-default-features --bin arena --bin self_play
```

For CLI or training changes also run `python3 scripts/check_cli_contract.py` and `./scripts/smoke_train_loop.sh`. Run `./scripts/run_python_tests.sh` when touching Python. Add targeted tests for shuffled action order, identical visible inputs with different hidden boards and identical permitted actions, repeatability across worker counts, mandatory rewards, observation filtering, live command identity and unchanged Greedy selections. If simulations are enabled, assert full state restoration including visibility and run the relevant undo-integrity probes.

**First deliverable.** A reproducible baseline, zero-adjustment control, movement-only challenger and one comparison report. No other behavior change belongs in that first measurement.
