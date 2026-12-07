# Strategist v2

[Qualification results and limits](strategist-v2-results.md) · [Machine-readable measurements](strategist-v2-metrics.json)

Strategist remains an opt-in, deterministic fixed opponent. Use `--fixed-opponent strategist` in an isolated arena or self-play study. The metadata label is `strategist-v2`. Omit the flags for normal training. The fixed seat generates no learner rows. This change adds no network features, policy targets or reward terms.

## Decision contract

Create a fresh `Strategist::new(Variant::Full)` for each game and player. Pass every decision, including forced moves, to `choose` or `choose_with_goal`. An isolated position starts with empty history. Replay the same ordered, observer-filtered inputs to reconstruct history, or use `fork()` for a counterfactual at the current point. A change of seat or a backwards turn resets the history. An unrelated game beginning on the same turn still needs a fresh instance.

The adapter obtains the acting player's observation and intersects its moves with legal commands in canonical order. The policy only sees the resulting view and actions. Each turn stores peak simultaneous counts for each observed opponent and type. Twenty decisions looking at the same five Riders still contribute five. Global evidence decays over eight own turns and local evidence over four, within four squares of an owned city. Local confidence combines prevalence, peak size, distinct observation turns, recency and global corroboration. History can adjust recruitment without creating targets or emergencies. A returning army could consist of the same survivors.

Recruitment considers the four most relevant visible enemies, the expected exchange, arrival time, nearby friendly coverage and cost. The research comparison prices only missing prerequisites plus the first useful action. It evaluates development, a recruit and affordable combinations sharing one research cost. For example, a Forge and a Swordsman can share Smithery. The route uses the tribe's technology replacements. Mining opportunities can justify climbing before metal is visible, without inspecting resources in fog. A city must have capacity and a free center for a military purchase. A projected lethal reply can rule out a Knight.

The autonomous planner reprices one commitment each decision. The protected balance is `max(0, remaining cost − remaining income turns × current income)`. The deadline stays fixed through repricing. Spending above the floor is legal. Early army needs and immediate defense can release it. A caller's active goal takes priority and clears the autonomous commitment. Explicit technology saving and caller-selected pacing use the existing `TechnologyBudget`. An unpaced explicit goal can defer all discretionary recruitment. Once a target is complete or the goal is removed, autonomous decisions use observations collected during directed play.

A Knight opportunity requires a plausible route into a visible group. Planning considers up to eight nearby targets, three eliminations and two continuations per elimination. Execution checks legal choices again after every action. Actual chains can exceed three. In version 115 the shared engine exhausted units during an involuntary push, including a kill advance. Persist now explicitly restores the surviving unit's attack after a kill when the unit still has Persist. Normal pushes and nonlethal attacks retain their old behavior. This correction applies to both seats and every policy. Existing replay formats are unchanged. A fresh simulation from an older decision history can diverge at a corrected Persist opportunity.

## Reproduce the evaluation

Use the Rust project directory. The study feature reads the frozen policy from commit `bd80f1a80e65e05852146df9bd718ff92ef9e085` using Git. That commit includes the previously uncommitted incumbent. Fetch its history before building from a shallow checkout. Normal builds exclude the frozen module. The standalone incumbent builder copies the current engine and substitutes the frozen policy and its versioned adapter in a new results directory.

```sh
cargo build --locked --release --no-default-features --bin arena --bin self_play
cargo build --locked --release --features strategist-study --example strategist_study --example strategist_bench
python3 -B scripts/strategist_incumbent.py strategist_runs/frozen
cargo test --locked --no-default-features --lib --tests --bin self_play
cargo test --locked --features strategist-study --lib --test strategist
cargo test --locked --test strategist -- --ignored --nocapture
python3 -B -m unittest discover -s tests -p test_strategist_study.py
```

The model-free runner uses eight standard tribe matchups, symmetric Tiny Drylands, fog, Domination, 45 turns, seed stride 1,000 and both seats. Each directory must be new. For the frozen-versus-control command the frozen player is configuration **two**. For the other commands the candidate is configuration **one**.

```sh
python3 -B scripts/strategist_study.py control full strategist_runs/old --incumbent --seed-start 2410001 --seeds 32
python3 -B scripts/strategist_study.py full control strategist_runs/new --seed-start 2410001 --seeds 32
python3 -B scripts/strategist_study.py full control strategist_runs/direct --incumbent --seed-start 2510001 --seeds 256
python3 -B scripts/strategist_study.py full control strategist_runs/train --stage 1 --forecast --seed-start 1610001 --seeds 16
python3 -B scripts/strategist_study.py full control strategist_runs/held --stage 1 --forecast --seed-start 1710001 --seeds 32
python3 -B scripts/strategist_forecast.py strategist_runs/train strategist_runs/held
target/release/examples/strategist_bench --paired --positions 2500 --seeds 48 --max-turns 45 --repeats 10
target/release/examples/strategist_bench --paired --positions 100000 --seeds 12 --max-turns 45 --repeats 7
```

Use `--stage 1` through `--stage 6` on the development seeds for the incremental comparisons. The final two stages deliberately exercise the same complete policy. Use `--trace` only on selected seeds. It emits the observed composition, recruitment scores, pressure, investment alternatives, economic and military value, research path, remaining cost, projected wait, protected stars and deadline. Capture complete turns including EndTurn. The study's end-to-end timers include bookkeeping. Use the paired benchmark for decision CPU. Knight lifetimes and actual opponent purchases are scored offline and never enter decision inputs.

For a short trace containing both a three-kill and a four-kill turn, run the following.

```sh
target/release/examples/strategist_study --variant1 full --variant2 control --incumbent --tribe1 bardur --tribe2 oumaji --seed-start 2517079 --seeds 1 --max-turns 45 --trace --output strategist_runs/knights.jsonl
```

For the learned comparisons, supply the same compatible frozen checkpoint to both runs. Use the checkpoint hash in the results to match the original study.

```sh
python3 -B scripts/strategist_league.py strategist_runs/learned-old --binary strategist_runs/frozen/target/release/arena --model model.safetensors --seed 2710001
python3 -B scripts/strategist_league.py strategist_runs/learned-new --binary target/release/arena --model model.safetensors --seed 2710001
python3 -B scripts/strategist_throughput.py model.safetensors strategist_runs/mixed --old-binary strategist_runs/frozen/target/release/self_play --binary target/release/self_play --seed 2810001 --games 8 --blocks 10 --share 0.25 --iteration 1
```

Repeat the last command with separate output directories for 100% fixed at iteration 1, 25% fixed at iteration 31 and 100% fixed at iteration 31. The stress tests used two alternating blocks each, starting at 2820001, 2830001 and 2840001 respectively. Each eight-game mixed block assigns one mirrored pair to the fixed opponent. The script validates the learner tensor row counts and rejects dropped games.
