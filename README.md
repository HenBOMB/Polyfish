# Polyfish

Polyfish is an open-source Rust game engine for *The Battle of Polytopia*. Fork it to use the game rules, map generation, and fog-of-war observations as the environment for your own bots and training pipelines. The engine runs headlessly without a model checkpoint, and the browser simulator lets you play and inspect matches.

The repository also includes model-free opponents, MCTS agents, and toolkits for self-play, neural-network training, and head-to-head evaluation.

![Polyfish browser simulator with an Oumaji Rider selected and available moves highlighted](docs/images/polyfish-simulator.png)

## Use the Rust engine

The `polyfish` crate lives in [`polyfish-rs/`](polyfish-rs/). To use it from another Rust project, clone or fork this repo and add the crate as a Cargo path dependency. For sibling checkouts, add this to your `Cargo.toml`.

```toml
[dependencies]
polyfish = { path = "../Polyfish/polyfish-rs" }
```

Create a seeded match, give your policy the acting player's observation and legal actions, and pass its choice back to the engine for validation and application. The API also supports simulation and undo for search, as well as saves and replays for reproducing matches. [Rust simulator API and agent example](research/simulator-api.md)

The model-free simulator supports **1v1 Might with fog of war**, all **12 regular tribes**, and boards of **121, 196, 256, 324, 400, and 900 tiles**. The supported map types are Drylands, Lakes, Continents, Pangea, Archipelago, and Water World. [Simulator guide](research/README.md)

- **`polyfish-rs/`**: The Rust-based game engine and AI agent.
- **`src/public/`**: The modern Web UI frontend (JS/HTML/CSS).
- **`polyfish-scraper/`**: Utilities for gathering game data and assets.
- **`polyfish-reader/`**: The C++ game state extraction suite.
- **`current_understanding.md`**: Single source of current truth on how the AI plays and where it's weak — **read this first.**
- **`notes.md` / `notes-heuristics.md`**: Historical research journal and evaluator-design spec (defer to `current_understanding.md` for what's still current).

### Headless

From the repository root, run a seeded match between two built-in opponents. The command prints a JSON result.

```sh
cargo run --manifest-path polyfish-rs/Cargo.toml --locked --release --bin research_match -- \
  --map-type drylands --map-size 121 --tribe1 imperius --tribe2 bardur --seed 42 \
  --preset1 easy --preset2 normal --max-turns 20
```

- **`polyfish-reader/polyfish-reader.cpp`**: C++ memory reader that extracts live game state for the simulator.
- **`polyfish-reader/inputerv2`**: Interactive tool for manipulating live game memory.
- **`polyfish-reader/polyfish-scanner.cpp`**: Utility for finding memory offsets in new game versions.