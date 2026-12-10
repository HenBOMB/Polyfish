# Map generation proof coverage

This inventory identifies the work needed to connect verified stage properties
to the final `GameState`. See the [map generation specification](mapgen.md) for
the top-level properties and the [proof ledger](mapgen-proof-ledger.md) for
individual verified claims and their evidence.

| Stage | Production entry or implementation | Proof work still needed |
| --- | --- | --- |
| Inputs and profile routing | [mapgen.rs](../polyfish-rs/src/mapgen.rs), [placement.rs](../polyfish-rs/src/mapgen/placement.rs) | Specify each public entry point and admissible settings. Establish profile dispatch and how callers satisfy its preconditions. |
| Random draws and board geometry | [dotnet_rng.rs](../polyfish-rs/src/dotnet_rng.rs), [coords.rs](../polyfish-rs/src/coords.rs) | Prove initial RNG state and index ranges, integer and floating-point semantics, coordinate/index relations and call-site bounds. |
| Capitals and early settlements | [mapgen.rs](../polyfish-rs/src/mapgen.rs) | Prove region enumeration and sampling, capital counts, and applicable suburb and initial settlement properties. Preserve phase-specific scope. |
| Terrain and water | [mapgen.rs](../polyfish-rs/src/mapgen.rs), [water.rs](../polyfish-rs/src/mapgen/water.rs) | Specify and verify noise, terrain classification, growth, connectivity, islands, coasts and candidate exhaustion for each generation path. |
| Biomes and village placement | [mapgen.rs](../polyfish-rs/src/mapgen.rs), [placement.rs](../polyfish-rs/src/mapgen/placement.rs) | Prove propagation, conversion, packing, spacing and maximality, and connect scalar decisions to generator loops. |
| Resources and map features | [mapgen.rs](../polyfish-rs/src/mapgen.rs) | Specify eligibility and candidate-limited behavior for resources, fairness, ruins, starfish and lighthouses. |
| Symmetry and output | [mapgen.rs](../polyfish-rs/src/mapgen.rs), [states.rs](../polyfish-rs/src/states.rs) | Prove which earlier properties survive mirroring and final overwrites, then establish returned-state fields and references. |
| Entry-point composition | [mapgen.rs](../polyfish-rs/src/mapgen.rs), [game.rs](../polyfish-rs/src/game.rs) | Compose the actual public generator and its production dependencies into final-state theorems. Describe `post_load` separately. |

Important boundaries include the full `i64` seed stored in settings versus its
`i32` RNG input, version-dependent corner lighthouses, symmetric relocation of
capitals, and the difference between stage quotas and guaranteed final counts.
Empty tribe lists and excessive player counts require explicit domain analysis.
Existing seeded tests expose counterexamples but cannot prove universal claims.
