# Map generation specifications

This checklist tracks the important properties we want from map generation.
**Verified** means the linked Lean proof establishes exactly the stated property,
under its stated conditions. **In progress** percentages are rough estimates of
the verification work completed for each property; they are not measurements of
map quality or proof that the final board satisfies it. **TODO** means no relevant
verification has started. Estimates may change as rules and proof gaps become clear.

The current proofs do **not** establish that the complete generator returns a
correct board. The verified entries below are deliberately limited to individual
decisions, not the final map. Their Anneal checks capture standalone functions
from the production source on x86-64 Linux. See the
[proof ledger](mapgen-proof-ledger.md) for supporting proofs, assumptions, and
verification details. The [rules audit](../polyfish-rs/verification/mapgen-rules-audit.md)
records the proposed input domain and unresolved rules for capital and resource generation.

## Settings and randomness

| # | Specification | Status | Details and evidence |
| --- | --- | --- | --- |
| 1 | Supported settings | In progress (15%) | Define the valid board sizes, player counts, tribes, map types, versions, and symmetry settings. All map sizes reject more than six players. Supported inputs complete without invalid indexing or arithmetic. Board initialization is partly verified. The complete input domain, including handling of an empty tribe list, and the full generator remain unproved. |
| 2 | Profile routing | In progress (50%) | Each public entry point selects the intended placement profile. Non-legacy profiles are used only for the settings they support. The profile compatibility decision is proved; public dispatch is not. |
| 3 | Reproducibility | In progress (20%) | The same settings and seed produce the same complete board, with the intended handling of the stored `i64` seed and the RNG's `i32` input. Seed conversion and parts of the RNG are proved; complete board determinism is not. |

## Capitals and terrain

| # | Specification | Status | Details and evidence |
| --- | --- | --- | --- |
| 4 | Capital region count decision | Verified | The region-count helper returns 2 regions per axis for 0–4 players, 3 for 5–9, and 4 for 10 or more. This does not prove where capitals are ultimately placed. [Lean specification](../polyfish-rs/verification/anneal/capital-quadrants/Spec.lean) · [proof](../polyfish-rs/verification/anneal/capital-quadrants/Proof.lean) |
| 5 | Capital placement | In progress (35%) | Every player receives exactly one distinct, in-bounds capital, on eligible terrain, with the intended region and separation rules for the chosen settings. Continents duels place capitals on separate landmasses in tested cases; Tiny duels also have two neutral villages on each. Lean proves capital positions, disjoint territories and balanced, separate Continents starts for [internal V2](../polyfish-rs/verification/mapgen-rules-audit.md#internal-v2-generation). |
| 6 | Terrain and water | In progress (5%) | Each map type generates terrain and water according to its defined rules. Define and verify any required connectivity, coast, and island properties. A Drylands handoff is partly proved; the terrain and water algorithms remain largely unverified. |
| 7 | Biomes | TODO | Biomes and terrain conversions follow the rules for the map type and tribes, including any version-specific behavior. |

## Villages

| # | Specification | Status | Details and evidence |
| --- | --- | --- | --- |
| 8 | Village spacing decision | Verified | Given a Chebyshev distance, a capital blocks below 3; an ordinary village blocks below 3 normally and below 2 when spacing is relaxed. A candidate at the threshold is allowed. This proves the decision helper, not spacing on every generated board. [Lean specification](../polyfish-rs/verification/anneal/village-spacing/Spec.lean) · [proof](../polyfish-rs/verification/anneal/village-spacing/Proof.lean) |
| 9 | Final village spacing | In progress (35%) | Define and prove the applicable capital clearance and village-to-village spacing on the returned board for each profile and symmetry mode. An intermediate placement phase is proved, but its final-board connection is not. A symmetric Tiny Legacy Drylands map at version 115, seed 1, has villages one tile apart, so a universal spacing claim is currently false for Imperius versus Imperius. |
| 10 | Village eligibility and coverage | In progress (55%) | For each applicable profile, villages appear only on permitted terrain and border rings, and placement exhausts the eligible space according to that profile's rules. Coverage is proved for an intermediate placement phase; other routes and the final board remain open. |
| 11 | Village survival | In progress (50%) | Villages placed by the generator retain their intended terrain and structure through later phases and in the returned game state. Several later stages preserve selected tiles under stated assumptions; their full connection to the returned state is unproved. |

## Resources and features

| # | Specification | Status | Details and evidence |
| --- | --- | --- | --- |
| 12 | Guaranteed capital resources | In progress (80%) | Each player owns a capital with eligible adjacent resources. Imperius gets 2 fruit, Bardur and Elyrion 2 game, Zebasi 1 crop, Kickoo and Aquarion 2 fish, and Cymanti 2 spores. Other tribes have no specified minimum. Lean proves [every internal V2 map](../polyfish-rs/verification/mapgen-rules-audit.md#internal-v2-generation) returns such a board. Public V1 has a [successful-return proof](../polyfish-rs/verification/mapgen-rules-audit.md#returned-board-quotas). Normal return for every public setting and seed remains open. |
| 13 | Resource placement and fairness | In progress (45%) | Resources appear only on valid tiles, with the intended tribe, terrain, and version rules. Define and verify the intended fairness and trimming behavior, including what happens when eligible space is insufficient. Individual resource and fairness stages are proved under assumptions; the final behavior is not. |
| 14 | Ruins, starfish, and lighthouses | In progress (40%) | Features obey their terrain, spacing, version, and occupancy rules, including the intended behavior when they encounter settlements or other features. Individual writer and ordering properties are proved; final feature behavior remains open, including version-dependent corner lighthouses and candidate-limited placement. |

## Symmetry and returned state

| # | Specification | Status | Details and evidence |
| --- | --- | --- | --- |
| 15 | Rotation decision | Verified | For square widths 1–30, the tile-rotation helper maps each valid index to its 180-degree counterpart and rotating twice restores the original index. This does not prove the generated map is symmetric. [Lean specification](../polyfish-rs/verification/anneal/tile-rotation/Spec.lean) · [proof](../polyfish-rs/verification/anneal/tile-rotation/Proof.lean) |
| 16 | Symmetric maps | In progress (10%) | Define and prove which terrain, settlements, resources, features, and starting positions are mirrored, including any permitted exceptions and post-mirroring changes. Rotation geometry is proved; the complete mirroring pass and subsequent capital relocation are not. |
| 17 | Complete, consistent board | In progress (50%) | Every tile is readable and the structures, resources, cities, units and player records agree. [Lean proves readback](../polyfish-rs/verification/mapgen-rules-audit.md#v2-board-construction) for every valid typed layout. The path from seed to layout and consistency of unrelated tile metadata remain open. |
| 18 | Playable initialization | In progress (45%) | Each player starts with the intended city, unit, ownership and technology. [Lean proves starting units, city ownership and capital markers](../polyfish-rs/verification/mapgen-rules-audit.md#v2-board-construction) given a valid layout. Technology rules, other starting attributes and `post_load` remain open. |
