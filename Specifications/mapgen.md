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
verification details.

## Settings and randomness

1. **In progress (15%) — Supported settings.** Define the valid board sizes, player counts,
   tribes, map types, versions, and symmetry settings. Supported inputs complete
   without invalid indexing or arithmetic; unsupported inputs are handled as
   specified. Board initialization is partly verified; the public input domain
   and full generator are not. The handling of empty tribe lists and excessive
   player counts still needs an explicit input-domain decision.
2. **In progress (50%) — Profile routing.** Each public entry point selects the intended
   placement profile. Non-legacy profiles are used only for the settings they
   support. The profile compatibility decision is proved; public dispatch is not.
3. **In progress (20%) — Reproducibility.** The same settings and seed produce the same
   complete board, with the intended handling of the stored `i64` seed and the
   RNG's `i32` input. Seed conversion and parts of the RNG are proved; complete
   board determinism is not.

## Capitals and terrain

4. **Verified — Capital region count decision.** The region-count helper returns
   2 regions per axis for 0–4 players, 3 for 5–9, and 4 for 10 or more.
   This does not prove where capitals are ultimately placed.
   [Lean specification](../polyfish-rs/verification/anneal/capital-quadrants/Spec.lean)
   · [proof](../polyfish-rs/verification/anneal/capital-quadrants/Proof.lean)
5. **In progress (35%) — Capital placement.** Every player receives exactly one distinct,
   in-bounds capital, on eligible terrain, with the intended region and
   separation rules for the chosen settings. The initial Drylands duel phase is
   partly proved; other settings and final positions remain open.
6. **In progress (5%) — Terrain and water.** Each map type generates terrain and water
   according to its defined rules. Define and verify any required connectivity,
   coast, and island properties. A Drylands handoff is partly proved; the
   terrain and water algorithms remain largely unverified.
7. **TODO — Biomes.** Biomes and terrain conversions follow the rules for the
   map type and tribes, including any version-specific behavior.

## Villages

8. **Verified — Village spacing decision.** Given a Chebyshev distance, a
   capital blocks below 3; an ordinary village blocks below 3 normally and
   below 2 when spacing is relaxed. A candidate at the threshold is allowed.
   This proves the decision helper, not spacing on every generated board.
   [Lean specification](../polyfish-rs/verification/anneal/village-spacing/Spec.lean)
   · [proof](../polyfish-rs/verification/anneal/village-spacing/Proof.lean)
9. **In progress (35%) — Final village spacing.** Define and prove the applicable capital
   clearance and village-to-village spacing on the returned board for each
   profile and symmetry mode. An intermediate placement phase is proved, but
   its final-board connection is not. A symmetric Tiny Legacy Drylands map at
   version 115, seed 1, has villages one tile apart, so a universal spacing claim
   is currently false for Imperius versus Imperius.
10. **In progress (55%) — Village eligibility and coverage.** For each applicable profile,
    villages appear only on permitted terrain and border rings, and placement
    exhausts the eligible space according to that profile's rules. Coverage is
    proved for an intermediate placement phase; other routes and the final board
    remain open.
11. **In progress (50%) — Village survival.** Villages placed by the generator retain their
    intended terrain and structure through later phases and in the returned
    game state. Several later stages preserve selected tiles under stated
    assumptions; their full connection to the returned state is unproved.

## Resources and features

12. **In progress (20%) — Starting resources.** Each capital receives the intended starting
    resources for its tribe and version, subject to the defined eligible tiles.
    A Drylands helper has a preservation proof; quotas and final outcomes remain open.
13. **In progress (45%) — Resource placement and fairness.** Resources appear only on valid
    tiles, with the intended tribe, terrain, and version rules. Define and
    verify the intended fairness and trimming behavior, including what happens
    when eligible space is insufficient. Individual resource and fairness stages
    are proved under assumptions; the final behavior is not.
14. **In progress (40%) — Ruins, starfish, and lighthouses.** Features obey their terrain,
    spacing, version, and occupancy rules, including the intended behavior when
    they encounter settlements or other features. Individual writer and ordering
    properties are proved; final feature behavior remains open, including
    version-dependent corner lighthouses and candidate-limited placement.

## Symmetry and returned state

15. **Verified — Rotation decision.** For square widths 1–30, the tile-rotation
    helper maps each valid index to its 180-degree counterpart and rotating twice
    restores the original index. This does not prove the generated map is
    symmetric. [Lean specification](../polyfish-rs/verification/anneal/tile-rotation/Spec.lean)
    · [proof](../polyfish-rs/verification/anneal/tile-rotation/Proof.lean)
16. **In progress (10%) — Symmetric maps.** Define and prove which terrain, settlements,
    resources, features, and starting positions are mirrored, including any
    permitted exceptions and post-mirroring changes. Rotation geometry is proved;
    the complete mirroring pass and subsequent capital relocation are not.
17. **In progress (15%) — Complete, consistent board.** The returned state has exactly the
    intended in-bounds tiles; tile, structure, resource, city, unit, player,
    and capital references agree and can be retrieved correctly through the
    actual storage implementation. Some storage and materialization helpers are
    proved; real structure lookup and final-state consistency remain open.
    [IndexMap verification research](https://github.com/HenBOMB/Polyfish/issues/233).
18. **TODO — Playable initialization.** Each player starts with the intended
    city, unit, ownership, technology, and other initial state for its tribe and
    game version, with no unintended overlaps or dangling references. No proof
    yet covers the actual initialized entities. The public generator's composition
    and the separate `post_load` step also need to be connected to these properties.
