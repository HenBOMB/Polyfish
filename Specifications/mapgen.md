# Map generation specifications

This checklist tracks the important properties we want from map generation.
**Verified** means the linked Lean proof establishes exactly the stated property,
under its stated conditions. **TODO** means the property has not been proved for
the production generator. Some TODOs also need a decision about the intended rule.

The current proofs do **not** establish that the complete generator returns a
correct board. The verified entries below are deliberately limited to individual
decisions, not the final map. Their Anneal checks capture standalone functions
from the production source on x86-64 Linux. See the
[proof ledger](mapgen-proof-ledger.md) for supporting proofs, assumptions, and
verification details.

## Settings and randomness

1. **TODO — Supported settings.** Define the valid board sizes, player counts,
   tribes, map types, versions, and symmetry settings. Supported inputs complete
   without invalid indexing or arithmetic; unsupported inputs are handled as
   specified.
2. **TODO — Profile routing.** Each public entry point selects the intended
   placement profile. Non-legacy profiles are used only for the settings they
   support.
3. **TODO — Reproducibility.** The same settings and seed produce the same
   complete board, with the intended handling of the stored `i64` seed and the
   RNG's `i32` input.

## Capitals and terrain

4. **Verified — Capital region count decision.** The region-count helper returns
   2 regions per axis for 0–4 players, 3 for 5–9, and 4 for 10 or more.
   This does not prove where capitals are ultimately placed.
   [Lean specification](../polyfish-rs/verification/anneal/capital-quadrants/Spec.lean)
   · [proof](../polyfish-rs/verification/anneal/capital-quadrants/Proof.lean)
5. **TODO — Capital placement.** Every player receives exactly one distinct,
   in-bounds capital, on eligible terrain, with the intended region and
   separation rules for the chosen settings.
6. **TODO — Terrain and water.** Each map type generates terrain and water
   according to its defined rules. Define and verify any required connectivity,
   coast, and island properties.
7. **TODO — Biomes.** Biomes and terrain conversions follow the rules for the
   map type and tribes, including any version-specific behavior.

## Villages

8. **Verified — Village spacing decision.** Given a Chebyshev distance, a
   capital blocks below 3; an ordinary village blocks below 3 normally and
   below 2 when spacing is relaxed. A candidate at the threshold is allowed.
   This proves the decision helper, not spacing on every generated board.
   [Lean specification](../polyfish-rs/verification/anneal/village-spacing/Spec.lean)
   · [proof](../polyfish-rs/verification/anneal/village-spacing/Proof.lean)
9. **TODO — Final village spacing.** Define and prove the applicable capital
   clearance and village-to-village spacing on the returned board for each
   profile and symmetry mode. A symmetric Tiny Legacy Drylands map at version
   115, seed 1, has villages one tile apart, so a universal spacing claim is
   currently false for Imperius versus Imperius.
10. **TODO — Village eligibility and coverage.** For each applicable profile,
    villages appear only on permitted terrain and border rings, and placement
    exhausts the eligible space according to that profile's rules.
11. **TODO — Village survival.** Villages placed by the generator retain their
    intended terrain and structure through later phases and in the returned
    game state.

## Resources and features

12. **TODO — Starting resources.** Each capital receives the intended starting
    resources for its tribe and version, subject to the defined eligible tiles.
13. **TODO — Resource placement and fairness.** Resources appear only on valid
    tiles, with the intended tribe, terrain, and version rules. Define and
    verify the intended fairness and trimming behavior, including what happens
    when eligible space is insufficient.
14. **TODO — Ruins, starfish, and lighthouses.** Features obey their terrain,
    spacing, version, and occupancy rules, including the intended behavior when
    they encounter settlements or other features.

## Symmetry and returned state

15. **Verified — Rotation decision.** For square widths 1–30, the tile-rotation
    helper maps each valid index to its 180-degree counterpart and rotating twice
    restores the original index. This does not prove the generated map is
    symmetric. [Lean specification](../polyfish-rs/verification/anneal/tile-rotation/Spec.lean)
    · [proof](../polyfish-rs/verification/anneal/tile-rotation/Proof.lean)
16. **TODO — Symmetric maps.** Define and prove which terrain, settlements,
    resources, features, and starting positions are mirrored, including any
    permitted exceptions and post-mirroring changes.
17. **TODO — Complete, consistent board.** The returned state has exactly the
    intended in-bounds tiles; tile, structure, resource, city, unit, player,
    and capital references agree and can be retrieved correctly through the
    actual storage implementation.
18. **TODO — Playable initialization.** Each player starts with the intended
    city, unit, ownership, technology, and other initial state for its tribe and
    game version, with no unintended overlaps or dangling references.
