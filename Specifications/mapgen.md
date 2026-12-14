# Map generation specifications

This checklist tracks the important properties we want from map generation.
**Verified** means the linked Lean proof establishes exactly the stated property,
under its stated conditions. **In progress** percentages are rough estimates of
the verification work completed for each property; they are not measurements of
map quality or proof that the final board satisfies it. **TODO** means no relevant
verification has started. Estimates may change as rules and proof gaps become clear.

The [public proofs](../polyfish-rs/verification/aeneas/geometry/V2Public.lean)
cover the board returned by all three entry points for every accepted seed,
size, map type, version and roster of up to six players. See the
[proof ledger](mapgen-proof-ledger.md) and [rules and assumptions](../polyfish-rs/verification/mapgen-rules-audit.md).

## Settings and randomness

| # | Specification | Status | Details and evidence |
| --- | --- | --- | --- |
| 1 | Supported settings | In progress (90%) | Every accepted setting returns a board. Zero players gives an empty roster. The six-player cap is enforced. Rejection behavior is tested. |
| 2 | Profile routing | In progress (90%) | Legacy works everywhere. The simulator selects DenseDrylands for asymmetric Drylands duels. Accepted public routes are proved. Rejection paths remain to be proved. |
| 3 | Reproducibility | In progress (55%) | The same settings and seed must reproduce the complete board. Lean follows the seed conversion and RNG. Fixed V2 boards are regression tested. |

## Capitals and terrain

| # | Specification | Status | Details and evidence |
| --- | --- | --- | --- |
| 4 | Capital region count decision | Verified | The region-count helper returns 2 regions per axis for 0–4 players, 3 for 5–9, and 4 for 10 or more. This does not prove where capitals are ultimately placed. [Lean specification](../polyfish-rs/verification/anneal/capital-quadrants/Spec.lean) · [proof](../polyfish-rs/verification/anneal/capital-quadrants/Proof.lean) |
| 5 | Capital placement | Verified | Each player owns exactly one distinct, in-bounds field capital in its assigned region. On Continents with at least two players, two landmasses hold the capitals and their populations differ by at most one. [Public proofs](../polyfish-rs/verification/aeneas/geometry/V2Public.lean) |
| 6 | Terrain and water | In progress (35%) | Continents starts are separated by protected water. Island counts, shorelines and navigable harbors are tested. Other terrain rules remain open. |
| 7 | Biomes | TODO | Biomes and terrain conversions follow the rules for the map type and tribes, including any version-specific behavior. |

## Villages

| # | Specification | Status | Details and evidence |
| --- | --- | --- | --- |
| 8 | Village spacing decision | Verified | Given a Chebyshev distance, a capital blocks below 3; an ordinary village blocks below 3 normally and below 2 when spacing is relaxed. A candidate at the threshold is allowed. This proves the decision helper, not spacing on every generated board. [Lean specification](../polyfish-rs/verification/anneal/village-spacing/Spec.lean) · [proof](../polyfish-rs/verification/anneal/village-spacing/Proof.lean) |
| 9 | Final village spacing | In progress (25%) | Prove that every returned village respects capital and village clearance, including mirrored pairs. The generator uses the checked spacing helper. |
| 10 | Village eligibility and coverage | In progress (15%) | Prove the permitted terrain, border rings and saturation rules for each route. Placement loops terminate. Final eligibility is tested. |
| 11 | Village survival | In progress (15%) | Prove that every placed village survives later writes. The final layout is read back exactly, but earlier changes to mutable plots remain open. |

## Resources and features

| # | Specification | Status | Details and evidence |
| --- | --- | --- | --- |
| 12 | Guaranteed capital resources | Verified | Every player gets the required resources on distinct, owned tiles adjacent to their capital. Imperius gets 2 fruit, Bardur and Elyrion 2 game, Zebasi 1 crop, Kickoo and Aquarion 2 fish, and Cymanti 2 spores. Other tribes have no specified minimum. [Public proofs](../polyfish-rs/verification/aeneas/geometry/V2Public.lean) |
| 13 | Resource placement and fairness | In progress (25%) | Placement, adjustment and trimming terminate and preserve guaranteed starts. Prove eligibility and best-effort balancing of other resources. Equal final yields are not guaranteed. |
| 14 | Ruins, starfish, and lighthouses | In progress (15%) | Feature placement terminates and preserves starts. Prove terrain, clearance, occupancy and version rules for all returned features. |

## Symmetry and returned state

| # | Specification | Status | Details and evidence |
| --- | --- | --- | --- |
| 15 | Rotation decision | In progress (20%) | The slot calculation stays in bounds. Prove that each mirrored index is the exact half-turn of the original. |
| 16 | Symmetric maps | In progress (20%) | Prove which terrain, settlements, resources and features are mirrored, including exceptions for differing tribe quotas. Symmetry applies only in duels. |
| 17 | Complete, consistent board | In progress (75%) | Every tile is readable. The final layout agrees with stored structures, terrain and resources. Consistency of unrelated metadata remains open. |
| 18 | Playable initialization | In progress (70%) | Each player starts with the intended capital, ownership and unit. Starting technology, other attributes and post-load behavior remain open. |
