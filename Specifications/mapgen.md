# Map generation specifications

The claims below cover production functions used during map generation. Each
links to the Rust entry point, its Lean claim, and the verification unit that
checks it.

## Verified claims

- For every unsigned 64-bit player count, the capital spawn grid has 2 regions
  per axis for 0–4 players, 3 for 5–9, and 4 for 10 or more. The function
  terminates. [`quadrants_per_side`](../polyfish-rs/src/mapgen/quadrants.rs) ·
  [`Spec.capitalQuadrants`](../polyfish-rs/verification/anneal/capital-quadrants/Spec.lean) ·
  [`Proof.verify`](../polyfish-rs/verification/anneal/capital-quadrants/Proof.lean) ·
  [Request](../polyfish-rs/verification/anneal/capital-quadrants/request.json)

- For every signed 32-bit Chebyshev distance and both spacing and capital flags,
  a capital blocks a village below distance 3. An ordinary village blocks below
  2 with relaxed spacing and below 3 otherwise. A candidate at the threshold is
  allowed. The function terminates.
  [`blocks_village_at_distance`](../polyfish-rs/src/mapgen/placement/village_spacing.rs) ·
  [`Spec.villageSpacing`](../polyfish-rs/verification/anneal/village-spacing/Spec.lean) ·
  [`Proof.verify`](../polyfish-rs/verification/anneal/village-spacing/Proof.lean) ·
  [Request](../polyfish-rs/verification/anneal/village-spacing/request.json)

- For every signed 32-bit board size from 1 to 30, radius from 0 to 30, and
  center index from 0 to `size² − 1`, the square-neighborhood helper returns
  exactly the in-bounds cells whose coordinates differ from the center by at
  most the radius on each axis. The result includes the center. Its flat
  indices are strictly increasing in row-major order and contain no duplicates.
  [`get_square_indices`](../polyfish-rs/src/functions.rs) ·
  [`PolyfishGeometry.square_indices_correct`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [`PolyfishGeometry.square_indices_returns`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [`PolyfishGeometry.mem_squareSites`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [`PolyfishGeometry.center_mem_squareSites`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [`PolyfishGeometry.squareSites_index_in_bounds`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [`PolyfishGeometry.squareSites_sorted`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

## Scope and verification

These are function-level claims. The generator's selection of inputs, use of
results, random sampling, and final board have separate proof obligations.
The [capital](../polyfish-rs/tests/capital_quadrants.rs) and
[Drylands village](../polyfish-rs/tests/drylands_placement.rs) integration
tests exercise those connections on fixed seeds.

The [Anneal workflow](../.github/workflows/anneal.yml) checks the requests and
records receipts. Anneal is an alpha verifier. Its receipts identify compilation
settings, selected scope, and assumptions.

The [Aeneas workflow](../.github/workflows/aeneas-geometry.yml) translates the
production geometry helper and checks the resulting Lean model against the
geometry theorems. Its evidence records the pinned translation and proof
toolchains, the axiom audit, and the rejection of a right-edge mutation.
