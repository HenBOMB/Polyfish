# Map generation specifications

The claims below cover production functions used during map generation. Each
links to the Rust function, Lean proposition, proof, and Anneal request.
The request defines the compiler target and capture scope.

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

## Scope and verification

These are function-level claims. The generator's selection of inputs, use of
results, random sampling, and final board have separate proof obligations.
The [capital](../polyfish-rs/tests/capital_quadrants.rs) and
[Drylands village](../polyfish-rs/tests/drylands_placement.rs) integration
tests exercise those connections on fixed seeds.

The [Anneal workflow](../.github/workflows/anneal.yml) checks the requests and
records receipts. Anneal is an alpha verifier. Its receipts identify compilation
settings, selected scope, and assumptions.
