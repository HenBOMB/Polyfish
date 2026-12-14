# Map generation proof ledger

For the guarantees on a generated board, see [the checklist](mapgen.md) and
[the production proof](../polyfish-rs/verification/aeneas/geometry/V2Public.lean).
The classifier and spacing checks below also serve replay analysis.

## Verified claims

- For every unsigned 64-bit player count, the capital spawn grid has 2 regions
  per axis for 0–4 players, 3 for 5–9, and 4 for 10 or more. The function
  terminates. [`quadrants_per_side`](../polyfish-rs/src/mapgen/quadrants.rs) ·
  [`Spec.capitalQuadrants`](../polyfish-rs/verification/anneal/capital-quadrants/Spec.lean) ·
  [`Proof.verify`](../polyfish-rs/verification/anneal/capital-quadrants/Proof.lean) ·
  [Request](../polyfish-rs/verification/anneal/capital-quadrants/request.json)

- For board widths 11, 14, 16, 18, 20, and 30 and grid sides 2, 3, and 4,
  each capital spawn interval for `0 ≤ region < side` starts at
  `region * floor(width / side) + 2`,
  capped at `width - 3`. The starting coordinate is at least 2 and the function
  terminates.
  [`capital_axis_start`](../polyfish-rs/src/mapgen/capital_geometry.rs) ·
  [`Spec.capitalAxisStart`](../polyfish-rs/verification/anneal/capital-axis-start/Spec.lean) ·
  [`Proof.verify`](../polyfish-rs/verification/anneal/capital-axis-start/Proof.lean) ·
  [Request](../polyfish-rs/verification/anneal/capital-axis-start/request.json)

- For those widths and sides, given that starting coordinate, the exclusive end
  is the greater of
  `(region + 1) * floor(width / side) - 2` and `start + 1`, capped at
  `width - 2`. The interval is nonempty and ends at or before the next start
  when there is a neighboring interval. The function terminates.
  [`capital_axis_end`](../polyfish-rs/src/mapgen/capital_geometry.rs) ·
  [`Spec.capitalAxisEnd`](../polyfish-rs/verification/anneal/capital-axis-end/Spec.lean) ·
  [`Proof.verify`](../polyfish-rs/verification/anneal/capital-axis-end/Proof.lean) ·
  [Request](../polyfish-rs/verification/anneal/capital-axis-end/request.json)

- For widths 11, 14, 16, 18, 20, and 30, every valid tile index, and every
  `usize` player count, the capital classifier terminates and returns the quadrant
  determined by its half-open axis windows, or `None` when either coordinate
  belongs to no window. Given coordinates inside a selected pair of windows,
  checked index arithmetic succeeds and the classifier recovers that quadrant.
  [`capital_spawn_quadrant`](../polyfish-rs/src/mapgen.rs) ·
  [`CapitalBinding.classifier_returns`](../polyfish-rs/verification/aeneas/geometry/CapitalBinding.lean) ·
  [`CapitalBinding.axisDecoder_eq`](../polyfish-rs/verification/aeneas/geometry/CapitalBinding.lean) ·
  [`CapitalBinding.sampled_window_roundtrip`](../polyfish-rs/verification/aeneas/geometry/CapitalBinding.lean) ·
  [`CapitalBinding.sampled_checked_construction`](../polyfish-rs/verification/aeneas/geometry/CapitalBinding.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_capital.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- For every signed 32-bit Chebyshev distance and both spacing and capital flags,
  a capital blocks a village below distance 3. An ordinary village blocks below
  2 with relaxed spacing and below 3 otherwise. A candidate at the threshold is
  allowed. The function terminates.
  [`blocks_village_at_distance`](../polyfish-rs/src/mapgen/placement/village_spacing.rs) ·
  [`Spec.villageSpacing`](../polyfish-rs/verification/anneal/village-spacing/Spec.lean) ·
  [`Proof.verify`](../polyfish-rs/verification/anneal/village-spacing/Proof.lean) ·
  [Request](../polyfish-rs/verification/anneal/village-spacing/request.json)

- The profile compatibility check accepts every input for Legacy. Each other
  profile requires asymmetric Drylands with exactly two players and width 11,
  14, 16, 18, 20, or 30. The village terrain check accepts only Field and
  Forest. Both functions return a Boolean for every input in their Rust types.
  [`MapgenProfile::supports`](../polyfish-rs/src/mapgen/placement.rs) ·
  [`PolyfishPlacement.profile_supports`](../polyfish-rs/verification/aeneas/geometry/PlacementProof.lean) ·
  [`village_terrain_allows`](../polyfish-rs/src/mapgen/placement.rs) ·
  [`PolyfishPlacement.village_terrain_eligible`](../polyfish-rs/verification/aeneas/geometry/PlacementProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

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
  [`PolyfishGeometry.length_square_le`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- Starting from `DotNetRandom::new(seed)` for any signed 32-bit seed, every
  finite sequence of calls to `internal_sample` completes, yielding one integer
  in `[0, 2147483647)` per call.
  [`DotNetRandom::new`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`DotNetRandom::internal_sample`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`PolyfishRandom.new_valid`](../polyfish-rs/verification/aeneas/rng/RngConstructorProof.lean) ·
  [`PolyfishRandom.internal_sample_bounds`](../polyfish-rs/verification/aeneas/rng/RngSampleProof.lean) ·
  [`PolyfishRandom.seeded_samples_bounds`](../polyfish-rs/verification/aeneas/rng/RngSequenceProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/rng/verify.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, starting from
  `DotNetRandom::new(seed)` for any signed 32-bit seed, every finite sequence
  of calls to `internal_sample` completes, yielding one integer in
  `[0, 2147483647)` per call. Applying this result to Rust relies on the
  pinned compiler, Charon, Aeneas, and their models of Rust arithmetic and
  array operations.
  [`DotNetRandom::new`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`DotNetRandom::internal_sample`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`PolyfishRandom.new_valid`](../polyfish-rs/verification/aeneas/rng/RngConstructorProof.lean) ·
  [`PolyfishRandom.internal_sample_bounds`](../polyfish-rs/verification/aeneas/rng/RngSampleProof.lean) ·
  [`PolyfishRandom.seeded_samples_bounds`](../polyfish-rs/verification/aeneas/rng/RngSequenceProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/rng/verify_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, the dense `BoardTiles` initializer helper
  returns an empty row vector. When stored keys equal their zero-based positions,
  appending at the current length with fewer than 900 rows returns no previous payload
  and preserves the positional invariant. For signed 32-bit keys from 0 through 900,
  lookup returns the optional payload at the corresponding position and mutable misses preserve all rows.
  Given the positional invariant and an occupied position in that range, a mutable hit
  returns the current payload and updating the borrow changes only that payload.
  Replacement insertion under the same premises returns the previous payload and changes only that payload.
  The results rely on the pinned compiler, Charon, Aeneas, and its slice and vector models
  with successful allocation. Wrapper default construction and forwarding are bound by source review only.
  Sparse fallback, real `IndexMap` operations, and actual generator execution or reachability
  of these helpers remain separate proof obligations.
  [Dense tile helpers](../polyfish-rs/src/states/board_tiles/indexed.rs) ·
  [`BoardTiles` reviewed wrapper](../polyfish-rs/src/states/board_tiles.rs) ·
  [`BoardTilesDenseProof.empty_exact`](../polyfish-rs/verification/aeneas/geometry/BoardTilesDenseProof.lean) ·
  [`BoardTilesDenseProof.get_exact`](../polyfish-rs/verification/aeneas/geometry/BoardTilesDenseProof.lean) ·
  [`BoardTilesDenseProof.key_at_slot`](../polyfish-rs/verification/aeneas/geometry/BoardTilesDenseProof.lean) ·
  [`BoardTilesDenseProof.get_mut_exact`](../polyfish-rs/verification/aeneas/geometry/BoardTilesDenseProof.lean) ·
  [`BoardTilesDenseProof.get_mut_miss`](../polyfish-rs/verification/aeneas/geometry/BoardTilesDenseProof.lean) ·
  [`BoardTilesDenseProof.append_exact`](../polyfish-rs/verification/aeneas/geometry/BoardTilesDenseProof.lean) ·
  [`BoardTilesDenseProof.replace_exact`](../polyfish-rs/verification/aeneas/geometry/BoardTilesDenseProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_board_tiles_dense_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for `x86_64-unknown-linux-gnu` with default features, public map generation terminates and returns a board satisfying the V2 starting-capital and resource guarantees. The guarantees cover the audited public production, simulator, and explicit-profile entry points under the input conditions of the corresponding theorems.
  [`generate`](../polyfish-rs/src/mapgen.rs) ·
  [`generate_for_simulator`](../polyfish-rs/src/mapgen.rs) ·
  [`generate_with_profile`](../polyfish-rs/src/mapgen.rs) ·
  [`V2.generate_verified`](../polyfish-rs/verification/aeneas/geometry/V2Public.lean) ·
  [`V2.simulator_verified`](../polyfish-rs/verification/aeneas/geometry/V2Public.lean) ·
  [`V2.profile_verified`](../polyfish-rs/verification/aeneas/geometry/V2Public.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_quota.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

## Scope and verification

The Aeneas square geometry, capital classifier, placement decisions, and development integer RNG proofs apply to the pinned Cargo development configuration on x86-64 Linux. The release integer RNG, dense tile and resource storage, starting unit, and public V2 map generation proofs apply to the pinned Cargo release configuration on x86-64 Linux. Deployed binaries require separate verification.

Anneal checks standalone `selected_unit` requests. Each compiles one Rust 2024 source file as a library for `x86_64-unknown-linux-gnu` with overflow checks disabled by default. The receipts apply to those standalone captures and record the compiler settings and assumptions.
