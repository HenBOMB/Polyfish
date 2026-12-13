# Map generation specifications

The claims below cover production map geometry, sampling, and replay-map
classification. Each links to its Rust entry point, Lean claim, and verification
unit. The capital classifier is used by replay analysis; map generation samples
from the shared capital ranges directly.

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

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, for widths 11, 14, 16, 18,
  20, and 30, every valid tile index and every `usize` player count, the replay
  classifier terminates and returns the quadrant determined by its half-open
  axis windows, or `None` if either coordinate belongs to no window.
  Starting with an already selected valid quadrant and a valid RNG state,
  two draws complete and wrapping row-major arithmetic gives an in-bounds
  index whose replay classification recovers that quadrant. The final RNG
  state is valid. The same result holds starting from `DotNetRandom::new(seed)`
  for every signed 32-bit seed.
  The source binding checks the production draw and flattening sequence.
  It trusts the pinned compiler, Charon and its pretty printer, Aeneas, and
  the local LLBC validator and translator for the floating range. The
  floating-range binding relies on the compiler and Charon for well-formed
  borrows and storage lifetimes.
  [`capital_spawn_quadrant`](../polyfish-rs/src/mapgen.rs) ·
  [`generate_map` draw site](../polyfish-rs/src/mapgen.rs) ·
  [`CapitalBinding.classifier_returns`](../polyfish-rs/verification/aeneas/geometry/CapitalBinding.lean) ·
  [`ReleaseCapitalSampling.captured_release_range_mode`](../polyfish-rs/verification/aeneas/range_sampling/ReleaseCapitalSampling.lean) ·
  [`ReleaseCapitalSampling.sampled_wrapping_construction`](../polyfish-rs/verification/aeneas/range_sampling/ReleaseCapitalSampling.lean) ·
  [`ReleaseCapitalSampling.drawClassify_recovers_quadrant`](../polyfish-rs/verification/aeneas/range_sampling/ReleaseCapitalSampling.lean) ·
  [`ReleaseCapitalSampling.from_seed_recovers_quadrant`](../polyfish-rs/verification/aeneas/range_sampling/ReleaseCapitalSampling.lean) ·
  [Release RNG gate](../polyfish-rs/verification/aeneas/rng/verify_release.py) ·
  [Release range gate](../polyfish-rs/verification/aeneas/range_sampling/verify_release.py) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_capital_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- For a square board of width 1 through 30, rotating any valid row-major tile
  index by 180 degrees returns a valid index whose row and column are reversed.
  A second rotation returns the original index. Both calls terminate. The
  only fixed tile is the center of a board with odd width.
  [`rotated_tile_index`](../polyfish-rs/src/mapgen/symmetry.rs) ·
  [`Spec.tileRotation`](../polyfish-rs/verification/anneal/tile-rotation/Spec.lean) ·
  [`Proof.verify`](../polyfish-rs/verification/anneal/tile-rotation/Proof.lean) ·
  [Request](../polyfish-rs/verification/anneal/tile-rotation/request.json)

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

- For every profile and in-bounds indices on a square board of width 1 through
  30, post-terrain village candidate pruning terminates and keeps exactly the
  candidates at or beyond the profile's Chebyshev spacing threshold of 2 or 3,
  preserving their order and multiplicity. Selecting a listed tile strictly
  reduces the candidate count. Across pruning calls whose selections come from
  their current lists, the selected tiles are pairwise spaced by that threshold,
  and the selection count plus the remaining count is at most the initial count.
  [`get_chebyshev_distance`](../polyfish-rs/src/functions.rs) ·
  [`PolyfishVillagePruning.distance_spec`](../polyfish-rs/verification/aeneas/geometry/VillagePruningProof.lean) ·
  [`MapgenProfile::prune_village_candidates`](../polyfish-rs/src/mapgen/placement.rs) ·
  [`PolyfishVillagePruning.prune_exact`](../polyfish-rs/verification/aeneas/geometry/VillagePruningProof.lean) ·
  [`PolyfishVillagePruning.prune_shrinks`](../polyfish-rs/verification/aeneas/geometry/VillagePruningProof.lean) ·
  [`PolyfishVillagePruning.pruning_trace`](../polyfish-rs/verification/aeneas/geometry/VillagePruningProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_pruning.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the gate's checked Cargo development configuration on x86-64 Linux, for
  a tile count from 0 to 900 and an eligibility callback that returns the
  specified Boolean on each index, the candidate scan terminates and returns
  exactly the accepted indices in row-major order. Given width 1 through 30,
  a tile count of width squared, tile, land-flag and settlement-status slices
  of that length in row-major order, the draw callback `|len| rng.next_index(len)`
  using the captured `DotNetRandom::next_index` from a valid initial RNG state,
  and a tag callback that successfully returns `"village"` on each call,
  `village_writes::place_post_terrain` exhausts its eligible candidate list
  and leaves a valid RNG state. Each selected tile was eligible on input,
  including Chebyshev distance at least 3 from status-2 capital markers.
  Selected pairs meet the profile spacing
  threshold. The phase sets each selected settlement status to 1, sets its
  tile tag to village, and converts its Forest terrain to Field. Other tile
  fields and all unselected tile and settlement entries retain their input
  values. For every profile and the same width range, the lighthouse corner
  helper returns the top-left, top-right, bottom-left and bottom-right
  row-major indices, all within the board. The village placement helper
  selects none of these indices and preserves the tile and settlement entries
  at each one. For a nonnegative signed 32-bit index within the tile and
  settlement-status slices, the captured `ruins::try_place` helper returns
  `None` with the original tile slice when the target has a tag or positive
  settlement status, for any adjacency and tag callbacks. When the adjacency
  callback successfully returns a Boolean for the supplied slices and index
  and the tag callback successfully returns a string, one attempt completes,
  preserves the tile slice length, and leaves every tile outside the target
  index and every tile with positive settlement status unchanged. Given the
  checked village placement result's settlement slice and a row-major tile slice of
  the same board size, an attempt at a recorded selection returns `None`
  with that tile slice unchanged for any callbacks. The captured
  `ruins::place` loop takes tile and settlement-status slices of length
  `tile_count`. Given a valid initial draw state, each draw with that count
  from a valid state must succeed, return an in-bounds index, and leave a valid
  state. The adjacency callback must successfully return a Boolean for
  every tile slice of that length, the supplied settlement-status slice
  and every in-bounds index. The tag callback must successfully return a
  string. Under these premises, the loop completes with the same tile slice
  length, preserves every tile with positive settlement status, and leaves
  a valid draw state. For positive `tile_count` and a valid initial RNG
  state, the seeded theorem satisfies the draw premises using the checked
  development `next_range(0, tile_count)` model. For each tribe, the
  captured `primary_resource` selector returns a tag different from
  `"village"` and `"capital"`.
  [`village_placement::collect`](../polyfish-rs/src/mapgen/village_placement.rs) ·
  [`OuterVillage.collect_exact`](../polyfish-rs/verification/aeneas/geometry/InitialCandidatesProof.lean) ·
  [`OuterVillage.collect_bounds`](../polyfish-rs/verification/aeneas/geometry/InitialCandidatesProof.lean) ·
  [`DotNetRandom::next_index`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`OuterVillage.nextIndex_valid`](../polyfish-rs/verification/aeneas/geometry/OuterVillageRng.lean) ·
  [`village_writes::place_post_terrain`](../polyfish-rs/src/mapgen/village_writes.rs) ·
  [`VillageWrites.mark_exact`](../polyfish-rs/verification/aeneas/geometry/VillageWritesProof.lean) ·
  [`VillageWrites.finish_exact`](../polyfish-rs/verification/aeneas/geometry/VillageWritesProof.lean) ·
  [`BoardVillagePlacement.place_on_board_exact`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`BoardVillagePlacement.place_post_terrain_exact`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`BoardVillagePlacement.place_post_terrain_seeded`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementRng.lean) ·
  [`lighthouses::corners`](../polyfish-rs/src/mapgen/lighthouses.rs) ·
  [`LighthouseCorners.corners_exact`](../polyfish-rs/verification/aeneas/geometry/LighthouseCornersProof.lean) ·
  [`LighthouseCorners.corners_exclude_village_edges`](../polyfish-rs/verification/aeneas/geometry/LighthouseCornersProof.lean) ·
  [`LighthouseCorners.eligible_disjoint_from_corners`](../polyfish-rs/verification/aeneas/geometry/LighthouseCornersProof.lean) ·
  [`LighthouseCorners.placement_excludes_lighthouse_corners`](../polyfish-rs/verification/aeneas/geometry/LighthouseCornersProof.lean) ·
  [`ruins::try_place`](../polyfish-rs/src/mapgen/ruins.rs) ·
  [`RuinTarget.target_excluded_exact`](../polyfish-rs/verification/aeneas/geometry/RuinTargetProof.lean) ·
  [`RuinTarget.target_excluded_at_positive_status`](../polyfish-rs/verification/aeneas/geometry/RuinTargetProof.lean) ·
  [`RuinTarget.try_place_preserves_excluded_tile`](../polyfish-rs/verification/aeneas/geometry/RuinTargetProof.lean) ·
  [`RuinTarget.try_place_preserves_other_tiles`](../polyfish-rs/verification/aeneas/geometry/RuinTargetProof.lean) ·
  [`RuinTarget.try_place_preserves_all_positive_statuses`](../polyfish-rs/verification/aeneas/geometry/RuinTargetProof.lean) ·
  [`RuinTarget.selected_villages_reject_ruin_targets`](../polyfish-rs/verification/aeneas/geometry/RuinTargetProof.lean) ·
  [`ruins::place`](../polyfish-rs/src/mapgen/ruins.rs) ·
  [`RuinPass.place_preserves_settled_tiles`](../polyfish-rs/verification/aeneas/geometry/RuinPassProof.lean) ·
  [`RuinPass.place_seeded_preserves_settled_tiles`](../polyfish-rs/verification/aeneas/geometry/RuinPassRng.lean) ·
  [`primary_resource`](../polyfish-rs/src/mapgen.rs) ·
  [`PrimaryResource.primary_resource_excludes_settlement_tags`](../polyfish-rs/verification/aeneas/geometry/PrimaryResourceProof.lean) ·
  [`generate_map` call sites](../polyfish-rs/src/mapgen.rs) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the gate's checked Cargo development configuration on x86-64 Linux, for
  any profile and board width 1 through 30, the post-terrain collector
  terminates and returns exactly the eligible indices in row-major order.
  The tile count must equal `width²`, and the supplied tile, land-flag, and
  settlement-status slices must each contain exactly `width²` entries in that
  order. An eligible tile has its land flag set and status zero. Legacy
  excludes Mountain terrain, and the other profiles require Field or Forest.
  Ring depth is the distance in tiles to the nearest board edge. DrylandsEdge
  and DenseDrylands allow ring 1 and deeper. Legacy and
  DrylandsSpacing allow ring 2 and deeper, skipping ring 3. In the supplied
  settlement slice, status zero is empty, status 2 is a capital marker, and
  every other nonzero status is an ordinary settlement. Eligible tiles have
  Chebyshev distance at least 3 from every capital marker. Ordinary settlements
  require distance at least 2 for DrylandsSpacing and DenseDrylands, and at
  least 3 for Legacy and DrylandsEdge.
  [`village_eligibility::collect`](../polyfish-rs/src/mapgen/village_eligibility.rs) ·
  [`generate_map` call site](../polyfish-rs/src/mapgen.rs) ·
  [`MapgenProfile::village_candidate_allows`](../polyfish-rs/src/mapgen/placement.rs) ·
  [`VillageEligibility.edge_exact`](../polyfish-rs/verification/aeneas/geometry/VillageEligibilityProof.lean) ·
  [`VillageEligibility.blocks_exact`](../polyfish-rs/verification/aeneas/geometry/VillageEligibilityProof.lean) ·
  [`VillageEligibility.clearance_exact`](../polyfish-rs/verification/aeneas/geometry/VillageEligibilityProof.lean) ·
  [`VillageEligibility.candidate_exact`](../polyfish-rs/verification/aeneas/geometry/VillageEligibilityProof.lean) ·
  [`VillageEligibility.candidate_matches_callback`](../polyfish-rs/verification/aeneas/geometry/VillageEligibilityProof.lean) ·
  [`VillageEligibility.collect_board_exact`](../polyfish-rs/verification/aeneas/geometry/BoardEligibilityProof.lean) ·
  [`VillageEligibility.collected_clearance`](../polyfish-rs/verification/aeneas/geometry/BoardEligibilityProof.lean) ·
  [`VillageEligibility.collected_capital_clearance`](../polyfish-rs/verification/aeneas/geometry/BoardEligibilityProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_eligibility.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, the post-terrain village
  phase terminates for every profile and width 1 through 30. It requires a tile
  count of `width²`, row-major tile, land-flag, and settlement-status slices of
  that length, the draw callback `|len| rng.next_index(len)` using the captured
  `DotNetRandom::next_index` from a valid initial RNG state, and a tag callback
  that successfully returns `"village"` on each call. The collector returns
  the exact eligible indices in row-major order under the profile's land,
  occupancy, terrain, edge, and settlement clearance rules. The phase
  exhausts the candidate list and leaves
  a valid RNG state. Each selected tile was eligible on input and is at
  Chebyshev distance at least 3 from each supplied status-2 capital marker.
  Selected pairs are at distance at least 2 for DrylandsSpacing and DenseDrylands,
  and at least 3 for Legacy and DrylandsEdge. Each selected entry receives
  settlement status 1 and the village tag, and its Forest terrain becomes Field.
  All other fields and unselected tile and settlement entries retain their input
  values. This claim ends at the phase's returned arrays. The generator link
  matches the source call and callback shapes. Whether that branch executes
  with these inputs is a separate proof obligation. The binding trusts the
  pinned compiler, Charon and its pretty printer, Aeneas, and the local LLBC
  validator and translator for the floating range. It relies on the compiler
  and Charon for well-formed borrows and storage lifetimes.
  [`village_writes::place_post_terrain`](../polyfish-rs/src/mapgen/village_writes.rs) ·
  [`generate_map` call site](../polyfish-rs/src/mapgen.rs) ·
  [`DotNetRandom::next_index`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`VillageEligibility.candidate_exact`](../polyfish-rs/verification/aeneas/geometry/VillageEligibilityProof.lean) ·
  [`VillageEligibility.collect_board_exact`](../polyfish-rs/verification/aeneas/geometry/BoardEligibilityProof.lean) ·
  [`VillageEligibility.collected_capital_clearance`](../polyfish-rs/verification/aeneas/geometry/BoardEligibilityProof.lean) ·
  [`OuterVillage.nextIndex_valid`](../polyfish-rs/verification/aeneas/geometry/OuterVillageRng.lean) ·
  [`VillageWrites.mark_exact`](../polyfish-rs/verification/aeneas/geometry/VillageWritesProof.lean) ·
  [`VillageWrites.finish_exact`](../polyfish-rs/verification/aeneas/geometry/VillageWritesProof.lean) ·
  [`BoardVillagePlacement.place_post_terrain_exact`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`BoardVillagePlacement.place_post_terrain_seeded`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementRng.lean) ·
  [Release RNG gate](../polyfish-rs/verification/aeneas/rng/verify_release.py) ·
  [Release range gate](../polyfish-rs/verification/aeneas/range_sampling/verify_release.py) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with
  default features, the captured `village_writes::place_post_terrain` phase covers
  every initially eligible candidate. It takes any profile, width 1 through 30,
  a tile count of `width²`, and row-major tile, land-flag, and settlement-status
  slices of that length. The vector model assumes successful allocation.
  The initial draw state must be valid. Every draw from a
  valid state with a candidate count from 1 through 900 must return an index below
  that count and a valid next state. The same release gate checks those draw
  premises for `DotNetRandom::next_index`. The tag callback must successfully
  return `"village"`. The initial list consists exactly of the indices allowed by
  the input land flag, zero settlement status, and the profile's terrain, edge,
  and settlement clearance rules. After the phase exhausts that list, every
  initial candidate is at Chebyshev distance strictly less than the village spacing
  from a selected site recorded in the phase output. The spacing is 2 for
  DrylandsSpacing and DenseDrylands and 3 for Legacy and DrylandsEdge. The gate uses
  the release phase's capture, RNG and translation assumptions and rejects a proof
  mutation that reduces the coverage radius by one. Generator execution,
  eligibility on final terrain, and coverage in the returned `GameState` require
  separate proofs.
  [`village_writes::place_post_terrain`](../polyfish-rs/src/mapgen/village_writes.rs) ·
  [`VillageEligibility.collect_board_exact`](../polyfish-rs/verification/aeneas/geometry/BoardEligibilityProof.lean) ·
  [`PolyfishVillagePruning.prune_exact`](../polyfish-rs/verification/aeneas/geometry/VillagePruningProof.lean) ·
  [`BoardVillagePlacement.place_post_terrain_exact`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`OuterVillage.nextIndex_valid`](../polyfish-rs/verification/aeneas/geometry/OuterVillageRng.lean) ·
  [`VillageCoverage.trace_covers_or_survives`](../polyfish-rs/verification/aeneas/geometry/VillageCoverageProof.lean) ·
  [`VillageCoverage.phase_covers_initial_eligible`](../polyfish-rs/verification/aeneas/geometry/VillageCoverageProof.lean) ·
  [`VillageCoverage.place_post_terrain_covers_initial_eligible`](../polyfish-rs/verification/aeneas/geometry/VillageCoverageProof.lean) ·
  [Release village coverage Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu`
  with default features, the captured `SettlementHandoff` constructor for
  Drylands retains the supplied settlement vector and disables shaped water
  for every player count and symmetry flag. Each pre-placement mark leaves
  that handoff unchanged for every index and status. The water accessor
  returns no mutable borrow, and its backward model retains the same handoff.
  The placement dispatcher calls its supplied callback with the original
  settlement vector and yields exactly the callback result. The composition
  proves this handoff after any finite sequence of mark calls. If the vector
  is the one returned by the checked Drylands duel initializer, the callback
  receives both status-2 capital markers at their original indices. This
  statement covers the supplied vector and carries the initializer's own
  premises. On recaptured Rust mutations, the gate rejects enabling Drylands
  marks or skipping placement for Drylands. The result relies on the pinned
  compiler, Charon, Aeneas, and its models of vectors and mutable borrows.
  Separate proof obligations cover reaching the dispatcher with that vector
  in the generator, executing terrain and biome logic, what the actual
  placement callback returns, and the final board.
  [`SettlementHandoff`](../polyfish-rs/src/mapgen/settlement_handoff.rs) ·
  [`start_board::initialize`](../polyfish-rs/src/mapgen/start_board.rs) ·
  [Checked Drylands duel initializer](../polyfish-rs/verification/aeneas/geometry/StartBoardProof.lean) ·
  [`DrylandsSettlementHandoff.new_keeps_statuses`](../polyfish-rs/verification/aeneas/geometry/SettlementHandoffProof.lean) ·
  [`DrylandsSettlementHandoff.shape_water_disabled`](../polyfish-rs/verification/aeneas/geometry/SettlementHandoffProof.lean) ·
  [`DrylandsSettlementHandoff.marks_keep_statuses`](../polyfish-rs/verification/aeneas/geometry/SettlementHandoffProof.lean) ·
  [`DrylandsSettlementHandoff.water_cannot_borrow`](../polyfish-rs/verification/aeneas/geometry/SettlementHandoffProof.lean) ·
  [`DrylandsSettlementHandoff.placement_receives_statuses`](../polyfish-rs/verification/aeneas/geometry/SettlementHandoffProof.lean) ·
  [`DrylandsSettlementHandoff.handoff_after_marks`](../polyfish-rs/verification/aeneas/geometry/SettlementHandoffProof.lean) ·
  [Release settlement handoff Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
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

- In the gate's checked Cargo development configuration, for ordered signed
  32-bit endpoints `lo < hi` and a valid RNG state, `next_range` completes,
  returns a value in `[lo, hi)`, and preserves the RNG invariant. When
  `hi ≤ lo`, it returns `lo` and leaves the state unchanged.
  For widths 11, 14, 16, 18, 20, and 30, every `usize` player count, and an
  already selected valid quadrant, two axis draws and checked flattening
  produce an index whose replay classification recovers that quadrant. Both
  draws complete and leave a valid state when starting from any valid RNG
  state, including `DotNetRandom::new(seed)` for every signed 32-bit seed.
  The source binding trusts the pinned compiler, Charon and its pretty
  printer, Aeneas, and the local LLBC validator and translator. It relies
  on the compiler and Charon for well-formed borrows and storage lifetimes.
  [`DotNetRandom::next_range`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`generate_map`](../polyfish-rs/src/mapgen.rs) ·
  [`PolyfishBinary64.nextRange_positive`](../polyfish-rs/verification/aeneas/range_sampling/CertifiedRange.lean) ·
  [`CapturedFloatRange.degenerate_range`](../polyfish-rs/verification/aeneas/range_sampling/CapturedFloatProof.lean) ·
  [`CapturedFloatRange.drawClassify_recovers_quadrant`](../polyfish-rs/verification/aeneas/range_sampling/CertifiedCapital.lean) ·
  [`CapturedFloatRange.from_seed_recovers_quadrant`](../polyfish-rs/verification/aeneas/range_sampling/CertifiedCapital.lean) ·
  [LLBC validator](../polyfish-rs/verification/aeneas/range_sampling/audit_range_llbc.py) ·
  [LLBC translator](../polyfish-rs/verification/aeneas/range_sampling/map_range_slice.py) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/range_sampling/verify_model.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, for ordered signed 32-bit
  endpoints `lo < hi` and a valid RNG state, `next_range` completes, returns an
  integer in `[lo, hi)`, and preserves the RNG invariant. This also holds for
  a call starting from `DotNetRandom::new(seed)` for every signed 32-bit seed.
  When `hi ≤ lo`, it returns `lo` and leaves the state unchanged.
  The source binding trusts the pinned compiler, Charon and its pretty
  printer, Aeneas for the RNG dependency, and the local LLBC validator and
  translator. It relies on the compiler and Charon for well-formed borrows
  and storage lifetimes.
  [`DotNetRandom::next_range`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`DotNetRandom::sample`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`PolyfishBinary64.nextRange_positive`](../polyfish-rs/verification/aeneas/range_sampling/CertifiedRange.lean) ·
  [`CapturedFloatRange.degenerate_range`](../polyfish-rs/verification/aeneas/range_sampling/CapturedFloatProof.lean) ·
  [`PolyfishBinary64.seeded_nextRange_positive`](../polyfish-rs/verification/aeneas/range_sampling/CertifiedRange.lean) ·
  [`PolyfishBinary64.offset_bounds`](../polyfish-rs/verification/aeneas/range_sampling/FloatPositiveRange.lean) ·
  [Release RNG gate](../polyfish-rs/verification/aeneas/rng/verify_release.py) ·
  [LLBC validator](../polyfish-rs/verification/aeneas/range_sampling/audit_range_llbc.py) ·
  [LLBC translator](../polyfish-rs/verification/aeneas/range_sampling/map_range_slice.py) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/range_sampling/verify_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the gate's checked Cargo development configuration on x86-64 Linux, for
  every profile, width 1 through 30, and radius 0 through 2, the list returned
  by the captured `get_square_indices` excludes every index selected by the
  checked post-terrain village placement phase. The center must be an in-bounds
  row-major index whose entry in the phase input settlement slice equals 2.
  The result must satisfy `BoardVillagePlacement.phaseResult` for the same
  width and profile, a tile count of `width²`, and row-major tile, land-flag,
  and settlement-status input slices of that length. For the captured phase
  to establish this result, the initial draw state must be valid. Each draw
  at a length from 1 through 900 from a valid state must succeed, return an
  index below that length, and leave a valid state. The tag callback must
  successfully return `"village"`. The same selection trace accounts for the
  phase's returned tile and settlement writes. Separate proof obligations
  cover generator execution, the correspondence between its capital cells
  and these input markers, the resource loops' target-to-write relations,
  and preservation on the final board.
  [`get_square_indices`](../polyfish-rs/src/functions.rs) ·
  [`village_writes::place_post_terrain`](../polyfish-rs/src/mapgen/village_writes.rs) ·
  [`PolyfishGeometry.square_indices_correct`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [`BoardVillagePlacement.place_post_terrain_exact`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`CapitalResourceSquares.excludes_selected_villages`](../polyfish-rs/verification/aeneas/geometry/CapitalResourceSquaresProof.lean) ·
  [Village placement Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, `DotNetRandom::next_float`
  completes from a valid RNG state and returns valid RNG state. Its state
  projection equals one `internal_sample` call. For the maximum permitted
  raw integer sample `2147483646`, the binary32 result model yields
  `0x3f800000` (`1.0f32`). This witness begins with the raw sample value.
  Its reachability from a seed and the generator's use of the draw are
  separate proof obligations. The source binding trusts the pinned compiler,
  Charon and its pretty printer, Aeneas for the RNG dependency, and the local
  LLBC validators and float models. It relies on the compiler and Charon
  for well-formed borrows and storage lifetimes.
  [`DotNetRandom::next_float`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`DotNetRandom::sample`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`PolyfishNextFloat.nextFloat_valid`](../polyfish-rs/verification/aeneas/range_sampling/NextFloatProof.lean) ·
  [`PolyfishNextFloat.exact_state_projection`](../polyfish-rs/verification/aeneas/range_sampling/NextFloatProof.lean) ·
  [`PolyfishNextFloat.maximum_integer_sample_rounds_to_one`](../polyfish-rs/verification/aeneas/range_sampling/NextFloatProof.lean) ·
  [Release RNG gate](../polyfish-rs/verification/aeneas/rng/verify_release.py) ·
  [Release range gate](../polyfish-rs/verification/aeneas/range_sampling/verify_release.py) ·
  [LLBC validator](../polyfish-rs/verification/aeneas/range_sampling/audit_range_llbc.py) ·
  [LLBC translator](../polyfish-rs/verification/aeneas/range_sampling/map_range_slice.py) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/range_sampling/verify_next_float_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, `board_init::initial_board`
  terminates for Tiny, Small, Normal, Large, Huge, and Massive and returns
  widths 11, 14, 16, 18, 20, and 30 respectively. It returns tile count `width²`
  and tile and land-flag vectors of that length. The tile indices are
  `0` through `width² − 1` in row-major order. Every tile is Ocean with no tag,
  tribe affinity, or original tribe affinity, and every land flag is false.
  For an integer count from 0 through 900, `board_init::empty_settlements`
  terminates with a vector of that length whose entries are all zero.
  A structural check matches the generator's allocation call sites. Their
  execution and the later generator phases are separate proof obligations.
  The binding trusts the pinned compiler, Charon, Aeneas, and its vector
  models, which model successful allocation.
  [`board_init::initial_board`](../polyfish-rs/src/mapgen/board_init.rs) ·
  [`board_init::empty_settlements`](../polyfish-rs/src/mapgen/board_init.rs) ·
  [`generate_map` allocation sites](../polyfish-rs/src/mapgen.rs) ·
  [`InitialBoardProof.initial_board_exact`](../polyfish-rs/verification/aeneas/geometry/InitialBoardProof.lean) ·
  [`InitialBoardProof.empty_settlements_exact`](../polyfish-rs/verification/aeneas/geometry/InitialBoardProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_board_init_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, `capital_writes::stamp_capitals`
  terminates for supplied nonnegative positions within both the tile and land-flag
  slices. The tribe slice must have at least one entry per supplied position,
  and the tag callback must successfully return `"capital"`. In input order,
  the helper sets each supplied tile's terrain to Field, applies the capital tag,
  sets both tribe affinities from the corresponding tribe entry, and sets its
  land flag to true. It preserves tile indices, slice lengths, and all entries
  outside the supplied positions. If a position repeats, its last corresponding
  tribe entry determines both affinities.
  Given nonnegative positions within the settlement slice, `capital_writes::mark_capitals`
  terminates, keeps its length, writes status 2 at those positions, and preserves
  other entries. From a zero-filled settlement slice the result is 2 exactly at
  the supplied positions and zero elsewhere. The generator link checks the call
  and callback shapes in the source. Capital selection, whether the generator
  executes the calls with these inputs, and later board phases are separate proof
  obligations. The binding trusts the pinned compiler, Charon, Aeneas, and its
  slice and integer models.
  [`capital_writes::stamp_capitals`](../polyfish-rs/src/mapgen/capital_writes.rs) ·
  [`capital_writes::mark_capitals`](../polyfish-rs/src/mapgen/capital_writes.rs) ·
  [`generate_map` write sites](../polyfish-rs/src/mapgen.rs) ·
  [`CapitalWritesProof.stamp_capitals_exact`](../polyfish-rs/verification/aeneas/geometry/CapitalWritesProof.lean) ·
  [`CapitalWritesProof.mark_capitals_exact`](../polyfish-rs/verification/aeneas/geometry/CapitalWritesProof.lean) ·
  [`CapitalWritesProof.markers_from_empty`](../polyfish-rs/verification/aeneas/geometry/CapitalWritesProof.lean) ·
  [`CapitalWritesProof.flag_at`](../polyfish-rs/verification/aeneas/geometry/CapitalWritesProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_capital_writes_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the gate's checked Cargo development configuration on x86-64 Linux,
  `resources::visit_unoccupied` completes on a row-major tile slice of length
  `width²` for width 1 through 30, radius 0 through 30, and an in-bounds center
  index. The initial chooser state must be valid. For every terrain and valid
  chooser state, the callback must successfully return an optional string tag
  and leave a valid state. The chooser's inner flag is true exactly when the
  radius is 1. The loop leaves a valid chooser state and preserves
  the tile slice length, every tile outside the captured square, every tile
  with a tag on entry, and all non-tag fields of every tile. The result covers
  one captured invocation of the historical `FnMut` reference writer. The
  generator source calls the separate explicit-state writer. Separate proof obligations cover the
  generator's call sequence, the actual chooser satisfying its premises, the
  other resource passes, and preservation on the final board.
  [`resources::visit_unoccupied`](../polyfish-rs/src/mapgen/resources.rs) ·
  [`get_square_indices`](../polyfish-rs/src/functions.rs) ·
  [`PolyfishGeometry.square_indices_correct`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [`ResourceVisit.visit_preserves_frame`](../polyfish-rs/verification/aeneas/geometry/ResourceVisitProof.lean) ·
  [Village placement Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the gate's checked Cargo development configuration on x86-64 Linux,
  `fairness::inject` completes on a row-major tile slice of length `width²`
  for width 1 through 30 and an in-bounds center index. The input score
  must be at most `i32::MAX - 4`, and the maximum score must be below
  `i32::MAX`. The tag callback must successfully return a string for the
  supplied state. The initial draw state must be valid. For every valid
  draw state and length from 1 through 900, the draw must succeed, return
  an index below that length, and leave a valid state. With these premises,
  the result preserves the tile slice length and every tile outside the
  center's radius-two square, and leaves a valid draw state. Given a valid
  input RNG state, the seeded theorem satisfies the draw premises using the
  checked development `next_index` model. Given a result satisfying
  `BoardVillagePlacement.phaseResult` for the same width and status 2 at the
  center index in that phase's input settlement slice, the helper preserves
  the contents of its selected village indices as they stood on entry to fairness.
  Separate proof obligations cover generator execution, its score computations
  and capital-marker correspondence, prior changes at selected indices, and
  later board phases.
  [`fairness::inject`](../polyfish-rs/src/mapgen/fairness.rs) ·
  [`DotNetRandom::next_index`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`CapitalFairness.inject_preserves_outside`](../polyfish-rs/verification/aeneas/geometry/CapitalFairnessProof.lean) ·
  [`OuterVillage.nextIndex_valid`](../polyfish-rs/verification/aeneas/geometry/OuterVillageRng.lean) ·
  [`CapitalFairness.inject_seeded`](../polyfish-rs/verification/aeneas/geometry/CapitalFairnessRng.lean) ·
  [`CapitalFairness.preserves_selected_villages`](../polyfish-rs/verification/aeneas/geometry/CapitalFairnessPhase.lean) ·
  [Village placement Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the gate's checked Cargo development configuration on x86-64 Linux,
  `starting_resources::place_drylands_from_square` completes for a supplied list of
  at most 900 in-bounds indices, a nonnegative capital index, any signed 32-bit
  required count, and any target terrain. The tag callback must successfully return
  a string for the supplied state. The initial draw state must be valid. For every
  valid draw state and length from 1 through 900, the draw must succeed, return an
  index below that length, and leave a valid state. The result preserves the tile
  slice length and the full contents of the capital tile if present, every tile
  tagged on entry, and every tile outside the supplied list. The final draw state
  is valid. The seeded theorem sequences the captured `get_square_indices` at
  radius one with this helper and uses the checked development `DotNetRandom::next_index`.
  For a row-major tile slice of length `width²`, width 1 through 30, and an in-bounds
  capital, it preserves the same tiles relative to the clipped radius-one square,
  given a valid input RNG state and a successful tag callback. The vector model
  assumes successful allocation. Separate proof obligations cover generator
  execution, its resource count and callback arguments, the presence of earlier
  village tags on entry, and preservation on the final board.
  [`starting_resources::place_drylands_from_square`](../polyfish-rs/src/mapgen/starting_resources.rs) ·
  [`get_square_indices`](../polyfish-rs/src/functions.rs) ·
  [`DotNetRandom::next_index`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`PolyfishGeometry.square_indices_correct`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [`StartingResources.remove_preserves_order`](../polyfish-rs/verification/aeneas/geometry/StartingResourceOrder.lean) ·
  [`StartingResources.place_preserves_tagged`](../polyfish-rs/verification/aeneas/geometry/StartingResourceProof.lean) ·
  [`StartingResources.collect_preserves_membership`](../polyfish-rs/verification/aeneas/geometry/StartingResourceSquareProof.lean) ·
  [`StartingResources.square_preserves_tagged_and_capital`](../polyfish-rs/verification/aeneas/geometry/StartingResourceSquareProof.lean) ·
  [`OuterVillage.nextIndex_valid`](../polyfish-rs/verification/aeneas/geometry/OuterVillageRng.lean) ·
  [`StartingResources.radius_one_seeded`](../polyfish-rs/verification/aeneas/geometry/StartingResourceRng.lean) ·
  [Village placement Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the gate's checked Cargo development configuration on x86-64 Linux,
  `trim_resources::trim_primary` completes on a row-major tile slice of length
  `width²` for width 1 through 30 and an in-bounds capital index. The matching
  callback must successfully return a Boolean for each queried tag. The initial draw state
  must be valid. For every valid draw state and length from 1 through 900, the
  draw must succeed, return an index below that length, and leave a valid state.
  With these premises, the result preserves the tile slice length and the full
  contents of every tile outside the clipped radius-one square. If the callback
  returns true only at permitted positions, the full contents of every tile at
  the other positions are also preserved. The final draw state is valid.
  For a valid initial RNG state and a matching callback that succeeds for every
  optional tag, the seeded theorem uses the checked development
  `DotNetRandom::next_index`. Given a checked `BoardVillagePlacement.phaseResult`
  for the same width and status 2 at the capital index in that phase's input
  settlement slice, it preserves the full contents at the selected village
  indices as they stood on entry to this trim. The vector model assumes
  successful allocation. Separate proof obligations cover the generator's
  per-capital call sequence, its capital-marker correspondence and matching
  callback, and preservation on the final board.
  [`trim_resources::trim_primary`](../polyfish-rs/src/mapgen/trim_resources.rs) ·
  [`get_square_indices`](../polyfish-rs/src/functions.rs) ·
  [`DotNetRandom::next_index`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`PolyfishGeometry.square_indices_correct`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [`BoardVillagePlacement.phaseResult`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`PrimaryTrim.clear_preserves`](../polyfish-rs/verification/aeneas/geometry/PrimaryTrimProof.lean) ·
  [`PrimaryTrim.collect_sound`](../polyfish-rs/verification/aeneas/geometry/PrimaryTrimSquare.lean) ·
  [`PrimaryTrim.trim_preserves`](../polyfish-rs/verification/aeneas/geometry/PrimaryTrimSquare.lean) ·
  [`CapitalResourceSquares.excludes_selected_villages`](../polyfish-rs/verification/aeneas/geometry/CapitalResourceSquaresProof.lean) ·
  [`OuterVillage.nextIndex_valid`](../polyfish-rs/verification/aeneas/geometry/OuterVillageRng.lean) ·
  [`PrimaryTrim.trim_seeded_preserves_selected`](../polyfish-rs/verification/aeneas/geometry/PrimaryTrimPhase.lean) ·
  [Village placement Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo development and release configurations on
  `x86_64-unknown-linux-gnu` with default features,
  `EarlyResourceCarry.run` is a Lean sequence that runs supplied ordered lists
  of starting resource, settlement visit, fairness, and primary trim jobs in
  that order. The release gate captures production village placement, the square
  helper, and those four resource writers together and checks the sequence
  against that capture. The modeled settlement step uses the historical `FnMut` writer as a reference.
  The generator source calls the separate explicit-state writer. The width must be 1 through 30, and the placement input
  tile and settlement slices must each have length `width²`. The sequence starts with
  the output tiles of a checked `BoardVillagePlacement.phaseResult` at that
  width and tile count. The supplied visit centers must equal the row-major
  list of positions with positive status in that placement output. Each
  captured settlement visit runs radius one followed by radius two and passes
  the updated chooser state from the first visit to the second. Preparing the
  chooser must succeed and retain the incoming
  RNG for every current tile slice of that length, in-bounds center, and valid
  RNG state. For every valid chooser state, both inner flags and every terrain,
  the chooser must successfully return an optional string tag and leave a valid
  RNG state. The initial resource RNG must be valid. The sequence uses the
  checked `next_index` from the same configuration for the supplied starting
  resource, fairness, and trim jobs. Each job center must be in bounds. Every
  fairness and trim center must have status 2 in the placement input settlement slice. Each
  fairness score must be at most `i32::MAX - 4`, and its maximum score must be
  below `i32::MAX`. The starting resource and fairness tag callbacks must
  successfully return strings for the supplied states, and each trim matcher
  must succeed for every optional tag. The sequence completes in the Lean
  model, whose vector operations assume successful allocation. It retains the
  tile slice length and a valid RNG state, and preserves the full placement output
  tile at each position whose settlement status changed from 0 to 1. Separate
  proof obligations cover the generator's actual dispatch, jobs and callback
  implementations, and final board materialization.
  [`EarlyResourceCarry.run`](../polyfish-rs/verification/aeneas/geometry/EarlyResourceCarry.lean) ·
  [`starting_resources::place_drylands_from_square`](../polyfish-rs/src/mapgen/starting_resources.rs) ·
  [`resources::visit_settlement`](../polyfish-rs/src/mapgen/resources.rs) ·
  [`fairness::inject`](../polyfish-rs/src/mapgen/fairness.rs) ·
  [`trim_resources::trim_primary`](../polyfish-rs/src/mapgen/trim_resources.rs) ·
  [`get_square_indices`](../polyfish-rs/src/functions.rs) ·
  [`DotNetRandom::next_index`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`PolyfishGeometry.square_indices_correct`](../polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean) ·
  [`OuterVillage.nextIndex_valid`](../polyfish-rs/verification/aeneas/geometry/OuterVillageRng.lean) ·
  [`BoardVillagePlacement.phaseResult`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`StartingResources.radius_one_seeded`](../polyfish-rs/verification/aeneas/geometry/StartingResourceRng.lean) ·
  [`CapitalFairness.inject_seeded`](../polyfish-rs/verification/aeneas/geometry/CapitalFairnessRng.lean) ·
  [`PrimaryTrim.trim_preserves`](../polyfish-rs/verification/aeneas/geometry/PrimaryTrimSquare.lean) ·
  [`SettlementResource.visit_settlement_exact`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceProof.lean) ·
  [`SettlementResource.visit_settlement_preserves`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceProof.lean) ·
  [`EarlyResourceCarry.phase_carry`](../polyfish-rs/verification/aeneas/geometry/EarlyResourceCarry.lean) ·
  [Release resource Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [Village placement Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with
  default features, the captured `settlement_centers::collect` takes a count
  from 0 through 900 and a settlement status slice of that length. It returns
  each index with strictly positive status once, in row-major order. The
  collector takes no RNG. The release gate captures the collector with the
  placement and resource writers, audits the generator source call and
  visit-loop shape, and checks that the collector proof rejects a recaptured
  predicate that skips status 1. The Lean schedule theorem calls the captured
  collector on the settlement slice of a checked
  `BoardVillagePlacement.phaseResult` and passes the resulting list to
  `EarlyResourceCarry.run`. Its width must be 1 through 30, the tile count must
  be `width²`, and the placement input tile and settlement slices must have
  that length. It takes a valid initial resource RNG and supplied ordered lists
  of starting resource, fairness, and primary trim jobs. Each job center must
  be in bounds. Every fairness and trim center must have status 2 in the
  placement input settlement slice. Each fairness score must be at most
  `i32::MAX - 4`, and its maximum score must be below `i32::MAX`. Preparing the
  chooser must succeed and retain the incoming RNG for every current tile slice
  of that length, in-bounds center, and valid RNG state. For every chooser state
  with valid RNG, both inner flags, and every terrain, the chooser must
  successfully return an optional string tag and leave a valid RNG state.
  Starting resource and fairness tag callbacks must successfully return
  strings for the supplied states, and trim matchers must succeed for every
  optional tag. The Lean sequence completes, retains the tile slice length and
  a valid RNG state, and preserves the full placement output tile at each
  position whose settlement status changed from 0 to 1. The vector model
  assumes successful allocation. Separate proof obligations cover generator
  dispatch and its placement inputs and resource RNG, the correspondence of
  its job lists and capital markers, its chooser preparation and callbacks,
  later writes, and final board materialization and lookup.
  [`settlement_centers::collect`](../polyfish-rs/src/mapgen/settlement_centers.rs) ·
  [`generate_map` settlement visit call site](../polyfish-rs/src/mapgen.rs) ·
  [`village_placement::collect`](../polyfish-rs/src/mapgen/village_placement.rs) ·
  [`OuterVillage.collect_exact`](../polyfish-rs/verification/aeneas/geometry/InitialCandidatesProof.lean) ·
  [`BoardVillagePlacement.phaseResult`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`EarlyResourceCarry.phase_carry`](../polyfish-rs/verification/aeneas/geometry/EarlyResourceCarry.lean) ·
  [`SettlementCenters.collect_exact`](../polyfish-rs/verification/aeneas/geometry/SettlementCentersProof.lean) ·
  [`EarlyResourceSchedule.phase_carry`](../polyfish-rs/verification/aeneas/geometry/EarlyResourceSchedule.lean) ·
  [Release settlement schedule Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with
  default features, the gate captures `resource_rolls::field` and
  `resource_rolls::single` with their shared helper. The validator checks the
  captured instruction shapes and the promoted `"fruit"` literal. On recaptured
  Rust mutations, the opcode audit rejects an inclusive fruit comparison and
  the exact instruction snapshot check rejects a counter increment of two. The
  lowering trusts the pinned compiler, Charon and its pretty printer for the
  instructions and storage lifetimes, and the local LLBC validator and
  translator. It uses `Float32.Model` from the checksum-pinned Lean 4.36.0
  `Init.Data.Float.Model` library for IEEE binary32 ordered less-than and
  round-to-nearest, ties-to-even addition, with canonical NaN in the model.
  Borrowed UTF-8 tags are modeled as Lean strings, and release `usize` is modeled
  by wrapping `UInt64`. Given a supplied sample and two thresholds, the Field
  helper returns `Some("fruit")` when the sample is strictly below the fruit
  threshold. Otherwise it returns the supplied farm tag when the sample is
  strictly below the binary32 sum of the two thresholds, or `None`. Given a
  sample and one threshold, the single-threshold helper returns the supplied
  tag when the sample is strictly below that threshold, or `None`. With
  `count.toNat + 1 < 2^64`, each helper increments the supplied count by one
  exactly when it takes a tag branch whose count flag is true, and otherwise
  retains the count. Each cap theorem bounds the next count
  by `max(3, count)` given a nonnegative finite sample. When the incoming count
  is at least 3, each true count flag requires its corresponding input threshold
  to equal positive zero. The Field cap theorem also requires the fruit threshold
  to be positive zero or the modeled binary32 product of `0.06f32` or `0.18f32`
  with one of `0.1f32`, `0.5f32`,
  `1.0f32`, `1.5f32`, or `2.0f32`. The generator link audits the source shape of
  the roll calls. Separate proof obligations cover the actual chooser and its
  preparation, probability lookup and multiplication, composition with the
  captured `next_float`, the real cap and count inputs, and conversion of
  borrowed tags to owned strings.
  [`resource_rolls::field`](../polyfish-rs/src/mapgen/resource_rolls.rs) ·
  [`resource_rolls::single`](../polyfish-rs/src/mapgen/resource_rolls.rs) ·
  [`generate_map` resource roll call sites](../polyfish-rs/src/mapgen.rs) ·
  [`ResourceRoll.field_exact`](../polyfish-rs/verification/aeneas/range_sampling/ResourceRollProof.lean) ·
  [`ResourceRoll.single_exact`](../polyfish-rs/verification/aeneas/range_sampling/ResourceRollProof.lean) ·
  [`ResourceRoll.field_count_step`](../polyfish-rs/verification/aeneas/range_sampling/ResourceRollProof.lean) ·
  [`ResourceRoll.single_count_step`](../polyfish-rs/verification/aeneas/range_sampling/ResourceRollProof.lean) ·
  [`ResourceRoll.field_primary_cap`](../polyfish-rs/verification/aeneas/range_sampling/ResourceRollProof.lean) ·
  [`ResourceRoll.single_primary_cap`](../polyfish-rs/verification/aeneas/range_sampling/ResourceRollProof.lean) ·
  [Captured roll instructions](../polyfish-rs/verification/aeneas/range_sampling/ResourceRolls.llbc.txt) ·
  [Resource roll validator and translator](../polyfish-rs/verification/aeneas/range_sampling/render_resource_rolls.py) ·
  [Pinned Lean and capture tools](../.github/actions/setup-aeneas/action.yml) ·
  [Release resource roll Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with
  default features, the gate captures the production typed probability table,
  multiplication and cap wrappers, and ordered counting loop. The probability
  model returns a nonnegative finite value for each typed resource, tribe, and
  inner flag. The cap substitutes positive binary32 zero when the supplied count
  flag is true and the count is at least the captured cap of 3, and otherwise
  retains the supplied threshold. The fruit threshold before and after the cap
  belongs to the roll proof's admissible set. The release gate recaptures
  multiplication changed to addition and a cap of 4 and requires distinct
  instruction and constant diagnostics. The lowering trusts the pinned compiler,
  Charon and its pretty printer for instructions, borrows and storage lifetimes,
  Aeneas for translated Rust, and the local validators and translators. The
  arithmetic uses the checksum-pinned Lean 4.36.0 `Init.Data.Float.Model` library,
  including the binary64 sample model and binary32 narrowing, multiplication,
  addition and ordered comparison. The multiplication wrapper relies on the
  standard-library bit reinterpretation semantics of the pinned sysroot
  `core::f32::from_bits` declaration identified by the validator. The modeled tags
  are Lean strings and the release roll counts are wrapping `UInt64` values. With
  a valid input RNG state, the release `next_float` model completes with a
  nonnegative finite sample and a valid state. The chooser gate requires that draw
  evidence from the same commit, run, and attempt. The Lean Field composition
  takes a supplied farm kind and uses the typed probabilities, cap and roll. The
  single composition takes a supplied probability and uses the cap and roll. With
  valid RNG and supplied count flags, the Field composition requires a farm tag of
  `crop` or `spores`, and the single composition requires a tag of `game`,
  `metal`, or `fish`. Each completes, preserves RNG validity, bounds the returned
  count by `max(3, count)`, and projects exactly the RNG state of one
  `internal_sample` call. Any returned tag belongs to `{fruit, crop, spores, game,
  metal, fish}`, which excludes village and capital tags. Given in-bounds indices
  and a matcher that succeeds and returns the specified predicate for every input
  tag, the counting loop returns the number of matches in the supplied ordered
  site list, including repeated indices. The combined Lean preparation and Field
  model uses a square of radius one, a width from 1 through 30, an in-bounds
  center, and a tile slice of length width squared. With the matcher and Field
  premises and successful allocation of the site vector, it completes with count
  at most 9, valid RNG, and the same tag restriction. The generator link binds
  helper call sites by source shape. Separate proof obligations cover the public
  string-to-resource adapter, the actual generator terrain dispatch and its
  callbacks, the empty-primary-resource branch, the preparation radius, matcher
  and count flags, correspondence of the real chooser probabilities, tags, counts
  and RNG, conversion to owned strings, and the resulting board.
  [Typed resource probability and cap](../polyfish-rs/src/mapgen/resource_probability.rs) ·
  [`resource_preparation::count_matching`](../polyfish-rs/src/mapgen/resource_preparation.rs) ·
  [`generate_map` resource choice call sites](../polyfish-rs/src/mapgen.rs) ·
  [`ResourceProbability.fruit_threshold`](../polyfish-rs/verification/aeneas/range_sampling/ResourceProbabilityProof.lean) ·
  [`ResourceProbability.capped_fruit_threshold`](../polyfish-rs/verification/aeneas/range_sampling/ResourceProbabilityProof.lean) ·
  [`ResourceProbability.probability_nonnegative_finite`](../polyfish-rs/verification/aeneas/range_sampling/ResourceProbabilityProof.lean) ·
  [`ResourceSample.next_float_nonnegative_finite`](../polyfish-rs/verification/aeneas/range_sampling/ResourceSampleProof.lean) ·
  [`ResourceChoice.field_carry`](../polyfish-rs/verification/aeneas/range_sampling/ResourceChoiceProof.lean) ·
  [`ResourceChoice.single_carry`](../polyfish-rs/verification/aeneas/range_sampling/ResourceChoiceProof.lean) ·
  [`ResourceChoice.draw_outcome_state`](../polyfish-rs/verification/aeneas/range_sampling/ResourceChoiceProof.lean) ·
  [`ResourceChoice.field_state`](../polyfish-rs/verification/aeneas/range_sampling/ResourceChoiceProof.lean) ·
  [`ResourceChoice.resource_tags_exclude_settlements`](../polyfish-rs/verification/aeneas/range_sampling/ResourceChoiceProof.lean) ·
  [`ResourcePreparation.count_exact`](../polyfish-rs/verification/aeneas/geometry/ResourcePreparationProof.lean) ·
  [`ResourcePreparation.radius_one_count`](../polyfish-rs/verification/aeneas/geometry/ResourcePreparationProof.lean) ·
  [`PreparedField.draw_carry`](../polyfish-rs/verification/aeneas/geometry/PreparedFieldProof.lean) ·
  [Probability wrapper validator and translator](../polyfish-rs/verification/aeneas/range_sampling/render_resource_probability.py) ·
  [Pinned Lean and capture tools](../.github/actions/setup-aeneas/action.yml) ·
  [Release next-float Aeneas gate](../polyfish-rs/verification/aeneas/range_sampling/verify_next_float_release.py) ·
  [Release resource choice Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with
  default features, the gate captures the production `resource_chooser::prepare`
  and `resource_chooser::choose` helpers. For a square of width 1 through 30, an
  in-bounds center, and a tile slice of length width squared, preparation returns
  zero for an empty primary tag. Otherwise it counts exactly the present tags with
  the same UTF-8 bytes as the supplied primary tag in the radius-one square.
  Preparation requires each present tile tag to have byte length at most
  `usize::MAX` and assumes successful site-vector allocation. Its result is at
  most 9. The chooser's Field branch uses fruit and either spores for Cymanti or
  crop for every other tribe. Forest uses game, Mountain uses metal, and Water
  uses fish. The fruit, farm, game, and fish count flags are true exactly when the
  inner flag is true and the corresponding tag bytes equal the supplied primary
  tag. The release gate recaptures a mutation that uses the inner flag alone for
  fruit and requires the exact plan theorem to reject it. The capture passes the
  typed thresholds, tags, count, and flags to the roll models, using the cap
  wrapper for Field, Forest, and Water. Field, Forest, Mountain, and Water each
  use one modeled `next_float` call. Mountain uses its uncapped threshold and
  retains the supplied count. The other terrains return no tag with unchanged RNG
  and count. Starting with valid RNG, the chooser completes, leaves valid RNG, and
  returns a count at most `max(3, count)`. Any returned owned tag belongs to
  `{fruit, crop, spores, game, metal, fish}`. The preparation followed by one
  chooser call gives the same tag and RNG guarantees with a count at most 9 under
  the preparation and chooser premises. The binding trusts the pinned compiler,
  Charon, Aeneas and the local model wiring. The gate checks the pinned sysroot
  sources for byte equality, emptiness, borrowing string bytes, and copying a
  borrowed tag into an owned string. The model trusts the standard-library
  byte-copy and byte-view semantics, including the transitive `str::to_owned`
  implementation in `alloc/src/str.rs` and the UTF-8 view in
  `core/src/str/converts.rs`. Owned-tag conversion assumes successful string
  allocation. The opaque numeric and RNG calls are linked to the checked
  probability, cap, binary32 roll and same-attempt `next_float` models. The float
  bridge relies on the checksum-pinned Lean binary64 and binary32 models and the
  standard-library `f32::from_bits` semantics. The counter bridge uses the roll
  model's wrapping `UInt64` representation for 64-bit `usize`. The generator
  source guard checks the reviewed preparation and chooser calls and their
  arguments. The helper proofs start with supplied inputs. Separate proof
  obligations cover reachability through the generator's enclosing control flow,
  its actual inputs and resource RNG, the complete generator resource phases, and
  the final board.
  [`resource_chooser::prepare`](../polyfish-rs/src/mapgen/resource_chooser.rs) ·
  [`resource_chooser::choose`](../polyfish-rs/src/mapgen/resource_chooser.rs) ·
  [Reviewed generator chooser call sites](../polyfish-rs/src/mapgen.rs) ·
  [`ResourceChooserWiring.plan_exact`](../polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean) ·
  [`ResourceChooserWiring.matches_primary_exact`](../polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean) ·
  [`ResourceChooserWiring.prepare_exact`](../polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean) ·
  [`ResourceChooserWiring.own_borrowed_resource`](../polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean) ·
  [`ResourceChooserWiring.choose_wiring`](../polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean) ·
  [`ResourceChooserWiring.choose_carry`](../polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean) ·
  [`ResourceChooserWiring.choose_skips`](../polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean) ·
  [`ResourceChooserWiring.prepare_then_choose`](../polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean) ·
  [Chooser model wiring](../polyfish-rs/verification/aeneas/geometry/ResourceWiringPrimitives.lean) ·
  [Chooser capture and sysroot validator](../polyfish-rs/verification/aeneas/geometry/render_chooser_wiring.py) ·
  [Pinned Lean and capture tools](../.github/actions/setup-aeneas/action.yml) ·
  [Release resource chooser wiring Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the gate's checked Cargo development configuration on x86-64 Linux,
  `starfish::place` completes on a tile slice of length `tile_count` for any
  signed 32-bit requested starfish count under the following premises. The
  initial draw state must be valid. A draw at `tile_count` must succeed from
  every valid draw state, return an index in `[0, tile_count)`, and leave a valid
  state. The proximity callback must successfully return a Boolean for every
  tile slice of the same length and every index in that range. The tag callback
  must successfully return a string for the supplied state. The result preserves
  the tile slice length, all non-tag fields of every tile, and the full contents
  of every tile tagged on entry. The final draw state is valid. For a positive
  `tile_count` and a valid input RNG state, the seeded theorem satisfies the draw
  premise with the checked development `DotNetRandom::next_range(0, tile_count)`.
  This covers one captured pass. Separate proof obligations cover generator
  dispatch, the supplied count and callback behavior, and preservation on the
  final board.
  [`starfish::place`](../polyfish-rs/src/mapgen/starfish.rs) ·
  [`DotNetRandom::next_range`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`Starfish.try_place_preserves_tagged`](../polyfish-rs/verification/aeneas/geometry/StarfishProof.lean) ·
  [`Starfish.place_preserves_tagged`](../polyfish-rs/verification/aeneas/geometry/StarfishProof.lean) ·
  [`Starfish.place_seeded_preserves_tagged`](../polyfish-rs/verification/aeneas/geometry/StarfishRng.lean) ·
  [Village placement Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features,
  `quadrant_capitals::filter_candidates` terminates for every input vector of
  signed 32-bit `(quadrant, score)` pairs and every signed 32-bit threshold.
  It returns one quadrant per pair whose score is greater than or equal to
  the threshold, preserving input order and repetitions. Computing the supplied
  scores and threshold, choosing or sampling a quadrant, and generator execution
  are separate proof obligations. The result relies on the pinned compiler,
  Charon, Aeneas, and its integer and vector models. The vector model assumes
  successful allocation.
  [`quadrant_capitals::filter_candidates`](../polyfish-rs/src/mapgen/quadrant_capitals.rs) ·
  [`QuadrantFilterProof.filter_exact`](../polyfish-rs/verification/aeneas/geometry/QuadrantFilterProof.lean) ·
  [`QuadrantFilterProof.filter_retains_witness`](../polyfish-rs/verification/aeneas/geometry/QuadrantFilterProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_quadrant_filter_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the gate's checked Cargo development configuration on x86-64 Linux,
  `lighthouses::place` completes on a row-major tile slice of length `width²`
  for widths 1 through 30. Below version 114 it returns the unchanged slice.
  At version 114 and above, the tag callback must successfully return the
  specified string for the supplied state. The helper sets that tag at the
  four corner indices, keeps all other fields and entries unchanged, and
  preserves the slice length. Given a result satisfying
  `BoardVillagePlacement.phaseResult` for the same width, the helper preserves
  the contents of the selected village indices as they stood on entry to the
  lighthouse pass. Generator execution and later board phases remain separate
  proof obligations.
  [`lighthouses::place`](../polyfish-rs/src/mapgen/lighthouses.rs) ·
  [`LighthouseWrites.place_exact`](../polyfish-rs/verification/aeneas/geometry/LighthouseWritesProof.lean) ·
  [`LighthouseWrites.place_preserves_selected`](../polyfish-rs/verification/aeneas/geometry/LighthouseWritesProof.lean) ·
  [Village placement Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo development and release configurations on
  `x86_64-unknown-linux-gnu` with default features,
  `AsymmetricTail.run` is a Lean sequence of the captured ruin, starfish, and
  lighthouse helpers in that order. The release gate captures the production
  village placement phase and these three writers together and checks the
  composition against that capture. The sequence passes a zero ruin water limit,
  threads one draw state through both random stages, and takes the ruin and
  starfish counts and lighthouse version as inputs. The width must be 1 through
  30, and the placement input tile and settlement slices and the tail input tile
  slice must each have length `width²`. The sequence assumes a checked
  `BoardVillagePlacement.phaseResult` for the same profile, width, and `width²`
  tile count and uses its output settlement slice. That result identifies the selected village positions
  exactly by settlement changes from 0 to 1. At every such position the tail
  input tile must equal the recorded finished tile in the placement result.
  The initial tail draw state must be valid. A draw at `width²` from every valid
  state must succeed, return an in-bounds index, and leave a valid state. For
  every current tile slice of that length and every in-bounds index, the ruin and
  starfish proximity callbacks must successfully return a Boolean. The ruin
  callback receives the placement output settlement slice. The ruin and starfish
  tag callbacks must succeed, and at version 114 and above the lighthouse callback
  must return the supplied tag. With these premises, the sequence completes,
  retains the tile slice length and a valid draw state, and keeps each selected
  village tile equal to its recorded finished tile. Separate proof obligations
  cover generator dispatch and its actual call sequence and arguments, the carry
  through earlier resource passes, and final structure materialization and lookup.
  The result relies on the pinned compiler, Charon, Aeneas, and its models of
  integer arithmetic and slices.
  [`AsymmetricTail.run`](../polyfish-rs/verification/aeneas/geometry/AsymmetricTailProof.lean) ·
  [`village_writes::place_post_terrain`](../polyfish-rs/src/mapgen/village_writes.rs) ·
  [`ruins::place`](../polyfish-rs/src/mapgen/ruins.rs) ·
  [`starfish::place`](../polyfish-rs/src/mapgen/starfish.rs) ·
  [`lighthouses::place`](../polyfish-rs/src/mapgen/lighthouses.rs) ·
  [`BoardVillagePlacement.phaseResult`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`BoardVillagePlacement.place_post_terrain_exact`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`RuinPass.place_preserves_settled_tiles`](../polyfish-rs/verification/aeneas/geometry/RuinPassProof.lean) ·
  [`Starfish.place_preserves_tagged`](../polyfish-rs/verification/aeneas/geometry/StarfishProof.lean) ·
  [`LighthouseWrites.place_exact`](../polyfish-rs/verification/aeneas/geometry/LighthouseWritesProof.lean) ·
  [`AsymmetricTail.late_writers_preserve_protected`](../polyfish-rs/verification/aeneas/geometry/AsymmetricTailProof.lean) ·
  [`AsymmetricTail.phase_positions_are_protected`](../polyfish-rs/verification/aeneas/geometry/AsymmetricTailProof.lean) ·
  [`AsymmetricTail.late_writers_preserve_selected`](../polyfish-rs/verification/aeneas/geometry/AsymmetricTailProof.lean) ·
  [Release village Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [Village placement Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo development and release configurations on x86-64 Linux,
  with default features, `VillagePreservation.run` is a Lean sequence that runs
  starting resource, settlement visit, fairness, and primary trim jobs followed
  by the captured ruin, starfish, and lighthouse writers in that order.
  Each gate checks the composition against one capture of the board and writer
  helpers, with separately checked RNG models from the same profile.
  The width must be 1 through 30. The tile count must be `width²`, and
  the placement input tile and settlement slices must have that length. One
  checked `BoardVillagePlacement.phaseResult` for the supplied profile, width,
  and tile count provides the early sequence's tiles and valid RNG. The late
  writers receive the updated tiles and RNG, and the same placement result's
  output settlement slice. The early proof establishes their tile carry premise
  at positions whose settlement status changed from 0 to 1. The resource job
  lists are supplied. Visit centers must equal the row-major list of positions
  with positive status in the placement output. Preparing the chooser must
  succeed and retain the incoming RNG for every current tile slice of that
  length, in-bounds center, and valid RNG state. For every valid chooser state,
  both inner flags, and every terrain, the chooser must successfully return an
  optional string tag and leave a valid RNG state. Starting resource, fairness,
  and trim jobs use the profile's checked `next_index`. Those job centers must
  be in bounds. Every fairness and trim center must have status 2 in the
  placement input settlement slice. Each fairness score is at most
  `i32::MAX - 4`, and its maximum score is below `i32::MAX`. The starting
  resource and fairness tag callbacks must successfully return strings for the
  supplied states, and trim matchers must succeed for every optional tag. The
  late sequence takes the ruin and starfish counts and lighthouse version as
  inputs. It uses a zero ruin water limit and the profile's checked
  `next_range(0, tile_count)` for the two random stages. For every current tile
  slice of that length and every in-bounds index, the ruin and starfish proximity callbacks
  must successfully return a Boolean. The ruin callback receives the placement
  output settlement slice. The ruin and starfish tag callbacks must successfully
  return strings for the supplied states, and at version 114 and above the
  lighthouse callback must return the supplied tag. With these premises, the
  sequence completes in the Lean model, whose vector operations assume
  successful allocation. It retains the tile slice length and a valid RNG state,
  and preserves the full placement output tile record at each position whose
  settlement status changed from 0 to 1. Separate proof obligations cover
  generator dispatch and the actual job lists, capital markers, arguments and
  callbacks, and final board materialization and lookup.
  [`VillagePreservation.run`](../polyfish-rs/verification/aeneas/geometry/VillagePreservationProof.lean) ·
  [`BoardVillagePlacement.phaseResult`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`EarlyResourceCarry.phase_carry`](../polyfish-rs/verification/aeneas/geometry/EarlyResourceCarry.lean) ·
  [`AsymmetricTail.late_writers_preserve_selected`](../polyfish-rs/verification/aeneas/geometry/AsymmetricTailProof.lean) ·
  [`DotNetRandom::next_range`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`PolyfishBinary64.nextRange_positive`](../polyfish-rs/verification/aeneas/range_sampling/CertifiedRange.lean) ·
  [`VillagePreservation.preserves_selected`](../polyfish-rs/verification/aeneas/geometry/VillagePreservationProof.lean) ·
  [Release village Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [Village placement Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, `structure_tag::from_tag`
  terminates for every modeled Rust `&str`. The exact tags `village` and `capital`
  return `Some` with type `Village`, `lighthouse` returns `Some` with type `Lighthouse`,
  and `ruin` returns `Some` with type `Ruin`. Each returned structure has `level` and
  `founded` both zero. All other strings return `None`. The binding trusts the pinned
  compiler, Charon, Aeneas, and the gate's replacement of its opaque Rust `str` equality
  declaration with equality of Aeneas byte slices, based on the pinned Rust
  `str` equality and `as_bytes` implementations. The proof covers classifier return values.
  Generator execution and materialization and lookup through `BoardStructures` remain separate proof obligations.
  [`structure_tag::from_tag`](../polyfish-rs/src/mapgen/structure_tag.rs) ·
  [`StructureTagProof.from_tag_exact`](../polyfish-rs/verification/aeneas/geometry/StructureTagProof.lean) ·
  [`StructureTagProof.village_constructor`](../polyfish-rs/verification/aeneas/geometry/StructureTagProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_structure_tag_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, the score scan in
  `quadrant_capitals::candidates` terminates for a square board of width 2
  through 30, a 2×2 quadrant grid with span `floor(width / 2)`, and a supplied
  capital slice whose indices satisfy `0 ≤ index < width²`. Starting with an
  empty score vector, the scan records each unused quadrant ID from 0 through
  3 exactly once, in ascending order, with a nonnegative score. An ID is unused
  when its entry in the supplied 16-element Boolean array is false. If the scan
  records any scores, its maximum is a recorded score at least as large as
  every other recorded score. If at least one of the four IDs is unused, the
  captured candidate helper terminates and returns a nonempty subsequence of the unused IDs in
  ascending order. Exact score magnitudes, the outer selector's flag updates
  and RNG draws, and generator execution remain separate proof obligations.
  The result relies on the pinned compiler, Charon, Aeneas, and its integer,
  array, slice, and vector models. The vector model assumes successful allocation.
  [`quadrant_capitals::candidates`](../polyfish-rs/src/mapgen/quadrant_capitals.rs) ·
  [`get_squared_euclidean_distance`](../polyfish-rs/src/functions.rs) ·
  [`QuadrantScoreProof.distance_exact`](../polyfish-rs/verification/aeneas/geometry/QuadrantScoreProof.lean) ·
  [`QuadrantScoreProof.score_scan`](../polyfish-rs/verification/aeneas/geometry/QuadrantScoreProof.lean) ·
  [`QuadrantScoreProof.candidates_nonempty`](../polyfish-rs/verification/aeneas/geometry/QuadrantScoreProof.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_quadrant_scores_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, `materialize::visit_materialization`
  takes a supplied tile vector whose modeled string tags have UTF-8 byte length at most `usize::MAX`.
  The prepare callback must succeed for every state and tile. The emit callback must succeed
  and append exactly the supplied tile and optional structure to its trace for every state, tile,
  prepared value, and optional structure. The loop terminates and appends the original tiles in
  input order, preserving every field including keys and tags. Each recorded row carries the exact
  structure classifier result for the input tag, or `None` for a tile with no tag. The rows with
  a structure give ordered `(tile.idx, StructureState)` events. The binding trusts the pinned
  compiler, Charon, Aeneas, its owned-vector iterator model, and the gate's executable UTF-8 byte
  models for Rust `String::as_str` and `str` equality. The proof ends at the callback trace.
  Generator execution, the concrete callback effects, and lookup through `BoardStructures`
  remain separate proof obligations.
  [`materialize::visit_materialization`](../polyfish-rs/src/mapgen/materialize.rs) ·
  [`StructureMaterializationProof.visit_exact`](../polyfish-rs/verification/aeneas/geometry/StructureMaterializationProof.lean) ·
  [String view model](../polyfish-rs/verification/aeneas/geometry/StringByteView.lean) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_structure_materialization_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, `quadrant_capitals::select`
  terminates for two players and widths 11, 14, 16, 18, 20, and 30. The initial
  draw state must be valid. From any valid state and signed 32-bit endpoints
  `lo < hi`, each draw must complete with an integer in `[lo, hi)` and a valid
  next state. The selector returns exactly two in-bounds capital indices
  whose replay classifier returns distinct quadrants. Its final draw state
  is valid. The seeded theorem meets the draw contract with the checked release
  `next_range` model starting at the captured `DotNetRandom::new` for every
  signed 32-bit seed. The source check matches the generator's draw callback
  and coordinate-sampling sequence. Generator dispatch, its conversion of the
  map seed to `i32`, and later board writes remain separate proof obligations.
  The result relies on the pinned compiler, Charon, Aeneas, and the checked
  floating-range translation. The vector model assumes successful allocation.
  [`quadrant_capitals::select`](../polyfish-rs/src/mapgen/quadrant_capitals.rs) ·
  [`capital_spawn_quadrant`](../polyfish-rs/src/mapgen.rs) ·
  [`generate_map` draw callback](../polyfish-rs/src/mapgen.rs) ·
  [`DotNetRandom::new`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`DotNetRandom::next_range`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`QuadrantSelectProof.select_two`](../polyfish-rs/verification/aeneas/geometry/QuadrantSelectProof.lean) ·
  [`QuadrantSelectRng.select_seeded`](../polyfish-rs/verification/aeneas/geometry/QuadrantSelectRng.lean) ·
  [Release RNG gate](../polyfish-rs/verification/aeneas/rng/verify_release.py) ·
  [Release range gate](../polyfish-rs/verification/aeneas/range_sampling/verify_release.py) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_quadrant_select_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, the seeded `start_board::initialize`
  composition terminates for Drylands, exactly two tribe entries, and widths
  11, 14, 16, 18, 20, and 30. The tag callback must successfully return `"capital"`
  on each call. Every signed 64-bit seed is narrowed to its low 32 bits interpreted
  as a signed 32-bit integer. The captured `DotNetRandom::new` takes that value, and
  the checked release `next_range` model supplies the draws. The returned initial
  board has `width²` tiles and exactly two in-bounds capital indices whose replay classifier returns distinct
  quadrants. In capital selection order the initializer writes Field terrain,
  the capital tag, both affinities from the corresponding tribe entry, and
  a true land flag at each selected index. The settlement slice has status 2
  at those indices and zero elsewhere. All other tile and land entries match
  the freshly allocated board. The returned RNG state is valid and equals the selector's
  state after its draws. The `generate_map` link is a structural source check of its initial call,
  seed and settings arguments, and draw and tag callbacks.
  Later generator phases and the returned `GameState` are outside the proof.
  The result relies on the pinned compiler, Charon, Aeneas, and the checked
  floating-range translation. The vector model assumes successful allocation.
  [`start_board::initialize`](../polyfish-rs/src/mapgen/start_board.rs) ·
  [`start_board::rng_seed`](../polyfish-rs/src/mapgen/start_board.rs) ·
  [`generate_map` initial call](../polyfish-rs/src/mapgen.rs) ·
  [`DotNetRandom::new`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`DotNetRandom::next_range`](../polyfish-rs/src/dotnet_rng.rs) ·
  [`StartBoardProof.rng_seed_exact`](../polyfish-rs/verification/aeneas/geometry/StartBoardProof.lean) ·
  [`StartBoardProof.initialize_drylands_duel`](../polyfish-rs/verification/aeneas/geometry/StartBoardProof.lean) ·
  [`StartBoardProof.initializeFromSeed_exact`](../polyfish-rs/verification/aeneas/geometry/StartBoardProof.lean) ·
  [Release RNG gate](../polyfish-rs/verification/aeneas/rng/verify_release.py) ·
  [Release range gate](../polyfish-rs/verification/aeneas/range_sampling/verify_release.py) ·
  [Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_start_board_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- The captured materialization loop in the pinned Cargo release configuration for
  `x86_64-unknown-linux-gnu` with default features uses a Lean model writer in this proof.
  The supplied tile vector must have distinct signed 32-bit keys, and modeled string tags must have
  UTF-8 byte length at most `usize::MAX`. The prepare callback must succeed for every state and tile.
  The writer applies the ordered structure events to an initially empty model store. The assumed store
  laws say lookup in the empty store returns `None`. Inserting an optional value `v` at key `k` gives
  `Some(v)` when looking up `k` and preserves lookup at every other key. For every signed 32-bit query,
  the modeled raw lookup returns `Some(Some(value))` if an event supplies that value at the key and
  `None` if the key has no event. The flattened lookup returns `Some(value)` or `None`, respectively.
  The proof uses the checked traversal and its UTF-8 byte models. Allocation success, the concrete
  generator callbacks, and lookup through `BoardStructures` in the returned `GameState` remain
  separate proof obligations.
  [`materialize::visit_materialization`](../polyfish-rs/src/mapgen/materialize.rs) ·
  [`StructureMaterializationProof.visit_exact`](../polyfish-rs/verification/aeneas/geometry/StructureMaterializationProof.lean) ·
  [`StructureLookupModel.lookup_from_empty_unique`](../polyfish-rs/verification/aeneas/geometry/StructureLookupModel.lean) ·
  [`StructureLookupModel.findStructure_of_event`](../polyfish-rs/verification/aeneas/geometry/StructureLookupModel.lean) ·
  [`StructureLookupModel.lookup_after_materialization`](../polyfish-rs/verification/aeneas/geometry/StructureLookupModel.lean) ·
  [Materialization Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_structure_materialization_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu`
  with default features, the captured `materialize::insert_structure` helper
  calls the supplied insert once for a classified structure, passing the
  stored `GenTile.idx` and `Some(structure)`. It returns true after a
  successful insert. With no structure, it leaves the insert state unchanged
  and returns false. The Lean composition uses this helper inside the captured
  materialization traversal and starts from an empty model store.
  The supplied tile vector must have stored keys equal to its zero-based slot
  indices, so the keys are distinct. Modeled string tags must have UTF-8 byte
  length at most `usize::MAX`, and preparation must succeed for every prepare
  state and tile. The store laws require raw lookup in the empty store to
  return `None`. Inserting an optional value `v` at `k` must give `Some(v)` in
  raw lookup at `k` and preserve lookup at every other key.
  After the traversal, raw lookup in the model returns `Some(Some(value))` at
  every classified row's stored key and `None` at keys with no structure event.
  The flattened lookup returns `Some(value)` or `None`, respectively. The
  generator link pins its production source. In the reviewed emit callback,
  `materialize::insert_structure` receives the stored key and captures the classified value for
  `layout.push`, which uses the append position as its key.
  The proof relies on the pinned compiler, Charon, Aeneas, and the trusted string
  and owned-vector models. Separate proof obligations cover generator
  reachability, row-major keys on the actual input, actual preparation and allocation, and composition
  with the generator's concrete callbacks through the returned `GameState`.
  [`materialize::insert_structure`](../polyfish-rs/src/mapgen/materialize.rs) ·
  [Reviewed generator materialization source](../polyfish-rs/src/mapgen.rs) ·
  [Reviewed board layout writer](../polyfish-rs/src/mapgen/board.rs) ·
  [`StructureMaterializationProof.visit_exact_with_invariant`](../polyfish-rs/verification/aeneas/geometry/StructureMaterializationProof.lean) ·
  [Structure store laws](../polyfish-rs/verification/aeneas/geometry/StructureLookupModel.lean) ·
  [`StructureInsertionProof.insert_some_exact`](../polyfish-rs/verification/aeneas/geometry/StructureInsertionProof.lean) ·
  [`StructureInsertionProof.insert_none_exact`](../polyfish-rs/verification/aeneas/geometry/StructureInsertionProof.lean) ·
  [`StructureInsertionProof.row_major_keys_unique`](../polyfish-rs/verification/aeneas/geometry/StructureInsertionProof.lean) ·
  [`StructureInsertionProof.row_major_key_at`](../polyfish-rs/verification/aeneas/geometry/StructureInsertionProof.lean) ·
  [`StructureInsertionProof.lookup_after_visit`](../polyfish-rs/verification/aeneas/geometry/StructureInsertionProof.lean) ·
  [`StructureInsertionProof.lookup_at_classified_row`](../polyfish-rs/verification/aeneas/geometry/StructureInsertionProof.lean) ·
  [Structure insertion Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_structure_materialization_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release capture of the production library for
  `x86_64-unknown-linux-gnu` with default features, the captured generic
  `final_structure_frame::preserve` calls the supplied finish callback once.
  If the callback succeeds, the Rust helper returns the identical supplied structures
  value. The translated result also carries the callback's updated state. The proof
  quantifies over both types and uses no `IndexMap` operations or laws. It relies on the pinned compiler,
  Charon, and Aeneas. The release gate freshly captures a Rust change that skips
  the callback and requires the unchanged proof to fail.
  The reviewed generator source moves the typed layout through the helper while the callback computes
  capital coordinates. It passes the returned layout and those coordinates to `board::prepare`.
  This wiring is checked by source pins. Generator reachability, concrete callback success and effects,
  actual store contents, and lookup through `BoardStructures` remain separate proof obligations.
  [`final_structure_frame::preserve`](../polyfish-rs/src/mapgen/final_structure_frame.rs) ·
  [Reviewed generator return source](../polyfish-rs/src/mapgen.rs) ·
  [`FinalStructureFrameProof.preserve_exact`](../polyfish-rs/verification/aeneas/geometry/FinalStructureFrameProof.lean) ·
  [`FinalStructureFrameProof.preserve_success`](../polyfish-rs/verification/aeneas/geometry/FinalStructureFrameProof.lean) ·
  [Final structure-frame Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_structure_materialization_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release captures for `x86_64-unknown-linux-gnu` with default features,
  the modeled seeded Drylands initializer with exactly two tribe entries returns stored
  `GenTile.idx` values equal to the zero-based vector positions, including capital stamping.
  This holds for every signed 64-bit seed and widths 11, 14, 16, 18, 20, and 30, when the
  supplied tag callback successfully returns `"capital"` and the checked RNG models supply the
  draws. The captured post-terrain placement helper preserves the full ordered stored-key list
  for a width from 1 through 30 and tile, land, and settlement slices that each match the
  square's tile count. It requires a valid initial draw state, a successful in-bounds draw
  retaining a valid state for every valid draw state and supplied length from 1 through 900,
  and a successful `"village"` tag callback. The captured historical `FnMut` reference settlement
  visit preserves the full key list through radii one and two, for an in-bounds center on a square
  of width 1 through 30. The chooser starts valid and must succeed and leave a valid state for
  each valid chooser state, both radius flags, and every terrain. The captured
  starting-resource writer preserves every stored key for at most 900 supplied in-bounds
  candidate indices whose entry tiles are all untagged. Its square wrapper preserves every key
  for at most 900 supplied in-bounds indices and a nonnegative capital index. Both require an
  initially valid draw state, the same successful bounded draw condition as placement, and a
  successful tag callback. Both starting-resource key results are also checked in the pinned
  Cargo development configuration on x86-64 Linux. The captured starfish pass preserves the
  full key list with matching tile count and slice length, a valid initial draw state, and an
  in-bounds result with a valid successor for every draw at that tile count from a valid
  state. Its neighbor callback must succeed for every same-length current board and in-bounds
  index, and its tag callback must succeed. The captured lighthouse pass preserves the full
  key list for a square of width 1 through 30,
  with a successful tag callback required when the version is at least 114. The captured
  materialization traversal appends rows whose stored keys equal the supplied tile vector's
  stored keys in order. String tags must have UTF-8 byte length at most `usize::MAX`.
  Preparation must succeed for every prepare state and tile. Emission must succeed and append
  the supplied original tile and optional structure to the modeled row trace. The results rely
  on the pinned compiler, Charon, Aeneas, and the trusted string and vector models with
  successful allocation. The captures use separate models. Separate proof obligations cover
  the pre-terrain and biome loops, actual
  generator reachability and model composition, and lookup through `BoardStructures` in the returned `GameState`.
  [`board_init::initial_board`](../polyfish-rs/src/mapgen/board_init.rs) ·
  [`capital_writes::stamp_capitals`](../polyfish-rs/src/mapgen/capital_writes.rs) ·
  [`start_board::initialize`](../polyfish-rs/src/mapgen/start_board.rs) ·
  [`village_writes::place_post_terrain`](../polyfish-rs/src/mapgen/village_writes.rs) ·
  [`resources::visit_settlement`](../polyfish-rs/src/mapgen/resources.rs) ·
  [`starting_resources::place_drylands_from_square`](../polyfish-rs/src/mapgen/starting_resources.rs) ·
  [`starfish::place`](../polyfish-rs/src/mapgen/starfish.rs) ·
  [`lighthouses::place`](../polyfish-rs/src/mapgen/lighthouses.rs) ·
  [`materialize::visit_materialization`](../polyfish-rs/src/mapgen/materialize.rs) ·
  [`StartBoardKeys.initialized_from_seed_keys`](../polyfish-rs/verification/aeneas/geometry/StartBoardKeysProof.lean) ·
  [`VillageBoardKeys.place_post_terrain_keys`](../polyfish-rs/verification/aeneas/geometry/VillageBoardKeysProof.lean) ·
  [`VillageBoardKeys.visit_settlement_keys`](../polyfish-rs/verification/aeneas/geometry/VillageBoardKeysProof.lean) ·
  [`VillageBoardKeys.lighthouse_keys`](../polyfish-rs/verification/aeneas/geometry/VillageBoardKeysProof.lean) ·
  [`VillageBoardKeys.starfish_keys`](../polyfish-rs/verification/aeneas/geometry/VillageBoardKeysProof.lean) ·
  [`StartingResources.place_preserves_keys_and_tagged`](../polyfish-rs/verification/aeneas/geometry/StartingResourceProof.lean) ·
  [`StartingResources.square_preserves_keys_tagged_and_capital`](../polyfish-rs/verification/aeneas/geometry/StartingResourceSquareProof.lean) ·
  [`MaterializationKeys.visit_emits_stored_keys`](../polyfish-rs/verification/aeneas/geometry/MaterializationKeysProof.lean) ·
  [Stored-key initializer release Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_start_board_release.py) ·
  [Stored-key village release Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [Starting-resource development Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [Stored-key materialization release Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_structure_materialization_release.py) ·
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

- In the pinned Cargo development and release captures on x86-64 Linux, the captured fairness,
  primary trimming, and ruin helpers preserve the tile slice length and the full record at
  every slot after erasing the tag. The ordered stored `GenTile.idx` and terrain lists are
  unchanged, and both affinity fields are unchanged at every slot. Fairness and the primary
  trim wrapper require a supplied tile slice of length `width²` for width 1 through 30 and an
  in-bounds center. Fairness requires a score at most `i32::MAX - 4`, a maximum score below
  `i32::MAX`, and a successful tag callback. The trim wrapper requires the matcher to succeed
  on each queried radius-one tile tag and return true only at permitted slots. The clearing
  helper takes at most 900 supplied in-bounds candidate indices, each permitted to be cleared.
  Fairness, the trim wrapper, and the clearing helper require a valid initial draw state. For
  every valid draw state and supplied length from 1 through 900, the draw must succeed, return
  an index below that length, and leave a valid state. A ruin attempt requires a nonnegative
  index in both the supplied tile and settlement slices, and successful neighbor and tag
  callbacks. For the ruin pass, both slices must match the supplied tile count, and the
  initial draw state must be valid. For every valid draw state, the draw at that tile count
  must succeed, return an in-bounds index, and leave a valid state. The neighbor callback must
  succeed for each same-length current tile slice and in-bounds index, and the tag callback
  must succeed. Both ruin helpers preserve the full contents at slots with positive settlement
  status. The captures rely on the pinned compiler, Charon, Aeneas, and the vector model with
  successful allocation. The release gate recaptures source changes that reset a fairness key,
  change a trimmed tile's terrain, and reset a ruin key, and requires Lean to reject each
  changed write. The helpers take supplied inputs and callbacks. Separate proof obligations
  cover the generator's actual calls, input and callback correspondence, composition across
  its phases, and preservation in the returned `GameState`.
  [`fairness::inject`](../polyfish-rs/src/mapgen/fairness.rs) ·
  [`trim_resources::clear_excess`](../polyfish-rs/src/mapgen/trim_resources.rs) ·
  [`trim_resources::trim_primary`](../polyfish-rs/src/mapgen/trim_resources.rs) ·
  [`ruins::try_place`](../polyfish-rs/src/mapgen/ruins.rs) ·
  [`ruins::place`](../polyfish-rs/src/mapgen/ruins.rs) ·
  [`GenTileFrame.keys_and_terrain`](../polyfish-rs/verification/aeneas/geometry/GenTileFrame.lean) ·
  [`CapitalFairness.inject_preserves_non_tag`](../polyfish-rs/verification/aeneas/geometry/CapitalFairnessProof.lean) ·
  [`PrimaryTrim.clear_preserves_non_tag`](../polyfish-rs/verification/aeneas/geometry/PrimaryTrimProof.lean) ·
  [`PrimaryTrim.trim_preserves_non_tag`](../polyfish-rs/verification/aeneas/geometry/PrimaryTrimSquare.lean) ·
  [`RuinTarget.try_place_preserves_non_tag_and_positive`](../polyfish-rs/verification/aeneas/geometry/RuinTargetProof.lean) ·
  [`RuinPass.place_preserves_non_tag_and_settled`](../polyfish-rs/verification/aeneas/geometry/RuinPassProof.lean) ·
  [Tile field frames development Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [Tile field frames release Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features,
  the gate captures `settlement_resources::visit_all` and `settlement_resources::prepare_center`.
  For a square of width 1 through 30, a tile count of `width²`, and a supplied status slice of that
  length, the captured loop visits every index with a strictly positive status once in row-major
  order. Each visit receives the board and RNG returned by the previous visit. The order theorem assumes an
  initial invariant and a successful supplied visit preserving it for every state satisfying
  that invariant and every in-bounds positive-status center. With no positive statuses the loop
  returns the input board and RNG without a visit. The captured preparation takes an in-bounds
  center and a tile slice of length `width²`, reads affinity from the current center tile with a
  Luxidoor fallback, looks up the primary tag, and returns the exact primary-resource preparation
  count, at most 9. The order and conditional carry proofs use a slice in which the Rust
  `settlement_resources::visit_center` call is opaque.
  Its correspondence to the model of the borrowed mutable callback is an explicit premise. For
  every current board of length `width²` with representable tag byte lengths, every valid RNG
  state, and every in-bounds center, the supplied visit must equal the model that prepares the
  center and uses the historical `FnMut` reference to visit radii one and two with the checked chooser.
  This equality includes both the updated tile slice and the updated RNG. The conditional theorem
  takes the equality as an input for an arbitrary supplied visit. The separate bridge theorem
  establishes it for the concrete writer. Under that premise and a supplied initial board
  of length `width²` with representable tags and valid RNG, the loop completes, preserves its
  tile slice length, all non-tag fields and the full contents of each tile tagged on entry, leaves
  valid RNG, and adds only tags from `{fruit, crop, spores, game, metal, fish}`. The modeled fold with the
  collected visit order equals the settlement-visit section of `EarlyResourceCarry` with this
  preparation and chooser. The gate recaptures a reversed-index visit loop and requires the
  order proof to reject it. The vector and string models assume successful allocation of the
  center vector, site vectors and owned tags. Preparation requires each present tile tag to have
  UTF-8 byte length at most `usize::MAX`. The modeled carry requires the same byte bound on the
  initial tile slice. The binding trusts the pinned compiler, Charon, Aeneas, and the renderer
  that links the captured collector and chooser preparation calls to their checked models and turns
  the opaque visit into a parameter. It trusts standard-library string byte equality, view and copy
  semantics, including `alloc/src/str.rs` and `core/src/str/converts.rs`.
  The checked probability, cap, binary32 roll and same-attempt `next_float` models rely on the
  local LLBC float translation, checksum-pinned binary32 and binary64 models, and standard-library
  `f32::from_bits` semantics. The `generate_map` binding checks the call and its arguments and the route
  to the explicit-state writer in source. Separate proof obligations cover whether the generator reaches the helper with its actual
  tile and status slices and resource RNG, composition with starting-resource, fairness and trim work,
  later writes, and the returned `GameState`.
  [`settlement_resources::visit_all`](../polyfish-rs/src/mapgen/settlement_resources.rs) ·
  [`settlement_resources::prepare_center`](../polyfish-rs/src/mapgen/settlement_resources.rs) ·
  [Opaque `settlement_resources::visit_center`](../polyfish-rs/src/mapgen/settlement_resources.rs) ·
  [`settlement_centers::collect`](../polyfish-rs/src/mapgen/settlement_centers.rs) ·
  [`resources::visit_settlement`](../polyfish-rs/src/mapgen/resources.rs) ·
  [Reviewed `generate_map` settlement resource call](../polyfish-rs/src/mapgen.rs) ·
  [`SettlementCenters.collect_exact`](../polyfish-rs/verification/aeneas/geometry/SettlementCentersProof.lean) ·
  [`ResourceChooserWiring.prepare_exact`](../polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean) ·
  [`ResourceChooserWiring.choose_carry`](../polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean) ·
  [`SettlementResource.visit_settlement_preserves_and_tags`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceProof.lean) ·
  [Early-resource visit model](../polyfish-rs/verification/aeneas/geometry/EarlyResourceCarry.lean) ·
  [`SettlementResourceLoop.visit_all_ordered`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceLoopProof.lean) ·
  [`SettlementResourceLoop.visit_all_no_centers`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceLoopProof.lean) ·
  [`SettlementResourceLoop.prepare_center_exact`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceLoopProof.lean) ·
  [`SettlementResourceLoop.modeled_center_carry`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceLoopProof.lean) ·
  [`SettlementResourceLoop.orderedVisits_earlyResource`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceLoopProof.lean) ·
  [`SettlementResourceLoop.visit_all_modeled_carry`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceLoopProof.lean) ·
  [Settlement resource capture validator and renderer](../polyfish-rs/verification/aeneas/geometry/render_settlement_resource_loop.py) ·
  [Pinned Lean and capture tools](../.github/actions/setup-aeneas/action.yml) ·
  [Release settlement resource loop Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features,
  a second capture of `settlement_resources::visit_all` includes the concrete `visit_center`
  and `resources::visit_settlement_with_roll`. The concrete chooser holds immutable tribe and
  primary-tag context and passes RNG and count as separate mutable arguments to
  `resource_chooser::choose`. The two-radius writer passes the RNG and count from radius one to
  radius two. Its captured result agrees with the historical `FnMut` reference model, including
  the tile slice, RNG and local count. The captured center visit starts with the preparation
  result on the current board and agrees with the reference center model in its returned board
  and RNG. These equalities include modeled failures. The captured outer loop equals the prior
  parameterized loop instantiated with this concrete visit. The center equality supplies the
  callback correspondence premise of the earlier carry theorem for this concrete instance.
  For width 1 through 30, the tile count must be `width²`, and the input tile and settlement
  status slices must each have that length. The initial resource RNG must be valid, and each
  present input tile tag must have UTF-8 byte length at most `usize::MAX`. Under these premises
  and successful allocation, the concrete loop completes and visits each strictly positive
  status index once in row-major order. It threads the current tile slice and RNG through
  those visits. It preserves the tile slice length, all non-tag fields and the full contents
  of each tile tagged on entry, leaves a valid RNG, and adds only tags from
  `{fruit, crop, spores, game, metal, fish}`. The gate recaptures a reset of the count between
  the two radii and requires the exact settlement theorem to reject it.
  The binding trusts the pinned compiler, Charon, Aeneas, and the renderer that retains the
  translated concrete visit, radius writers, chooser dispatch and outer loop and links their calls to the
  checked preparation, square geometry, collector and chooser models with shared board and RNG
  types. The vector and string models assume successful allocation of the center vector, site
  vectors and owned tags. The binding also trusts standard-library UTF-8 byte equality, view and copy
  semantics, including `alloc/src/str.rs` and `core/src/str/converts.rs`. The probability, cap,
  binary32 roll and same-attempt `next_float` models rely on the local LLBC float translation,
  checksum-pinned binary32 and binary64 models, and standard-library `f32::from_bits` semantics.
  The reviewed `generate_map` source binds the call arguments and the route through the
  explicit-state writer. Runtime reachability with the actual board, status slice and resource
  RNG, composition with starting-resource, fairness and trim work, later writes, and the
  returned `GameState` remain separate proof obligations.
  [`settlement_resources::visit_all`](../polyfish-rs/src/mapgen/settlement_resources.rs) ·
  [Concrete `settlement_resources::visit_center`](../polyfish-rs/src/mapgen/settlement_resources.rs) ·
  [`resources::visit_settlement_with_roll`](../polyfish-rs/src/mapgen/resources.rs) ·
  [Reference `resources::visit_settlement`](../polyfish-rs/src/mapgen/resources.rs) ·
  [`resource_chooser::choose`](../polyfish-rs/src/mapgen/resource_chooser.rs) ·
  [Reviewed explicit-state dispatch](../polyfish-rs/src/mapgen.rs) ·
  [Settlement resource source guard](../polyfish-rs/verification/anneal/mapgen_resource_chooser_source.py) ·
  [Parameterized order and carry proofs](../polyfish-rs/verification/aeneas/geometry/SettlementResourceLoopProof.lean) ·
  [`SettlementResourceBridge.visit_settlement_exact`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceBridgeProof.lean) ·
  [`SettlementResourceBridge.visit_center_exact`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceBridgeProof.lean) ·
  [`SettlementResourceBridge.visit_all_exact`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceBridgeProof.lean) ·
  [`SettlementResourceBridge.visit_all_carry`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceBridgeProof.lean) ·
  [Concrete capture validator and renderer](../polyfish-rs/verification/aeneas/geometry/render_settlement_resource_bridge.py) ·
  [Pinned Lean and capture tools](../.github/actions/setup-aeneas/action.yml) ·
  [Release concrete settlement resource Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, the
  captured `post_settlement::run` has exactly the result of the concrete settlement-resource visit,
  then fairness, then primary trimming, then a supplied late-feature dispatch. Each stage receives
  the tile slice and RNG returned by the preceding stage. The equality includes modeled failures and
  uses the same-attempt concrete settlement bridge and checked release `next_index`. The
  late-feature adapter is an opaque call represented by a supplied operation. When the supplied
  capital slice has at least two entries, fairness collects scores on its input tile slice, then
  computes one maximum and passes the score vector and maximum to the injection loop. If the
  captured scorer succeeds for every supplied center, the score vector's center indices equal the
  capital list in order, including duplicates. Given the first score from slot zero, the maximum
  loop returns one of the recorded scores and every recorded score is at most that value. At a
  supplied in-range score slot where the recorded score plus four equals the maximum under signed
  32-bit wrapping arithmetic, the injection step advances the slot with the same tile slice and RNG.
  The models assume successful vector and string allocation. The binding trusts the pinned compiler,
  Charon, Aeneas, the checked bridge's dependencies, the reviewed standard-library UTF-8 byte
  equality, view and copy models, and the renderer that compares reused generated declaration bodies
  and links the reviewed external calls. The release gate recaptures source changes that put
  trimming before fairness, admit equality at the injection threshold, and record the slot-zero
  capital for every score, and requires Lean to reject the corresponding proofs. The generator
  binding verifies the reviewed call and its arguments in source. Runtime reachability with valid
  inputs, the exact per-tile score formula, concrete late-feature callbacks, symmetry, and the
  returned `GameState` remain separate proof obligations.
  [`post_settlement::run`](../polyfish-rs/src/mapgen/post_settlement.rs) ·
  [`settlement_resources::visit_all`](../polyfish-rs/src/mapgen/settlement_resources.rs) ·
  [`fairness::inject`](../polyfish-rs/src/mapgen/fairness.rs) ·
  [`trim_resources::trim_primary`](../polyfish-rs/src/mapgen/trim_resources.rs) ·
  [`DotNetRandom::next_index`](../polyfish-rs/src/dotnet_rng.rs) ·
  [Reviewed continuation call site](../polyfish-rs/src/mapgen.rs) ·
  [Reviewed continuation dispatch](../polyfish-rs/verification/anneal/mapgen_late_features_source.py) ·
  [Whole-generator source check](../polyfish-rs/verification/aeneas/geometry/verify_structure_materialization_release.py) ·
  [`SettlementResourceBridge.visit_all_exact`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceBridgeProof.lean) ·
  [Reviewed UTF-8 byte models](../polyfish-rs/verification/aeneas/geometry/ResourceWiringPrimitives.lean) ·
  [`PostSettlementOrder.draw_is_next_index`](../polyfish-rs/verification/aeneas/geometry/PostSettlementProof.lean) ·
  [`PostSettlementOrder.exact_order`](../polyfish-rs/verification/aeneas/geometry/PostSettlementProof.lean) ·
  [`PostSettlementOrder.exact_order_concrete_visit`](../polyfish-rs/verification/aeneas/geometry/PostSettlementProof.lean) ·
  [`PostSettlementOrder.fairness_snapshot_before_writes`](../polyfish-rs/verification/aeneas/geometry/PostSettlementProof.lean) ·
  [`PostSettlementOrder.threshold_does_not_draw`](../polyfish-rs/verification/aeneas/geometry/PostSettlementProof.lean) ·
  [`PostSettlementOrder.snapshot_each_capital`](../polyfish-rs/verification/aeneas/geometry/PostSettlementProof.lean) ·
  [`PostSettlementOrder.maximum_of_scores`](../polyfish-rs/verification/aeneas/geometry/PostSettlementProof.lean) ·
  [Continuation capture validator and renderer](../polyfish-rs/verification/aeneas/geometry/render_post_settlement.py) ·
  [Pinned Lean and capture tools](../.github/actions/setup-aeneas/action.yml) ·
  [Release post-settlement continuation Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features,
  the captured `post_settlement::run` prefix performs the concrete settlement-resource visit,
  fairness, and primary trimming in order, threading the board and RNG through each phase. The
  width must be 1 through 30 and the tile count must be `width²`. The continuation input tile slice,
  placement input tile slice, and placement output settlement slice must each have that length.
  A supplied `BoardVillagePlacement.phaseResult` relates the placement inputs and outputs for
  the same tile count, width, profile, land flags, and placement draw-validity predicate. The
  prefix uses that result's output settlement slice. The input resource RNG must be valid.
  At each slot whose settlement status changed from 0 to 1 in the placement result, the
  continuation input must contain the same complete tile as the placement output. Every supplied
  capital index must point to a status-2 entry in the supplied pre-placement settlement slice.
  Each present continuation input tag must have UTF-8 byte length at most `usize::MAX`. After the
  concrete visit and fairness succeed, every present tag must also meet that bound on the initial
  trim board and every board reached by successful trim loop iterations.
  Under these premises, the prefix completes with the same tile slice length and a valid RNG.
  Every slot whose status changed from 0 to 1 retains the complete tile from the placement output.
  For each supplied in-bounds capital, the captured radius-two score scan on a board of length
  `width²` with the tag-byte bound returns a score from 0 through 100. Fairness snapshots these
  scores before writing when its capital slice has at least two entries.
  The vector and string models assume successful allocation. The binding trusts the pinned compiler,
  Charon, Aeneas, and the same-attempt concrete settlement bridge. It trusts the renderer that compares
  reused generated declaration bodies and links the reviewed external calls.
  The bridge relies on the reviewed standard-library UTF-8 byte equality, view and copy models,
  including `alloc/src/str.rs` and `core/src/str/converts.rs`. The binding also relies on signed-index
  and RNG models, local LLBC float translations, checksum-pinned binary32 and binary64 models, and
  standard-library `f32::from_bits` semantics. Fresh Rust recaptures that record the slot-zero capital
  for every score or clear tile zero after a per-capital trim call must fail the corresponding proof.
  The generator binding checks the reviewed `generate_map` call, its arguments, and the enclosing
  source text. Runtime reachability, actual generator capital and placement inputs, and carry from
  earlier phases remain open. The opaque late dispatch follows the proved prefix. Its concrete
  callbacks, symmetry, materialization, and the returned `GameState`, including real `IndexMap`
  lookup, remain separate proof obligations.
  [`post_settlement::run`](../polyfish-rs/src/mapgen/post_settlement.rs) ·
  [Reviewed continuation call site](../polyfish-rs/src/mapgen.rs) ·
  [Reviewed continuation dispatch](../polyfish-rs/verification/anneal/mapgen_late_features_source.py) ·
  [Whole-generator source check](../polyfish-rs/verification/aeneas/geometry/verify_structure_materialization_release.py) ·
  [`BoardVillagePlacement.phaseResult`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [`SettlementResourceBridge.visit_all_carry`](../polyfish-rs/verification/aeneas/geometry/SettlementResourceBridgeProof.lean) ·
  [`PostSettlementScores.score_capital_bounds`](../polyfish-rs/verification/aeneas/geometry/PostSettlementScores.lean) ·
  [`PostSettlementScores.snapshot_scores_bounded`](../polyfish-rs/verification/aeneas/geometry/PostSettlementScores.lean) ·
  [`PostSettlementFrames.fairness_loop_carries`](../polyfish-rs/verification/aeneas/geometry/PostSettlementFrames.lean) ·
  [`PostSettlementTrim.trim_all_carries`](../polyfish-rs/verification/aeneas/geometry/PostSettlementTrim.lean) ·
  [`PostSettlementCarry.captured_run_through_trim`](../polyfish-rs/verification/aeneas/geometry/PostSettlementCarry.lean) ·
  [`PostSettlementCarry.newly_marked_villages_through_trim`](../polyfish-rs/verification/aeneas/geometry/PostSettlementCarry.lean) ·
  [Reviewed UTF-8 byte models](../polyfish-rs/verification/aeneas/geometry/ResourceWiringPrimitives.lean) ·
  [Continuation capture validator and renderer](../polyfish-rs/verification/aeneas/geometry/render_post_settlement.py) ·
  [Pinned Lean and capture tools](../.github/actions/setup-aeneas/action.yml) ·
  [Release post-settlement preservation Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

- In the pinned Cargo development and release captures on `x86_64-unknown-linux-gnu` with
  default features, the captured `late_features::place` has exactly the result of calling the
  ruin helper, then the supplied starfish count callback, then the starfish helper, then the
  lighthouse helper. The starfish and lighthouse writers receive the preceding writer's tile
  slice. The ruin stage's returned draw state goes to the starfish stage, and the sequencer
  returns the lighthouse tile slice with the starfish draw state. The equality includes modeled
  failures at any stage. For the village preservation theorem, the width must be 1 through 30,
  the tile count must be `width²`, and the tail tile slice and the placement input tile and
  settlement slices must each have that length. A supplied `BoardVillagePlacement.phaseResult`
  must relate the placement inputs and outputs for the same width, tile count, profile, land
  flags, and placement draw-validity predicate. The sequencer uses that result's output
  settlement slice. At each slot whose settlement status changed from 0 to 1 in the placement
  result, the tail input tile must equal the complete finished tile recorded there. The water
  ruin limit must be zero, and the count callback must succeed with the supplied starfish count.
  The initial tail draw state must be valid. A draw at `width²` from every valid state must
  succeed, return an in-bounds index, and leave a valid state. For every current tile slice of
  that length and every in-bounds index, both neighbor callbacks must successfully return a
  Boolean. The ruin callback receives the placement output settlement slice. The ruin and
  starfish tag callbacks must succeed, and at version 114 and above the lighthouse tag callback
  must succeed with the supplied tag. Under these premises, the sequencer completes with the
  same tile slice length and a valid draw state, and each newly marked tile still equals its
  complete finished placement tile. The captures rely on the pinned compiler, Charon, Aeneas,
  and its models of integer arithmetic, slices, borrows, and vectors with successful allocation.
  The release gate recaptures a Rust source change that moves lighthouses before ruins and
  requires the order theorem to fail. The caller check verifies the reviewed Rust dispatch and
  callback text. A separate whole-generator source check guards the enclosing code. Runtime
  reachability, the real generator's inputs and callbacks, carry across earlier phases, symmetry
  dispatch, materialization, and the returned `GameState` remain separate proof obligations.
  [`late_features::place`](../polyfish-rs/src/mapgen/late_features.rs) ·
  [`ruins::place`](../polyfish-rs/src/mapgen/ruins.rs) ·
  [`starfish::place`](../polyfish-rs/src/mapgen/starfish.rs) ·
  [`lighthouses::place`](../polyfish-rs/src/mapgen/lighthouses.rs) ·
  [Generator call site](../polyfish-rs/src/mapgen.rs) ·
  [Reviewed dispatch source check](../polyfish-rs/verification/anneal/mapgen_late_features_source.py) ·
  [Whole-generator source check](../polyfish-rs/verification/aeneas/geometry/verify_structure_materialization_release.py) ·
  [`LateFeatures.place_exact`](../polyfish-rs/verification/aeneas/geometry/LateFeaturesOrder.lean) ·
  [`LateFeatures.place_preserves_selected`](../polyfish-rs/verification/aeneas/geometry/LateFeaturesProof.lean) ·
  [`AsymmetricTail.late_writers_preserve_selected`](../polyfish-rs/verification/aeneas/geometry/AsymmetricTailProof.lean) ·
  [`BoardVillagePlacement.phaseResult`](../polyfish-rs/verification/aeneas/geometry/BoardVillagePlacementProof.lean) ·
  [Late-feature sequencer development Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py) ·
  [Late-feature sequencer release Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·
  [CI workflow](../.github/workflows/aeneas-geometry.yml)

## Scope and verification

The initial village candidate coverage, integer RNG, floating range, binary32 draw, binary32 resource rolls,
resource preparation and modeled choices, board initialization,
structure materialization traversal, modeled structure insertion, final structure-field frame, stored tile keys,
fairness, trimming, and ruin tile field frames,
captured resource chooser wiring, dense tile storage,
captured late-feature sequencing,
settlement resource loop ordering and modeled carry,
concrete settlement resource bridge and carry,
captured post-settlement continuation,
captured preservation through primary trimming,
modeled structure lookup, capital sampling, structure tag classification, quadrant candidate scoring,
Drylands settlement handoff, combined village preservation,
settlement visit scheduling, early resource preservation,
late village preservation, two-player quadrant selection, Drylands duel capital initialization,
quadrant score filtering, capital writes, and post-terrain village release claims apply to
the pinned Cargo release configuration on x86-64 Linux. The other Aeneas
claims apply to the pinned Cargo development configuration on x86-64 Linux.
Deployed binaries require separate verification.

These individual claims do not establish end-to-end properties of the final board.

The village phase proof begins with the supplied arrays. Their construction,
the resulting game state, and later map phases remain separate proof obligations.
The binding checker matches the shape of the generator's village placement and
lighthouse call sites in the Rust source. This structural check does not prove
that either call executes.

The initial capital sampling proof begins with a selected quadrant and ends
with classification of the resulting index. The two-player selector proof
also covers choosing distinct quadrants. The seeded Drylands initializer proof
checks the board writes and returned RNG state at initialization. Later moves
of capital tiles and the final board have separate proof obligations.
The [capital](../polyfish-rs/tests/capital_quadrants.rs) and
[Drylands village](../polyfish-rs/tests/drylands_placement.rs) integration
tests exercise those connections on fixed seeds.

Anneal checks standalone `selected_unit` requests. Each compiles one Rust
2024 source file as a library for `x86_64-unknown-linux-gnu` with overflow
checks disabled by default. The receipts apply to those standalone
captures and record the compiler settings and assumptions.

The [Anneal workflow](../.github/workflows/anneal.yml) checks those requests
with the pinned alpha verifier and records receipts. [Anneal capture guide](https://github.com/google/anneal/blob/anneal-v0.2.0-alpha.16/docs/alpha.md#runtime-overflow-checks)

The [Aeneas workflow](../.github/workflows/aeneas-geometry.yml) translates the
production geometry and RNG methods and checks the resulting Lean models.
Applying these results to Rust relies on the pinned translation and
standard-library models. The artifacts record toolchain versions, axiom
audits, and the rejected mutations. The workflow requires a completion record
from each proof gate for the current checkout and run attempt.

The binding checker compares the claim text with reviewed wording and checks
its links and the input bounds stated in the Lean declarations. The Lean gates
check the formal claims.
