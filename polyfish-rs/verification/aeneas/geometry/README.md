# Kernel-checked Polyfish geometry

The gate extracts `polyfish::functions::get_square_indices` from the production Cargo checkout. Lean proves that the generated function terminates and returns exactly the clipped square for every board size from 1 to 30, radius from 0 to 30, and center index from 0 through `size² − 1`. The output contains the center and every in-bounds coordinate within the radius on both axes. Indices appear in strictly increasing row-major order.

The concrete check proves that `get_square_indices(10, 1, 11)` returns `[9, 10, 20, 21]`. The gate changes `x < size` to `x < size - 1` in a disposable copy and requires both original proofs to fail. It also proves that the mutant returns `[9, 20]` for that input, confirming a regression within the quantified domain. Lean checks the generated definitions as emitted.

The gate audits all six universal theorems and both concrete proofs and permits only Lean's standard `propext`, `Classical.choice` and `Quot.sound`. Applying the theorem to Rust relies on the pinned Charon/Aeneas translation and its models of checked integer arithmetic, inclusive ranges and vectors. The contract applies to the neighborhood helper under the input bounds above.

[Universal proof](GeometryUniversal.lean) · [Concrete check](GeometryGate.lean) · [Gate](verify.py) · [Dependency cache](cache-deps.py)

## Pinned toolchain

- Aeneas [nightly-2026.12.09-0a8562f](https://github.com/AeneasVerif/aeneas/releases/tag/nightly-2026.12.09-0a8562f), bundling [Charon 0.1.338 at `3f69bd9f`](https://github.com/AeneasVerif/charon/tree/3f69bd9f4c823f77943875ae377a43b7e2c3117a) and the prebuilt Aeneas Lean library. The gate checks both binary versions.
- Rust `nightly-2026-11-25`, with `rustc-dev` and `rust-src`. The gate uses the default dev profile and `--sysroot default`.
- Lean [4.36.0](https://github.com/leanprover/lean4/releases/tag/v4.36.0), commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`.
- Mathlib [4.36.0](https://github.com/leanprover-community/mathlib4/tree/fc4f59e577feb1a4956671bc04ac18aaaf8cd842), commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`. `cache-deps.py` selects the Mathlib and Batteries dependencies of the generated module's `Aeneas` import. The macOS run selected 33 roots, 1,508 compiled files and about 102 MiB of compressed data.

| Platform | Aeneas archive SHA-256 | Lean archive SHA-256 |
| --- | --- | --- |
| macOS Apple Silicon (`aeneas-macos-aarch64.tar.gz`, `lean-4.36.0-darwin_aarch64.tar.zst`) | `1f8a437c5f59a2c048890d0e5c30360a9abde9db90c4f3e4f21768471f2ae8f0` | `49acada8749ad1343eff1224a3d2510ac61ed53363d37b5e738e8c587e7deabd` |
| Linux x86-64 (`aeneas-linux-x86_64.tar.gz`, `lean-4.36.0-linux.tar.zst`) | `f12b4bab3fbc08a1f021432a8dd00a819aaf9e7f533d47b087e0d83f6e55a829` | `2b7ab1ed8b92d2e6abfaf41344823b510064dbc9c0260cac73eb496ab2dea6eb` |

## Reproduce locally or in CI

The development job and two release workers run in parallel. Release proofs
that consume RNG and range outputs run together on one worker. Each worker
uploads diagnostics with the attempt in the artifact name. The
`geometry-release` and final `geometry` checks require successful jobs and
completion records for the same checkout, run ID, and attempt. Use
**Re-run all jobs** to regenerate every record on a retry.

Run the development village placement, integer RNG and floating-range gates
on native x86-64 Linux. They reject target, compiler and profile environment
overrides and audit complete `x86_64-unknown-linux-gnu` captures with checked
arithmetic. The placement gate separately audits its focused `next_index`
capture. The floating-range gate audits its focused `next_range` capture and
the imported integer RNG and capital captures. The workflow uses fresh Cargo
and Rustup homes. The binding relies on the checkout's Cargo configuration,
the pinned compiler, Charon and Aeneas, and the local LLBC float validator and
translator. The focused captures compile the RNG source in the probe crate.
The compiler and Charon remain responsible for well-formed borrows and storage
lifetimes.

Use a clean checkout and working `python3`, `git`, `tar`, `curl` and `rustup`. Set `GATE_DIR` to the directory containing these scripts, `REPO` to the Polyfish checkout and `TOOLS` to a disposable tool directory. Download the matching release assets above, check their SHA-256 values, and extract Aeneas into `$TOOLS/aeneas` and the Lean archive's inner folder into `$TOOLS/lean`. Use the separate output directory below for logs and generated files. The Aeneas archives contain the compiled Lean package.

```sh
export RUSTUP_HOME="$TOOLS/rustup"
export CARGO_HOME="$TOOLS/cargo"
rustup toolchain install nightly-2026-11-25 --profile minimal \
  --component rustc-dev --component rust-src --no-self-update

git clone --depth 1 --branch v4.36.0 \
  https://github.com/leanprover-community/mathlib4.git "$TOOLS/mathlib"
python3 "$GATE_DIR/cache-deps.py" --aeneas "$TOOLS/aeneas" \
  --lean-bin "$TOOLS/lean/bin" --mathlib "$TOOLS/mathlib"

python3 "$GATE_DIR/verify.py" --repo "$REPO" --out "$TOOLS/geometry-evidence" \
  --aeneas "$TOOLS/aeneas" --lean "$TOOLS/lean/bin/lean" --mathlib "$TOOLS/mathlib"
```

Ensure the Rustup `cargo` and `rustc` proxies remain on `PATH`. Use `--offline` for the gate when the isolated Cargo registry and Git cache are populated. The gate builds with a unique Cargo target directory so Charon extracts the freshly built library, then deletes that build directory. The source edit happens in the output directory's mutation copy.

The [GitHub Actions workflow](../../../../.github/workflows/aeneas-geometry.yml)
uses Ubuntu 24.04 x86-64 and pins action revisions and archive hashes. The gate
ran locally on Apple Silicon. The hosted Linux workflow runs on pull requests.

## Release board initialization

The [board initialization gate](verify_board_init_release.py) captures
`board_init::initial_board` and `board_init::empty_settlements` from the
default-feature production library with Cargo
`--lib --locked --release --target x86_64-unknown-linux-gnu`.
It verifies the embedded production sources and requires a complete Aeneas
translation. The [Lean proof](InitialBoardProof.lean) checks that the first
helper terminates for all six map sizes. It returns the corresponding width,
exactly width squared tiles and land flags, and all land flags false. The
tiles have ascending row-major indices, Ocean terrain, and absent tags and
tribe affinities. The second helper
returns a vector of zero settlement statuses of the requested length for
counts 0 through 900.

The generator uses the first helper before capital placement and allocates
settlement statuses where the previous allocation occurred. The theorem
applies at the function boundary. Capital selection, terrain updates, and
whether the generator later reaches the village phase remain separate proof
obligations. Applying the theorem to Rust trusts the pinned compiler, Charon,
Aeneas and its collection models. The vector model concerns successful
allocation and the resulting elements.

CI checks that a disposable source mutation leaving every tile index at
zero still translates but fails the exact tile proof. The checker requires
fresh release evidence for the current checkout and run attempt.

```bash
python3 "$GATE_DIR/verify_board_init_release.py" --repo "$REPO" \
  --out "$TOOLS/board-init-release-evidence" --aeneas "$TOOLS/aeneas" \
  --lean "$TOOLS/lean/bin/lean" --mathlib "$TOOLS/mathlib"
```

### Dense tile storage

The [dense BoardTiles gate](verify_board_tiles_dense_release.py) captures
the four private dense-storage helpers from the default-feature production
library with Cargo `--lib --locked --release --target x86_64-unknown-linux-gnu`.
It verifies the captured source and executable roots. It separately checks
the reviewed wrapper source that initializes `Storage::Indexed` and forwards
dense operations to those helpers. This forwarding check is a source review
binding. The [Lean theorems](BoardTilesDenseProof.lean) check the helper
implementations.

The empty helper yields zero rows. Appending with the next positional key
and fewer than 900 previous rows preserves the invariant that each stored key
equals its position. For signed input keys from 0 through 900, lookup reads
the optional payload at that position and mutable misses preserve all rows.
Given the positional invariant, mutable hits update only the selected payload
and preserve the keys. Replacement insertion at an occupied position under the
same invariant also returns the old payload. Applying these results to Rust
trusts the pinned compiler, Charon, Aeneas, and its slice and vector models.
Vector allocation is modeled as successful. Sparse promotion to the ordered
storage variant, real IndexMap operations, and whether the generator supplies
the positional keys remain separate obligations.

CI recaptures a Rust mutation that stores zero for every appended key. The
translation must succeed and the original append theorem must fail.

```bash
python3 "$GATE_DIR/verify_board_tiles_dense_release.py" --repo "$REPO" \
  --out "$TOOLS/board-tiles-dense-release-evidence" --aeneas "$TOOLS/aeneas" \
  --lean "$TOOLS/lean/bin/lean" --mathlib "$TOOLS/mathlib"
```

## Capital composition

The same workflow runs `verify_capital.py` after the square-neighborhood gate.
Run it locally with the flags above and a separate output directory. It captures
`capital_spawn_quadrant` from the actual crate, checks
[`CapitalContract.lean`](CapitalContract.lean) and
[`CapitalBinding.lean`](CapitalBinding.lean), then recaptures a disposable copy
with an inclusive upper endpoint. The original boundary and universal proofs
must fail on that copy, and a separate theorem checks its new boundary result.

The binding covers every in-bounds index on widths 11, 14, 16, 18, 20, and 30,
and all `usize` player counts. It proves exact classification and termination,
plus the roundtrip through checked index arithmetic when both sampled
coordinates lie inside the selected windows. The RNG and later capital moves
remain separate proof obligations. Lean checks the generated model; the
connection to Rust trusts the pinned Charon/Aeneas translation and its library
models.

### Release capital geometry and sampling

The [release capital gate](verify_capital_release.py) recaptures the classifier,
axis windows, and coordinate helper from the default-feature production library
using Cargo `--lib --locked --release --target x86_64-unknown-linux-gnu`.
It checks the target, runtime checks, and source bytes of the captured methods.
Lean checks exact classification on the same board widths and player counts
against the release capture. The half-open boundary mutation also runs in
release and must produce the independently proved changed boundary result.

The [release sampling proof](../range_sampling/ReleaseCapitalSampling.lean)
starts from a valid RNG state or any signed 32-bit seed and an already selected
valid quadrant. It composes two draws from the verified release range with
wrapping row-major flattening and the release classifier. The wrapping
arithmetic gives the mathematical index for these coordinates, the classifier
recovers the selected quadrant, and the final RNG state is valid.

The gate checks the two draws and flattening against the production source
sequence. The theorem covers that composition when reached with the stated
inputs. Quadrant selection, the generator's other branches, later placements,
and deployed binaries require separate verification. The Rust-to-Lean
connection relies on the pinned capture and translation and the narrow float
translator used by the release range gate.

Run the release RNG and range gates on the same checkout first. Pass their
top-level evidence directories to the capital gate.

```bash
python3 "$GATE_DIR/verify_capital_release.py" --repo "$REPO" \
  --out "$TOOLS/capital-release-evidence" --aeneas "$TOOLS/aeneas" \
  --lean "$TOOLS/lean/bin/lean" --mathlib "$TOOLS/mathlib" \
  --rng "$TOOLS/rng-release-evidence" --range "$TOOLS/range-release-evidence"
```

### Release capital initialization writes

The [capital write gate](verify_capital_writes_release.py) captures
`capital_writes::stamp_capitals` and `capital_writes::mark_capitals` from the
default-feature production library with Cargo
`--lib --locked --release --target x86_64-unknown-linux-gnu`.
The [Lean proof](CapitalWritesProof.lean) checks exact ordered updates and
preserved slice lengths. Stamping requires nonnegative capital indices
within both the map and land slices, enough tribe entries for the supplied
capital list, and a tag callback that successfully returns `"capital"`.
Each stamp sets the tile to Field, applies the tag and both tribe affinities,
preserves the tile index, and sets its land flag. Repeated positions are
processed in input order.

The marker pass requires nonnegative supplied indices within the settlement
slice. It writes status 2 exactly at those positions and preserves all other
entries. From an initially zero settlement slice, the result has status 2
at the supplied positions and zero at every other position. The release
gate recaptures a source mutation writing status 1 and requires the marker
proof to fail at that write.

The extracted functions do not draw from the RNG. Quadrant selection,
establishing these input conditions inside the generator, and later board
stages remain separate proof obligations. The Rust binding trusts the
pinned compiler, Charon, Aeneas, and its slice and integer models.

```bash
python3 "$GATE_DIR/verify_capital_writes_release.py" --repo "$REPO" \
  --out "$TOOLS/capital-writes-release-evidence" --aeneas "$TOOLS/aeneas" \
  --lean "$TOOLS/lean/bin/lean" --mathlib "$TOOLS/mathlib"
```

## Profile and terrain eligibility

The [placement gate](verify_placement.py) captures `MapgenProfile::supports`
and `village_terrain_allows` from the production crate. The
[placement proof](PlacementProof.lean) covers every `i32` width, `usize` player
count, map type, profile, and symmetry flag, as well as every terrain variant.
These decisions cover configuration compatibility and the terrain requirement
for villages.

The [boundary checks](PlacementChecks.lean) show that DenseDrylands rejects
one player on an asymmetric 11×11 Drylands board and that a Mountain fails
the terrain check. The gate separately loosens each rule in a disposable copy,
requires the original boundary check to fail, and proves the changed result.
Run `verify_placement.py` with the same toolchain flags and a separate output
directory.

## Post-terrain village candidate pruning

The [pruning gate](verify_village_pruning.py) captures the actual
`MapgenProfile::prune_village_candidates` call used after each village selection
in the post-terrain placement pass. The [Lean proof](VillagePruningProof.lean)
covers every profile, widths from 1 to 30, and in-bounds candidate and selected
indices. The returned list preserves the relative order and multiplicity of
exactly the candidates at or beyond the profile's Chebyshev spacing threshold
of 2 or 3. If the selected tile was in the candidate list, the list strictly
shrinks. The proof covers empty candidate lists for the exact filter contract.

For traces in which every selection is drawn from the current candidates and
each step runs the extracted pruning method, Lean proves pairwise spacing among
the selections. It also proves that the selection count plus the remaining
candidate count is bounded by the initial candidate count. The generator's
initial candidate collection, actual RNG draws, and later board phases are
separate proof obligations.

The gate requires the universal proof to fail after replacing each retained
candidate value with zero in a disposable copy. It checks the generated model
as emitted and audits the distance, exact filter, strict decrease, and trace
theorems. Run `verify_village_pruning.py` with the same toolchain flags and a
separate output directory.

## Post-terrain village collection and placement loops

The [placement loop gate](verify_village_placement.py) captures
`village_writes::place_post_terrain` and its dependencies in the pinned Cargo
development configuration on x86-64 Linux. A structural source check matches
the helper's call site in the generator.

The [collection proof](InitialCandidatesProof.lean) assumes that the eligibility
callback returns the specified Boolean for each index. With a tile count from
0 through 900, the loop terminates with the exact row-major list of accepted
indices, all in bounds and with length at most the tile count. The board
eligibility gate below composes this result with the actual callback.

The [placement proof](BoardVillagePlacementProof.lean) composes the eligibility
collector with the loop's draw, mark, prune, and finish operations.
The [writer proof](VillageWritesProof.lean) checks the indexed writes.
The [RNG composition](BoardVillagePlacementRng.lean) uses the bound
[`next_index` proof](OuterVillageRng.lean), whose wrapper is matched against
the checked binary64 range model. The phase uses `|len| rng.next_index(len)`
as the draw callback from a valid initial RNG state. It requires width 1 through
30, tile count `width²`, tile, land-flag, and settlement-status slices of that
length in row-major order, and a tag callback that successfully returns
`"village"` on each call.

The phase exhausts the eligible list and returns valid RNG state. Each
selected tile was eligible on input and selected pairs meet the profile's
Chebyshev spacing. Selected tiles receive status one and the village tag.
Forest becomes Field. Their other fields and all unselected entries retain
their input values. This result is about the intermediate tile and
settlement arrays. Subsequent island placement can add villages, the
lighthouse and symmetry passes can change tile tags, and symmetry can change
terrain and settlement statuses before final structure materialization.

For asymmetric Drylands, the generator skips the earlier ordinary-village
passes, Tiny Island Villages and mirroring. The resource and ruin passes
preserve occupied village tags. The generator's lighthouse write block is
checked by matching its source. For width 1 through 30 and every profile,
the [corner proof](LighthouseCornersProof.lean) checks that the extracted
corner indices are disjoint from the post-terrain selections. These results
identify part of the proof needed to connect the intermediate result to the
final board. The remaining suffix writes and final structure materialization
are separate proof obligations.

Symmetric Drylands provides a concrete counterexample to applying the
intermediate spacing claim to every final board. On Tiny Legacy Drylands
with version 115, seed 1, and two Imperius players, mirroring changes the village indices
from `27, 52, 57, 92` to `27, 52, 57, 63, 68, 93`. Indices 52 and 63
become non-capital village structures one tile apart. To reproduce the final
board check, run this command from `polyfish-rs/`.

```sh
cargo test --locked --test drylands_placement symmetric_drylands_spacing_counterexample -- --ignored
```

The gate checks that every prerequisite completed for the same checkout and
run attempt. It rejects the original proofs when a disposable Rust mutation
uses the sampled index plus one, writes settlement status two, or produces
an interior lighthouse index. The map
generation test workflow exercises the original seed fixtures and compares
the new phase with the previous Rust operations. The parity test compares
draw lengths, exact tile fields and settlement statuses.

## Post-terrain village eligibility

The [eligibility gate](verify_village_eligibility.py) captures the actual
`village_eligibility::collect` entry and its callback in the pinned Cargo
development configuration on x86-64 Linux. The proof assumes a square board
with width from 1 to 30. The terrain, land, and settlement slices must each
contain exactly `width²` entries and the collector must scan that many indices.

The [rule proof](VillageEligibilityProof.lean) covers the land and empty-tile
checks, Legacy's Mountain exclusion, and the Field-or-Forest rule for the
other profiles. The edge rule starts at ring 1 for DrylandsEdge and DenseDrylands.
For Legacy and DrylandsSpacing it starts at ring 2 and skips ring 3.
The clearance scan treats status zero as empty, status 2 as a capital, and
every other nonzero status as an ordinary settlement. Capitals require
Chebyshev distance at least 3. Ordinary settlements require 2 for
DrylandsSpacing and DenseDrylands, and 3 for the other profiles.

The [board callback proof](BoardEligibilityProof.lean) establishes the array
reads and composes the rule with the row-major collector. It returns exactly
the eligible indices in row-major order. Every returned index respects the
existing settlement clearances, including distance at least 3 from every
capital marker in the supplied slice. The earlier creation of those arrays
is a separate proof obligation.

The gate requires the original proof to fail after changing the capital marker
test from 2 to 1 in a disposable copy. The Rust tests compare candidate lists
with the previous filter and check the ordinary and capital distance boundary.

### Release post-terrain village phase

The [release village gate](verify_village_release.py) recaptures
`village_writes::place_post_terrain` from the default-feature production library
with Cargo `--lib --locked --release --target x86_64-unknown-linux-gnu`.
It checks the target, runtime checks, the source bytes of the captured board
helpers, and the generator's call and callback argument sequence. The pinned
Aeneas translator must succeed on the complete helper capture. Lean checks the
wrapping arithmetic emitted in release within the same board bounds, including
the differences used for Chebyshev distance and the eligibility scan counters.

The [composed theorem](BoardVillagePlacementRng.lean) checks an entire invocation
of this phase given width 1 through 30, equal row-major arrays of length
`width²`, the draw callback `|len| rng.next_index(len)` from a valid initial
RNG state, and a tag callback that successfully returns `"village"` on each
call. It checks exact row-major eligibility including capital clearance, termination of
selection with profile spacing, the village marker and forest-to-field writes,
preservation of the rest of the supplied arrays, and validity of the returned
RNG state. Earlier terrain and settlement construction, later village, ruin,
and lighthouse passes, mirroring, and final structure materialization are
separate proof obligations.

The [coverage proof](VillageCoverageProof.lean) uses the same captured phase
and input bounds. Each original eligible candidate either survives a pruning
trace or lies strictly closer than the profile's village spacing to a selected
site. The phase ends with an empty candidate list, so every original eligible
site is covered by a selected site recorded in the phase's outputs. The gate
rejects a proof mutation that reduces the coverage radius by one. Eligibility
in the returned `GameState` requires a separate proof.

The gate matches a fresh release capture of `next_index` to the verified release
binary64 range model. The link to Rust relies on the pinned Rust compiler,
Charon, Aeneas, and the narrow float translator described by the
[range gate](../range_sampling/README.md). The call from the generator is
checked structurally in the Rust source. The gate requires a completed release
RNG and range proof from the same checkout and CI run. It recaptures two
disposable source mutations that change the capital predicate or write a
capital marker instead of a village marker. The eligibility or writer proof
must reject each respective change.

```bash
python3 "$GATE_DIR/verify_village_release.py" --repo "$REPO" \
  --out "$TOOLS/village-release-evidence" --aeneas "$TOOLS/aeneas" \
  --lean "$TOOLS/lean/bin/lean" --mathlib "$TOOLS/mathlib" \
  --rng "$TOOLS/rng-release-evidence" --range "$TOOLS/range-release-evidence"
```

## Ruin attempts and primary resource tags

The [ruin attempt proof](RuinTargetProof.lean) checks the extracted
`ruins::try_place` helper in the checked Cargo development configuration.
For an in-bounds target, the helper rejects a present tag or a positive
settlement status, and a rejected target leaves the entire tile slice intact.
With successful adjacency and tag callbacks, one attempt preserves every
tile other than its target and every tile with positive settlement status.
Given the placement result's settlement slice and an aligned tile slice,
an attempt targeting a selected village returns no placement and preserves
the entire supplied tile slice without premises on either callback.

The [ruin pass proof](RuinPassProof.lean) checks the extracted bounded loop.
Given tile and settlement slices of the supplied tile count, in-bounds draws
that preserve draw validity, and successful adjacency and tag callbacks on
the slices and indices they receive, the loop terminates with the original
tile slice length and preserves every positive-status tile. The
[seeded version](RuinPassRng.lean) uses the verified development
`next_range(0, tile_count)` model for a positive tile count and a valid
initial RNG state. This is a result about the captured helper and its
callback premises.

The [primary resource proof](PrimaryResourceProof.lean) checks that the
extracted `primary_resource` selector returns a tag different from
`village` and `capital` for every tribe. The resource-removal loop, the
generator-to-helper connection and the final structure insertion remain
separate proof obligations.

The development placement gate rejects the original ruin proofs after
changing the guard to permit status 1 on an untagged tile or removing the
attempt counter's increase.

## Quadrant score filtering

[`verify_quadrant_filter_release.py`](verify_quadrant_filter_release.py) captures
the generator's `quadrant_capitals::filter_candidates` in the pinned x86-64
Linux release configuration. [`QuadrantFilterProof.lean`](QuadrantFilterProof.lean)
checks that the captured scan returns every row's quadrant with a score at
least the threshold, in input order. The input score vector can contain any
signed scores or quadrant IDs, including repetitions. The gate mutates the
comparison to exclude equality and checks that Lean rejects the original proof.

The selector visits unused quadrants in ascending order, matching the order
left by deleting entries from the original ascending list. For supported
widths, the absolute coordinate difference on either axis is at most 29. The
largest squared distance is 1682, so the original binary32 conversion and
division by two were exact before truncation to an integer. The regression
compares each RNG call's endpoints and result, the resulting capitals, and
the RNG state against the original selector.

## Quadrant score scan

[`verify_quadrant_scores_release.py`](verify_quadrant_scores_release.py) captures
`quadrant_capitals::candidates` and its squared distance helper in the pinned
x86-64 Linux release configuration. [`QuadrantScoreProof.lean`](QuadrantScoreProof.lean)
checks that the distance helper returns the exact squared Euclidean distance
between in-bounds indices on widths 1 through 30, with a value from 0 to 1682.
For widths 2 through 30 and a 2×2 quadrant grid whose span is `width / 2`,
the captured score scan records exactly the unused IDs in ascending order,
with nonnegative scores. When it records any score, the running maximum
equals a score in the output and bounds every score above. With in-bounds
capital indices and at least one unused flag among the four quadrant IDs,
the captured candidate function then returns a nonempty subsequence of the
unused IDs. The gate reverses the used-flag check and requires the original
proof to fail. The score magnitudes and the outer selector's RNG calls,
flag updates, capital coordinates, and generator integration have separate
proof obligations.

## Two-player quadrant selection

[`verify_quadrant_select_release.py`](verify_quadrant_select_release.py) captures
`quadrant_capitals::select` and `capital_spawn_quadrant` in one production
x86-64 Linux release model. [`QuadrantSelectProof.lean`](QuadrantSelectProof.lean)
checks that the two-player selector terminates for widths 11, 14, 16, 18, 20,
and 30 with exactly two in-bounds indices whose replay classifier returns
distinct quadrants. The supplied draw state must be valid. A draw from a valid
state with a positive interval must finish, return a value in that interval,
and leave the state valid. The final state is valid.
[`QuadrantSelectRng.lean`](QuadrantSelectRng.lean) satisfies the draw premises
with the checked release `next_range` model and the captured RNG constructor
for every signed 32-bit seed. The source check matches the generator's draw
closure and flattening sequence. Generator dispatch, its seed cast, and later
board phases are separate proof obligations. The proofs use the pinned
translation and its integer, array, and vector models, including successful
vector allocation.

## Drylands duel capital initialization

The [release start-board gate](verify_start_board_release.py) captures
`start_board::initialize`, its signed seed conversion, and the selector,
board allocation, and capital writers in one x86-64 Linux Cargo release
model. [The proof](StartBoardProof.lean) checks that the Drylands branch
completes for two tribes and each supported map width. It retains the two
in-bounds, distinctly classified capitals and returns the selector's
exact final draw state. It records the exact ordered tile writes, true
land flags, and status-2 markers on the initial board. The seeded theorem
uses the captured conversion to interpret the low 32 bits of any signed
64-bit seed and the checked RNG constructor and range model.

The gate checks that `generate_map` passes the production settings,
`next_range` closure, and capital tag supplier at the start of generation.
The theorem takes a tag supplier that returns `"capital"` successfully.
The initialization branch depends on map type. Symmetry and profile matter
to later generator phases, whose writes and final game state are outside
this proof. The gate requires Lean to reject a fresh capture that omits
Drylands from the quadrant dispatch.

## Capital resource neighborhoods

The [resource square proof](CapitalResourceSquaresProof.lean) composes the
captured square-neighborhood helper with the checked post-terrain placement
result in the pinned Cargo development configuration. For width 1 through
30, radius 0 through 2, and an in-bounds center whose row-major index is
status 2 in the placement input, the returned square excludes every selected
village. The same selection records the phase's tile and settlement writes.
The result uses the checked Chebyshev clearance of at least three.

The development placement gate checks the proof against the live
`get_square_indices` capture. It requires the geometry proof to reject an
extra row in the Rust square and the composition proof to reject a radius
bound of three. The correspondence between capital cells and status-2
markers, and the resource loops' use of these neighborhoods, are separate
caller obligations.

## Per-village resource writes

The [resource visit proof](ResourceVisitProof.lean) checks the captured
`resources::visit_unoccupied` loop in the pinned Cargo development
configuration. On a row-major tile slice of length `width²` with width 1
through 30, radius 0 through 30, and an in-bounds center, the loop uses
the captured square helper to determine its write targets. Given a valid
initial chooser state, the chooser must return successfully for each
terrain from a valid state and leave a valid state. Its inner flag is
true exactly at radius one. The loop completes,
preserves the slice length and valid chooser state, leaves every tile
outside the square and every initially tagged tile unchanged, and
preserves all non-tag fields. This covers the writer around the
per-village resource chooser. Generator execution, the float-based
chooser's premises, and the separate capital-centered write passes remain
proof obligations.

The development placement gate rejects the proof after reversing the
writer's empty-tag check.

The [settlement visit proof](SettlementResourceProof.lean) checks the
captured `resources::visit_settlement` helper used by the generator. It
calls the radius-one visit first and passes its tile slice and chooser
state to the radius-two visit. Given a valid initial chooser and success
and validity of both flag cases, it retains the slice length and valid
chooser state, every initially tagged tile, and all non-tag fields.
The gate rejects the exact sequence proof after changing the first
radius to two.

## Capital fairness writes

The [fairness write proof](CapitalFairnessProof.lean) checks the captured
`fairness::inject` helper in the pinned Cargo development configuration.
It completes on a row-major tile slice of length `width²` for widths 1
through 30 and an in-bounds center. The input score must leave room for
adding 4, and the maximum score must be below signed 32-bit maximum. The
tag callback must succeed. From a valid initial draw state, each draw
with length 1 through 900 from a valid state must succeed, return an
index below the length, and leave a valid state. The proof checks that
the shuffle retains the original radius-two square's membership as an
upper bound on the write targets. The returned tile slice keeps its
length and all tiles outside that square unchanged. Fairness and primary
trimming pass draw state as a value and return its final value to the caller.
The [seeded theorem](CapitalFairnessRng.lean) satisfies the draw premise with
the checked development `next_index` model.

The [placement composition](CapitalFairnessPhase.lean) also shows that
the helper preserves the current contents of the indices selected by a
checked post-terrain placement result, provided the same-width center is
an in-bounds index with status 2 in that phase's input settlement slice.
Generator execution, its score and capital-marker premises, the state of
the selected tiles on entry to fairness, and later writes remain separate
proof obligations.

The development placement gate rejects the original proof after shifting
the board write target by one row-major index.

## Guaranteed Drylands starting-resource writes

The [starting-resource square proof](StartingResourceSquareProof.lean)
checks the captured `starting_resources::place_drylands_from_square`
helper in the pinned Cargo development configuration. The supplied
square can contain up to 900 in-bounds indices, and the capital index
must be nonnegative. From a valid initial draw state, each draw with
length 1 through 900 from a valid state must succeed, return an index
below the length, and leave a valid state. The tag callback must succeed.
The helper preserves the whole input tile at every initially tagged
index, at the capital index, and outside the supplied square. The slice
length stays the same, and the final draw state is valid.

The [collector proof](StartingResourceSquareProof.lean) checks that the
captured scan returns at most one candidate per supplied entry and that
every returned candidate is in the square, is different from the capital,
and initially has an empty tag. The [removal proof](StartingResourceOrder.lean)
checks that choosing a slot returns that slot's value and removes it from
the active prefix, keeping all other active entries in their original
order. The shrinking prefix replaces the old removal from a vector. It
has the same remaining length for each draw, and the local backing slice
is dropped after placement. The existing coastal and other non-Drylands
branches use their original selection code.

The [seeded radius-one composition](StartingResourceRng.lean) sequences
the captured square-index helper with radius one and the captured writer,
and supplies the draw premise using the checked development `next_index`
model. It requires a tile slice of length `width²` for widths 1 through
30, an in-bounds capital, a valid input RNG state, and a successful tag
callback. It preserves the same tiles, with the supplied square replaced
by the clipped radius-one square.

The development placement gate rejects the write proof after shifting
the board write target by one row-major index. The checked helper takes
the square, capital index, required count, and callbacks as inputs. The
generator dispatch, radius-one argument, per-capital outer loop, and
presence of earlier village tags on entry are separate proof obligations.

## Capital primary-resource trimming

The [trimming proof](PrimaryTrimSquare.lean) checks the captured
`trim_resources::trim_primary` helper in the pinned Cargo development
configuration. It takes a row-major tile slice of length `width²` for
widths 1 through 30 and an in-bounds capital index. The matcher must
succeed at each queried tag. Each successful positive-length draw on a
valid state must return an index below the requested length and leave a
valid state, for lengths up to 900. With a valid initial draw state,
the helper preserves the slice length and every tile outside the clipped
radius-one square. If the matcher reports a match only at permitted
positions, every tile at the other positions is also preserved.

The collected entries are scanned in the square's original order. While
more than three entries remain, the helper clears the chosen entry's tag,
replaces that entry in the active prefix with the last active entry, and
shrinks the prefix. This is the order of the old `swap_remove` loop. The
generator still supplies its original exact string equality callback.
The proof uses successful callback evaluation and the collector's bounds.
Proving the callback itself remains a separate obligation. The gate rejects the
[writer proof](PrimaryTrimProof.lean) after shifting the write by one
index.

The [seeded placement composition](PrimaryTrimPhase.lean) uses the
checked development `next_index` and the radius-one exclusion proof to
preserve the current contents of the selected village indices, given a
checked post-terrain placement result at the same width and status 2 at
the capital index in that phase's input settlement slice. This theorem
requires the matcher to succeed for every input tag. The vector model
assumes successful allocation. Generator dispatch, its capital marker
correspondence, and later board phases remain separate proof obligations.

## Early Drylands resource composition

The [early resource composition](EarlyResourceCarry.lean) sequences
the captured guaranteed starting resource, settlement visit, fairness,
and primary trim helpers in Lean under the pinned Cargo development and
release configurations. Each stage folds a supplied ordered list of jobs. The
settlement list must equal the row-major positive-status positions in
the checked placement output. Each visit passes the updated chooser state
from the radius-one pass to the radius-two pass. Preparing the chooser at
each of those positions must succeed and retain the incoming RNG state. Each
chooser step from a valid state, at either visit radius and for any terrain,
must succeed and leave a valid RNG state.

The proof uses the checked `next_index` from the same configuration for
the other resource stages, given a valid initial RNG. It requires in-bounds
centers and successful supplied tag and matching callbacks. Fairness
scores must allow the captured addition by four, and the maximum score
must be below `i32::MAX`. Each fairness and trim center must correspond
to status 2 in the placement input settlement slice. The board and
settlement dimensions must agree at the checked width, from 1 through
30. The Lean vector model assumes successful allocation. With the stated
premises, the sequence preserves the complete finished
tiles at the placement's 0-to-1 settlement positions, the map length,
and validity of the draw state. This supplies the carry property needed
by the late-writer composition. Generator dispatch, its capital job
construction and chooser implementations, and final board materialization
remain separate proof obligations.

The [release village gate](verify_village_release.py) captures the actual
square helper and all four resource writers in the same x86-64 release
model as village placement. The square proof checks the bounded scalar
operations in each capture and rejects an extra row in both profiles.

The [settlement center proof](SettlementCentersProof.lean) checks the
generator's extracted `settlement_centers::collect` helper in the release
capture. For a count from 0 through 900 and a status slice of that length,
it returns exactly the positions with positive status in row-major order.
The scan borrows only the status slice and takes no RNG. The gate checks
that `generate_map` passes `village_map` and visits the returned positions.
It also rejects a recaptured predicate that skips status 1.

The [resource schedule theorem](EarlyResourceSchedule.lean) obtains the
center list from the captured helper applied to the supplied placement
output. All other resource composition premises still apply. Connecting the
placement dispatch, other job lists, chooser preparation, and chooser
callback to that sequence remains separate work.

The release gate also captures the Field and single-threshold resource rolls
in separate LLBC. The [roll validator](../range_sampling/render_resource_rolls.py)
checks the value and control-flow instructions against the reviewed program and lowers
binary32 comparison and rounded addition to Lean's `Float32.Model`. The
lowering trusts the pinned compiler, Charon and its pretty printer for the
captured instructions and storage lifetimes, and the Lean IEEE model for binary32 semantics.
It treats borrowed UTF-8 tags as Lean strings and the release `usize` counter
as a wrapping unsigned 64-bit value. The raw instruction audit rejects a
recaptured inclusive fruit comparison. The exact instruction snapshot check
rejects a recaptured change to increment the counter by two.

The [roll proof](../range_sampling/ResourceRollProof.lean) gives exact selected
tags and counter changes for the two captured helpers, and bounds the next
count by `max 3 old_count` under the supplied nonnegative finite sample,
modeled fruit-threshold and cap premises. The helpers receive the sample,
thresholds, tag and count flags. The following modules check several inputs
to those helpers and how they compose in Lean.

The [probability model](../range_sampling/ResourceProbabilityProof.lean)
uses an Aeneas capture of the typed input table. The table stores the
binary32 constants as integer bits. A separate [wrapper validator](../range_sampling/render_resource_probability.py)
binds the captured table call, verifies that both `f32::from_bits` calls
resolve to the pinned sysroot declaration, and checks the binary32 product.
The lowering trusts the local validator and translator, the standard-library
bit reinterpretation semantics, and Lean's IEEE multiplication model. The gate
recaptures multiplication changed to addition and a cap of four and requires
the corresponding instruction and constant diagnostics. The checked table
produces nonnegative finite probabilities and admits the fruit values used
by the Field cap proof. The public string-to-resource adapter is outside
the capture.

The cap capture checks the production constant of three and the conditional
substitution of binary32 positive zero for a counted tag. The chooser still
supplies the flag that says whether a tag counts toward the primary cap.

The [sample proof](../range_sampling/ResourceSampleProof.lean) checks that the
release `next_float` model returns a nonnegative finite sample from every
valid RNG state. The [Lean choice models](../range_sampling/ResourceChoiceProof.lean)
compose that draw with the cap and roll models, and use the typed probability
table for Field. They preserve the count bound `max(3, count)` and project
exactly the state of one integer sample.
The generator's choice dispatch, count flags and owned tags remain separate
proof obligations.

The [preparation proof](ResourcePreparationProof.lean) checks the extracted
counting loop. With a matcher that returns the supplied predicate result for
each tag, the loop counts precisely the matching entries of the ordered
site list. At a checked radius-one square it returns a count at most nine,
assuming allocation of the square's site vector succeeds.
The matcher implementation and the generator's preparation dispatch remain
separate obligations.

The [prepared Field model](PreparedFieldProof.lean) connects that radius-one
count to the Field draw. Under the matcher, board, vector allocation and valid
RNG premises, it preserves the count bound of nine and a valid RNG. If the
supplied farm tag is crop or spores, any returned tag is a resource tag. The
modeled single draw has the same whitelist property for game, metal, or fish
inputs.

The [chooser wiring proof](ResourceChooserWiringProof.lean) checks the
captured production preparation and chooser helpers. Preparation skips an
empty primary tag and otherwise counts byte-equal tags in the radius-one
square. It requires valid square geometry, representable string lengths in
the tile slice, and successful allocation of the site vector. The chooser
selects the crop or spores branch and count flags from the terrain, tribe,
primary tag, and inner flag. It composes the checked numeric and RNG models,
preserves valid RNG state, bounds the count by `max(3, count)`, and returns
only permitted owned resource tags under successful string allocation. The
other terrain branches return no tag with unchanged RNG and count.

The release gate binds the opaque chooser calls to the existing probability,
roll, and RNG models. It checks the pinned sysroot sources for byte equality,
emptiness, borrowing string bytes, and copying a borrowed tag into an owned
string. The standard-library byte and successful allocation semantics and
the local model wiring are trusted. The source guard matches the generator's
call to `settlement_resources::visit_all` and checks the reviewed production
bytes of the extracted loop and chooser.
Generator reachability, the real placement inputs and resource RNG, and the
rest of the board's construction remain separate proof obligations.
The release gate also recaptures a mutation that uses the inner flag alone for
fruit and requires the original exact plan theorem to reject it.

The release gate captures `visit_all` and `prepare_center` from the default-feature
production library with Cargo `--lib --locked --release --target x86_64-unknown-linux-gnu`.
The bridge trusts the pinned compiler, Charon, Aeneas, and a local renderer
that parameterizes the opaque
`visit_center` call and links the captured definitions to the separately checked
collector, chooser preparation, and shared board and RNG types from the same
run. The renderer and the chooser's string, numeric, and RNG models are part of
the source-to-Lean binding. [Release gate](verify_village_release.py) ·
[Renderer](render_settlement_resource_loop.py)

The order theorem takes a square width from 1 through 30, a tile count of
`width²`, a status slice of that length, and successful allocation of the
center vector. It takes an invariant that holds for the input board and RNG.
Each supplied visit must succeed and preserve that invariant for every
invariant state and positive-status center in bounds. The loop visits those
centers in row-major order, passing the board and RNG from each visit to the
next. With no positive center it returns the input board and RNG without
calling the callback.

The preparation theorem requires an in-bounds center, a tile slice of
length `width²`, tag byte lengths at most `usize::MAX`, and successful
allocation of the site vector. It reads affinity from the current center
tile, uses Luxidoor if affinity is absent, and returns the checked
primary-resource preparation count, at most nine.

The carry theorem also requires a tile slice of length `width²`, a valid
initial RNG, representable initial tag byte lengths, and successful vector
and string allocations. Its per-center contract equates the supplied visit
to modeled preparation and both radius-one and radius-two visits for each
in-bounds center, valid RNG, and current board of the required length with
representable tags. Under those premises, the loop preserves every
initially tagged tile, all non-tag fields, the tile count, and RNG validity.
Any newly set tag is `fruit`, `crop`, `spores`, `game`, `metal`, or `fish`. The
ordered fold of the modeled visits equals the settlement-visit part of
`EarlyResourceCarry` with this preparation and chooser. The captured
historical `FnMut` traversal serves as the reference model.
[Lean theorems](SettlementResourceLoopProof.lean)

The release gate recaptures a reverse-order mutation and requires the
original order theorem to reject it before recording a fresh receipt.

The production writer passes RNG and count as separate mutable arguments
to the chooser. A second release capture includes the concrete visit and
both radius visits. Its renderer keeps the translated visitor, chooser
dispatch, and outer loop, and links preparation, square geometry, center
collection, chooser execution, and RNG to the separately checked models.
The bridge proves that the captured concrete visit returns
the same board and RNG as the reference model, and that both radius visits
thread the same updated count. The native outer loop then satisfies the
carry theorem without the earlier callback correspondence premise. The
gate recaptures a variant that resets the count between the radii and
requires the exact settlement theorem to reject it.
[Bridge proof](SettlementResourceBridgeProof.lean) ·
[Bridge renderer](render_settlement_resource_bridge.py)

The generator binding checks the source call to the post-settlement
continuation and its route through the explicit-state writer. The
[continuation proof](post-settlement.md) checks the board and RNG handoff
from this concrete visit through fairness and trim to the supplied late
dispatch. Runtime reachability with the actual generator inputs,
preservation through the combined phases, and the final board remain
separate proof obligations.

## Starfish placement

The [starfish proof](StarfishProof.lean) checks the captured
`starfish::place` helper in the pinned Cargo development configuration.
It takes a tile slice of length `tile_count` and a supplied starfish
count. It completes and preserves the slice length, all non-tag fields,
and the full contents of every tile tagged on entry. The initial draw
state must be valid. A draw at `tile_count` must succeed from every
valid state, return an index in `[0, tile_count)`, and leave a valid
state. The proximity callback must succeed for each map of the same
length and each such index. The tag callback must succeed. The result
leaves a valid draw state.

The [seeded proof](StarfishRng.lean) supplies the draw premise with the
checked development `next_range(0, tile_count)` for a positive tile count.
The generator keeps its starfish count calculation and string-based
proximity check. The captured loop checks for Water or Ocean and an
empty tag before querying proximity. The gate rejects the proof after
inverting the empty-tag check. Generator dispatch, its count and
callback arguments, and later phases remain separate proof obligations.

## Versioned lighthouse writes

The [lighthouse writer proof](LighthouseWritesProof.lean) checks the
captured `lighthouses::place` helper in the pinned Cargo development
configuration. It takes a row-major tile slice of length `width²` for
widths 1 through 30. Below version 114 it leaves that slice unchanged.
At version 114 and above, the supplied tag callback must successfully return
the tag. The helper sets that tag at the four corner indices, keeps all other
fields and entries unchanged, and preserves the slice length.

When a checked post-terrain placement result supplies a selection trace
at the same width, the helper preserves the tile contents at its selected
indices as they stood on entry to the lighthouse pass. Generator control
flow and later changes to the board are separate proof obligations.
The development placement gate rejects the original writer proof after
the source write index is shifted by one.

## Drylands late-writer composition

The [captured Rust sequence](late-features.md) checks the three calls inside
their shared production helper and applies the conditional preservation result.

The [late-writer composition](AsymmetricTailProof.lean) sequences the
captured ruin, starfish and lighthouse helpers in Lean under the pinned
Cargo development configuration. The ruin water limit is zero, and the
two random stages share one draw state. The proof takes the ruin and
starfish quotas and lighthouse version as inputs. It requires a tile
count of `width²` for width 1 through 30 and matching tile slice lengths.
From a valid initial draw state, each draw at the tile count must succeed,
return an in-bounds index and leave a valid state. The neighbor callbacks
must succeed at every in-bounds index on each board of the supplied
length. The ruin and starfish tag callbacks must succeed. At version 114
and above, the lighthouse callback must return the supplied tag.

A checked `phaseResult` identifies the selected village positions
exactly by status changes from 0 to 1. Given the same width and placement
settlement output, the composition preserves the full contents of those
positions when they still equal their finished village tiles at entry to
the ruin pass. The result retains the board length and a valid draw state.
The gate rejects the proof after reversing the protected-position edge
condition. The generator's call sequence, quota and callback arguments,
earlier resource passes, dispatch, and final structure materialization
remain separate proof obligations.

The [release village gate](verify_village_release.py) also captures these
three late writers and village placement together in the production
x86-64 Linux Cargo release configuration. It checks the same theorem
against that model and requires the captured starfish proof to reject a
mutation that permits overwriting tagged tiles. The arithmetic lemmas
check each captured form and establish exact scalar values under the
loop and board bounds. The preceding resource composition establishes
the carry premise under its own input contracts.

## Composed village preservation

The [combined proof](VillagePreservationProof.lean) runs the
early resource sequence followed by the ruin, starfish and lighthouse
sequence from one checked `BoardVillagePlacement.phaseResult`. Each
gate checks it against its board and writer capture and the separately
checked RNG models for that build profile. The early sequence starts
from the placement result's tile slice and valid RNG state. The tail
receives the updated tiles and RNG, and the same placement result's
output settlement slice. Its ruin water limit is zero. The checked
`next_range(0, tile_count)` supplies the tail draws. The early sequence
establishes the carry premise used by the late-writer proof.

With the checked dimensions and the supplied resource job, capital
marker, chooser, proximity, and tag callback premises from the two
sequence proofs, the composition completes. The Lean vector model
assumes successful allocation. The result preserves the board
length and valid RNG, and preserves each finished village tile whose
settlement status changed from 0 to 1 in the placement result. The
development gate rejects an empty settlement slice at the late-writer
handoff. The release gate rejects resetting the RNG there to the state
from before the resource sequence. The generator's dispatch, actual
jobs and callback construction, and final structure materialization
and lookup remain separate proof obligations.

## Settlement handoff into post-terrain placement

The [handoff proof](SettlementHandoffProof.lean) checks the production
`SettlementHandoff` methods in the pinned release capture. On Drylands,
the constructor stores the supplied settlement vector unchanged and
disables shaped water for every player count and symmetry flag. Any
finite sequence of marking calls leaves the vector untouched. The
water accessor returns no mutable borrow, and the post-terrain
dispatcher calls its supplied callback with the original vector. A checked
two-player initializer result with two status-2 entries supplies both entries
unchanged when its vector goes through this handoff.

The generator keeps the handoff's settlement vector private across the
terrain and biome code and binds the dispatcher callback to
`village_writes::place_post_terrain`. The source check pins the module
declarations, the generator prefix through dispatch, and the complete wrapper
file. Those checks bind the reviewed use of immutable reads and wrapper
methods. The proof covers the translated handoff methods conditional
on reaching them, and leaves terrain and biome execution, the placement
callback's result, and later board phases to separate proofs. The gate
recaptures two changes and rejects the proof after enabling Drylands
marks or excluding Drylands from the placement dispatcher.

## Release structure tag classification

The [structure tag proof](StructureTagProof.lean) checks the captured
`structure_tag::from_tag` helper for every modeled Rust string in Cargo
release on `x86_64-unknown-linux-gnu`. The exact tags `village` and
`capital` yield `Village`, `lighthouse` yields `Lighthouse`, and `ruin`
yields `Ruin`. Each returned structure has level and founded turn zero.
All other strings yield `None`.

The [release gate](verify_structure_tag_release.py) checks the production
helper, state, and type source bytes in the Charon capture. Aeneas emits
Rust `str` equality as an opaque declaration. The gate requires that exact
declaration, replaces it with executable equality on Aeneas `Str` byte
slices, and rejects all other generated opaque declarations or proof gaps.
The correspondence of this one operation is trusted. The gate pins the
Rust standard library sources implementing `str` equality via `as_bytes`
and the byte-slice view of a string, and retains both Lean files for review.
Rust compilation, Charon, and Aeneas remain part of the proof boundary.
[Rust string representation](https://doc.rust-lang.org/std/primitive.str.html#representation).

The gate recaptures a mutation mapping `village` and `capital` to `Ruin`
and requires Lean to reject the unchanged theorem. The generator's
row-major materialization loop calls this helper before entering its
resource match. The proof covers classifier return values. Loop execution,
resource materialization, and final `IndexMap` insertion and lookup remain
separate proof obligations.

## Release structure materialization traversal

The [materialization proof](StructureMaterializationProof.lean) checks the
captured `materialize::visit_materialization` loop in Cargo release on
`x86_64-unknown-linux-gnu`. Each supplied tag must fit in the modeled string
view. The prepare callback must succeed, and the emit callback must succeed
and record the supplied tile and optional structure in its trace. Under
these premises, the loop finishes with exactly the supplied tiles recorded
in input order, including their original keys, tags, and other fields. For
each row it supplies the exact result of the checked structure classifier.
Filtering out rows with no structure yields the corresponding ordered
`(tile.idx, StructureState)` events.

The production generator uses this loop to prepare tile fields and then
apply structure, resource, and tile writes. Its callbacks and the final
`IndexMap` operations remain outside the proof. The result uses the pinned
compiler, Charon, Aeneas, and its owned-vector iterator model. The
[release gate](verify_structure_materialization_release.py) supplies two
executable byte-based primitives and rejects any other generated opaque
operation. The string equality model is the one used by the classifier
gate. The [string view](StringByteView.lean) models the pinned
`String::as_str` implementation as a byte-preserving view of valid UTF-8.
The Rust source correspondence of both primitives is trusted.

The gate checks the classifier theorem against the same capture. It also
recaptures a mutation that adds one to the tile key given to `emit` and
requires Lean to reject the unchanged traversal proof.

## Conditional structure store lookup

The [lookup model](StructureLookupModel.lean) supplies a Lean callback to the
captured materialization loop. It records the ordered rows and inserts each
structure event into a formal store, starting from empty. `StoreLaws` is an
explicit theorem argument. It requires empty lookup to return `None` and
insertion to give `Some(value)` at the written key while preserving every
other lookup. These laws distinguish an absent entry from a stored `None`.

Along with the traversal's tag bounds and successful preparation, the
composition requires distinct keys in the supplied tiles. Each key in
the event sequence comes from the same ordered input subsequence. After
materialization through the modeled callback, lookup at every signed
32-bit key gives exactly the optional structure associated with that key
in the ordered events. A separate lemma identifies that result for any
supplied event in the sequence. The theorem checks both the raw nested
option and the flattened accessor result. The release gate checks these
theorems against the same captured traversal.

The Rust `IndexMap` implementation and the generator's real callbacks have
no instance of these laws here. A concrete proof needs to establish the
laws for the pinned Rust store under successful allocation, relate the real
callbacks to the modeled writes, and establish the input and final-field
premises in the generator. The lemma therefore applies to the explicit
store model and callback, with final `GameState` lookup still to prove.

## Release insertion at stored tile keys

The [insertion proof](StructureInsertionProof.lean) checks the captured
`materialize::insert_structure` helper and composes it with the captured
traversal. With a structure, the helper forwards the supplied key and
`Some(structure)` to the insert callback and returns true after that call
succeeds. With no structure, it leaves the insert state unchanged and returns
false. The model emitter supplies `GenTile.idx` as the key. The reviewed
generator supplies a callback that calls `game_state.structures.insert`.
The release gate pins the bytes of `mapgen.rs` through the end of `generate_map`
and rejects a recapture that adds one to the insert key. The source check
establishes continuity of the reviewed text. Generator execution and the store
on entry to the traversal remain separate proof obligations.

The composition assumes an initially empty store with `StoreLaws`, successful
preparation, and modeled string tags whose UTF-8 length fits in `usize`.
The supplied tile keys must equal their zero-based vector positions. This
gives distinct keys and identifies the stored key for every classified row.
Lookup in the model store returns precisely the classified structure at its
key. Raw lookup distinguishes `Some(Some(value))` from an absent entry.
Showing that the generator supplies such a row-major vector, that the real
prepare and `IndexMap` operations satisfy the hypotheses, and that later work
retains the lookup in the returned state remain separate proof obligations.

## Release final structure-field frame

The [frame proof](FinalStructureFrameProof.lean) checks the generic production
`final_structure_frame::preserve` helper against the same pinned release
capture. It invokes the supplied finish callback once, threads its resulting
state, and returns the identical structures value if that call succeeds. The
theorems quantify the store type and use no `IndexMap` operations or laws.

In the reviewed Rust source, `generate_map` moves its structures field into
this helper after materialization. The callback supplies only mutable tile
and tribe fields and the starting-board inputs to `populate_starting_board`.
The returned `GameState` uses the helper's structures field directly. The
release gate pins both source files, captures the helper, and requires Lean
to reject a recapture that skips the callback. The concrete callback and
the generator return are source-reviewed wiring. The proof does not establish
that the generator reaches the helper, that final setup succeeds, or that
the incoming store implements the modeled lookup laws.

## Stored tile keys in captured helpers

The [initializer corollary](StartBoardKeysProof.lean) gives the complete
ordered list of stored `GenTile.idx` values after the captured seeded Drylands
duel initialization, including capital stamping. Under the existing
two-tribe and capital tag premises, the keys are the zero-based vector
positions. The start-board release gate checks the corollary.

The [writer corollaries](VillageBoardKeysProof.lean) preserve the full ordered
key list of a supplied board for the captured post-terrain placement helper,
one complete per-settlement resource visit, the starfish pass and the
lighthouse pass. Each uses its existing board, draw and callback premises.
The village release gate checks these four corollaries.

The [starting-resource writer](StartingResourceProof.lean) and
[square wrapper](StartingResourceSquareProof.lean) also preserve the stored
key at every slot, including altered tiles. The wrapper's hypotheses include
a supplied list of at most 900 in-bounds indices, a nonnegative capital
index, and the same valid draw and successful tag premises as the existing
whole-tile frame. Both village gates check these stronger postconditions.

The [materialization corollary](MaterializationKeysProof.lean) projects the
input tiles' stored keys from the captured traversal's appended rows, in
order. It retains the existing string bounds and the supplied prepare and
emit callback premises. The materialization release gate checks this
corollary.

The initializer, village writers and materialization use separate generated
tile types. Executable key preservation across the pre-terrain and biome
loops and the actual generator chain into materialization remain open. The
corollaries also leave the concrete output stores outside their scope.

The [fairness, trimming and ruin field frames](tile-field-frames.md) preserve
all fields other than tags, including stored keys and terrain.
