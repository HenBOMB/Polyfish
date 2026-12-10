# Anneal pilot

Polyfish checks candidate push destinations before converting them to tile indices.
[Spec.lean](Spec.lean) describes the map bounds rule over every `i32` input.
Both coordinates must belong to the half-open interval `[0, size)`.
[Proof.lean](Proof.lean) proves that the captured Rust function returns a
Boolean matching that rule. A zero or negative size therefore accepts no
coordinates.

The [verification request](request.json) points directly at the
[production Rust source](../../src/functions/map_bounds.rs). Anneal captures
that file as a dependency-free crate and checks the selected function with its
pinned compiler. The receipt covers this function under the reported
compilation settings. Anneal is alpha software.
The proof follows the captured short-circuit paths, so a change to the
function's control flow may require a proof update.

## Run on x86-64 Linux

Use the **Anneal pilot** workflow in GitHub Actions, or run these commands
from the repository root on x86-64 Linux with glibc (for example, Ubuntu 24.04).
The published toolchain requires x86-64 Linux, and its capture rejects the
Rosetta executable mapping in Docker Desktop's translated containers on
Apple Silicon. A full x86-64 Linux guest can run the verifier.

```sh
cargo install --locked cargo-anneal@0.2.0-alpha.16
cargo anneal setup </dev/null
cargo anneal verify \
  --request polyfish-rs/verification/anneal/request.json \
  --lean-memory-mb 3072 \
  --receipt-out /tmp/polyfish-anneal-receipt.json
```

Look for `[SCOPED]` and receipt status `selected_unit_verified`. The 3 GiB
Lean cap gives symbolic execution room to evaluate all short-circuit paths.
For proof debugging, pass `--artifacts` with a fresh directory path to retain
the captured Rust MIR, generated Lean claim, and diagnostics.

## Village spacing

The workflow also verifies the [village-spacing request](village-spacing/request.json)
and uploads its own receipt. For a local run, use that request and a separate
`--receipt-out` path in the command above.

The [spacing specification](village-spacing/Spec.lean) covers the decision given
a signed 32-bit Chebyshev distance and the two flags for relaxed spacing and
capital status. Capitals require three tiles of clearance in every profile.
Ordinary villages require two in DrylandsSpacing and DenseDrylands, and three
in Legacy and DrylandsEdge. Placement is allowed at exactly the required distance.
The Drylands integration suite checks coordinate conversion, profile selection,
and placement on generated boards.

## Capital spawn regions

The capital-quadrants request verifies the grid side selected for a player
count. It is two for up to four players, three for five through nine, and
four for ten or more. Run it using the same command with request
`polyfish-rs/verification/anneal/capital-quadrants/request.json`.

The [start](capital-axis-start/request.json) and [end](capital-axis-end/request.json)
requests check the scalar functions used to build the capital spawn interval.
The claims cover every region for the six supported board widths and sides 2–4.
Each interval is nonempty, leaves two tiles clear at each map edge, and ends
at or before its neighbor begins. The end proof uses the starting coordinate
specified by the start proof.

The Drylands integration test checks that generated capitals occupy distinct
spawn regions across the supported map sizes, player counts and fixed seeds.
The test exercises the generator's use of the verified scalar functions.
The [community map-generation guide](https://wiki.polytopia.com/wiki/map-generation)
describes choosing unused regions, while [official patch notes](https://store.steampowered.com/news/posts/?appids=874390&enddate=1626719103&feed=steam_community_announcements)
describe a preference for more distant starts.

## Symmetric map rotation

The [tile-rotation request](tile-rotation/request.json) checks the index
calculation used for capital placement and terrain copying during 1v1
symmetry. Given a valid row-major index and the square board's tile count,
it returns the opposite cell on both axes. The proof covers widths 1–30,
and establishes that rotating twice returns the starting cell.

## Try a regression

In a disposable copy of the checkout, change `x < size` to `x <= size` in
`map_bounds.rs` and rerun verification with the same Lean files. This change
admits `(11, 0)` on an 11×11 board. A successful demonstration produces a
`proof_failed` receipt for the changed code after the original verifies.

For village spacing, change `distance < required_spacing(...)` to
`distance <= required_spacing(...)` in a disposable copy. The altered code
blocks a DenseDrylands candidate exactly two tiles from an ordinary village.
Verify against the same village-spacing specification and look for `proof_failed`.

For tile rotation, change `tile_count - 1 - index` to `tile_count - index`
in a disposable copy. The top-left cell would rotate to a position one past
the end of the board. Verify against the same tile-rotation specification.

[Anneal alpha guide](https://github.com/google/anneal/blob/anneal-v0.2.0-alpha.16/docs/alpha.md)
