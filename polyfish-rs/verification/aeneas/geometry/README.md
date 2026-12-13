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

The development job and two release workers run in parallel. Each worker
uploads diagnostics with the attempt in the artifact name. The
`geometry-release` and final `geometry` checks require successful jobs and
completion records for the same checkout, run ID, and attempt. Use
**Re-run all jobs** to regenerate every record on a retry.

Run the development and release RNG gates on native x86-64 Linux. The
workflow uses fresh Cargo and Rustup homes and reports the capture scope
for each proof.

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

## Dense tile storage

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
