# Capital coordinate sampling

The generator's quadranted initial placement branch calls `DotNetRandom::next_range`
once for each axis and flattens the result. The composition starts after a
valid quadrant has been selected. It checks the resulting index against the
replay classifier. Quadrant selection and later placement adjustments are
outside the composition. [Map generator](../../../src/mapgen.rs)

- `nextRange_positive` proves that every ordered signed-32 interval and valid
  RNG state produces an in-range result and a valid updated state.
  `seeded_nextRange_positive` establishes this result starting from
  any signed 32-bit seed.
  `degenerate_range` proves that an equal or inverted interval returns the
  lower argument and leaves the state unchanged.
- `offset_bounds` reasons about Lean's executable binary64 model. It proves
  that both rounded products and the truncating cast give an offset below the
  interval width for every RNG sample in `[0, 2147483647)` and every positive
  width below `2^32`. The proof uses exact integer-to-float casts and error
  bounds on the kernel rounder, including normalization when rounding carries.
- `from_seed_recovers_quadrant` uses the captured RNG constructor, both
  floating-point draws, the captured axis helper, checked 32-bit flattening
  and the captured replay classifier. For every seed and selected quadrant
  on the six supported widths and all player buckets, the classifier recovers
  that quadrant and both draws leave a valid state.

## Translation and proof boundary

The development gate captures `sample` and `next_range` from the exact
production source with debug assertions and checked overflow enabled.
It matches the Rust bytes embedded in the capture and validates the serialized
statement and operator shapes. It maps the admitted, typed printed executable
LLBC instructions to Lean and rejects unrecognized printed instructions. The renderer
erases storage-lifetime markers; their well-formedness and borrow ordering are
trusted to Rust and Charon. The gate matches the RNG type, `MBIG` definition and complete `internal_sample` body against
the separately captured RNG slice. [Production RNG source](../../../src/dotnet_rng.rs)

The local Python validator and translator, Charon and its pretty printer,
and Aeneas's translation of the state update and geometry are trusted.
Lean checks the emitted definitions and proofs. Rust compiler lowering and
hardware adherence to Rust's floating-point semantics are outside the kernel
proof. The proofs use Lean's standard axioms and reason directly about
the binary64 operations without assuming agreement with the dyadic model.
[Rust numeric casts](https://doc.rust-lang.org/reference/expressions/operator-expr.html#numeric-cast) ·
[Lean floating-point model](https://lean-lang.org/doc/reference/latest/Basic-Types/Floating-Point-Numbers/)

Pinned upstream Aeneas reports `Invalid inputs for binop` on the second
product and `Improperly typed constant value` on the reciprocal in
`sample`. Its partial output is recorded as a diagnostic. The narrow
float mappings follow the same approach as the Conjure fork, using
kernel-visible binary64 operations and casts.
[Conjure Aeneas fork](https://github.com/michaeljancsy/aeneas/tree/5433b0974205f917f8393ea8c03d9683d9e464e3)

## Independent checks

For seed 0 and `[0, 568587932)`, the native Rust program and the captured
Lean implementation return `412933159`. Direct integer division returns
`412933158`. The native harness also compares results and full RNG state
after 278,528 draws across small and wide intervals. A scratch Rust mutation
uses the sample itself as the second multiplier. The mutant is captured
and compiled, the original seeded result proof fails, and Lean proves the
same call returns zero under the mutation.

## Reproduce

Set up the pinned tools with the existing [geometry instructions](../geometry/README.md).
Run the [capital](../geometry/verify_capital.py) and [RNG](../rng/verify.py)
checks against the same checkout first. Pass their `baseline` output
directories to the sampling gate.

```bash
python3 "$repo/polyfish-rs/verification/aeneas/range_sampling/verify_model.py" \
  --repo "$repo" --out "$output/range-model" \
  --aeneas "$aeneas" --lean "$lean" --mathlib "$mathlib" \
  --capital "$output/capital/baseline" --rng "$output/rng/baseline"
```

The script records capture and model inputs, pinned tool versions, axiom
audits, the native test and mutation outcomes, and a completion record.
The [Actions workflow](../../../../.github/workflows/aeneas-geometry.yml)
generates the baselines and requires a fresh completion record.

## Release range

The [release gate](verify_release.py) captures `next_range` and its reachable
methods from the production library with default features on native Linux
x86-64, using `--lib --locked --release --target x86_64-unknown-linux-gnu`.
It verifies the captured target, runtime checks, and exact Rust source. It
matches the RNG type, `MBIG` definition, and complete printed
`internal_sample` body to the separately checked release RNG capture. The
RNG completion record must match this checkout and run attempt, and its
capture metadata must match the source, target, and LLBC digest.

The validator and translator admit the wrapping signed-64-bit subtraction
and addition emitted in this release capture. The Lean proof establishes
their exact integer results from the endpoint and offset bounds. It uses
the release RNG proof and the same binary64 model to check positive and
degenerate intervals and the seeded wide-span result. The scratch mutation
uses the sample itself as the second multiplier only when debug assertions
are disabled. Its release capture invalidates the unchanged seeded result
proof, and Lean proves that the wide-span call returns zero.

The release checks retain the translation boundary described above. Capital
composition in release, other release targets, and deployed binaries require
separate verification. Run the [release RNG gate](../rng/verify_release.py)
first and pass its top-level evidence directory.

```bash
python3 "$repo/polyfish-rs/verification/aeneas/range_sampling/verify_release.py" \
  --repo "$repo" --out "$output/range-release" \
  --aeneas "$aeneas" --lean "$lean" --mathlib "$mathlib" \
  --rng "$output/rng-release"
```
