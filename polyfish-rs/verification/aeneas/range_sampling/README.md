# Capital coordinate sampling research

The generator's quadranted initial placement branch calls `DotNetRandom::next_range`
once for each axis and flattens the two coordinates. The proof starts with an
already selected quadrant. It checks the resulting index against the replay
classifier. Initial quadrant selection, the production floating-point draw and
later placement adjustments remain outside the checked composition.
[`mapgen.rs`](../../../src/mapgen.rs)

- `CapitalPremises.extracted_axis_premises` checks the captured axis helper for
  the six supported widths, every player bucket and each valid axis quadrant.
  The interval starts at or above 2, its exclusive end is at most `width - 2`,
  and its width is between 1 and 11. `selected_quadrant_axes` shows how quotient
  and remainder index valid axes after a valid linear quadrant is selected.
- `ModeledCapitalSampling.drawClassify_recovers_quadrant` assumes each draw
  returns a coordinate in its half-open interval and preserves the RNG invariant.
  Under that contract, the captured axis helper and replay classifier compose
  with checked 32-bit flattening to recover the selected quadrant.
- `seededDrawClassify_recovers_quadrant` instantiates the draw with captured
  RNG state transitions and a dyadic rounding model. It starts with the
  captured seeded constructor and proves that both sample steps terminate
  and leave a valid state. `RangeArithmetic.modeled_next_range` proves that
  the modeled offset fits any positive signed-32 endpoint difference and that
  adding it returns a signed-32 coordinate inside the interval.

## Floating-point translation

Rust widens both endpoints to `i64` before subtraction. An equal or inverted
interval returns the lower argument and consumes no draw. For a positive
interval, the code converts one integer RNG sample to `f64`, multiplies by
`1.0 / 2147483647.0`, multiplies again by the interval width converted to
`f64`, casts the result to `i64` and adds the lower bound. Both integer
operands fit within binary64's 53 bits of precision. The kernel reference
confirms the reciprocal's bits are `0x3e00000000200000`, corresponding to
`(2^31 + 1) × 2^-62`. The dyadic model rounds each product to 53 bits with
ties to even. [`dotnet_rng.rs`](../../../src/dotnet_rng.rs)

The pinned Charon captures `next_range` from the unchanged Rust module.
Aeneas reports `Invalid inputs for binop` on the second product and
`Improperly typed constant value` on the reciprocal in `sample`, and emits
a partial Lean file. The research check records this expected diagnostic.
The remaining bridge is a typed translation of these float operations
and casts into Lean's executable `Float.Model`, followed by a universal
equivalence proof for the dyadic evaluator or a direct proof of the interval
contract on that translated implementation.

Seed 0 with interval `[0, 568587932)` yields `412933159` in Rust and in
Lean's binary64 reference. Direct integer division of the raw sample times
the width by `2147483647` yields `412933158`. The native probe also compares
278,528 draws across small and wide ranges against the dyadic evaluator,
including RNG state after each draw. These experiments provide concrete
checks of the floating-point behavior. The universal Lean theorem applies
to the explicit model.

## Reproduce

Set up the pinned tools with the existing [geometry instructions](../geometry/README.md).
Run the [capital](../geometry/verify_capital.py) and [RNG](../rng/verify.py)
checks against the same checkout first. Pass their `baseline` output
directories to the research check.

```bash
python3 "$repo/polyfish-rs/verification/aeneas/range_sampling/verify_model.py" \
  --repo "$repo" --out "$output/range-model" \
  --aeneas "$aeneas" --lean "$lean" --mathlib "$mathlib" \
  --capital "$output/capital/baseline" --rng "$output/rng/baseline"
```

The script records tool versions, source and model hashes, kernel axiom
audits and both translator and native probe logs. The
[Actions workflow](../../../../.github/workflows/aeneas-geometry.yml) runs
the same check after generating both production baselines.
