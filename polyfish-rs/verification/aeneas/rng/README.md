# Kernel-checked bounds for the map RNG

The gate extracts `DotNetRandom::new` and `DotNetRandom::internal_sample` from the production Rust library. For every signed 32-bit seed and every finite draw count, Lean proves that initialization and all draws complete and every draw lies in `[0, 2147483647)`. The sampling step also preserves the state invariant that both cursors are below 56 and all 56 entries are nonnegative signed 32-bit integers. The constructor proof establishes this invariant for every seed without assumptions about an existing state.

The constructor is first related to a list recurrence that models 32-bit wrapping subtraction exactly. During the first warm-up round, the initially signed seed offset can affect bounds directly at slots 24 and 55. The proof derives four exceptional seed magnitudes by solving modular equations and checks those cases by Lean kernel reduction. It proves preservation across the remaining steps by induction. The Rust constructor expresses the original loop visits as counters and reuses the value just written to the array so Aeneas can translate the loops. This preserves the seed normalization, writes, recurrence, iteration order and wrapping operations. The Rust regression test fixes outputs across both cursor wraps, including the four exceptional magnitudes and both signed extremes.

The gate also removes the negative correction from the sampler in a temporary crate copy. The original sampler proof must fail to check. A separate Lean theorem checks that the first draw at seed zero changes from `1559595546` to `-587888101`, a value outside the proved interval.

The axiom audit allows only `propext`, `Classical.choice` and `Quot.sound`. Applying the theorem to Rust relies on the pinned Charon/Aeneas translation and its models of arithmetic and array operations. The theorem covers integer draws from this constructor. Floating-point conversion, statistical quality, and map outputs are outside its scope.

[Constructor proof](RngConstructorProof.lean) · [Sampler proof](RngSampleProof.lean) · [Sequence proof](RngSequenceProof.lean) · [Seed zero witness](RngSeedZero.lean) · [Gate](verify.py)

## Reproduce

The [Aeneas workflow](../../../../.github/workflows/aeneas-geometry.yml) runs both gates using the [same pinned toolchain](../geometry/README.md). After setting up the tools and environment as described there, use a fresh output directory.

```sh
python3 "$REPO/polyfish-rs/verification/aeneas/rng/verify.py" --repo "$REPO" \
  --out "$TOOLS/rng-evidence" --aeneas "$TOOLS/aeneas" \
  --lean "$TOOLS/lean/bin/lean" --mathlib "$TOOLS/mathlib"
```
