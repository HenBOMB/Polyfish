# Kernel-checked bounds for the map RNG

The gate extracts `DotNetRandom::new` and `DotNetRandom::internal_sample` from the production Rust library. For every signed 32-bit seed and every finite draw count, Lean proves that initialization and all draws complete and every draw lies in `[0, 2147483647)`. The sampling step also preserves the state invariant that both cursors are below 56 and all 56 entries are nonnegative signed 32-bit integers. The constructor proof establishes this invariant for every seed without assumptions about an existing state.

The constructor is first related to a list recurrence that models 32-bit wrapping subtraction exactly. During the first warm-up round, the initially signed seed offset can affect bounds directly at slots 24 and 55. The proof derives four exceptional seed magnitudes by solving modular equations and checks those cases by Lean kernel reduction. It proves preservation across the remaining steps by induction. The Rust constructor expresses the original loop visits as counters and reuses the value just written to the array so Aeneas can translate the loops. This preserves the seed normalization, writes, recurrence, iteration order and wrapping operations. The Rust regression test fixes outputs across both cursor wraps, including the four exceptional magnitudes and both signed extremes.

The gate also removes the negative correction from the sampler in a temporary crate copy. The original sampler proof must fail to check. A separate Lean theorem checks that the first draw at seed zero changes from `1559595546` to `-587888101`, a value outside the proved interval.

The axiom audit allows only `propext`, `Classical.choice` and `Quot.sound`. Applying the theorem to Rust relies on the pinned Charon/Aeneas translation and its models of arithmetic and array operations. The theorem covers integer draws from this constructor. Floating-point conversion, statistical quality, and map outputs are outside its scope.

[Constructor proof](RngConstructorProof.lean) · [Sampler proof](RngSampleProof.lean) · [Sequence proof](RngSequenceProof.lean) · [Seed zero witness](RngSeedZero.lean) · [Gate](verify.py)

## Reproduce

The [Aeneas workflow](../../../../.github/workflows/aeneas-geometry.yml) runs the development and release RNG gates with the [pinned toolchain](../geometry/README.md). After setting up those tools, use a fresh output directory for each gate.

```sh
python3 "$REPO/polyfish-rs/verification/aeneas/rng/verify.py" --repo "$REPO" \
  --out "$TOOLS/rng-evidence" --aeneas "$TOOLS/aeneas" \
  --lean "$TOOLS/lean/bin/lean" --mathlib "$TOOLS/mathlib"
```

## Release capture

The [release gate](verify_release.py) captures the same two production methods using Cargo `--lib --locked --release --target x86_64-unknown-linux-gnu` with default features on a native Linux x86-64 runner. It checks the captured source bytes, target and compiler runtime check settings before compiling the whole Aeneas translation. Lean proves the arithmetic contracts for checked and wrapping operations separately, then checks the same constructor, sampler and sequence proofs against the release capture. The guarded seed negation uses `0i32.wrapping_sub(seed)` so the pinned translator can handle both profiles. The minimum seed still takes its dedicated branch, and the proof checks equality between the old checked negation and wrapping subtraction for every other seed.

The release mutation compiles the negative correction only when debug assertions are enabled. The unmodified sampler proof must fail on the translated release mutant, and the seed-zero theorem must show its negative first draw. The release evidence contains the LLBC files, generated Lean, source and capture digests, axiom audits, and a fresh completion receipt.

The scope is the two integer RNG methods captured from the pinned Cargo release configuration. Applying these checks to compiled Rust relies on Charon/Aeneas and its Rust arithmetic and array models. The deployed binary, floating-point ranges and map generation have separate verification requirements.

```sh
python3 "$REPO/polyfish-rs/verification/aeneas/rng/verify_release.py" --repo "$REPO" \
  --out "$TOOLS/rng-release-evidence" --aeneas "$TOOLS/aeneas" \
  --lean "$TOOLS/lean/bin/lean" --mathlib "$TOOLS/mathlib"
```
