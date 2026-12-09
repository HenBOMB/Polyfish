# Rust-to-Lean bridge investigation

The map generator's final output requires a proof connected to its production
Rust implementation. Anneal's pinned alpha does not capture the complete
generator. An Aeneas experiment tested whether its Rust-to-Lean translation
could cover the existing implementation.

## Experiment

The input was an isolated source export of commit
`f4e10081708b9dda13dc14d6411e1e721b8356bf`, with Rust
`nightly-2026-11-25` and the default development profile on Apple Silicon.
[Aeneas nightly 2026.12.09](https://github.com/AeneasVerif/aeneas/releases/tag/nightly-2026.12.09-0a8562f)
at commit `0a8562fa5bf989a4ecfd7d89af51f6b70509142b` bundles
[Charon 0.1.338](https://github.com/AeneasVerif/charon/tree/3f69bd9f4c823f77943875ae377a43b7e2c3117a)
and targets Lean 4.36.0.

| Production target | Result |
| --- | --- |
| `mapgen::generate_with_profile` | Charon captured the library successfully. Aeneas exited with an internal error while translating iterator trait constraints. It did not emit a complete Lean program. |
| `mapgen::water::priority` | Charon captured the function. Aeneas reported an improperly typed constant on its floating-point multiplication and cast, and emitted a partial file containing `sorry`. |
| `functions::get_square_indices` | Charon and Aeneas translated the production function, including nested loops and vector writes. Translation issued two warnings about `Step` methods. Lean could not load its Mathlib dependency in the local environment, so no theorem was checked. |

A separate collection probe generated Lean assumptions for `HashSet`,
`BinaryHeap` and their supporting operations. Those assumptions need
verification or an explicitly reviewed trust boundary before they can support
claims about production collections.

An independent source mutation changed the neighborhood helper's right-edge
condition from `x < size` to `x < size - 1`. Its generated Lean changed at
the corresponding condition. A native Rust check for `(10, 1, 11)` returned
`[9, 10, 20, 21]` for the original and `[9, 20]` after the mutation. This
checks extraction sensitivity and the concrete Rust behavior.

## Reproduce the production captures

Use the pinned tools above with a separate Rustup and Cargo home and an
export of the specified commit. The Cargo cache must contain the dependencies
used by the selected library target. Set `CHARON` and `AENEAS` to the bundled
executables and `SPIKE` to an absolute scratch directory.

```sh
cd "$SPIKE/subject/polyfish-rs"
"$CHARON" cargo --preset=aeneas --sysroot default \
  --start-from crate::mapgen::generate_with_profile \
  --dest-file "$SPIKE/mapgen.llbc" -- --lib --locked --offline
"$AENEAS" -backend lean -dest "$SPIKE/generated/mapgen" \
  -no-progress-bar -print-error-emitters "$SPIKE/mapgen.llbc"
```

For focused captures, repeat with
`crate::functions::get_square_indices` or `crate::mapgen::water::priority`
as `--start-from`, distinct output paths, and an invalidated Cargo source
timestamp so Charon actually re-extracts the target. For the neighborhood
helper, add `-filter-trait-methods` to the Aeneas command.

The next gate is a pinned Lean and Mathlib environment that checks the
translated production helper, a theorem about its output, and a negative proof
run against the source mutation. Whole-generator proof additionally needs
supported or proved semantics for floating-point operations, RNG, collection
operations and the composition into the returned `GameState`.

The [geometry gate](../polyfish-rs/verification/aeneas/geometry/README.md)
now checks the translated helper and this concrete right-edge theorem using
the pinned Lean and Mathlib environment. It also checks that the original
theorem fails on the mutation while the mutant's result is proved. This is a
single-input bridge check and depends on the Aeneas translation boundary.
