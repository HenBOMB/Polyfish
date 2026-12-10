# Production structure lookup verification

The Lean lookup theorem connects the captured materialization traversal to
lookup under explicit store laws. It applies to a modeled writer, with valid
tags, a successful preparation callback, and distinct tile keys. The production
writer inserts into the public `GameState.structures: IndexMap<i32, Option<StructureState>>`.
The real writer and its map operations have no proved correspondence to the model.
[Lean lookup theorem](../polyfish-rs/verification/aeneas/geometry/StructureLookupModel.lean).

## What remains to prove

For concrete maps reachable from `new` by successful inserts, prove that a new
map has no keys, that insert sets lookup at its own key and preserves every other
lookup, and that insert preserves the representation invariant. The raw lookup
must distinguish an absent key from a key storing `None`. Prove both vacancy
and replacement, and cover the allocation and relocation steps needed to grow.
A total-success claim also needs explicit capacity and memory premises and a
termination argument. Instantiating these laws would still leave the production
generator call and its final-state data flow to verify.

The lockfile pins IndexMap 2.13.0 and hashbrown 0.16.1. IndexMap keeps entries
in an ordered vector and indexes their vector positions by key hash in a
separate `HashTable<usize>`. Lookup has empty, singleton, and
hashed cases. An earlier pinned Aeneas dependency capture stopped at a
`PtrMetadata` projection in `IndexMap::get_index_of`, before reaching the raw
table. [Cargo.lock](../polyfish-rs/Cargo.lock), [pinned hashbrown source](https://github.com/rust-lang/hashbrown/tree/v0.16.1).

DeepMind published an end-to-end Lean theorem for a fixed AArch64 Linux musl
ELF using hashbrown 0.17.1 and `HashMap<u64, u64, FxBuildHasher>`. Its proof of
probing, resizing, and allocation offers a design for the invariant. Polyfish's
pinned version, table interface, `RandomState`, and x86 SSE2 backend require
their own proof. [Hashbrown case study](https://github.com/google-deepmind/code-verification/blob/main/arm64-semantics/CaseStudies/Hashbrown/README.md),
[closed theorem](https://github.com/google-deepmind/code-verification/blob/main/arm64-semantics/CaseStudies/Hashbrown/Theorems/Top.lean).

## Proposed stages

1. Record provenance for one release executable. Capture the Cargo.lock
   checksums, resolved features, compiler revision, target, profile and actual
   codegen flags, allocator and libc, and executable digest. The current Lean
   capture targets `x86_64-unknown-linux-gnu` with default features. The CUDA
   setup script selects a different feature set. No deployed executable has
   been identified for this proposed proof. [CUDA setup script](../polyfish-rs/remote_setup.sh).
2. Probe the pinned 16-lane SSE2 tag-mask path on x86-64. Show that each output
   bit means the corresponding initialized control byte matches the tag. Run
   a small symbolic harness with exact dependencies, unwinding checks, and
   coverage of the hashed branch, collisions, replacement, first growth, and
   nullable values. Record toolchain differences, unsupported operations, and
   any overrides. A passing run quantifies over the harness bounds. It leaves
   unrestricted insertion sequences and unproved external calls open.
   [Kani loop contracts](https://model-checking.github.io/kani/reference/experimental/loop-contracts.html),
   [sail-x86 instruction model](https://arxiv.org/html/2611.40606v1).
3. Prove the exact source path with an unsafe-Rust verifier such as RefinedRust.
   Relate live buckets to valid vector indices and prove that the tags, probe
   sequence, cached hashes, and lookup agree. Show that reserve and growth
   preserve this relation, and validate the memory and SIMD contracts and
   equal-key hash consistency for the pinned `RandomState`.
   [RefinedRust paper and artifact](https://plv.mpi-sws.org/refinedrust/),
   [Rust RandomState API](https://doc.rust-lang.org/std/hash/struct.RandomState.html).

The source route relies on the verifier's input translation and the release
compiler and linker. A machine-code proof can remove the compiler from the
trust boundary for the verified code. That route requires matching the deployed
instructions, data, and relocations after fat LTO, with a stated ISA, ABI, and
external-call model.

Until those obligations are discharged, retain the conditional lookup claim.
Native differential tests and bounded symbolic checks are evidence for their
stated cases. Treating the pinned library laws as premises would require an
explicit dependency assumption.
