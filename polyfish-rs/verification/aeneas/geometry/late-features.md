# Captured late-feature sequence

The [production helper](../../../src/mapgen/late_features.rs) calls the ruin pass,
computes the supplied starfish count, calls the starfish pass, and places
lighthouses. The count calculation stays after the ruin pass. The random
passes receive the same mutable draw callback in sequence.

[The ordering theorem](LateFeaturesOrder.lean) reduces the captured helper to
that exact sequence for every modeled input, including a failed callback.
It passes the returned tiles and draw state from ruins to starfish and
returns the post-starfish draw state with the final tile slice. The
development and release village gates capture and check the helper.
The release gate recaptures a source mutation that moves lighthouses
before ruins and requires the original ordering proof to fail.

[The preservation theorem](LateFeaturesProof.lean) uses the existing
[late-writer composition](AsymmetricTailProof.lean) when the ruin water limit
is zero and the supplied count callback successfully yields the declared
starfish count. It requires the same checked post-terrain placement result,
the original finished tile at each newly marked position on tail entry,
width 1 through 30, and matching square tile and settlement lengths. The
initial draw state must be valid. Each draw at the tile count must return an
in-bounds index and a valid state. Neighbor callbacks must succeed for each
in-bounds index on each current tile slice of that length. The ruin and
starfish tag callbacks must succeed. At version 114 and above, the lighthouse
tag callback must succeed with the supplied tag. Under those premises the
helper retains the tile slice length, a valid draw state, and the full
contents at every newly marked position.

The proof uses the pinned compiler, Charon, Aeneas, and the existing vector
and writer models under successful allocation. The source guard checks the
reviewed generator call and callback shapes. An enclosing disabled branch
can leave that source region intact. The separate whole-generator pin
rejects such a source edit. Runtime reachability, the actual inputs and
callback conditions, symmetry dispatch, and the returned `GameState`
remain separate proof obligations.
