# Fields preserved by fairness, trimming and ruins

The [field frame](GenTileFrame.lean) equates tile records at every slot
after erasing the tag. It gives exact ordered stored-key and terrain lists
and preserves both affinity fields, including at permitted tag write sites.

- [Fairness](CapitalFairnessProof.lean) checks `fairness::inject` on a
  supplied square tile slice of width 1 through 30 with an in-bounds
  center. The score is at most `i32::MAX - 4`, the maximum score is below
  `i32::MAX`, and the tag callback succeeds.
- [Primary trimming](PrimaryTrimSquare.lean) checks `trim_primary` for
  the same square width and center bounds. The matcher succeeds on each
  queried radius-one tile tag and returns true only for permitted slots.
  The [clearing proof](PrimaryTrimProof.lean) takes at most 900 supplied
  in-bounds candidate indices with the corresponding permission premise.
  Fairness and trim both require a valid initial draw state and an
  in-bounds result with a valid successor for every draw from a valid
  state with a supplied length from 1 through 900.
- The [ruin attempt](RuinTargetProof.lean) requires an index in both
  supplied slices and successful neighbor and tag callbacks. The
  [ruin pass](RuinPassProof.lean) requires both slices to match the
  supplied tile count, a valid initial draw state, and a successful
  in-bounds draw with a valid successor for every valid state. Its
  neighbor callback must succeed for each same-length current board and
  in-bounds index. Both retain the full records at positive-status slots.

The pinned development and release village gates audit these proofs. The
release gate recaptures source mutations that change a fairness key, a
trimmed tile's terrain, and a ruin key, and requires rejection of each
changed write. These contracts assume successful allocation. The actual
generator call sequence, its callbacks, and the final board remain open.
