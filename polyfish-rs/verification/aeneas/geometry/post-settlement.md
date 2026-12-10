# Post-settlement resource continuation

The [release village gate](verify_village_release.py) captures
`post_settlement::run` from the default-feature Cargo release build on
`x86_64-unknown-linux-gnu`. The [order proof](PostSettlementProof.lean)
checks that the captured helper threads the board and RNG through the
settlement-resource visit, fairness, primary trimming and late-feature
dispatch in order. The concrete visit theorem instantiates the visit
with the same-run [settlement resource bridge](SettlementResourceBridgeProof.lean).
Fairness and trim receive the checked release `next_index` operation,
and the late dispatch remains a supplied operation with its own
board/RNG result.

For at least two capital entries, fairness gathers the score vector
from the input board and computes one maximum before injection. If
`score_capital` succeeds on every input capital, the score vector's
centers equal the input list, including its order and duplicates. With
a supplied first score at slot zero, the maximum loop returns one of
the input scores and is at least every input score. When a supplied
in-range score satisfies `score + 4 = maximum` in release arithmetic,
the injection step advances that slot with the same board and RNG.
The release gate recaptures source changes that put trimming before
fairness, admit equality at the injection threshold, and record slot
zero as every center. Lean rejects each corresponding theorem.

The capture trusts the pinned compiler, Charon and Aeneas. The gate
kernel-checks the raw generated Rust translation, then checks the
reused generated declarations against its shared release model. The
[linker](render_post_settlement.py) accepts only the expected external
declarations, uses the checked RNG and reviewed standard-library UTF-8
byte equality, view and copy models, and binds the two opaque call names
as parameters. It preserves the generated executable bodies and their
state updates. The vector and string models assume successful
allocation. The kernel checks the linked model and theorem assumptions.

## Preservation through primary trimming

The [score proof](PostSettlementScores.lean) bounds every radius-two score
from zero through 100. It requires a square board of width 1 through 30,
in-bounds supplied capitals, representable UTF-8 byte lengths, and the
release vector allocation model. The actual snapshot keeps every supplied
capital in order and carries those bounds to the recorded maximum. The
[fairness](PostSettlementFrames.lean) and [trim](PostSettlementTrim.lean)
loop proofs thread a valid RNG and preserve the board length and every
tile outside the corresponding squares in its entirety. Fairness uses
the captured terrain and fallback tag selection. Trim uses the captured
primary-resource selector and matcher. Each reached trim state, including
the initial one, must have tags whose UTF-8 byte lengths fit in `usize`.

The [composition](PostSettlementCarry.lean) instantiates the concrete
settlement visit and connects the captured fairness and trim schedules.
At entry, both the board and settlement slice must have width squared
entries and all board tags must be representable. It requires a valid
RNG and the trim byte-bound premise through the actual reached states.
The corollary uses a supplied `BoardVillagePlacement.phaseResult` for
the same width and tile count, with placement input length equal to
that count. It assumes that each supplied capital has a pre-placement
status of two. At every slot whose status changed from zero to one,
the continuation input must agree with the placement output. The trace
then shows that these slots are occupied at entry and lie outside the
capital squares. Each such slot retains its complete placement tile
through the return from primary trimming. The board and RNG are threaded
through both phases.

The release gate checks these proofs against the same source-audited
capture. Recording the slot-zero capital for every snapshot entry also
fails the new bounded snapshot theorem. A separate fresh source mutation
clears tile zero after the trim call and fails the trim frame proof.

The generator binding checks source text around the call and its
arguments. Runtime reachability with valid inputs, correspondence of the
actual capital list and placement input, and carry from earlier phases
remain separate proof obligations. The linked run proof places the
supplied late callback after the verified prefix. The concrete late
dispatcher and callbacks, symmetry, and the final state remain open.
