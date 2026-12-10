import hashlib

from mapgen_release_village_binding import check_release_village_capture


SETTLEMENT_HANDOFF_GATE = "Release settlement handoff Aeneas gate"
SETTLEMENT_HANDOFF_PROOF = "SettlementHandoffProof.lean"
SETTLEMENT_HANDOFF_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "the captured `SettlementHandoff` constructor for Drylands retains the supplied settlement vector "
    "and disables shaped water for every player count and symmetry flag. Each pre-placement mark leaves "
    "that handoff unchanged for every index and status. The water accessor returns no mutable borrow, "
    "and its backward model retains the same handoff. The placement dispatcher calls its supplied callback "
    "with the original settlement vector and yields exactly the callback result. The composition proves this "
    "handoff after any finite sequence of mark calls. If the vector is the one returned by the checked "
    "Drylands duel initializer, the callback receives both status-2 capital markers at their original indices. "
    "This statement covers the supplied vector and carries the initializer's own premises. "
    "On recaptured Rust mutations, the gate rejects enabling Drylands marks or skipping placement for Drylands. "
    "The result relies on the pinned compiler, Charon, Aeneas, and its models of vectors "
    "and mutable borrows. Separate proof obligations cover reaching the dispatcher with that vector in the generator, "
    "executing terrain and biome logic, what the actual placement callback returns, and the final board."
)
HANDOFF_NAMESPACE = "DrylandsSettlementHandoff"
HANDOFF_THEOREMS = tuple(f"{HANDOFF_NAMESPACE}.{name}" for name in (
    "new_keeps_statuses", "shape_water_disabled", "marks_keep_statuses", "water_cannot_borrow",
    "placement_receives_statuses", "handoff_after_marks",
))
REVIEWED_PROOF = "d39ae17ccd6a4a1906accc265d37378ad02557097347ce188be4b7b0be12611a"


def check_settlement_handoff_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    mapgen = repo / "polyfish-rs/src/mapgen"
    source = mapgen / "settlement_handoff.rs"
    proof = geometry / SETTLEMENT_HANDOFF_PROOF
    expected_links = [
        ("`SettlementHandoff`", source),
        ("`start_board::initialize`", mapgen / "start_board.rs"),
        ("Checked Drylands duel initializer", geometry / "StartBoardProof.lean"),
        *((f"`{theorem}`", proof) for theorem in HANDOFF_THEOREMS),
        (SETTLEMENT_HANDOFF_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The settlement handoff claim must link the initializer, handoff, proofs and release gate")
    check_release_village_capture(gate)
    check_lean_audits(proof, HANDOFF_NAMESPACE, set(HANDOFF_THEOREMS), "settlement handoff")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_PROOF:
        raise ValueError("Reviewed settlement handoff proof changed")
    return proof
