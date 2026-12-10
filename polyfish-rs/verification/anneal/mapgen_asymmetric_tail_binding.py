import hashlib


TAIL_ENTRY = "`AsymmetricTail.run`"
TAIL_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, "
    "`AsymmetricTail.run` is a Lean sequence of the captured ruin, starfish, and lighthouse "
    "helpers in that order. It passes a zero ruin water limit, threads one draw state through "
    "both random stages, and takes the ruin and starfish counts and lighthouse version as inputs. "
    "The width must be 1 through 30, and the placement input tile and settlement slices and the "
    "tail input tile slice must each have length `width²`. The sequence uses the output settlement "
    "slice from a checked `BoardVillagePlacement.phaseResult` for the same width and `width²` tile count. "
    "That result identifies the selected village positions exactly by settlement changes from 0 to 1. "
    "At every such position the tail input tile must equal the recorded finished tile in the placement result. "
    "The initial tail draw state must be valid. A draw at `width²` from every valid state must succeed, "
    "return an in-bounds index, and leave a valid state. For every current tile slice of that length "
    "and every in-bounds index, the ruin and starfish proximity callbacks must successfully return a Boolean. "
    "The ruin callback receives the placement output settlement slice. The ruin and starfish tag callbacks "
    "must succeed, and at version 114 and above the lighthouse callback must return the supplied tag. "
    "With these premises, the sequence completes, retains the tile slice length and a valid draw state, "
    "and keeps each selected village tile equal to its recorded finished tile. Separate proof obligations "
    "cover generator dispatch and its actual call sequence and arguments, the carry through earlier resource "
    "passes, and final structure materialization and lookup."
)
TAIL_PROOF = "AsymmetricTailProof.lean"
REVIEWED_WRITERS = {
    "ruins.rs": "62884c4cd9796131078754a275c34702039caec54415401fb095291c95a82e61",
    "starfish.rs": "c66aa54ca2e8731c092df55ede670738c12dd095973b755113d7ee6d75d1d2dc",
    "lighthouses.rs": "5d88ea2d563a5864ac683d46663828fb935a46e570f043d4188adc8f8ee07bc4",
}
REVIEWED_PREREQUISITES = {
    "BoardVillagePlacementProof.lean": "ea83a963ae78422a18563bc44f14bf3fdc6ddbe3e9f9016214168c4ad1e85f6a",
    "RuinPassProof.lean": "651784d354d562c58f09321dbeeff5f80e3eae4b670adab96a757d88c626094a",
    "StarfishProof.lean": "6a2794e4d7884510e947b3e6fc9d4b0fde272019d8df10b1a13beab0310d7263",
    "LighthouseWritesProof.lean": "f41fcee4a484d8371fa729022aa4260fe0488f491f57f0a941960628d638e220",
}
REVIEWED_TAIL_PROOF = "16f1a1f4bf3793147bec50dcbeba8ddef185d1552477a64909c26c46a47fa71c"
TAIL_THEOREMS = (
    "AsymmetricTail.late_writers_preserve_protected",
    "AsymmetricTail.phase_positions_are_protected",
    "AsymmetricTail.late_writers_preserve_selected",
)


def check_asymmetric_tail_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    mapgen = repo / "polyfish-rs/src/mapgen"
    proof = geometry / TAIL_PROOF
    expected_links = [
        (TAIL_ENTRY, proof),
        ("`ruins::place`", mapgen / "ruins.rs"),
        ("`starfish::place`", mapgen / "starfish.rs"),
        ("`lighthouses::place`", mapgen / "lighthouses.rs"),
        ("`BoardVillagePlacement.phaseResult`", geometry / "BoardVillagePlacementProof.lean"),
        ("`RuinPass.place_preserves_settled_tiles`", geometry / "RuinPassProof.lean"),
        ("`Starfish.place_preserves_tagged`", geometry / "StarfishProof.lean"),
        ("`LighthouseWrites.place_exact`", geometry / "LighthouseWritesProof.lean"),
        *((f"`{theorem}`", proof) for theorem in TAIL_THEOREMS),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The late-writer claim must link the ordered captured writers, proofs and gate")
    for filename, reviewed in REVIEWED_WRITERS.items():
        production = (mapgen / filename).read_bytes().partition(b"#[cfg(test)]")[0]
        if hashlib.sha256(production).hexdigest() != reviewed:
            raise ValueError(f"Reviewed late-writer production source changed in {filename}")
    for filename, reviewed in REVIEWED_PREREQUISITES.items():
        if hashlib.sha256((geometry / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed late-writer proof dependency changed in {filename}")
    check_lean_audits(proof, "AsymmetricTail", set(TAIL_THEOREMS), "late-writer")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_TAIL_PROOF:
        raise ValueError("Reviewed late-writer composition proof changed")
    return proof
