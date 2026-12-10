import hashlib

from mapgen_release_village_binding import check_release_village_capture


TAIL_ENTRY = "`AsymmetricTail.run`"
TAIL_CLAIM = (
    "In the pinned Cargo development and release configurations on `x86_64-unknown-linux-gnu` "
    "with default features, "
    "`AsymmetricTail.run` is a Lean sequence of the captured ruin, starfish, and lighthouse "
    "helpers in that order. The release gate captures the production village placement phase "
    "and these three writers together and checks the composition against that capture. "
    "The sequence passes a zero ruin water limit, threads one draw state through "
    "both random stages, and takes the ruin and starfish counts and lighthouse version as inputs. "
    "The width must be 1 through 30, and the placement input tile and settlement slices and the "
    "tail input tile slice must each have length `width²`. The sequence assumes a checked "
    "`BoardVillagePlacement.phaseResult` for the same profile, width, and `width²` tile count "
    "and uses its output settlement slice. "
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
    "passes, and final structure materialization and lookup. The result relies on the pinned "
    "compiler, Charon, Aeneas, and its models of integer arithmetic and slices."
)
TAIL_PROOF = "AsymmetricTailProof.lean"
REVIEWED_WRITERS = {
    "ruins.rs": "62884c4cd9796131078754a275c34702039caec54415401fb095291c95a82e61",
    "starfish.rs": "c66aa54ca2e8731c092df55ede670738c12dd095973b755113d7ee6d75d1d2dc",
    "lighthouses.rs": "5d88ea2d563a5864ac683d46663828fb935a46e570f043d4188adc8f8ee07bc4",
}
REVIEWED_PREREQUISITES = {
    "BoardVillagePlacementProof.lean": "ea83a963ae78422a18563bc44f14bf3fdc6ddbe3e9f9016214168c4ad1e85f6a",
    "VillagePruningProof.lean": "89bcda82bec4120f8196c0874c07f370eac2a6b339804f00455396a159774c97",
    "VillageEligibilityProof.lean": "219c5ccd48e7f2051a41357242b0d7a54f7653eb7b614ac132185a9a7e3e5f4d",
    "VillageWritesProof.lean": "2868095b4e5345fc706292a60877719563ef0a0346d3e5cba2ef044b2a5d6fc9",
    "RuinTargetProof.lean": "0734847930852e7106c60803320a9488428a4cf346465ea01129db6b32346e74",
    "RuinPassProof.lean": "e118438598c15205a99fed1cdf3de94500a9c5a73e711be01749b848c8d5413f",
    "StarfishProof.lean": "79949c21a9f93f65f4438274dabf4bf6008eab7fd8a069e466b8b1c203182b0b",
    "LighthouseCornersProof.lean": "2201f6cb094475c2b84c48b3063b2aa22204e264e0ceca0cda8e767c751d4524",
    "LighthouseWritesProof.lean": "8666e80a270e21ee4429882ed36d37b266e7aea511b7021610a9e5cbe391f9f2",
}
REVIEWED_TAIL_PROOF = "16f1a1f4bf3793147bec50dcbeba8ddef185d1552477a64909c26c46a47fa71c"
TAIL_THEOREMS = (
    "AsymmetricTail.late_writers_preserve_protected",
    "AsymmetricTail.phase_positions_are_protected",
    "AsymmetricTail.late_writers_preserve_selected",
)


def check_asymmetric_tail_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    release_gate = geometry / "verify_village_release.py"
    mapgen = repo / "polyfish-rs/src/mapgen"
    proof = geometry / TAIL_PROOF
    expected_links = [
        (TAIL_ENTRY, proof),
        ("`village_writes::place_post_terrain`", mapgen / "village_writes.rs"),
        ("`ruins::place`", mapgen / "ruins.rs"),
        ("`starfish::place`", mapgen / "starfish.rs"),
        ("`lighthouses::place`", mapgen / "lighthouses.rs"),
        ("`BoardVillagePlacement.phaseResult`", geometry / "BoardVillagePlacementProof.lean"),
        ("`BoardVillagePlacement.place_post_terrain_exact`", geometry / "BoardVillagePlacementProof.lean"),
        ("`RuinPass.place_preserves_settled_tiles`", geometry / "RuinPassProof.lean"),
        ("`Starfish.place_preserves_tagged`", geometry / "StarfishProof.lean"),
        ("`LighthouseWrites.place_exact`", geometry / "LighthouseWritesProof.lean"),
        *((f"`{theorem}`", proof) for theorem in TAIL_THEOREMS),
        ("Release village Aeneas gate", release_gate),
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
    check_release_village_capture(release_gate)
    return proof
