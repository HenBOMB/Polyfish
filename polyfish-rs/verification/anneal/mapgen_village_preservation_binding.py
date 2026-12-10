import hashlib

from mapgen_release_village_binding import check_release_village_capture


VILLAGE_PRESERVATION_ENTRY = "`VillagePreservation.run`"
VILLAGE_PRESERVATION_PROOF = "VillagePreservationProof.lean"
VILLAGE_PRESERVATION_THEOREM = "VillagePreservation.preserves_selected"
VILLAGE_PRESERVATION_CLAIM = (
    "In the pinned Cargo development and release configurations on x86-64 Linux, with default features, "
    "`VillagePreservation.run` is a Lean sequence that runs starting resource, settlement visit, fairness, "
    "and primary trim jobs followed by the captured ruin, starfish, and lighthouse writers in that order. "
    "Each gate checks the composition against one capture of the board and writer helpers, "
    "with separately checked RNG models from the same profile. "
    "The width must be 1 through 30. The tile count must be `width²`, and the placement input tile and "
    "settlement slices must have that length. One checked `BoardVillagePlacement.phaseResult` for the supplied "
    "profile, width, and tile count provides the early sequence's tiles and valid RNG. "
    "The late writers receive the updated tiles and RNG, and the same placement result's output settlement slice. "
    "The early proof establishes their tile carry premise at positions whose settlement status changed from 0 to 1. "
    "The resource job lists are supplied. Visit centers must equal the row-major list of positions with positive "
    "status in the placement output. Preparing the chooser must succeed and retain the incoming RNG for every "
    "current tile slice of that length, in-bounds center, and valid RNG state. For every valid chooser state, "
    "both inner flags, and every terrain, the chooser must successfully return an optional string tag and leave "
    "a valid RNG state. Starting resource, fairness, and trim jobs use the profile's checked `next_index`. "
    "Those job centers must be in bounds. Every fairness "
    "and trim center must have status 2 in the placement input settlement slice. Each fairness score is at most "
    "`i32::MAX - 4`, and its maximum score is below `i32::MAX`. The starting resource and fairness tag callbacks "
    "must successfully return strings for the supplied states, and trim matchers must succeed for every optional tag. "
    "The late sequence takes the ruin and starfish counts and lighthouse version as inputs. It uses a zero "
    "ruin water limit and the profile's checked `next_range(0, tile_count)` for the two random stages. "
    "For every current tile slice of that length and every in-bounds index, the ruin and starfish proximity "
    "callbacks must successfully return a Boolean. The ruin callback receives the placement output settlement slice. "
    "The ruin and starfish tag callbacks must successfully return strings for the supplied states, and at version "
    "114 and above the lighthouse callback must return the supplied tag. "
    "With these premises, the sequence completes in the Lean model, whose vector operations assume successful "
    "allocation. It retains the tile slice length and a valid RNG state, and preserves the full placement output "
    "tile record at each position whose settlement status changed from 0 to 1. Separate proof obligations cover "
    "generator dispatch and the actual job lists, capital markers, arguments and callbacks, "
    "and final board materialization and lookup."
)
REVIEWED_PROOF = "9e87cbb30a49e2c8e828ca9c1df5c4f0462b0c8a56bb39ebb9a406dbdd2b4dc3"


def check_village_preservation_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    release_gate = geometry / "verify_village_release.py"
    range_proof = geometry.parent / "range_sampling/CertifiedRange.lean"
    proof = geometry / VILLAGE_PRESERVATION_PROOF
    expected_links = [
        (VILLAGE_PRESERVATION_ENTRY, proof),
        ("`BoardVillagePlacement.phaseResult`", geometry / "BoardVillagePlacementProof.lean"),
        ("`EarlyResourceCarry.phase_carry`", geometry / "EarlyResourceCarry.lean"),
        ("`AsymmetricTail.late_writers_preserve_selected`", geometry / "AsymmetricTailProof.lean"),
        ("`DotNetRandom::next_range`", repo / "polyfish-rs/src/dotnet_rng.rs"),
        ("`PolyfishBinary64.nextRange_positive`", range_proof),
        (f"`{VILLAGE_PRESERVATION_THEOREM}`", proof),
        ("Release village Aeneas gate", release_gate),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The village preservation claim must link the placement result, sequence proofs, draw and both gates")
    check_lean_audits(proof, "VillagePreservation", {VILLAGE_PRESERVATION_THEOREM}, "village preservation")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_PROOF:
        raise ValueError("Reviewed village preservation composition proof changed")
    check_release_village_capture(release_gate)
    return proof
