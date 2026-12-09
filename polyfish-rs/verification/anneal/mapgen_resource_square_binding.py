import hashlib
import re

from mapgen_aeneas_completion import LANES
from mapgen_outer_village_binding import REVIEWED_GATE_SHA256
from mapgen_release_capital_binding import SHARED_HELPERS, helper_digest


RESOURCE_SQUARE_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, for every profile, "
    "width 1 through 30, and radius 0 through 2, the list returned by the captured `get_square_indices` "
    "excludes every index selected by the checked post-terrain village placement phase. The center "
    "must be an in-bounds row-major index whose entry in the phase input settlement slice equals 2. "
    "The result must satisfy `BoardVillagePlacement.phaseResult` for the same width and profile, "
    "a tile count of `width²`, and row-major tile, land-flag, and settlement-status input slices "
    "of that length. For the captured phase to establish this result, the initial draw state must "
    "be valid. Each draw at a length from 1 through 900 from a valid state must succeed, return "
    "an index below that length, and leave a valid state. The tag callback must successfully return "
    '`"village"`. '
    "The same selection trace accounts for the phase's returned tile and settlement writes. "
    "Separate proof obligations cover generator execution, the correspondence between its capital cells "
    "and these input markers, the resource loops' target-to-write relations, and preservation on the final board."
)
RESOURCE_SQUARE_PROOF = "CapitalResourceSquaresProof.lean"
RESOURCE_SQUARE_NAMESPACE = "CapitalResourceSquares"
RESOURCE_SQUARE_THEOREM = f"{RESOURCE_SQUARE_NAMESPACE}.excludes_selected_villages"
RESOURCE_SQUARE_EVIDENCE = "aeneas-village-placement-evidence"
REVIEWED_SQUARE_SOURCE = "c6f249a6a253da83c71dd40b7e1d1d5bf19020b90bac6028d4fdcf2302ebb7d9"
REVIEWED_PROOFS = {
    RESOURCE_SQUARE_PROOF: "073a8cc65147bc5833f1fb41ed377f8151a102f7f8d701133c77dc97fff77c8a",
    "GeometryUniversal.lean": "a3e538c3de7b157f00e2063ac5c4952310fcedbd049dbe31940da7d6dc2aa5f3",
}
REVIEWED_CAPTURE_HELPERS = "c29bcbd59c2451be94dd4c436567d35af41d4e6f706bc4000c50043dca1fdd64"
REVIEWED_COMPLETION = "540d14dbe4048f1c47137ba13adb0bb74df368edb6d7d5ba3d879c4cff131a34"
REVIEWED_COMPLETION_HELPERS = "193f18d3ab79f6523d2af9f160224623e7156e9b42d5b62e012711133a72ad88"


def check_resource_square_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    src = repo / "polyfish-rs/src"
    square_source = src / "functions.rs"
    proof = geometry / RESOURCE_SQUARE_PROOF
    expected_links = [
        ("`get_square_indices`", square_source),
        ("`village_writes::place_post_terrain`", src / "mapgen/village_writes.rs"),
        ("`PolyfishGeometry.square_indices_correct`", geometry / "GeometryUniversal.lean"),
        ("`BoardVillagePlacement.place_post_terrain_exact`", geometry / "BoardVillagePlacementProof.lean"),
        (f"`{RESOURCE_SQUARE_THEOREM}`", proof),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The capital resource square claim must link the captured entries, proofs and gate")

    definitions = re.findall(rb"^pub fn get_square_indices\([^\n]*\n.*?^}\n",
                             square_source.read_bytes(), re.MULTILINE | re.DOTALL)
    if len(definitions) != 1 or hashlib.sha256(definitions[0]).hexdigest() != REVIEWED_SQUARE_SOURCE:
        raise ValueError("The capital resource square claim requires the reviewed production square helper")

    check_lean_audits(proof, RESOURCE_SQUARE_NAMESPACE, {RESOURCE_SQUARE_THEOREM}, "capital resource square")
    for filename, reviewed in REVIEWED_PROOFS.items():
        if hashlib.sha256((geometry / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed capital resource square proof changed in {filename}")

    if (hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE_SHA256
            or helper_digest(geometry / "verify.py", SHARED_HELPERS | {"capture", "compile_model"})
            != REVIEWED_CAPTURE_HELPERS):
        raise ValueError("Reviewed capital resource square capture, translation or audit changed")

    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["development"].count(RESOURCE_SQUARE_EVIDENCE) != 1
        or RESOURCE_SQUARE_EVIDENCE in LANES["release"]
        or hashlib.sha256((geometry / "verify_completion.py").read_bytes()).hexdigest() != REVIEWED_COMPLETION
        or helper_digest(completion, {"check_records", "main"}) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The capital resource square claim requires current-attempt development completion evidence")
