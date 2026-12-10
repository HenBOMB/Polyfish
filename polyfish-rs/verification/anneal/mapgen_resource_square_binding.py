import hashlib
import re

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_asymmetric_tail_binding import TAIL_CLAIM, TAIL_ENTRY, TAIL_PROOF, check_asymmetric_tail_binding
from mapgen_early_resource_binding import (
    EARLY_RESOURCE_CLAIM, EARLY_RESOURCE_ENTRY, EARLY_RESOURCE_PROOF, check_early_resource_binding,
)
from mapgen_fairness_binding import FAIRNESS_CLAIM, FAIRNESS_PROOF, check_fairness_binding
from mapgen_lighthouse_writes_binding import (
    LIGHTHOUSE_WRITES_CLAIM, LIGHTHOUSE_WRITES_PROOF, check_lighthouse_writes_binding,
)
from mapgen_outer_village_binding import REVIEWED_GATE_SHA256
from mapgen_primary_trim_binding import (
    PRIMARY_TRIM_CLAIM, PRIMARY_TRIM_ENTRY, PRIMARY_TRIM_PROOF, check_primary_trim_binding,
)
from mapgen_release_capital_binding import SHARED_HELPERS, helper_digest
from mapgen_starfish_binding import STARFISH_CLAIM, STARFISH_ENTRY, STARFISH_PROOF, check_starfish_binding
from mapgen_starting_resource_binding import (
    STARTING_RESOURCE_CLAIM, STARTING_RESOURCE_ENTRY, STARTING_RESOURCE_PROOF, check_starting_resource_binding,
)
from mapgen_village_preservation_binding import (
    VILLAGE_PRESERVATION_CLAIM, VILLAGE_PRESERVATION_ENTRY, VILLAGE_PRESERVATION_PROOF,
    check_village_preservation_binding,
)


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
RESOURCE_VISIT_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, "
    "`resources::visit_unoccupied` completes on a row-major tile slice of length `width²` "
    "for width 1 through 30, radius 0 through 30, and an in-bounds center index. "
    "The initial chooser state must be valid. For every terrain and valid chooser state, "
    "the callback must successfully return an optional string tag and leave a valid state. "
    "The chooser's inner flag is true exactly when the radius is 1. "
    "The loop leaves a valid chooser state and preserves the tile slice length, every tile "
    "outside the captured square, every tile with a tag on entry, and all non-tag fields of every tile. "
    "The result covers one captured invocation of the historical `FnMut` reference writer. "
    "The generator source calls the separate explicit-state writer. Separate proof obligations cover the "
    "generator's call sequence, the actual chooser satisfying its premises, the other resource passes, "
    "and preservation on the final board."
)
RESOURCE_VISIT_PROOF = "ResourceVisitProof.lean"
RESOURCE_VISIT_NAMESPACE = "ResourceVisit"
RESOURCE_VISIT_THEOREM = f"{RESOURCE_VISIT_NAMESPACE}.visit_preserves_frame"
RESOURCE_VISIT_AUDITS = {RESOURCE_VISIT_THEOREM, *(f"{RESOURCE_VISIT_NAMESPACE}.{name}" for name in (
    "visit_preserves_frame_and_tags", "tagsFrom_refl", "tagsFrom_trans",
))}
RESOURCE_CLAIMS = {
    RESOURCE_SQUARE_PROOF: RESOURCE_SQUARE_CLAIM,
    RESOURCE_VISIT_PROOF: RESOURCE_VISIT_CLAIM,
    FAIRNESS_PROOF: FAIRNESS_CLAIM,
    LIGHTHOUSE_WRITES_PROOF: LIGHTHOUSE_WRITES_CLAIM,
    STARTING_RESOURCE_PROOF: STARTING_RESOURCE_CLAIM,
    PRIMARY_TRIM_PROOF: PRIMARY_TRIM_CLAIM,
    STARFISH_PROOF: STARFISH_CLAIM,
    TAIL_PROOF: TAIL_CLAIM,
    EARLY_RESOURCE_PROOF: EARLY_RESOURCE_CLAIM,
    VILLAGE_PRESERVATION_PROOF: VILLAGE_PRESERVATION_CLAIM,
}
RESOURCE_EVIDENCE = "aeneas-village-placement-evidence"
REVIEWED_SQUARE_SOURCE = "c6f249a6a253da83c71dd40b7e1d1d5bf19020b90bac6028d4fdcf2302ebb7d9"
REVIEWED_VISIT_SOURCE = "d52b27f9ffa6b73b0aaae5e154da3acebd86f5e2bdd7cc1d057b3f80927a1151"
REVIEWED_VISIT_PROOF = "110f169ec98c091ccc9f8b97959f2ef0ca2f4818bd4f28d67d1bda82eea27767"
REVIEWED_PROOFS = {
    RESOURCE_SQUARE_PROOF: "073a8cc65147bc5833f1fb41ed377f8151a102f7f8d701133c77dc97fff77c8a",
    "GeometryUniversal.lean": "626864eb07a7ea89f1553ea8c5621d0c3f3d34311561369726118e26e7be4e4d",
}
REVIEWED_CAPTURE_HELPERS = "c29bcbd59c2451be94dd4c436567d35af41d4e6f706bc4000c50043dca1fdd64"
REVIEWED_COMPLETION = "540d14dbe4048f1c47137ba13adb0bb74df368edb6d7d5ba3d879c4cff131a34"
REVIEWED_COMPLETION_HELPERS = "85099e0d71ea723c88139a3afb9b22f5b6e5ccea23d83e94a5b0463470a3e4c9"


def check_square_source(square_source):
    definitions = re.findall(rb"^pub fn get_square_indices\([^\n]*\n.*?^}\n",
                             square_source.read_bytes(), re.MULTILINE | re.DOTALL)
    if len(definitions) != 1 or hashlib.sha256(definitions[0]).hexdigest() != REVIEWED_SQUARE_SOURCE:
        raise ValueError("The resource claim requires the reviewed production square helper")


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

    check_square_source(square_source)
    check_lean_audits(proof, RESOURCE_SQUARE_NAMESPACE, {RESOURCE_SQUARE_THEOREM}, "capital resource square")
    for filename, reviewed in REVIEWED_PROOFS.items():
        if hashlib.sha256((geometry / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed capital resource square proof changed in {filename}")
    return proof


def check_resource_visit_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    src = repo / "polyfish-rs/src"
    visit_source = src / "mapgen/resources.rs"
    proof = geometry / RESOURCE_VISIT_PROOF
    expected_links = [
        ("`resources::visit_unoccupied`", visit_source),
        ("`get_square_indices`", src / "functions.rs"),
        ("`PolyfishGeometry.square_indices_correct`", geometry / "GeometryUniversal.lean"),
        (f"`{RESOURCE_VISIT_THEOREM}`", proof),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The resource visit claim must link the captured entries, proofs and gate")
    definitions = re.findall(rb"^pub\(super\) fn visit_unoccupied\([^\n]*\n.*?^}\n",
                             visit_source.read_bytes(), re.MULTILINE | re.DOTALL)
    if len(definitions) != 1 or hashlib.sha256(definitions[0]).hexdigest() != REVIEWED_VISIT_SOURCE:
        raise ValueError("The resource visit claim requires the reviewed reference writer")
    check_lean_audits(proof, RESOURCE_VISIT_NAMESPACE, RESOURCE_VISIT_AUDITS, "resource visit")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_VISIT_PROOF:
        raise ValueError("Reviewed resource visit proof changed")
    return proof


def check_resource_binding(links, repo, gate, workflow, check_lean_audits):
    if links and links[0][0] == "`lighthouses::place`":
        proof = check_lighthouse_writes_binding(links, repo, gate, workflow, check_lean_audits)
    elif links and links[0][0] == "`fairness::inject`":
        proof = check_fairness_binding(links, repo, gate, workflow, check_lean_audits)
    elif links and links[0][0] == "`resources::visit_unoccupied`":
        proof = check_resource_visit_binding(links, repo, gate, workflow, check_lean_audits)
    elif links and links[0][0] == STARTING_RESOURCE_ENTRY:
        proof = check_starting_resource_binding(links, repo, gate, workflow, check_lean_audits, check_square_source)
    elif links and links[0][0] == PRIMARY_TRIM_ENTRY:
        proof = check_primary_trim_binding(links, repo, gate, workflow, check_lean_audits, check_square_source)
    elif links and links[0][0] == STARFISH_ENTRY:
        proof = check_starfish_binding(links, repo, gate, workflow, check_lean_audits)
    elif links and links[0][0] == TAIL_ENTRY:
        proof = check_asymmetric_tail_binding(links, repo, gate, workflow, check_lean_audits)
    elif links and links[0][0] == EARLY_RESOURCE_ENTRY:
        proof = check_early_resource_binding(links, repo, gate, workflow, check_lean_audits, check_square_source)
    elif links and links[0][0] == VILLAGE_PRESERVATION_ENTRY:
        proof = check_village_preservation_binding(links, repo, gate, workflow, check_lean_audits)
    else:
        proof = check_resource_square_binding(links, repo, gate, workflow, check_lean_audits)
    geometry = gate.parent
    if (hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE_SHA256
            or helper_digest(geometry / "verify.py", SHARED_HELPERS | {"capture", "compile_model"})
            != REVIEWED_CAPTURE_HELPERS):
        raise ValueError("Reviewed resource capture, translation or audit changed")

    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["development"].count(RESOURCE_EVIDENCE) != 1
        or RESOURCE_EVIDENCE in LANES["release"]
        or hashlib.sha256((geometry / "verify_completion.py").read_bytes()).hexdigest() != REVIEWED_COMPLETION
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The resource claim requires current-attempt development completion evidence")
    return proof
