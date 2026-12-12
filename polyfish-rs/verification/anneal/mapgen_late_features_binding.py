import hashlib

from mapgen_aeneas_completion import LANES, WORKERS
from mapgen_asymmetric_tail_binding import REVIEWED_PREREQUISITES, REVIEWED_TAIL_PROOF, REVIEWED_WRITERS, TAIL_THEOREMS
from mapgen_late_features_source import check_late_feature_sources
from mapgen_outer_village_binding import REVIEWED_GATE_SHA256 as REVIEWED_DEV_VILLAGE
from mapgen_release_capital_binding import REVIEWED_GATE_FILES
from mapgen_release_village_binding import check_release_village_capture
from mapgen_resource_roll_binding import REVIEWED_SETUP
from mapgen_structure_materialization_binding import REVIEWED_GATE as REVIEWED_MATERIALIZATION


LATE_FEATURE_PROOF = "LateFeaturesProof.lean"
LATE_FEATURE_GATE = "Late-feature sequencer release Aeneas gate"
LATE_FEATURE_CLAIM = (
    "In the pinned Cargo development and release captures on `x86_64-unknown-linux-gnu` with default features, "
    "the captured `late_features::place` has exactly the result of calling the ruin helper, then the supplied "
    "starfish count callback, then the starfish helper, then the lighthouse helper. "
    "The starfish and lighthouse writers receive the preceding writer's tile slice. The ruin stage's returned draw state goes to "
    "the starfish stage, and the sequencer returns the lighthouse tile slice with the starfish draw state. "
    "The equality includes modeled failures at any stage. "
    "For the village preservation theorem, the width must be 1 through 30, the tile count must be `width²`, "
    "and the tail tile slice and the placement input tile and settlement slices must each have that length. "
    "A supplied `BoardVillagePlacement.phaseResult` must relate the placement inputs and outputs for the same "
    "width, tile count, profile, land flags, and placement draw-validity predicate. "
    "The sequencer uses that result's output settlement slice. At each slot whose settlement status changed "
    "from 0 to 1 in the placement result, the tail input tile must equal the complete finished tile recorded there. "
    "The water ruin limit must be zero, and the count callback must succeed with the supplied starfish count. "
    "The initial tail draw state must be valid. A draw at `width²` from every valid state must succeed, "
    "return an in-bounds index, and leave a valid state. For every current tile slice of that length and every "
    "in-bounds index, both neighbor callbacks must successfully return a Boolean. The ruin callback receives "
    "the placement output settlement slice. The ruin and starfish tag callbacks must succeed, and at version "
    "114 and above the lighthouse tag callback must succeed with the supplied tag. Under these premises, the "
    "sequencer completes with the same tile slice length and a valid draw state, and each newly marked tile "
    "still equals its complete finished placement tile. "
    "The captures rely on the pinned compiler, Charon, Aeneas, and its models of integer arithmetic, slices, "
    "borrows, and vectors with successful allocation. The release gate recaptures a Rust source change that "
    "moves lighthouses before ruins and requires the order theorem to fail. "
    "The caller check verifies the reviewed Rust dispatch and callback text. A separate whole-generator "
    "source check guards the enclosing code. Runtime reachability, the real generator's inputs and callbacks, "
    "carry across earlier phases, symmetry dispatch, materialization, and the returned `GameState` remain "
    "separate proof obligations."
)
LATE_FEATURE_PROOFS = (
    ("LateFeaturesOrder.lean", "place_exact", "859e1b56ad857624dc917fce86fe5387e5e7bcb62f93a4e4b6300ebe25f44718"),
    (LATE_FEATURE_PROOF, "place_preserves_selected", "342695fb7643bab71f5380b5dfa170217301557ca40ab66cdea5b8b34e58f9b1"),
)
LATE_FEATURE_GATES = (
    ("Late-feature sequencer development Aeneas gate", "verify_village_placement.py",
     "development", "aeneas-village-placement-evidence"),
    (LATE_FEATURE_GATE, "verify_village_release.py", "release-rng", "aeneas-village-release-evidence"),
)
REVIEWED_SOURCE_CHECK = "14766fdcb95e2c06a277fa8adcaad4c6b9dd55bf00ac20f50a6e297afb19942c"
REVIEWED_DEV_CAPTURE = "3c469c0bbaad418415276763732718ef804a7284319c1529ec7aebdee23f53e5"


def check_late_feature_source_guards(source_check, enclosing_source_gate):
    for path, digest in ((source_check, REVIEWED_SOURCE_CHECK), (enclosing_source_gate, REVIEWED_MATERIALIZATION)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reviewed late-feature source, capture or completion binding changed in {path.name}")


def check_late_features_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    generator = repo / "polyfish-rs/src/mapgen.rs"
    sources = generator.with_suffix("")
    wrapper = sources / "late_features.rs"
    source_check = repo / "polyfish-rs/verification/anneal/mapgen_late_features_source.py"
    enclosing_source_gate = geometry / "verify_structure_materialization_release.py"
    expected_links = [
        ("`late_features::place`", wrapper),
        ("`ruins::place`", sources / "ruins.rs"),
        ("`starfish::place`", sources / "starfish.rs"),
        ("`lighthouses::place`", sources / "lighthouses.rs"),
        ("Generator call site", generator),
        ("Reviewed dispatch source check", source_check),
        ("Whole-generator source check", enclosing_source_gate),
        *((f"`LateFeatures.{theorem}`", geometry / file) for file, theorem, _ in LATE_FEATURE_PROOFS),
        ("`AsymmetricTail.late_writers_preserve_selected`", geometry / "AsymmetricTailProof.lean"),
        ("`BoardVillagePlacement.phaseResult`", geometry / "BoardVillagePlacementProof.lean"),
        *((label, geometry / file) for label, file, _, _ in LATE_FEATURE_GATES),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The late-feature sequencer claim must link its source, audited theorems and both capture gates")
    check_late_feature_source_guards(source_check, enclosing_source_gate)
    for path, digest in (
        (repo / ".github/actions/setup-aeneas/action.yml", REVIEWED_SETUP),
        (geometry / "verify_village_placement.py", REVIEWED_DEV_VILLAGE),
        (geometry / "development_capture.py", REVIEWED_DEV_CAPTURE),
        (geometry / "verify_completion.py", REVIEWED_GATE_FILES["verify_completion.py"]),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reviewed late-feature source, capture or completion binding changed in {path.name}")
    check_late_feature_sources(generator.read_bytes(), wrapper.read_bytes(),
                               wrapper.with_name("post_settlement.rs").read_bytes())
    for file, reviewed in REVIEWED_WRITERS.items():
        production = (sources / file).read_bytes().partition(b"#[cfg(test)]")[0]
        if hashlib.sha256(production).hexdigest() != reviewed:
            raise ValueError(f"Reviewed late-feature writer source changed in {file}")
    for file, theorem, digest in LATE_FEATURE_PROOFS:
        proof = geometry / file
        check_lean_audits(proof, "LateFeatures", {f"LateFeatures.{theorem}"}, "late-feature sequencer")
        if hashlib.sha256(proof.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reviewed late-feature theorem or premises changed in {file}")
    tail = geometry / "AsymmetricTailProof.lean"
    check_lean_audits(tail, "AsymmetricTail", set(TAIL_THEOREMS), "late-feature sequencer dependency")
    for file, digest in ((tail.name, REVIEWED_TAIL_PROOF), *REVIEWED_PREREQUISITES.items()):
        if hashlib.sha256((geometry / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reviewed late-feature proof dependency changed in {file}")
    for _, file, lane, evidence in LATE_FEATURE_GATES:
        evidence_lanes = [worker for worker in WORKERS for output in LANES[worker] if output == evidence]
        if evidence_lanes != [lane]:
            raise ValueError(f"The late-feature sequencer claim requires current-attempt {lane} evidence from {file}")
    check_release_village_capture(gate)
    return geometry / LATE_FEATURE_PROOF
