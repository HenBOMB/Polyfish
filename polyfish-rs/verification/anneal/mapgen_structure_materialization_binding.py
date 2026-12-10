import hashlib

from mapgen_aeneas_completion import LANES
from mapgen_release_capital_binding import REVIEWED_GATE_FILES, SHARED_HELPERS, helper_digest
from mapgen_release_village_binding import REVIEWED_COMPLETION_HELPERS, REVIEWED_GATE as REVIEWED_CAPTURE
from mapgen_structure_tag_binding import (
    REVIEWED_GATE as REVIEWED_TAG_GATE,
    REVIEWED_HELPERS,
    REVIEWED_LEAN_HELPER,
    REVIEWED_PROOF as REVIEWED_TAG_PROOF,
    REVIEWED_SOURCE as REVIEWED_TAG_SOURCE,
)


STRUCTURE_MATERIALIZATION_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, `materialize::visit_materialization` "
    "takes a supplied tile vector whose modeled string tags have UTF-8 byte length at most `usize::MAX`. "
    "The prepare callback must succeed for every state and tile. The emit callback must succeed "
    "and append exactly the supplied tile and optional structure to its trace for every state, tile, "
    "prepared value, and optional structure. The loop terminates and appends the original tiles in "
    "input order, preserving every field including keys and tags. Each recorded row carries the exact "
    "structure classifier result for the input tag, or `None` for a tile with no tag. The rows with "
    "a structure give ordered `(tile.idx, StructureState)` events. The binding trusts the pinned "
    "compiler, Charon, Aeneas, its owned-vector iterator model, and the gate's executable UTF-8 byte "
    "models for Rust `String::as_str` and `str` equality. The proof ends at the callback trace. "
    "The generator's execution, its real callback effects, and final `IndexMap` insertion and lookup "
    "remain separate proof obligations."
)
EVIDENCE = "aeneas-materialization-release-evidence"
STRUCTURE_MATERIALIZATION_INVOCATION = (
    'python3 "$gate/verify_structure_materialization_release.py" --repo "$GITHUB_WORKSPACE" '
    f'--out "$RUNNER_TEMP/{EVIDENCE}" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
)
NAMESPACE = "StructureMaterializationProof"
THEOREM = f"{NAMESPACE}.visit_exact"
REVIEWED_SOURCE = "7e58484d07bb0f6898b4bd47a121fa09ee807de8289299dfdbfe79dce12f7a41"
REVIEWED_PROOF = "722803316748de921a958aa95186dd752b258440d702a6e9312e68cfc6c74d89"
REVIEWED_VIEW = "2d9f1fb5a509127f2a4899e042d61b9135f6ea72ec9b636a79c0def7e862b846"
REVIEWED_GATE = "beeb1308cb987d255d36bea5c3b76bb1c4bc0c95a8ba8c7b714b15a49c60c3df"


def check_structure_materialization_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    source = repo / "polyfish-rs/src/mapgen/materialize.rs"
    proof = geometry / "StructureMaterializationProof.lean"
    view = geometry / "StringByteView.lean"
    tag_gate = geometry / "verify_structure_tag_release.py"
    expected_links = [
        ("`materialize::visit_materialization`", source),
        (f"`{THEOREM}`", proof),
        ("String view model", view),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The materialization claim must link the production traversal, theorem, string view and gate")
    check_lean_audits(proof, NAMESPACE, {THEOREM}, "structure materialization")
    reviewed = (
        (source, REVIEWED_SOURCE, "production materialization traversal"),
        (proof, REVIEWED_PROOF, "materialization contract"),
        (view, REVIEWED_VIEW, "materialization string view model"),
        (gate, REVIEWED_GATE, "release materialization capture, proof or mutation binding"),
        (tag_gate, REVIEWED_TAG_GATE, "materialization classifier gate dependency"),
        (geometry / "StructureTagProof.lean", REVIEWED_TAG_PROOF, "materialization classifier proof dependency"),
        (source.with_name("structure_tag.rs"), REVIEWED_TAG_SOURCE, "materialization classifier source dependency"),
    )
    for path, digest, label in reviewed:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reviewed {label} changed")
    if (
        hashlib.sha256((geometry / "verify_village_release.py").read_bytes()).hexdigest() != REVIEWED_CAPTURE
        or helper_digest(geometry / "verify.py", SHARED_HELPERS | {"compile_model", "parse_gate_args"})
        != REVIEWED_HELPERS
        or helper_digest(geometry / "verify_village_placement.py", {"compile_proof"}) != REVIEWED_LEAN_HELPER
    ):
        raise ValueError("Reviewed materialization capture or proof helper changed")

    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["release"].count(EVIDENCE) != 1
        or EVIDENCE in LANES["development"]
        or hashlib.sha256((geometry / "verify_completion.py").read_bytes()).hexdigest()
        != REVIEWED_GATE_FILES["verify_completion.py"]
        or helper_digest(completion, {"check_records", "main"}) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The materialization claim requires current-attempt release completion evidence")
