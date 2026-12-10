import hashlib

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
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
STRUCTURE_LOOKUP_MODEL_CLAIM = (
    "The captured materialization loop in the pinned Cargo release configuration for "
    "`x86_64-unknown-linux-gnu` with default features uses a Lean model writer in this proof. "
    "The supplied tile vector must have distinct signed 32-bit keys, and modeled string tags must have "
    "UTF-8 byte length at most `usize::MAX`. The prepare callback must succeed for every state and tile. "
    "The writer applies the ordered structure events to an initially empty model store. The assumed store "
    "laws say lookup in the empty store returns `None`. Inserting an optional value `v` at key `k` gives "
    "`Some(v)` when looking up `k` and preserves lookup at every other key. For every signed 32-bit query, "
    "the modeled raw lookup returns `Some(Some(value))` if an event supplies that value at the key and "
    "`None` if the key has no event. The flattened lookup returns `Some(value)` or `None`, respectively. "
    "The proof uses the checked traversal and its UTF-8 byte models. The real Rust `IndexMap` laws, "
    "allocation success, the actual generator callbacks, and lookup in the returned `GameState` remain "
    "separate proof obligations."
)
EVIDENCE = "aeneas-materialization-release-evidence"
STRUCTURE_MATERIALIZATION_INVOCATION = (
    'python3 "$gate/verify_structure_materialization_release.py" --repo "$GITHUB_WORKSPACE" '
    f'--out "$RUNNER_TEMP/{EVIDENCE}" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
)
NAMESPACE = "StructureMaterializationProof"
THEOREM = f"{NAMESPACE}.visit_exact"
VISIT_AUDITS = {THEOREM, f"{NAMESPACE}.visit_exact_with_invariant"}
LOOKUP_NAMESPACE = "StructureLookupModel"
LOOKUP_THEOREMS = tuple(f"{LOOKUP_NAMESPACE}.{name}" for name in (
    "lookup_from_empty_unique", "findStructure_of_event", "lookup_after_materialization",
))
LOOKUP_AUDITS = {*LOOKUP_THEOREMS, f"{LOOKUP_NAMESPACE}.emitted_keys"}
REVIEWED_LOOKUP = "810e0892a71631a68ff0afd82b2e9a5327f7a2b1a03d82725bd218839127b85c"
REVIEWED_SOURCE = "95faa37d173bc9acf3ab18cdd8e61801e86ad30b3f8f03587b109e20a5ca1169"
REVIEWED_PROOF = "6b19f522b934fcbeef21a6a7b7803146d0099800bc9d62b79c615f8163695995"
REVIEWED_VIEW = "2d9f1fb5a509127f2a4899e042d61b9135f6ea72ec9b636a79c0def7e862b846"
REVIEWED_GATE = "9e0ea3f961c216737d4fee1c09d9959fba5ac9476156c8d6b15d16e70a0a1e29"


def check_structure_materialization_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    source = repo / "polyfish-rs/src/mapgen/materialize.rs"
    proof = geometry / "StructureMaterializationProof.lean"
    view = geometry / "StringByteView.lean"
    expected_links = [
        ("`materialize::visit_materialization`", source),
        (f"`{THEOREM}`", proof),
        ("String view model", view),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The materialization claim must link the production traversal, theorem, string view and gate")
    check_reviewed_materialization(repo, gate, check_lean_audits)


def check_structure_lookup_model_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    model = geometry / "StructureLookupModel.lean"
    expected_links = [
        ("`materialize::visit_materialization`", repo / "polyfish-rs/src/mapgen/materialize.rs"),
        (f"`{THEOREM}`", geometry / "StructureMaterializationProof.lean"),
        *((f"`{theorem}`", model) for theorem in LOOKUP_THEOREMS),
        ("Materialization Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The structure lookup claim must link the traversal, modeled lookup proofs and release gate")
    check_lean_audits(model, LOOKUP_NAMESPACE, LOOKUP_AUDITS, "structure lookup model")
    if hashlib.sha256(model.read_bytes()).hexdigest() != REVIEWED_LOOKUP:
        raise ValueError("Reviewed structure lookup laws, modeled writer or proof changed")
    check_reviewed_materialization(repo, gate, check_lean_audits)


def check_reviewed_materialization(repo, gate, check_lean_audits):
    geometry = gate.parent
    source = repo / "polyfish-rs/src/mapgen/materialize.rs"
    proof = geometry / "StructureMaterializationProof.lean"
    view = geometry / "StringByteView.lean"
    tag_gate = geometry / "verify_structure_tag_release.py"
    check_lean_audits(proof, NAMESPACE, VISIT_AUDITS, "structure materialization")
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
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The materialization claim requires current-attempt release completion evidence")
