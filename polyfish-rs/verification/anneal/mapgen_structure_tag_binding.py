import hashlib

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_release_capital_binding import REVIEWED_GATE_FILES, SHARED_HELPERS, helper_digest
from mapgen_release_village_binding import REVIEWED_COMPLETION_HELPERS, REVIEWED_GATE as REVIEWED_CAPTURE


STRUCTURE_TAG_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, `structure_tag::from_tag` "
    "terminates for every modeled Rust `&str`. The exact tags `village` and `capital` "
    "return `Some` with type `Village`, `lighthouse` returns `Some` with type `Lighthouse`, "
    "and `ruin` returns `Some` with type `Ruin`. Each returned structure has `level` and "
    "`founded` both zero. All other strings return `None`. The binding trusts the pinned "
    "compiler, Charon, Aeneas, and the gate's replacement of its opaque Rust `str` equality "
    "declaration with equality of Aeneas byte slices, based on the pinned Rust "
    "`str` equality and `as_bytes` implementations. The proof covers classifier return values. "
    "Generator execution and materialization and lookup through `BoardStructures` remain separate proof obligations."
)
EVIDENCE = "aeneas-structure-tag-release-evidence"
STRUCTURE_TAG_INVOCATION = (
    'python3 "$gate/verify_structure_tag_release.py" --repo "$GITHUB_WORKSPACE" '
    f'--out "$RUNNER_TEMP/{EVIDENCE}" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
)
NAMESPACE = "StructureTagProof"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in ("from_tag_exact", "village_constructor"))
REVIEWED_SOURCE = "64939f6de63767f3916431df4aa30287224e94602095ff6b8ffadaab761104d6"
REVIEWED_PROOF = "1a3c95003136fed0980c284c935080ed9eff3908ebd61df0f791a0aaa624efc8"
REVIEWED_GATE = "de6a836d3c6829cc6644abd9fe3e15ac7e770bdd11aceb796ba3dbf0b71ef66d"
REVIEWED_HELPERS = "cfc2aab74474811f5fc670c079cf723c076062ebd46fedd652c100dd2a748947"
REVIEWED_LEAN_HELPER = "de7e7bf47b578d11645ca92af87e5e1df1a94c1389ea89e7974235abac903088"


def check_structure_tag_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    source = repo / "polyfish-rs/src/mapgen/structure_tag.rs"
    proof = geometry / "StructureTagProof.lean"
    expected_links = [
        ("`structure_tag::from_tag`", source),
        *((f"`{name}`", proof) for name in THEOREMS),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The structure tag claim must link the production classifier, theorem proofs and release gate")
    if hashlib.sha256(source.read_bytes()).hexdigest() != REVIEWED_SOURCE:
        raise ValueError("Reviewed production structure tag classifier changed")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "structure tag")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_PROOF:
        raise ValueError("Reviewed structure tag contract changed")
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE:
        raise ValueError("Reviewed release structure tag capture, byte equality model, proof or mutation binding changed")
    if (
        hashlib.sha256((geometry / "verify_village_release.py").read_bytes()).hexdigest() != REVIEWED_CAPTURE
        or helper_digest(geometry / "verify.py", SHARED_HELPERS | {"compile_model", "parse_gate_args"})
        != REVIEWED_HELPERS
        or helper_digest(geometry / "verify_village_placement.py", {"compile_proof"}) != REVIEWED_LEAN_HELPER
    ):
        raise ValueError("Reviewed structure tag capture or proof helper changed")

    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["release"].count(EVIDENCE) != 1
        or EVIDENCE in LANES["development"]
        or hashlib.sha256((geometry / "verify_completion.py").read_bytes()).hexdigest()
        != REVIEWED_GATE_FILES["verify_completion.py"]
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The structure tag claim requires current-attempt release completion evidence")
