import ast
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
    "Generator execution, the concrete callback effects, and lookup through `BoardStructures` "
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
    "The proof uses the checked traversal and its UTF-8 byte models. Allocation success, the concrete "
    "generator callbacks, and lookup through `BoardStructures` in the returned `GameState` remain "
    "separate proof obligations."
)
STRUCTURE_INSERTION_GATE = "Structure insertion Aeneas gate"
STRUCTURE_INSERTION_PROOF = "StructureInsertionProof.lean"
STRUCTURE_INSERTION_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "the captured `materialize::insert_structure` helper calls the supplied insert once for a classified structure, "
    "passing the stored `GenTile.idx` and `Some(structure)`. It returns true after a successful insert. "
    "With no structure, it leaves the insert state unchanged and returns false. The Lean composition uses this "
    "helper inside the captured materialization traversal and starts from an empty model store. "
    "The supplied tile vector must have stored keys equal to its zero-based slot indices, so the keys are distinct. "
    "Modeled string tags must have UTF-8 byte length at most `usize::MAX`, and preparation must succeed for every "
    "prepare state and tile. The store laws require raw lookup in the empty store to return `None`. Inserting "
    "an optional value `v` at `k` must give `Some(v)` in raw lookup at `k` and preserve lookup at every other key. "
    "After the traversal, raw lookup in the model returns `Some(Some(value))` at every classified row's stored "
    "key and `None` at keys with no structure event. The flattened lookup returns `Some(value)` or `None`, "
    "respectively. The generator link pins its production source. In the reviewed emit callback, "
    "`materialize::insert_structure` receives the stored key and captures the classified value for "
    "`layout.push`, which uses the append position as its key. The proof relies on the pinned compiler, "
    "Charon, Aeneas, and the trusted string and owned-vector models. Separate proof obligations cover generator "
    "reachability, row-major keys on the actual input, actual preparation and allocation, and composition "
    "with the generator's concrete callbacks through the returned `GameState`."
)
FINAL_STRUCTURE_FRAME_GATE = "Final structure-frame Aeneas gate"
FINAL_STRUCTURE_FRAME_PROOF = "FinalStructureFrameProof.lean"
FINAL_STRUCTURE_FRAME_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, the captured generic "
    "`final_structure_frame::preserve` calls the supplied finish callback once. "
    "If the callback succeeds, the Rust helper returns the identical supplied structures value. "
    "The translated result also carries the callback's updated state. The proof quantifies over both types "
    "and uses no `IndexMap` operations or laws. It relies on the pinned compiler, "
    "Charon, and Aeneas. The release gate freshly captures a Rust change that skips "
    "the callback and requires the unchanged proof to fail. "
    "The reviewed generator source moves the typed layout through the helper while the callback computes "
    "capital coordinates. It passes the returned layout and those coordinates to `board::prepare`. "
    "This wiring is checked by source pins. Generator reachability, concrete callback success and effects, "
    "actual store contents, and lookup through `BoardStructures` remain separate proof obligations."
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
INSERTION_NAMESPACE = "StructureInsertionProof"
INSERTION_THEOREMS = tuple(f"{INSERTION_NAMESPACE}.{name}" for name in (
    "insert_some_exact", "insert_none_exact", "row_major_keys_unique", "row_major_key_at",
    "lookup_after_visit", "lookup_at_classified_row",
))
FRAME_NAMESPACE = "FinalStructureFrameProof"
FRAME_THEOREMS = tuple(f"{FRAME_NAMESPACE}.{name}" for name in ("preserve_exact", "preserve_success"))
REVIEWED_FRAME_SOURCE = "035124473d9dfc9c2d241d0c4fbbcb43ee52cba46c465c92a87e5fe1bef5c1fa"
REVIEWED_FRAME_PROOF = "c77868bdba08fd45538b9926a38bcaa2060e303a826b73326b3e114760140650"
REVIEWED_INSERTION_PROOF = "00c15d07ed02768e2589183bda8c3ce022bd21cd9eff018f80b62517365d2a19"
REVIEWED_LOOKUP = "810e0892a71631a68ff0afd82b2e9a5327f7a2b1a03d82725bd218839127b85c"
REVIEWED_SOURCE = "95faa37d173bc9acf3ab18cdd8e61801e86ad30b3f8f03587b109e20a5ca1169"
REVIEWED_PROOF = "6b19f522b934fcbeef21a6a7b7803146d0099800bc9d62b79c615f8163695995"
REVIEWED_VIEW = "2d9f1fb5a509127f2a4899e042d61b9135f6ea72ec9b636a79c0def7e862b846"
REVIEWED_GATE = "03f4cd105a0c103075a18550be4ca37a24cdf02f69747eec2feca792be97d7cb"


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


def check_structure_insertion_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    generator = repo / "polyfish-rs/src/mapgen.rs"
    source = generator.with_suffix("") / "materialize.rs"
    proof = geometry / STRUCTURE_INSERTION_PROOF
    expected_links = [
        ("`materialize::insert_structure`", source),
        ("Reviewed generator materialization source", generator),
        ("Reviewed board layout writer", source.with_name("board.rs")),
        ("`StructureMaterializationProof.visit_exact_with_invariant`", geometry / "StructureMaterializationProof.lean"),
        ("Structure store laws", geometry / "StructureLookupModel.lean"),
        *((f"`{theorem}`", proof) for theorem in INSERTION_THEOREMS),
        (STRUCTURE_INSERTION_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The structure insertion claim must link the helper, generator source, proofs and release gate")
    check_reviewed_materialization(repo, gate, check_lean_audits)
    check_lean_audits(proof, INSERTION_NAMESPACE, set(INSERTION_THEOREMS), "structure insertion")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_INSERTION_PROOF:
        raise ValueError("Reviewed structure insertion proof changed")
    return proof


def check_structure_insertion_source(generator, layout, gate):
    settings = {
        node.targets[0].id: node.value
        for node in ast.parse(gate.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    boundary = ast.literal_eval(settings["GENERATOR_TESTS"])
    reviewed = ast.literal_eval(settings["REVIEWED_GENERATOR"])
    production, _, _ = generator.partition(boundary)
    if generator.count(boundary) != 1 or hashlib.sha256(production).hexdigest() != reviewed:
        raise ValueError("Reviewed generator materialization source changed")
    start = ast.literal_eval(settings["LAYOUT_START"])
    end = ast.literal_eval(settings["LAYOUT_END"])
    reviewed = ast.literal_eval(settings["REVIEWED_LAYOUT"])
    body = layout.partition(start)[2].partition(end)[0]
    if layout.count(start) != 1 or layout.count(end) != 1 or hashlib.sha256(body).hexdigest() != reviewed:
        raise ValueError("Reviewed board layout materialization source changed")


def check_final_structure_frame_binding(links, repo, gate, workflow, check_lean_audits):
    generator = repo / "polyfish-rs/src/mapgen.rs"
    source = generator.with_suffix("") / "final_structure_frame.rs"
    proof = gate.with_name(FINAL_STRUCTURE_FRAME_PROOF)
    expected_links = [
        ("`final_structure_frame::preserve`", source),
        ("Reviewed generator return source", generator),
        *((f"`{theorem}`", proof) for theorem in FRAME_THEOREMS),
        (FINAL_STRUCTURE_FRAME_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The final structure-frame claim must link the helper, generator return source, proof and release gate")
    check_reviewed_materialization(repo, gate, check_lean_audits)
    check_lean_audits(proof, FRAME_NAMESPACE, set(FRAME_THEOREMS), "final structure frame")
    if hashlib.sha256(source.read_bytes()).hexdigest() != REVIEWED_FRAME_SOURCE:
        raise ValueError("Reviewed final structure-frame source changed")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_FRAME_PROOF:
        raise ValueError("Reviewed final structure-frame proof changed")
    return proof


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
