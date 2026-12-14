import ast
import hashlib

from mapgen_aeneas_completion import COMPLETION_HELPERS


BOARD_TILES_DENSE_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, the dense `BoardTiles` initializer helper "
    "returns an empty row vector. When stored keys equal their zero-based positions, "
    "appending at the current length with fewer than 900 rows returns no previous payload "
    "and preserves the positional invariant. For signed 32-bit keys from 0 through 900, "
    "lookup returns the optional payload at the corresponding position and mutable misses preserve all rows. "
    "Given the positional invariant and an occupied position in that range, a mutable hit "
    "returns the current payload and updating the borrow changes only that payload. "
    "Replacement insertion under the same premises returns the previous payload and changes only that payload. "
    "The results rely on the pinned compiler, Charon, Aeneas, and its slice and vector models "
    "with successful allocation. Wrapper default construction and forwarding are bound by source review only. "
    "Sparse fallback, real `IndexMap` operations, and actual generator execution or reachability "
    "of these helpers remain separate proof obligations."
)
NAMESPACE = "BoardTilesDenseProof"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in (
    "empty_exact", "get_exact", "key_at_slot", "get_mut_exact", "get_mut_miss", "append_exact", "replace_exact",
))
REVIEWED_SOURCE = "d4e5ce9ef93b9e884f3be3a4ad5ea319acffb872161ab40c2c4b453a592716bb"
REVIEWED_WRAPPER = "c8a617fec65ea50305e6c65841a29067afd8d3391ba11059c44cbc49fa689c26"
REVIEWED_PROOF = "90884556e43dd113f8ca8e9f7b8f3e61276e3630b2c13daeab6289c8107d0ccc"
REVIEWED_GATE = "f96c112374c8ee1bd59c2a4af3bdd90248b90d964dea96c247e4233224a7b3b7"
REVIEWED_CAPTURE = "8d95d6440807b7d00314270d24c102f0362abe54bdeaa7731c267304ff73189f"
REVIEWED_SETUP = "bafb61faaac137a754c5c6ba1f1937a74aa0e8226826b43c2446d046a771b99f"
REVIEWED_HELPERS = "cfc2aab74474811f5fc670c079cf723c076062ebd46fedd652c100dd2a748947"
REVIEWED_COMPLETION = "540d14dbe4048f1c47137ba13adb0bb74df368edb6d7d5ba3d879c4cff131a34"
REVIEWED_COMPLETION_HELPERS = "85099e0d71ea723c88139a3afb9b22f5b6e5ccea23d83e94a5b0463470a3e4c9"
CAPTURE_HELPERS = {"run", "require", "check_axioms", "check_toolchain", "check_proof", "mutate",
                   "compile_model", "parse_gate_args"}
TOOLCHAIN_CONSTANTS = {"ALLOWED_AXIOMS", "AENEAS_VERSION", "CHARON_VERSION", "LEAN_VERSION", "LEAN_COMMIT",
                       "MATHLIB_COMMIT", "RUST_NIGHTLY", "RUST_COMMIT"}


def helper_digest(path, helper_names):
    source = path.read_text(encoding="utf-8")
    snippets = []
    for node in ast.parse(source).body:
        if (
            isinstance(node, (ast.Import, ast.ImportFrom))
            or isinstance(node, ast.FunctionDef) and node.name in helper_names
            or isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in TOOLCHAIN_CONSTANTS for target in node.targets)
        ):
            if isinstance(node, ast.FunctionDef):
                snippets.extend(ast.get_source_segment(source, decorator) for decorator in node.decorator_list)
            snippets.append(ast.get_source_segment(source, node))
    return hashlib.sha256("\n\n".join(snippets).encode("utf-8")).hexdigest()


def check_board_tiles_dense_binding(links, repo, gate, workflow, check_lean_audits):
    wrapper = repo / "polyfish-rs/src/states/board_tiles.rs"
    source = wrapper.with_suffix("") / "indexed.rs"
    geometry = gate.parent
    proof = geometry / "BoardTilesDenseProof.lean"
    expected_links = [
        ("Dense tile helpers", source),
        ("`BoardTiles` reviewed wrapper", wrapper),
        *((f"`{name}`", proof) for name in THEOREMS),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The dense BoardTiles claim must link the production helpers, reviewed wrapper, "
                         "audited theorems and release gate")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "dense BoardTiles")
    reviewed = (
        (source, REVIEWED_SOURCE, "production dense BoardTiles helpers"),
        (wrapper, REVIEWED_WRAPPER, "dense BoardTiles wrapper forwarding"),
        (proof, REVIEWED_PROOF, "dense BoardTiles theorem or premises"),
        (gate, REVIEWED_GATE, "dense BoardTiles release capture, proof or mutation binding"),
        (geometry / "release_capture.py", REVIEWED_CAPTURE, "dense BoardTiles release capture helper"),
        (repo / ".github/actions/setup-aeneas/action.yml", REVIEWED_SETUP, "dense BoardTiles toolchain setup"),
    )
    for path, digest, label in reviewed:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reviewed {label} changed")
    if helper_digest(geometry / "verify.py", CAPTURE_HELPERS) != REVIEWED_HELPERS:
        raise ValueError("Reviewed dense BoardTiles capture or proof helper changed")
    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        hashlib.sha256((geometry / "verify_completion.py").read_bytes()).hexdigest() != REVIEWED_COMPLETION
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The dense BoardTiles claim requires current-attempt release-independent completion evidence")
