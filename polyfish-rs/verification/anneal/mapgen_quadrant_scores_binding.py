import hashlib
import re

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_release_capital_binding import SHARED_HELPERS, helper_digest
from mapgen_release_village_binding import (
    REVIEWED_CAPTURE_HELPERS, REVIEWED_COMPLETION_HELPERS, REVIEWED_GATE as REVIEWED_CAPTURE,
)


QUADRANT_SCORES_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, the score scan in "
    "`quadrant_capitals::candidates` terminates for a square board of width 2 "
    "through 30, a 2×2 quadrant grid with span `floor(width / 2)`, and a supplied "
    "capital slice whose indices satisfy `0 ≤ index < width²`. Starting with an "
    "empty score vector, the scan records each unused quadrant ID from 0 through "
    "3 exactly once, in ascending order, with a nonnegative score. An ID is unused "
    "when its entry in the supplied 16-element Boolean array is false. If the scan "
    "records any scores, its maximum is a recorded score at least as large as "
    "every other recorded score. If at least one of the four IDs is unused, the "
    "captured candidate helper terminates and returns a nonempty subsequence of the unused IDs in "
    "ascending order. Exact score magnitudes, the outer selector's flag updates "
    "and RNG draws, and generator execution remain separate proof obligations. "
    "The result relies on the pinned compiler, Charon, Aeneas, and its integer, "
    "array, slice, and vector models. The vector model assumes successful allocation."
)
EVIDENCE = "aeneas-quadrant-scores-release-evidence"
QUADRANT_SCORES_INVOCATION = (
    'python3 "$gate/verify_quadrant_scores_release.py" --repo "$GITHUB_WORKSPACE" '
    f'--out "$RUNNER_TEMP/{EVIDENCE}" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
)
NAMESPACE = "QuadrantScoreProof"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in ("distance_exact", "score_scan", "candidates_nonempty"))
RUST_ENTRIES = (
    (
        "`quadrant_capitals::candidates`", "polyfish-rs/src/mapgen/quadrant_capitals.rs",
        rb"^fn candidates\([^)]*\) -> Vec<i32> \{\n.*?^\}",
        "6f805ca5290967de5067c9d83f1e5edb45ad2b25b6f59dfe9b075d343ee14791",
    ),
    (
        "`get_squared_euclidean_distance`", "polyfish-rs/src/functions.rs",
        rb"^pub fn get_squared_euclidean_distance\([^)]*\) -> i32 \{\n.*?^\}",
        "7fe93dc7aeada04bc3c2f7f72fd48be1b1bfbe17801844843f8994f2c0874f2d",
    ),
)
REVIEWED_PROOF = "1d89e7a6474f56f325dc5d3a143576b96534d5312bd749ec5f968b9f21126e12"
REVIEWED_GATE = "f30eb1acdb55b6884aba9656f71793c022073fe8ee57cb6d63a8997ea6d06d02"
REVIEWED_FILTER_COMPILER = "cb6c15e9310ee6c448f4bfdb8ea3f982ea5922588e558fa14b1a8d8bf5542635"


def check_quadrant_scores_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    proof = geometry / "QuadrantScoreProof.lean"
    expected_links = [
        *((label, repo / path) for label, path, _, _ in RUST_ENTRIES),
        *((f"`{name}`", proof) for name in THEOREMS),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The quadrant score claim must link the production entries, theorem proofs and release gate")
    for label, path, pattern, reviewed in RUST_ENTRIES:
        matches = re.findall(pattern, (repo / path).read_bytes(), re.M | re.S)
        if len(matches) != 1 or hashlib.sha256(matches[0]).hexdigest() != reviewed:
            raise ValueError(f"Reviewed quadrant score production entry changed: {label}")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "quadrant score")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_PROOF:
        raise ValueError("Reviewed quadrant score contract changed")
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE:
        raise ValueError("Reviewed release quadrant score capture, proof or mutation binding changed")
    if (
        hashlib.sha256((geometry / "verify_village_release.py").read_bytes()).hexdigest() != REVIEWED_CAPTURE
        or helper_digest(geometry / "verify.py", SHARED_HELPERS | {"compile_model"}) != REVIEWED_CAPTURE_HELPERS
        or helper_digest(geometry / "verify_village_placement.py", {"compile_proof"}) != REVIEWED_FILTER_COMPILER
    ):
        raise ValueError("Reviewed quadrant score capture or proof helper changed")
    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["release"].count(EVIDENCE) != 1
        or EVIDENCE in LANES["development"]
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The quadrant score claim requires current-attempt release completion evidence")
