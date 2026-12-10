import hashlib
import re

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_release_capital_binding import SHARED_HELPERS, helper_digest
from mapgen_release_village_binding import (
    REVIEWED_CAPTURE_HELPERS, REVIEWED_COMPLETION_HELPERS, REVIEWED_GATE as REVIEWED_CAPTURE,
)


QUADRANT_FILTER_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, "
    "`quadrant_capitals::filter_candidates` terminates for every input vector of "
    "signed 32-bit `(quadrant, score)` pairs and every signed 32-bit threshold. "
    "It returns one quadrant per pair whose score is greater than or equal to "
    "the threshold, preserving input order and repetitions. Computing the supplied "
    "scores and threshold, choosing or sampling a quadrant, and generator execution "
    "are separate proof obligations. The result relies on the pinned compiler, "
    "Charon, Aeneas, and its integer and vector models. The vector model assumes "
    "successful allocation."
)
EVIDENCE = "aeneas-quadrant-filter-release-evidence"
QUADRANT_FILTER_INVOCATION = (
    'python3 "$gate/verify_quadrant_filter_release.py" --repo "$GITHUB_WORKSPACE" '
    f'--out "$RUNNER_TEMP/{EVIDENCE}" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
)
NAMESPACE = "QuadrantFilterProof"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in ("filter_exact", "filter_retains_witness"))
REVIEWED_FILTER = "b020f92b8731be7377bec9c0f08fa3fe715f3a5a3aa3e9f2b5d9f1d1ccc13c15"
REVIEWED_PROOF = "df46b0b8196d8baf2c8dea0e76537fb6fe4b86085e9731b6fae9c6782d8f9541"
REVIEWED_GATE = "0d02eea4a579c96282758e04f3999dc6e5df8d485e1d4bf9a7f8e6ce5b16617b"


def check_quadrant_filter_binding(links, repo, gate, workflow, check_lean_audits):
    source = repo / "polyfish-rs/src/mapgen/quadrant_capitals.rs"
    geometry = gate.parent
    proof = geometry / "QuadrantFilterProof.lean"
    expected_links = [
        ("`quadrant_capitals::filter_candidates`", source),
        *((f"`{name}`", proof) for name in THEOREMS),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The quadrant filter claim must link the production filter, theorem proofs and release gate")
    matches = re.findall(rb"^fn filter_candidates\([^\n]*\{\n.*?^\}", source.read_bytes(), re.M | re.S)
    if len(matches) != 1 or hashlib.sha256(matches[0]).hexdigest() != REVIEWED_FILTER:
        raise ValueError("Reviewed production quadrant filter changed")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "quadrant filter")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_PROOF:
        raise ValueError("Reviewed quadrant filter contract changed")
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE:
        raise ValueError("Reviewed release quadrant filter capture, proof or mutation binding changed")
    if (
        hashlib.sha256((geometry / "verify_village_release.py").read_bytes()).hexdigest() != REVIEWED_CAPTURE
        or helper_digest(geometry / "verify.py", SHARED_HELPERS | {"compile_model"}) != REVIEWED_CAPTURE_HELPERS
    ):
        raise ValueError("Reviewed quadrant filter capture or proof helper changed")
    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["release"].count(EVIDENCE) != 1
        or EVIDENCE in LANES["development"]
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The quadrant filter claim requires current-attempt release completion evidence")
