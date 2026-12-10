import hashlib
import re

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_quadrant_scores_binding import REVIEWED_FILTER_COMPILER
from mapgen_range_binding import check_capital_calls
from mapgen_release_capital_binding import SHARED_HELPERS, helper_digest
from mapgen_release_village_binding import REVIEWED_CAPTURE_HELPERS, REVIEWED_COMPLETION_HELPERS


QUADRANT_SELECT_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, `quadrant_capitals::select` "
    "terminates for two players and widths 11, 14, 16, 18, 20, and 30. The initial "
    "draw state must be valid. From any valid state and signed 32-bit endpoints "
    "`lo < hi`, each draw must complete with an integer in `[lo, hi)` and a valid "
    "next state. The selector returns exactly two in-bounds capital indices "
    "whose replay classifier returns distinct quadrants. Its final draw state "
    "is valid. The seeded theorem meets the draw contract with the checked release "
    "`next_range` model starting at the captured `DotNetRandom::new` for every "
    "signed 32-bit seed. The source check matches the generator's draw callback "
    "and coordinate-sampling sequence. Generator dispatch, its conversion of the "
    "map seed to `i32`, and later board writes remain separate proof obligations. "
    "The result relies on the pinned compiler, Charon, Aeneas, and the checked "
    "floating-range translation. The vector model assumes successful allocation."
)
EVIDENCE = "aeneas-quadrant-select-release-evidence"
QUADRANT_SELECT_INVOCATION = (
    'python3 "$gate/verify_quadrant_select_release.py" --repo "$GITHUB_WORKSPACE" '
    f'--out "$RUNNER_TEMP/{EVIDENCE}" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib" '
    '--rng "$RUNNER_TEMP/aeneas-rng-release-evidence" --range "$RUNNER_TEMP/aeneas-range-release-evidence"'
)
REVIEWED_SELECTOR = "6ca02b465b509defe740bb42da4a5b1642a469f87b4ee4ea541babd2b1454a69"
REVIEWED_GATE = "233052152874a97b6e0398b0bfadd44cb91ca43aa2e986727d1acdf9d275d5a4"
PROOFS = (
    ("QuadrantSelectProof", "select_two", "a5cd1a038f8dc139879f0fe56574d18e1c6f5cde093609f75a6cf78a3ca9ee8f"),
    ("QuadrantSelectRng", "select_seeded", "aff4227be36f7c403fadfbec4e31560f5a597cbc68bfdd5a235dd791d22f1924"),
)


def check_quadrant_select_binding(links, repo, gate, workflow, check_lean_audits):
    source = repo / "polyfish-rs/src/mapgen/quadrant_capitals.rs"
    generator = source.parent.with_suffix(".rs")
    rng = source.parents[1] / "dotnet_rng.rs"
    geometry = gate.parent
    expected_links = [
        ("`quadrant_capitals::select`", source),
        ("`capital_spawn_quadrant`", generator),
        ("`generate_map` draw callback", generator),
        ("`DotNetRandom::new`", rng),
        ("`DotNetRandom::next_range`", rng),
        *((f"`{module}.{theorem}`", geometry / f"{module}.lean") for module, theorem, _ in PROOFS),
        ("Release RNG gate", geometry.parent / "rng/verify_release.py"),
        ("Release range gate", geometry.parent / "range_sampling/verify_release.py"),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The quadrant selector claim must link the production entries, theorem proofs and release gates")
    check_capital_calls(generator)
    matches = re.findall(rb"^pub\(super\) fn select\(.*?^\}", source.read_bytes(), re.M | re.S)
    if len(matches) != 1 or hashlib.sha256(matches[0]).hexdigest() != REVIEWED_SELECTOR:
        raise ValueError("Reviewed quadrant selector production entry changed")
    for module, theorem, reviewed in PROOFS:
        proof = geometry / f"{module}.lean"
        check_lean_audits(proof, module, {f"{module}.{theorem}"}, "quadrant selector")
        if hashlib.sha256(proof.read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed quadrant selector contract changed: {module}")
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE:
        raise ValueError("Reviewed release quadrant selector capture or proof binding changed")
    if (
        helper_digest(geometry / "verify.py", SHARED_HELPERS | {"compile_model"}) != REVIEWED_CAPTURE_HELPERS
        or helper_digest(geometry / "verify_village_placement.py", {"compile_proof"}) != REVIEWED_FILTER_COMPILER
    ):
        raise ValueError("Reviewed quadrant selector capture or proof helper changed")
    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["release"].count(EVIDENCE) != 1
        or EVIDENCE in LANES["development"]
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The quadrant selector claim requires current-attempt release completion evidence")
