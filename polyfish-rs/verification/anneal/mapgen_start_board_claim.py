import hashlib

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_quadrant_scores_binding import REVIEWED_FILTER_COMPILER
from mapgen_release_capital_binding import SHARED_HELPERS, helper_digest
from mapgen_release_village_binding import REVIEWED_CAPTURE_HELPERS, REVIEWED_COMPLETION_HELPERS
from mapgen_start_board_binding import start_board_generator_is_bound


START_BOARD_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, the seeded `start_board::initialize` "
    "composition terminates for Drylands, exactly two tribe entries, and widths "
    "11, 14, 16, 18, 20, and 30. The tag callback must successfully return `\"capital\"` "
    "on each call. Every signed 64-bit seed is narrowed to its low 32 bits interpreted "
    "as a signed 32-bit integer. The captured `DotNetRandom::new` takes that value, and "
    "the checked release `next_range` model supplies the draws. The returned initial "
    "board has `width²` tiles and exactly two in-bounds capital indices whose replay classifier returns distinct "
    "quadrants. In capital selection order the initializer writes Field terrain, "
    "the capital tag, both affinities from the corresponding tribe entry, and "
    "a true land flag at each selected index. The settlement slice has status 2 "
    "at those indices and zero elsewhere. All other tile and land entries match "
    "the freshly allocated board. The returned RNG state is valid and equals the selector's "
    "state after its draws. The `generate_map` link is a structural source check of its initial call, "
    "seed and settings arguments, and draw and tag callbacks. "
    "Later generator phases and the returned `GameState` are outside the proof. "
    "The result relies on the pinned compiler, Charon, Aeneas, and the checked "
    "floating-range translation. The vector model assumes successful allocation."
)
EVIDENCE = "aeneas-start-board-release-evidence"
START_BOARD_INVOCATION = (
    'python3 "$gate/verify_start_board_release.py" --repo "$GITHUB_WORKSPACE" '
    f'--out "$RUNNER_TEMP/{EVIDENCE}" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib" '
    '--rng "$RUNNER_TEMP/aeneas-rng-release-evidence" --range "$RUNNER_TEMP/aeneas-range-release-evidence"'
)
NAMESPACE = "StartBoardProof"
THEOREMS = tuple(f"{NAMESPACE}.{theorem}" for theorem in (
    "rng_seed_exact", "initialize_drylands_duel", "initializeFromSeed_exact",
))
REVIEWED_SOURCE = "28561a39de81f015a9587cf0c5088bd1fdd5078906802d450c303853a31b651b"
REVIEWED_PROOF = "702d14e7396eb841b1148071c20515891300a386e7f1126d0151d355ddecc420"
REVIEWED_GATE = "5a6eece877902b3a42d41bf0b236dfe69630a5ff2317d46b11f8dc74a826bca4"
REVIEWED_BINDING = "3f15539b029b6ee3b1c8d61983c8235f8ae93e59eb198ab5d603ebfe3497a255"


def check_start_board_binding(links, repo, gate, workflow, check_lean_audits):
    source = repo / "polyfish-rs/src/mapgen/start_board.rs"
    generator = source.parent.with_suffix(".rs")
    rng = source.parents[1] / "dotnet_rng.rs"
    geometry = gate.parent
    proof = geometry / "StartBoardProof.lean"
    expected_links = [
        ("`start_board::initialize`", source),
        ("`start_board::rng_seed`", source),
        ("`generate_map` initial call", generator),
        ("`DotNetRandom::new`", rng),
        ("`DotNetRandom::next_range`", rng),
        *((f"`{theorem}`", proof) for theorem in THEOREMS),
        ("Release RNG gate", geometry.parent / "rng/verify_release.py"),
        ("Release range gate", geometry.parent / "range_sampling/verify_release.py"),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The start-board claim must link the production entries, theorem proofs and release gates")
    if not start_board_generator_is_bound(generator):
        raise ValueError("The start-board claim requires the production generator's initial call and callbacks")
    if hashlib.sha256(source.read_bytes()).hexdigest() != REVIEWED_SOURCE:
        raise ValueError("Reviewed production start-board source changed")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "start-board")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_PROOF:
        raise ValueError("Reviewed start-board theorem or premises changed")
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE:
        raise ValueError("Reviewed release start-board capture, proof or mutation binding changed")
    anneal = geometry.parents[1] / "anneal"
    if (
        hashlib.sha256((anneal / "mapgen_start_board_binding.py").read_bytes()).hexdigest() != REVIEWED_BINDING
        or helper_digest(geometry / "verify.py", SHARED_HELPERS | {"compile_model"}) != REVIEWED_CAPTURE_HELPERS
        or helper_digest(geometry / "verify_village_placement.py", {"compile_proof"}) != REVIEWED_FILTER_COMPILER
    ):
        raise ValueError("Reviewed start-board source, capture or proof helper changed")
    if (
        LANES["release"].count(EVIDENCE) != 1
        or EVIDENCE in LANES["development"]
        or helper_digest(anneal / "mapgen_aeneas_completion.py", COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The start-board claim requires current-attempt release completion evidence")
