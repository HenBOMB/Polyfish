import hashlib
import re

from mapgen_aeneas_completion import LANES
from mapgen_release_capital_binding import SHARED_HELPERS, helper_digest
from mapgen_release_village_binding import REVIEWED_CAPTURE_HELPERS, REVIEWED_COMPLETION_HELPERS


BOARD_INIT_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, `board_init::initial_board` "
    "terminates for Tiny, Small, Normal, Large, Huge, and Massive and returns "
    "widths 11, 14, 16, 18, 20, and 30 respectively. It returns tile count `width²` "
    "and tile and land-flag vectors of that length. The tile indices are "
    "`0` through `width² − 1` in row-major order. Every tile is Ocean with no tag, "
    "tribe affinity, or original tribe affinity, and every land flag is false. "
    "For an integer count from 0 through 900, `board_init::empty_settlements` "
    "terminates with a vector of that length whose entries are all zero. "
    "A structural check matches the generator's allocation call sites. Their "
    "execution and the later generator phases are separate proof obligations. "
    "The binding trusts the pinned compiler, Charon, Aeneas, and its vector "
    "models, which model successful allocation."
)
BOARD_INIT_INVOCATION = (
    'python3 "$gate/verify_board_init_release.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-board-init-release-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
)
NAMESPACE = "InitialBoardProof"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in ("initial_board_exact", "empty_settlements_exact"))
EVIDENCE = "aeneas-board-init-release-evidence"
REVIEWED_GATE = "66054e10831f97f45a35d26472bc7e88723cef8e402225698299f3fbd078be30"
REVIEWED_PROOF = "fcf6dd3263537bbc3a232c5428e853aa45cb26d0043e8d5dc020d9acd9d71494"
REVIEWED_SOURCE = "ce6f91591e30da3582567f98ccfe502cbff7541c29770b5bce0629ccb7526322"


def check_board_init_binding(links, repo, gate, workflow, check_lean_audits):
    source = repo / "polyfish-rs/src/mapgen/board_init.rs"
    generator = source.parent.with_suffix(".rs")
    geometry = gate.parent
    proof = geometry / "InitialBoardProof.lean"
    expected_links = [
        ("`board_init::initial_board`", source),
        ("`board_init::empty_settlements`", source),
        ("`generate_map` allocation sites", generator),
        *((f"`{name}`", proof) for name in THEOREMS),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The board initialization claim must link the production entries, theorem proofs and release gate")
    implementation = re.search(r"^fn generate_map\([^\n]*\{\n(.*?)^\}", generator.read_text(encoding="utf-8"),
                               re.MULTILINE | re.DOTALL)
    if not implementation or any(implementation[1].count(call) != 1 for call in (
        "let (size, tile_count, mut map, mut is_land) = board_init::initial_board(settings.size);",
        "let mut village_map = board_init::empty_settlements(tile_count);",
    )):
        raise ValueError("The board initialization claim requires the production allocation call sites")
    if hashlib.sha256(source.read_bytes()).hexdigest() != REVIEWED_SOURCE:
        raise ValueError("Reviewed production board initialization source changed")
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE:
        raise ValueError("Reviewed release board initialization capture, proof or mutation binding changed")
    if helper_digest(geometry / "verify.py", SHARED_HELPERS | {"compile_model"}) != REVIEWED_CAPTURE_HELPERS:
        raise ValueError("Reviewed board initialization capture or proof helper changed")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "board initialization")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_PROOF:
        raise ValueError("Reviewed board initialization contract changed")
    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["release"].count(EVIDENCE) != 1
        or EVIDENCE in LANES["development"]
        or helper_digest(completion, {"check_records", "main"}) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The board initialization claim requires current-attempt release completion evidence")
