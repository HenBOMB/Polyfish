import hashlib
import re

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_outer_village_binding import REVIEWED_GATE_SHA256 as REVIEWED_DEV_VILLAGE
from mapgen_release_capital_binding import REVIEWED_GATE_FILES, helper_digest
from mapgen_release_village_binding import REVIEWED_COMPLETION_HELPERS, REVIEWED_GATE as REVIEWED_RELEASE_VILLAGE
from mapgen_resource_roll_binding import REVIEWED_SETUP
from mapgen_start_board_claim import REVIEWED_GATE as REVIEWED_START_BOARD
from mapgen_structure_materialization_binding import REVIEWED_GATE as REVIEWED_MATERIALIZATION


TILE_KEY_PROOF = "StartBoardKeysProof.lean"
TILE_KEY_GATE = "Stored-key materialization release Aeneas gate"
TILE_KEY_CLAIM = (
    "In the pinned Cargo release captures for `x86_64-unknown-linux-gnu` with default features, "
    "the modeled seeded Drylands initializer with exactly two tribe entries returns stored "
    "`GenTile.idx` values equal to the zero-based vector positions, including capital stamping. "
    "This holds for every signed 64-bit seed and widths 11, 14, 16, 18, 20, and 30, "
    "when the supplied tag callback successfully returns `\"capital\"` and the checked RNG models supply the draws. "
    "The captured post-terrain placement helper preserves the full ordered stored-key list for a width "
    "from 1 through 30 and tile, land, and settlement slices that each match the square's tile count. "
    "It requires a valid initial draw state, a successful in-bounds draw retaining a valid state for "
    "every valid draw state and supplied length from 1 through 900, and a successful `\"village\"` tag callback. "
    "One captured per-settlement resource visit preserves the full key list through radii one and two, "
    "for an in-bounds center on a square of width 1 through 30. The chooser starts valid and must succeed "
    "and leave a valid state for each valid chooser state, both radius flags, and every terrain. "
    "The captured starting-resource writer preserves every stored key for at most 900 supplied in-bounds "
    "candidate indices whose entry tiles are all untagged. Its square wrapper preserves every key for at most "
    "900 supplied in-bounds indices and a nonnegative capital index. Both require an initially valid draw "
    "state, the same successful bounded draw condition as placement, and a successful tag callback. "
    "Both starting-resource key results are also checked in the pinned Cargo development configuration on x86-64 Linux. "
    "The captured starfish pass preserves the full key list with matching tile count and slice length, a valid "
    "initial draw state, and an in-bounds result with a valid successor for every draw at that tile count "
    "from a valid state. Its neighbor callback must "
    "succeed for every same-length current board and in-bounds index, and its tag callback must succeed. "
    "The captured lighthouse pass preserves the full key list for a square of width 1 through 30, "
    "with a successful tag callback required when the version is at least 114. "
    "The captured materialization traversal appends rows whose stored keys equal the supplied tile vector's "
    "stored keys in order. String tags must have UTF-8 byte length at most `usize::MAX`. "
    "Preparation must succeed for every prepare state and tile. Emission must succeed and append the supplied "
    "original tile and optional structure to the modeled row trace. "
    "The results rely on the pinned compiler, Charon, Aeneas, and the trusted string and vector models "
    "with successful allocation. The captures use separate models. Separate proof obligations cover the "
    "pre-terrain and biome loops, key frames for fairness, primary trimming and ruins, actual generator "
    "reachability and model composition, and the real Rust `IndexMap` and returned `GameState`."
)

TILE_KEY_SOURCES = (
    ("`board_init::initial_board`", "board_init.rs", "ce6f91591e30da3582567f98ccfe502cbff7541c29770b5bce0629ccb7526322"),
    ("`capital_writes::stamp_capitals`", "capital_writes.rs", "edb0f8e6adab23c84dc13eddbfadd13cda2c2e4fda0b975f42afe7dbc26f4884"),
    ("`start_board::initialize`", "start_board.rs", "2f860bb713c7e886ee93ab7508e630a56b46676d3d8ede279655490561bc3e29"),
    ("`village_writes::place_post_terrain`", "village_writes.rs", "2af858fdcf2e31a0d9135d704ecb931574d4a595575faadf3f70b7f88a6e1559"),
    ("`resources::visit_settlement`", "resources.rs", "66ed23e8cfe25ef81eea161057d4de4081bd0b05ef4c47d8384ef3be4c8808c1"),
    ("`starting_resources::place_drylands_from_square`", "starting_resources.rs",
     "86517b90c0be97ecacb8e27a45a45e1e4747996c5898f9c52755ea878c572647"),
    ("`starfish::place`", "starfish.rs", "c66aa54ca2e8731c092df55ede670738c12dd095973b755113d7ee6d75d1d2dc"),
    ("`lighthouses::place`", "lighthouses.rs", "5d88ea2d563a5864ac683d46663828fb935a46e570f043d4188adc8f8ee07bc4"),
    ("`materialize::visit_materialization`", "materialize.rs", "95faa37d173bc9acf3ab18cdd8e61801e86ad30b3f8f03587b109e20a5ca1169"),
)
TILE_KEY_AUDITS = (
    (TILE_KEY_PROOF, "StartBoardKeys", ("initialized_from_seed_keys",), (),
     "1a6078d986735eba2c2ffeb8b5a101ac3fccebe9bc18a86585ba1f7d5cc8925a"),
    ("VillageBoardKeysProof.lean", "VillageBoardKeys",
     ("place_post_terrain_keys", "visit_settlement_keys", "lighthouse_keys", "starfish_keys"), (),
     "96fd193c372ea0f80ab1cb97b9f6bef732a74dd9ee7d84f84f9de0cb427a4f23"),
    ("StartingResourceProof.lean", "StartingResources", ("place_preserves_keys_and_tagged",),
     ("place_preserves_tagged",), "ae040d16b672fe60abf5924c76446efa8eaad3c2e516859468d087944abd9b9c"),
    ("StartingResourceSquareProof.lean", "StartingResources", ("square_preserves_keys_tagged_and_capital",),
     ("collect_preserves_membership", "square_preserves_tagged_and_capital"),
     "3d6b25f312c13d62a2b914c665d48c3abbb112a3255e4cc19d7b363cfe51f13e"),
    ("MaterializationKeysProof.lean", "MaterializationKeys", ("visit_emits_stored_keys",), (),
     "4c8f0bdf25d2d716d2a9e0f6b82b1872b200fce0c79404007723220cb49514f5"),
)
TILE_KEY_GATES = (
    ("Stored-key initializer release Aeneas gate", "verify_start_board_release.py", REVIEWED_START_BOARD,
     "release-rng", "aeneas-start-board-release-evidence"),
    ("Stored-key village release Aeneas gate", "verify_village_release.py", REVIEWED_RELEASE_VILLAGE,
     "release-rng", "aeneas-village-release-evidence"),
    ("Starting-resource development Aeneas gate", "verify_village_placement.py", REVIEWED_DEV_VILLAGE,
     "development", "aeneas-village-placement-evidence"),
    (TILE_KEY_GATE, "verify_structure_materialization_release.py", REVIEWED_MATERIALIZATION,
     "release-independent", "aeneas-materialization-release-evidence"),
)


def check_tile_key_binding(links, repo, gate, workflow):
    geometry = gate.parent
    sources = repo / "polyfish-rs/src/mapgen"
    expected_links = [
        *((label, sources / file) for label, file, _ in TILE_KEY_SOURCES),
        *((f"`{namespace}.{theorem}`", geometry / file) for file, namespace, theorems, _, _ in TILE_KEY_AUDITS
          for theorem in theorems),
        *((label, geometry / file) for label, file, _, _, _ in TILE_KEY_GATES),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The stored-key claim must link all production helpers, audited corollaries and proof gates")
    setup = repo / ".github/actions/setup-aeneas/action.yml"
    if hashlib.sha256(setup.read_bytes()).hexdigest() != REVIEWED_SETUP:
        raise ValueError("Reviewed stored-key toolchain setup changed")
    for _, file, reviewed in TILE_KEY_SOURCES:
        production = (sources / file).read_bytes().partition(b"#[cfg(test)]")[0]
        if hashlib.sha256(production).hexdigest() != reviewed:
            raise ValueError(f"Reviewed stored-key production helper changed in {file}")
    for file, namespace, theorems, other_audits, reviewed in TILE_KEY_AUDITS:
        proof = (geometry / file).read_bytes()
        printed = re.findall(r"^#print axioms ([\w.]+)[ \t]*$", proof.decode(), re.M)
        printed = [name if "." in name else f"{namespace}.{name}" for name in printed]
        if sorted(printed) != sorted(f"{namespace}.{name}" for name in (*theorems, *other_audits)):
            raise ValueError(f"Stored-key axiom audits changed in {file}")
        if hashlib.sha256(proof).hexdigest() != reviewed:
            raise ValueError(f"Reviewed stored-key theorem or premises changed in {file}")
    for _, file, reviewed, lane, evidence in TILE_KEY_GATES:
        if hashlib.sha256((geometry / file).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed stored-key capture or audit binding changed in {file}")
        evidence_lanes = [worker for worker in ("development", "release-rng", "release-independent")
                          for output in LANES[worker] if output == evidence]
        if evidence_lanes != [lane]:
            raise ValueError(f"The stored-key claim requires current-attempt {lane} evidence from {file}")
    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
        or hashlib.sha256((geometry / "verify_completion.py").read_bytes()).hexdigest()
        != REVIEWED_GATE_FILES["verify_completion.py"]
    ):
        raise ValueError("The stored-key claim requires reviewed current-attempt completion checks")
    return geometry / TILE_KEY_PROOF
