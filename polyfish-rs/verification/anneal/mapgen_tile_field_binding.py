import hashlib

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES, WORKERS
from mapgen_fairness_binding import FAIRNESS_AUDITS, FAIRNESS_PROOF, REVIEWED_FAIRNESS_SOURCE
from mapgen_outer_village_binding import (
    AUDITS, REVIEWED_GATE_SHA256 as REVIEWED_DEV_VILLAGE, REVIEWED_WRITE_PROOFS, RUIN_FIELD_AUDITS,
)
from mapgen_primary_trim_binding import PRIMARY_TRIM_AUDITS, PRIMARY_TRIM_FIELD_AUDITS, REVIEWED_TRIM_SOURCE
from mapgen_release_capital_binding import REVIEWED_GATE_FILES, helper_digest
from mapgen_release_village_binding import REVIEWED_COMPLETION_HELPERS, REVIEWED_GATE as REVIEWED_RELEASE_VILLAGE
from mapgen_resource_roll_binding import REVIEWED_SETUP


TILE_FIELD_PROOF = "GenTileFrame.lean"
TILE_FIELD_GATE = "Tile field frames release Aeneas gate"
TILE_FIELD_CLAIM = (
    "In the pinned Cargo development and release captures on x86-64 Linux, "
    "the captured fairness, primary trimming, and ruin helpers preserve the tile slice length "
    "and the full record at every slot after erasing the tag. The ordered stored `GenTile.idx` "
    "and terrain lists are unchanged, and both affinity fields are unchanged at every slot. "
    "Fairness and the primary trim wrapper require a supplied tile slice of length `width²` "
    "for width 1 through 30 and an in-bounds center. Fairness requires a score at most "
    "`i32::MAX - 4`, a maximum score below `i32::MAX`, and a successful tag callback. "
    "The trim wrapper requires the matcher to succeed on each queried radius-one tile tag and "
    "return true only at permitted slots. The clearing helper takes at most 900 supplied "
    "in-bounds candidate indices, each permitted to be cleared. Fairness, the trim wrapper, "
    "and the clearing helper require a valid initial draw state. For every valid draw state "
    "and supplied length from 1 through 900, the draw must succeed, return an index below "
    "that length, and leave a valid state. "
    "A ruin attempt requires a nonnegative index in both the supplied tile and settlement "
    "slices, and successful neighbor and tag callbacks. For the ruin pass, both slices must "
    "match the supplied tile count, and the initial draw state must be valid. For every valid "
    "draw state, the draw at that tile count must succeed, return an in-bounds index, and "
    "leave a valid state. The neighbor callback must succeed for each same-length current "
    "tile slice and in-bounds index, and the tag callback must succeed. Both ruin helpers "
    "preserve the full contents at slots with positive settlement status. "
    "The captures rely on the pinned compiler, Charon, Aeneas, and the vector model with "
    "successful allocation. The release gate recaptures source changes that reset a fairness "
    "key, change a trimmed tile's terrain, and reset a ruin key, and requires Lean to reject "
    "each changed write. The helpers take supplied inputs and callbacks. Separate proof "
    "obligations cover the generator's actual calls, input and callback correspondence, "
    "composition across its phases, and preservation in the returned `GameState`."
)
TILE_FIELD_SOURCES = (
    ("fairness.rs", REVIEWED_FAIRNESS_SOURCE, ("fairness::inject",)),
    ("trim_resources.rs", REVIEWED_TRIM_SOURCE, ("trim_resources::clear_excess", "trim_resources::trim_primary")),
    ("ruins.rs", "62884c4cd9796131078754a275c34702039caec54415401fb095291c95a82e61",
     ("ruins::try_place", "ruins::place")),
)
TILE_FIELD_THEOREMS = (
    (TILE_FIELD_PROOF, "GenTileFrame.keys_and_terrain"),
    (FAIRNESS_PROOF, "CapitalFairness.inject_preserves_non_tag"),
    ("PrimaryTrimProof.lean", "PrimaryTrim.clear_preserves_non_tag"),
    ("PrimaryTrimSquare.lean", "PrimaryTrim.trim_preserves_non_tag"),
    ("RuinTargetProof.lean", "RuinTarget.try_place_preserves_non_tag_and_positive"),
    ("RuinPassProof.lean", "RuinPass.place_preserves_non_tag_and_settled"),
)
TILE_FIELD_GATES = (
    ("Tile field frames development Aeneas gate", "verify_village_placement.py", REVIEWED_DEV_VILLAGE,
     "development", "aeneas-village-placement-evidence"),
    (TILE_FIELD_GATE, "verify_village_release.py", REVIEWED_RELEASE_VILLAGE,
     "release-rng", "aeneas-village-release-evidence"),
)


def check_tile_field_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    sources = repo / "polyfish-rs/src/mapgen"
    expected_links = [
        *((f"`{entry}`", sources / file) for file, _, entries in TILE_FIELD_SOURCES for entry in entries),
        *((f"`{theorem}`", geometry / file) for file, theorem in TILE_FIELD_THEOREMS),
        *((label, geometry / file) for label, file, _, _, _ in TILE_FIELD_GATES),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The tile field claim must link its production helpers, audited frames and both capture gates")
    setup = repo / ".github/actions/setup-aeneas/action.yml"
    if hashlib.sha256(setup.read_bytes()).hexdigest() != REVIEWED_SETUP:
        raise ValueError("Reviewed tile field toolchain setup changed")
    for file, reviewed, _ in TILE_FIELD_SOURCES:
        production = (sources / file).read_bytes().partition(b"#[cfg(test)]")[0]
        if hashlib.sha256(production).hexdigest() != reviewed:
            raise ValueError(f"Reviewed tile field production helper changed in {file}")
    for file, theorem in TILE_FIELD_THEOREMS:
        if file == FAIRNESS_PROOF:
            namespace, prior, reviewed = FAIRNESS_AUDITS[file]
            audits = {f"{namespace}.{prior}", theorem}
        elif file in PRIMARY_TRIM_FIELD_AUDITS:
            namespace, prior, reviewed = PRIMARY_TRIM_AUDITS[file]
            audits = {f"{namespace}.{name}" for name in (*prior, *PRIMARY_TRIM_FIELD_AUDITS[file])}
        else:
            namespace, prior = AUDITS[file]
            reviewed = REVIEWED_WRITE_PROOFS[file]
            audits = {f"{namespace}.{name}" for name in (*prior, *RUIN_FIELD_AUDITS.get(file, ()))}
        proof = geometry / file
        check_lean_audits(proof, namespace, audits, "tile field")
        if theorem not in audits or hashlib.sha256(proof.read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed tile field theorem or premises changed in {file}")
    for _, file, reviewed, lane, evidence in TILE_FIELD_GATES:
        if hashlib.sha256((geometry / file).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed tile field capture, audit or mutation binding changed in {file}")
        evidence_lanes = [worker for worker in WORKERS for output in LANES[worker] if output == evidence]
        if evidence_lanes != [lane]:
            raise ValueError(f"The tile field claim requires current-attempt {lane} evidence from {file}")
    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
        or hashlib.sha256((geometry / "verify_completion.py").read_bytes()).hexdigest()
        != REVIEWED_GATE_FILES["verify_completion.py"]
    ):
        raise ValueError("The tile field claim requires reviewed current-attempt completion checks")
    return geometry / TILE_FIELD_PROOF
