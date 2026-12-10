import hashlib
import re
from collections.abc import Callable
from pathlib import Path
from mapgen_outer_village_binding import production_phase_is_bound
from mapgen_start_board_binding import start_board_calls_are_bound, start_board_sources


ELIGIBILITY_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, for any profile and board "
    "width 1 through 30, the post-terrain collector terminates and returns exactly the eligible indices "
    "in row-major order. The tile count must equal `width²`, and the supplied tile, land-flag, and "
    "settlement-status slices must each contain exactly `width²` entries in that order. An eligible tile "
    "has its land flag set and status zero. Legacy excludes Mountain terrain, and the other profiles "
    "require Field or Forest. Ring depth is the distance in tiles to the nearest board edge. DrylandsEdge and "
    "DenseDrylands allow ring 1 and deeper. Legacy and DrylandsSpacing allow ring 2 and deeper, skipping ring 3. "
    "In the supplied settlement slice, "
    "status zero is empty, status 2 is a capital marker, and every other nonzero status is an ordinary "
    "settlement. Eligible tiles have Chebyshev distance at least 3 from every capital marker. Ordinary "
    "settlements require distance at least 2 for DrylandsSpacing and DenseDrylands, and at least 3 for "
    "Legacy and DrylandsEdge."
)
ELIGIBILITY_INVOCATION = (
    'python3 "$gate/verify_village_eligibility.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-village-eligibility-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
)

NAMESPACE = "VillageEligibility"
RULE_PROOF = "VillageEligibilityProof.lean"
BOARD_PROOF = "BoardEligibilityProof.lean"
RULE_AUDITS = ("edge_exact", "blocks_exact", "clearance_exact", "candidate_exact", "candidate_matches_callback")
BOARD_AUDITS = ("collect_board_exact", "collected_clearance", "collected_capital_clearance")

BOUNDS = "(hw : 0 < width.val ∧ width.val ≤ 30) (hi : on_board width index)"
SLICE_LENGTH = "(hsize : (settlements.length : Int) = width.val * width.val)"
BOARD_INPUTS = (
    "(tileCount width : I32) (profile : MapgenProfile) (map : Slice GenTile) "
    "(land : Slice Bool) (settlements : Slice I32) "
    "(hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val) "
    "(hmap : (map.length : Int) = tileCount.val) (hland : (land.length : Int) = tileCount.val) "
    "(hsettlements : (settlements.length : Int) = tileCount.val) : "
    "village_eligibility.collect tileCount width profile map land settlements ⦃ candidates => "
)
CONTRACTS = {
    RULE_PROOF: (
        "import VillagePruningProof",
        "def terrainPolicy (profile : MapgenProfile) (terrain : TerrainType) : Bool := match profile, terrain with "
        "| .Legacy, .Mountain => false | .Legacy, _ => true | _, .Field | _, .Forest => true | _, _ => false",
        "def edgeDistance (index width : Int) : Int := let x := index % width let y := index / width "
        "min (min (min x y) (width - 1 - x)) (width - 1 - y)",
        "def edgePolicy (profile : MapgenProfile) (edge : Int) : Bool := match profile with "
        "| .Legacy | .DrylandsSpacing => decide (2 ≤ edge ∧ edge ≠ 3) "
        "| .DrylandsEdge | .DenseDrylands => decide (1 ≤ edge)",
        "def threshold (profile : MapgenProfile) (capital : Bool) : Int := if capital then 3 else spacing profile",
        "theorem edge_exact (profile : MapgenProfile) (index width : I32) " + BOUNDS + " : "
        "MapgenProfile.village_edge_allows profile index width ⦃ result => "
        "result = edgePolicy profile (edgeDistance index.val width.val) ⦄ := by",
        "theorem blocks_exact (profile : MapgenProfile) (index settlement width : I32) (capital : Bool) "
        + BOUNDS + " (hs : on_board width settlement) : "
        "MapgenProfile.blocks_village profile index settlement width capital ⦃ blocked => "
        "blocked = decide (distance index.val settlement.val width.val < threshold profile capital) ⦄ := by",
        "def clearAt (profile : MapgenProfile) (index width : I32) (settlements : Slice I32) "
        "(j : Fin settlements.length) : Prop := let status := settlements.val[j.val]'j.isLt "
        "status = 0#i32 ∨ threshold profile (status = 2#i32) ≤ distance index.val (Int.ofNat j.val) width.val",
        "def clearance (profile : MapgenProfile) (index width : I32) (settlements : Slice I32) : Prop := "
        "∀ j, clearAt profile index width settlements j",
        "theorem clearance_exact (profile : MapgenProfile) (index width : I32) (settlements : Slice I32) "
        + BOUNDS + " " + SLICE_LENGTH + " : MapgenProfile.village_clearance_allows profile index width settlements "
        "⦃ ok => ok = true ↔ clearance profile index width settlements ⦄ := by",
        "def eligible (profile : MapgenProfile) (index width : I32) (terrain : TerrainType) (is_land : Bool) "
        "(settlements : Slice I32) : Prop := "
        "is_land = true ∧ settlements.val[index.val.toNat]? = some 0#i32 ∧ terrainPolicy profile terrain = true ∧ "
        "edgePolicy profile (edgeDistance index.val width.val) = true ∧ clearance profile index width settlements",
        "theorem candidate_exact (profile : MapgenProfile) (index width : I32) (terrain : TerrainType) (is_land : Bool) "
        "(settlements : Slice I32) " + BOUNDS + " " + SLICE_LENGTH + " : "
        "MapgenProfile.village_candidate_allows profile index width terrain is_land settlements ⦃ result => "
        "result = true ↔ eligible profile index width terrain is_land settlements ⦄ := by",
        "theorem candidate_matches_callback (profile : MapgenProfile) (index width : I32) (terrain : TerrainType) "
        "(is_land accepted : Bool) (settlements : Slice I32) "
        + BOUNDS + " " + SLICE_LENGTH + " "
        "(hpolicy : accepted = true ↔ eligible profile index width terrain is_land settlements) : "
        "MapgenProfile.village_candidate_allows profile index width terrain is_land settlements = .ok accepted := by",
    ),
    BOARD_PROOF: (
        "import VillageEligibilityProof import InitialCandidatesProof",
        "def boardEligibility (profile : MapgenProfile) (width : I32) (map : Slice GenTile) (land : Slice Bool) "
        "(settlements : Slice I32) (raw : Int) : Prop := ∃ (index : I32) (tile : GenTile) (landAt : Bool), "
        "index.val = raw ∧ map.val[raw.toNat]? = some tile ∧ land.val[raw.toNat]? = some landAt ∧ "
        "eligible profile index width tile.terrain_type landAt settlements",
        "@decide (boardEligibility profile width map land settlements raw) (Classical.propDecidable _)",
        "private abbrev keep := village_eligibility.collect.closure.Insts.CoreOpsFunctionFnTupleI32Bool",
        "theorem collect_board_exact " + BOARD_INPUTS +
        "candidates.val.map IScalar.val = OuterVillage.eligibleIndices "
        "(boardEligibilityFlag profile width map land settlements) tileCount.val.toNat ⦄ := by",
        "theorem collected_clearance " + BOARD_INPUTS +
        "∀ index ∈ candidates.val, clearance profile index width settlements ⦄ := by",
        "theorem collected_capital_clearance " + BOARD_INPUTS +
        "∀ index ∈ candidates.val, ∀ capital : Fin settlements.length, "
        "settlements.val[capital.val]'capital.isLt = 2#i32 → "
        "3 ≤ distance index.val (Int.ofNat capital.val) width.val ⦄ := by",
    ),
}

# The proof gate selects the production roots and checks all linked rule and list theorems.
REVIEWED_GATE_SHA256 = "3cd3f3d4b5d666e65b158bfb896f8475f427486add832252d530b4524bc708ff"


def check_village_eligibility_binding(
    links: list[tuple[str, Path]], repo: Path, gate: Path, workflow: Path,
    lean_source: Callable[[Path], str], check_lean_audits: Callable[[Path, str, set[str], str], None],
) -> None:
    mapgen = repo / "polyfish-rs/src/mapgen"
    generator = mapgen.with_suffix(".rs")
    source = mapgen / "village_eligibility.rs"
    placement = mapgen / "placement.rs"
    geometry = gate.parent
    expected_links = [
        ("`village_eligibility::collect`", source),
        ("`generate_map` call site", generator),
        ("`MapgenProfile::village_candidate_allows`", placement),
        *((f"`{NAMESPACE}.{name}`", geometry / RULE_PROOF) for name in RULE_AUDITS),
        *((f"`{NAMESPACE}.{name}`", geometry / BOARD_PROOF) for name in BOARD_AUDITS),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The eligibility claim must link the production entries, theorem audits and CI gate")
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE_SHA256:
        raise ValueError("Reviewed eligibility capture or audit changed")

    generator_text = generator.read_text(encoding="utf-8")
    generator_body, prefix_body = start_board_sources(generator)
    init_source = (mapgen / "board_init.rs").read_text(encoding="utf-8")
    dimensions = r"^    let tile_count = size \* size;$"
    if (not start_board_calls_are_bound(generator_body, prefix_body)
            or len(re.findall(dimensions, init_source, re.MULTILINE)) != 1
            or not production_phase_is_bound(generator_text, (mapgen / "village_writes.rs").read_text(encoding="utf-8"))):
        raise ValueError("The eligibility claim requires the production square-board collection call")
    callback = (
        "village_placement::collect(tile_count, |index| { profile.village_candidate_allows( index, width, "
        "map[index as usize].terrain_type, is_land[index as usize], settlements, ) })"
    )
    if (" ".join(source.read_text(encoding="utf-8").split()).count(callback) != 1
            or not re.search(r"^    pub\(super\) fn village_candidate_allows\(",
                             placement.read_text(encoding="utf-8"), re.MULTILINE)):
        raise ValueError("The eligibility claim requires the production candidate callback and array reads")

    for file, names in ((RULE_PROOF, RULE_AUDITS), (BOARD_PROOF, BOARD_AUDITS)):
        proof = geometry / file
        check_lean_audits(proof, NAMESPACE, {f"{NAMESPACE}.{name}" for name in names}, "village eligibility")
        statement = " ".join(lean_source(proof).split())
        if any(contract not in statement for contract in CONTRACTS[file]):
            raise ValueError(f"Village eligibility contract changed in {file}")
