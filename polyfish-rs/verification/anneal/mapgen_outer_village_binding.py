import hashlib
import re
from collections.abc import Callable
from pathlib import Path


OUTER_VILLAGE_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, for a tile count from 0 to 900 "
    "and an eligibility callback that returns the specified Boolean on each index, the candidate scan "
    "terminates and returns exactly the accepted indices in row-major order. Given width 1 through 30, "
    "a tile count of width squared, tile, land-flag and settlement-status slices of that length in row-major order, "
    "the draw callback `|len| rng.next_index(len)` using the captured `DotNetRandom::next_index` from a valid initial "
    'RNG state, and a tag callback that successfully returns `"village"` on each call, '
    "`village_writes::place_post_terrain` exhausts its eligible candidate list and leaves a valid RNG state. Each selected "
    "tile was eligible on input, including Chebyshev distance at least 3 from status-2 "
    "capital markers. Selected pairs meet the profile spacing threshold. The phase sets each selected "
    "settlement status to 1, sets its tile tag to village, and converts its Forest terrain to Field. "
    "Other tile fields and all unselected tile and settlement entries retain their input values. "
    "For every profile and the same width range, the lighthouse corner helper returns the top-left, top-right, "
    "bottom-left and bottom-right row-major indices, all within the board. The village placement helper "
    "selects none of these indices and preserves the tile and settlement entries at each one. "
    "For a nonnegative signed 32-bit index within the tile and settlement-status slices, the captured "
    "`ruins::try_place` helper returns `None` with the original tile slice when the target has a tag or positive "
    "settlement status, for any adjacency and tag callbacks. When the adjacency callback successfully returns "
    "a Boolean for the supplied slices and index and the tag callback successfully returns a string, one attempt "
    "completes, preserves the tile slice length, and leaves every tile outside the target index and every tile "
    "with positive settlement status unchanged. Given the checked village placement result's settlement slice "
    "and a row-major tile slice of the same board size, an attempt at a recorded selection returns `None` with that tile slice "
    "unchanged for any callbacks. The captured `ruins::place` loop takes tile and settlement-status slices of length "
    "`tile_count`. Given a valid initial draw state, each draw with that count from a valid state must succeed, "
    "return an in-bounds index, and leave a valid state. The adjacency callback must successfully return a Boolean "
    "for every tile slice of that length, the supplied settlement-status slice and every in-bounds index. The tag callback "
    "must successfully return a string. Under these premises, the loop completes with the same tile slice length, preserves "
    "every tile with positive settlement status, and leaves a valid draw state. For positive `tile_count` and a valid "
    "initial RNG state, the seeded theorem satisfies the draw premises using the checked development "
    "`next_range(0, tile_count)` model. For each tribe, the captured `primary_resource` selector returns a tag different "
    'from `"village"` and `"capital"`.'
)
OUTER_VILLAGE_INVOCATION = (
    'python3 "$gate/verify_village_placement.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-village-placement-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib" '
    '--pruning "$RUNNER_TEMP/aeneas-village-pruning-evidence" '
    '--rng "$RUNNER_TEMP/aeneas-rng-evidence" --range "$RUNNER_TEMP/aeneas-range-model-evidence"'
)
RELEASE_VILLAGE_INVOCATION = (
    'python3 "$gate/verify_village_release.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-village-release-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib" '
    '--rng "$RUNNER_TEMP/aeneas-rng-release-evidence" --range "$RUNNER_TEMP/aeneas-range-release-evidence"'
)

AUDITS = {
    "InitialCandidatesProof.lean": ("OuterVillage", ("collect_exact", "collect_bounds")),
    "OuterVillageRng.lean": ("OuterVillage", ("nextIndex_valid",)),
    "VillageWritesProof.lean": ("VillageWrites", ("mark_exact", "finish_exact")),
    "BoardVillagePlacementProof.lean": ("BoardVillagePlacement", ("place_on_board_exact", "place_post_terrain_exact")),
    "BoardVillagePlacementRng.lean": ("BoardVillagePlacement", ("place_post_terrain_seeded",)),
    "LighthouseCornersProof.lean": ("LighthouseCorners", (
        "corners_exact", "corners_exclude_village_edges", "eligible_disjoint_from_corners",
        "placement_excludes_lighthouse_corners",
    )),
    "RuinTargetProof.lean": ("RuinTarget", (
        "target_excluded_exact", "target_excluded_at_positive_status", "try_place_preserves_excluded_tile",
        "try_place_preserves_other_tiles", "try_place_preserves_all_positive_statuses",
        "selected_villages_reject_ruin_targets",
    )),
    "RuinPassProof.lean": ("RuinPass", ("place_preserves_settled_tiles",)),
    "RuinPassRng.lean": ("RuinPass", ("place_seeded_preserves_settled_tiles",)),
    "PrimaryResourceProof.lean": ("PrimaryResource", ("primary_resource_excludes_settlement_tags",)),
}
COLLECT_INPUTS = (
    "(tileCount : I32) (eligible : Int → Bool) (htiles : 0 ≤ tileCount.val ∧ tileCount.val ≤ 900) "
    "(hkeep : ∀ i : I32, 0 ≤ i.val → i.val < tileCount.val → "
    "keepInst.call keep i = .ok (eligible i.val)) : "
    "polyfish.mapgen.village_placement.collect keepInst tileCount keep"
)
CONTRACTS = {
    "InitialCandidatesProof.lean": (
        "import VillagePlacement",
        "def eligibleIndices (eligible : Int → Bool) (tileCount : Nat) : List Int := "
        "((List.range tileCount).map Int.ofNat).filter eligible",
        "theorem collect_exact {Keep : Type} (keepInst : core.ops.function.Fn Keep I32 Bool) (keep : Keep) "
        + COLLECT_INPUTS + " ⦃ chosen => chosen.val.map IScalar.val = eligibleIndices eligible tileCount.val.toNat ⦄ := by",
        "theorem collect_bounds {Keep : Type} (keepInst : core.ops.function.Fn Keep I32 Bool) (keep : Keep) "
        + COLLECT_INPUTS + " ⦃ chosen => chosen.length ≤ tileCount.val.toNat ∧ "
        "∀ x ∈ chosen.val, 0 ≤ x.val ∧ x.val < tileCount.val ∧ eligible x.val = true ⦄ := by",
    ),
    "OuterVillageRng.lean": (
        "import NextIndexSlice import CertifiedRange",
        "theorem nextIndex_valid (rng : DotNetRandom) (len : Usize) (valid : Valid rng) "
        "(hpos : 0 < len.val) (hmax : len.val ≤ 900) : "
        "nextIndex rng len ⦃ r => r.1.val < len.val ∧ Valid r.2 ⦄ := by",
    ),
}

# The gate validates and renders next_index and composes the checked prerequisite captures.
REVIEWED_GATE_SHA256 = "9f45e05cb5b41f57ffc9be7da9630ebf24fe4b40d1b338a94bc0706e7c3b27b6"
REVIEWED_WRITE_PROOFS = {
    "VillageWritesProof.lean": "2868095b4e5345fc706292a60877719563ef0a0346d3e5cba2ef044b2a5d6fc9",
    "BoardVillagePlacementProof.lean": "ea83a963ae78422a18563bc44f14bf3fdc6ddbe3e9f9016214168c4ad1e85f6a",
    "BoardVillagePlacementRng.lean": "52609f952ba183d9c6e8691e754705c066a6dcf61a263cb00024d83d92baba94",
    "LighthouseCornersProof.lean": "69a00aaa251ecce8ba02f77873a3352ab006c05ad6ecd4690b79860733ec1836",
    "RuinTargetProof.lean": "0734847930852e7106c60803320a9488428a4cf346465ea01129db6b32346e74",
    "RuinPassProof.lean": "651784d354d562c58f09321dbeeff5f80e3eae4b670adab96a757d88c626094a",
    "RuinPassRng.lean": "6197c92fc73989632948ea8c04a1308d936192669ff3eec121144d469e391284",
    "PrimaryResourceProof.lean": "8bb644b78e2d85116dd8948ad138f64e27b881866be88554c1468b739b88b626",
}
REVIEWED_RUIN_HELPERS_SHA256 = "9e64c6d1e24c429a03824646fd38e9219de55c1d259adcad1fa0f3a82249fb39"
REVIEWED_RUIN_PASS_SHA256 = "3f6afef6763299cfd26f95369e616ab3276d593e8246c7de10283255c25a870a"
REVIEWED_PRIMARY_RESOURCE_SHA256 = "ef6a9a0e1eb1e94a25df7ad68dfc7aa951e0fcdd3b1b63aee9df1247e2d41f8f"


def production_phase_is_bound(generator: str, writes: str) -> bool:
    implementation = re.search(r"^fn generate_map\([^\n]*\{\n(.*?)^\}", generator, re.MULTILINE | re.DOTALL)
    calls = " ".join(implementation[1].split()) if implementation else ""
    guards = {
        "uses_capital_quadrants": (
            "pub(crate) fn uses_capital_quadrants(map_type: MapType) -> bool { "
            "matches!( map_type, MapType::Drylands | MapType::Lakes | MapType::Archipelago | MapType::WaterWorld ) }"
        ),
        "packs_post_terrain_villages": (
            "pub(crate) fn packs_post_terrain_villages(map_type: MapType, shape_water: bool) -> bool { "
            "uses_capital_quadrants(map_type) && (!shape_water || map_type == MapType::Lakes) }"
        ),
    }
    for name, reviewed in guards.items():
        definitions = re.findall(
            rf"^pub\(crate\) fn {name}\([^\n]*\{{\n.*?^\}}",
            generator, re.MULTILINE | re.DOTALL,
        )
        if [" ".join(definition.split()) for definition in definitions] != [reviewed]:
            return False
    phase = (
        'if self::packs_post_terrain_villages(settings.map_type, shape_water) { '
        'village_writes::place_post_terrain( tile_count, size, profile, &mut map, &is_land, '
        '&mut village_map, &mut |len| rng.next_index(len), &|| "village".to_string(), ); }'
    )
    transition = (
        'let candidates = village_eligibility::collect(tile_count, width, profile, map, land, settlements); '
        'place_on_board(candidates, draw, map, settlements, profile, width, make_tag);'
    )
    return calls.count(phase) == 1 and " ".join(writes.split()).count(transition) == 1


def check_outer_village_binding(
    links: list[tuple[str, Path]], repo: Path, gate: Path, workflow: Path,
    lean_source: Callable[[Path], str], check_lean_audits: Callable[[Path, str, set[str], str], None],
) -> None:
    source = repo / "polyfish-rs/src/mapgen/village_placement.rs"
    eligibility = source.with_name("village_eligibility.rs")
    writes = source.with_name("village_writes.rs")
    corners = source.with_name("lighthouses.rs")
    ruins = source.with_name("ruins.rs")
    rng = repo / "polyfish-rs/src/dotnet_rng.rs"
    generator = repo / "polyfish-rs/src/mapgen.rs"
    geometry = gate.parent
    expected_links = [
        ("`village_placement::collect`", source),
        ("`OuterVillage.collect_exact`", geometry / "InitialCandidatesProof.lean"),
        ("`OuterVillage.collect_bounds`", geometry / "InitialCandidatesProof.lean"),
        ("`DotNetRandom::next_index`", rng),
        ("`OuterVillage.nextIndex_valid`", geometry / "OuterVillageRng.lean"),
        ("`village_writes::place_post_terrain`", writes),
        ("`VillageWrites.mark_exact`", geometry / "VillageWritesProof.lean"),
        ("`VillageWrites.finish_exact`", geometry / "VillageWritesProof.lean"),
        ("`BoardVillagePlacement.place_on_board_exact`", geometry / "BoardVillagePlacementProof.lean"),
        ("`BoardVillagePlacement.place_post_terrain_exact`", geometry / "BoardVillagePlacementProof.lean"),
        ("`BoardVillagePlacement.place_post_terrain_seeded`", geometry / "BoardVillagePlacementRng.lean"),
        ("`lighthouses::corners`", corners),
        *((f"`LighthouseCorners.{name}`", geometry / "LighthouseCornersProof.lean")
          for name in AUDITS["LighthouseCornersProof.lean"][1]),
        ("`ruins::try_place`", ruins),
        *((f"`RuinTarget.{name}`", geometry / "RuinTargetProof.lean") for name in AUDITS["RuinTargetProof.lean"][1]),
        ("`ruins::place`", ruins),
        ("`RuinPass.place_preserves_settled_tiles`", geometry / "RuinPassProof.lean"),
        ("`RuinPass.place_seeded_preserves_settled_tiles`", geometry / "RuinPassRng.lean"),
        ("`primary_resource`", generator),
        ("`PrimaryResource.primary_resource_excludes_settlement_tags`", geometry / "PrimaryResourceProof.lean"),
        ("`generate_map` call sites", generator),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The village loop claim must link the production entries, theorem audits and CI gate")
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE_SHA256:
        raise ValueError("Reviewed village loop capture, translation or audit changed")

    source_text = source.read_text(encoding="utf-8")
    if not re.search(r"^pub\(super\) fn collect\(", source_text, re.MULTILINE):
        raise ValueError("The village loop claim requires the production collection function")
    index_method = (
        r"pub\(crate\) fn next_index\(&mut self, len: usize\) -> usize \{\n"
        r"\s*self\.next_range\(0, len as i32\) as usize\n    \}"
    )
    if not re.search(index_method, rng.read_text(encoding="utf-8")):
        raise ValueError("The village loop claim requires the production next_index wrapper")
    scan = "village_placement::collect(tile_count, |index| {"
    writes_text = writes.read_text(encoding="utf-8")
    generator_text = generator.read_text(encoding="utf-8")
    if (not production_phase_is_bound(generator_text, writes_text)
            or eligibility.read_text(encoding="utf-8").count(scan) != 1):
        raise ValueError("The village loop claim requires the production scan and placement call sites")
    writer_steps = (
        "let selected = candidates[draw(candidates.len())]; mark(settlements, selected); "
        "profile.prune_village_candidates(&mut candidates, selected, width); finish(map, selected, make_tag);",
        "settlements[index as usize] = 1;",
        "let tile = &mut map[index as usize]; if tile.terrain_type == TerrainType::Forest { "
        "tile.terrain_type = TerrainType::Field; } tile.above = Some(make_tag());",
    )
    if any(" ".join(writes_text.split()).count(step) != 1 for step in writer_steps):
        raise ValueError("The village loop claim requires the production tile and settlement writes")
    lighthouse_pass = 'lighthouses::place(&mut map, size, settings.version, &|| "lighthouse".to_string());'
    corner_entries = re.findall(rb"^pub\(super\) fn corners\([^\n]*\n.*?^}\n",
                                corners.read_bytes(), re.MULTILINE | re.DOTALL)
    if (generator_text.count(lighthouse_pass) != 1
            or len(corner_entries) != 1
            or hashlib.sha256(corner_entries[0]).hexdigest()
            != "15fd7ccb16b37aa963db69edc518211743884638f6d6be70c84267c6265aaefb"):
        raise ValueError("The village loop claim requires the production lighthouse corner targets and call site")

    ruin_helpers, ruin_pass_decl, ruin_pass_rest = ruins.read_bytes().partition(b"pub(super) fn place(")
    if hashlib.sha256(ruin_helpers).hexdigest() != REVIEWED_RUIN_HELPERS_SHA256:
        raise ValueError("The village loop claim requires the reviewed production ruin attempt helpers")
    ruin_pass = ruin_pass_decl + ruin_pass_rest.partition(b"#[cfg(test)]")[0]
    if hashlib.sha256(ruin_pass).hexdigest() != REVIEWED_RUIN_PASS_SHA256:
        raise ValueError("The village loop claim requires the reviewed production ruin loop")
    primary = re.findall(
        r"^fn primary_resource\(tribe: TribeType\) -> &'static str \{\n.*?^\}\n",
        generator_text, re.MULTILINE | re.DOTALL,
    )
    if (len(primary) != 1
            or hashlib.sha256(primary[0].encode("utf-8")).hexdigest() != REVIEWED_PRIMARY_RESOURCE_SHA256):
        raise ValueError("The village loop claim requires the reviewed production primary resource selector")

    for file, (namespace, names) in AUDITS.items():
        proof = geometry / file
        check_lean_audits(proof, namespace, {f"{namespace}.{name}" for name in names}, "village loop")
        statement = " ".join(lean_source(proof).split())
        if (any(contract not in statement for contract in CONTRACTS.get(file, ()))
                or (file in REVIEWED_WRITE_PROOFS
                    and hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_WRITE_PROOFS[file])):
            raise ValueError(f"Village loop contract changed in {file}")
