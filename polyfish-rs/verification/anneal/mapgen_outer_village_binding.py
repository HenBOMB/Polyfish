import hashlib
import re
from collections.abc import Callable
from pathlib import Path


OUTER_VILLAGE_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, for a tile count from 0 to 900 "
    "and an eligibility callback that returns the specified Boolean on each index, the candidate scan "
    "terminates and returns exactly the accepted indices in row-major order. Given a valid initial RNG "
    "state, width 1 through 30, at most 900 in-bounds initial candidates, and mark and finish callbacks "
    "whose initial states satisfy their respective empty-history relations and whose calls succeed and "
    "extend those histories by the selected index, the placement loop terminates with no remaining candidates and "
    "a valid RNG state. It selects only initial candidates, at most the initial count, and every pair "
    "of selected villages meets the profile's Chebyshev spacing threshold. The eligibility check, including "
    "clearance from existing capitals, and the board writes remain separate proof obligations."
)
OUTER_VILLAGE_INVOCATION = (
    'python3 "$gate/verify_village_placement.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-village-placement-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib" '
    '--pruning "$RUNNER_TEMP/aeneas-village-pruning-evidence" '
    '--rng "$RUNNER_TEMP/aeneas-rng-evidence" --range "$RUNNER_TEMP/aeneas-range-model-evidence"'
)

NAMESPACE = "OuterVillage"
AUDITS = {
    "InitialCandidatesProof.lean": ("collect_exact", "collect_bounds"),
    "OuterVillageProof.lean": ("place_terminates",),
    "OuterVillageRng.lean": ("nextIndex_valid", "place_with_seeded_draws"),
}
COLLECT_INPUTS = (
    "(tileCount : I32) (eligible : Int → Bool) (htiles : 0 ≤ tileCount.val ∧ tileCount.val ≤ 900) "
    "(hkeep : ∀ i : I32, 0 ≤ i.val → i.val < tileCount.val → "
    "keepInst.call keep i = .ok (eligible i.val)) : "
    "polyfish.mapgen.village_placement.collect keepInst tileCount keep"
)
PLACEMENT_RESULT = (
    "⦃ r => ∃ chosen remaining, remaining.val = [] ∧ PruningTrace profile width candidates chosen remaining ∧ "
    "chosen ⊆ candidates.val ∧ chosen.length ≤ candidates.length ∧ "
    "chosen.Pairwise (fun a b => spacing profile ≤ distance b.val a.val width.val) ∧ "
)
PLACEMENT_BOUNDS = (
    "(hw : 0 < width.val ∧ width.val ≤ 30) (hlen : candidates.length ≤ 900) "
    "(hboard : ∀ a ∈ candidates.val, on_board width a)"
)
MARK_CALLBACK = (
    "(hmark : ∀ m chosen selected, marks chosen m → on_board width selected → "
    "markInst.call_mut m selected ⦃ r => marks (chosen ++ [selected]) r.2 ⦄)"
)
FINISH_CALLBACK = (
    "(hfinish : ∀ f chosen selected, finishes chosen f → on_board width selected → "
    "finishInst.call_mut f selected ⦃ r => finishes (chosen ++ [selected]) r.2 ⦄)"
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
    "OuterVillageProof.lean": (
        "import VillagePlacement import VillagePruningProof",
        "private abbrev pruneProduction := polyfish.mapgen.placement.MapgenProfile.prune_village_candidates",
        PLACEMENT_BOUNDS,
        "(hdrawInit : drawValid draw) (hmarkInit : marks [] mark) (hfinishInit : finishes [] finish)",
        "(hdraw : ∀ d len, drawValid d → 0 < len.val → len.val ≤ 900 → "
        "drawInst.call_mut d len ⦃ r => r.1.val < len.val ∧ drawValid r.2 ⦄)",
        MARK_CALLBACK,
        "(hprune : ∀ v selected, pruneInst.call prune (v, selected) = pruneProduction profile v selected width)",
        FINISH_CALLBACK + " : polyfish.mapgen.village_placement.place drawInst markInst pruneInst finishInst "
        "candidates draw mark prune finish " + PLACEMENT_RESULT
        + "drawValid r.1 ∧ marks chosen r.2.1 ∧ finishes chosen r.2.2 ⦄ := by",
    ),
    "OuterVillageRng.lean": (
        "import OuterVillageProof import NextIndexSlice import CertifiedRange",
        "theorem nextIndex_valid (rng : DotNetRandom) (len : Usize) (valid : Valid rng) "
        "(hpos : 0 < len.val) (hmax : len.val ≤ 900) : "
        "nextIndex rng len ⦃ r => r.1.val < len.val ∧ Valid r.2 ⦄ := by",
        "private def drawInst : core.ops.function.FnMut DotNetRandom Usize Usize where "
        "FnOnceInst := {call_once := fun rng len => Prod.fst <$> nextIndex rng len} call_mut := nextIndex",
        "private def pruneCall (config : Profile × I32) (request : Candidates × I32) : Result Candidates := "
        "polyfish.mapgen.placement.MapgenProfile.prune_village_candidates config.1 request.1 request.2 config.2",
        "private def pruneInst : core.ops.function.Fn (Profile × I32) (Candidates × I32) Candidates where "
        "FnMutInst := { FnOnceInst := {call_once := pruneCall} call_mut := fun config request => "
        "(fun result => (result, config)) <$> pruneCall config request } call := pruneCall",
        PLACEMENT_BOUNDS + " (hvalid : Valid rng) (hmarkInit : marks [] mark) (hfinishInit : finishes [] finish) "
        + MARK_CALLBACK + " " + FINISH_CALLBACK + " : polyfish.mapgen.village_placement.place drawInst markInst "
        "pruneInst finishInst candidates rng mark (profile, width) finish " + PLACEMENT_RESULT
        + "Valid r.1 ∧ marks chosen r.2.1 ∧ finishes chosen r.2.2 ⦄ := by",
    ),
}

# The gate validates and renders next_index and composes the checked prerequisite captures.
REVIEWED_GATE_SHA256 = "9318a8ef6cd649360ba5cbe816a0e5f90cb6987a0e6f7f657793eda9b6bc0852"


def check_outer_village_binding(
    links: list[tuple[str, Path]], repo: Path, gate: Path, workflow: Path,
    lean_source: Callable[[Path], str], check_lean_audits: Callable[[Path, str, set[str], str], None],
) -> None:
    source = repo / "polyfish-rs/src/mapgen/village_placement.rs"
    eligibility = source.with_name("village_eligibility.rs")
    rng = repo / "polyfish-rs/src/dotnet_rng.rs"
    generator = repo / "polyfish-rs/src/mapgen.rs"
    geometry = gate.parent
    expected_links = [
        ("`village_placement::collect`", source),
        ("`OuterVillage.collect_exact`", geometry / "InitialCandidatesProof.lean"),
        ("`OuterVillage.collect_bounds`", geometry / "InitialCandidatesProof.lean"),
        ("`DotNetRandom::next_index`", rng),
        ("`OuterVillage.nextIndex_valid`", geometry / "OuterVillageRng.lean"),
        ("`village_placement::place`", source),
        ("`OuterVillage.place_terminates`", geometry / "OuterVillageProof.lean"),
        ("`OuterVillage.place_with_seeded_draws`", geometry / "OuterVillageRng.lean"),
        ("`generate_map` call sites", generator),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The village loop claim must link the production entries, theorem audits and CI gate")
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE_SHA256:
        raise ValueError("Reviewed village loop capture, translation or audit changed")

    source_text = source.read_text(encoding="utf-8")
    if not all(re.search(rf"^pub\(super\) fn {name}\(", source_text, re.MULTILINE) for name in ("collect", "place")):
        raise ValueError("The village loop claim requires the production collection and placement functions")
    index_method = (
        r"pub\(crate\) fn next_index\(&mut self, len: usize\) -> usize \{\n"
        r"\s*self\.next_range\(0, len as i32\) as usize\n    \}"
    )
    if not re.search(index_method, rng.read_text(encoding="utf-8")):
        raise ValueError("The village loop claim requires the production next_index wrapper")
    implementation = re.search(
        r"^fn generate_map\([^\n]*\{\n(.*?)^\}",
        generator.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL,
    )
    calls = " ".join(implementation[1].split()) if implementation else ""
    collect = "let candidates = village_eligibility::collect(tile_count, size, profile, &map, &is_land, &village_map);"
    place = (
        "village_placement::place( candidates, &mut |len| rng.next_index(len), &mut |idx| village_map[idx as usize] = 1, "
        "|mut candidates, idx| { profile.prune_village_candidates(&mut candidates, idx, size); candidates }, "
        "&mut |idx| { if map[idx as usize].terrain_type == TerrainType::Forest { "
        "map[idx as usize].terrain_type = TerrainType::Field; } map[idx as usize].above = Some(\"village\".to_string()); }, );"
    )
    scan = "village_placement::collect(tile_count, |index| {"
    if (calls.count(collect) != 1 or calls.count(place) != 1 or calls.index(collect) > calls.index(place)
            or eligibility.read_text(encoding="utf-8").count(scan) != 1):
        raise ValueError("The village loop claim requires the production scan and placement call sites")

    for file, names in AUDITS.items():
        proof = geometry / file
        check_lean_audits(proof, NAMESPACE, {f"{NAMESPACE}.{name}" for name in names}, "village loop")
        statement = " ".join(lean_source(proof).split())
        if any(contract not in statement for contract in CONTRACTS[file]):
            raise ValueError(f"Village loop contract changed in {file}")
