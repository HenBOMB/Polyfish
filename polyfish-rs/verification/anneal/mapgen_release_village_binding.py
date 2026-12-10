import hashlib
import re

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_outer_village_binding import AUDITS, production_phase_is_bound
from mapgen_release_capital_binding import SHARED_HELPERS, helper_digest
from mapgen_village_eligibility_binding import BOARD_AUDITS, BOARD_PROOF, RULE_AUDITS, RULE_PROOF


RELEASE_VILLAGE_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, the post-terrain village "
    "phase terminates for every profile and width 1 through 30. It requires a tile "
    "count of `width²`, row-major tile, land-flag, and settlement-status slices of "
    "that length, the draw callback `|len| rng.next_index(len)` using the captured "
    "`DotNetRandom::next_index` from a valid initial RNG state, and a tag callback "
    "that successfully returns `\"village\"` on each call. The collector returns the exact eligible indices in "
    "row-major order under the profile's land, occupancy, terrain, edge, and "
    "settlement clearance rules. The phase exhausts the candidate list and leaves "
    "a valid RNG state. Each selected tile was eligible on input and is at "
    "Chebyshev distance at least 3 from each supplied status-2 capital marker. "
    "Selected pairs are at distance at least 2 for DrylandsSpacing and DenseDrylands, "
    "and at least 3 for Legacy and DrylandsEdge. Each selected entry receives "
    "settlement status 1 and the village tag, and its Forest terrain becomes Field. "
    "All other fields and unselected tile and settlement entries retain their input "
    "values. This claim ends at the phase's returned arrays. The generator link "
    "matches the source call and callback shapes. Whether that branch executes "
    "with these inputs is a separate proof obligation. The binding trusts the "
    "pinned compiler, Charon and its pretty printer, Aeneas, and the local LLBC "
    "validator and translator for the floating range. It relies on the compiler "
    "and Charon for well-formed borrows and storage lifetimes."
)
COVERAGE_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "the captured `village_writes::place_post_terrain` phase covers every initially eligible candidate. "
    "It takes any profile, width 1 through 30, a tile count of `width²`, and row-major tile, land-flag, "
    "and settlement-status slices of that length. The vector model assumes successful allocation. "
    "The initial draw state must be valid. Every draw from a "
    "valid state with a candidate count from 1 through 900 must return an index below that count and a valid "
    "next state. The same release gate checks those draw premises for `DotNetRandom::next_index`. "
    'The tag callback must successfully return `"village"`. The initial list consists exactly of the '
    "indices allowed by the input land flag, zero settlement status, and the profile's terrain, edge, and "
    "settlement clearance rules. After the phase exhausts that list, every initial candidate is at "
    "Chebyshev distance strictly less than the village spacing from a selected site recorded in the phase "
    "output. The spacing is 2 for DrylandsSpacing and DenseDrylands and 3 for Legacy and DrylandsEdge. "
    "The gate uses the release phase's capture, RNG and translation assumptions and rejects a proof mutation "
    "that reduces the coverage radius by one. Generator execution, eligibility on final terrain, and "
    "coverage in the returned `GameState` require separate proofs."
)
COVERAGE_GATE = "Release village coverage Aeneas gate"
COVERAGE_PROOF = "VillageCoverageProof.lean"
COVERAGE_NAMESPACE = "VillageCoverage"
COVERAGE_THEOREMS = tuple(f"{COVERAGE_NAMESPACE}.{name}" for name in (
    "trace_covers_or_survives", "phase_covers_initial_eligible", "place_post_terrain_covers_initial_eligible",
))
REVIEWED_COVERAGE_PROOF = "19d69c31b9ac0982204ad236a5eb99db069beb7c1595b2b6a3a7a486c90f1bbe"
RELEASE_VILLAGE_EVIDENCE = "aeneas-village-release-evidence"
PROBABILITY_ARTIFACTS = (
    "resource-rolls/probability-capture.json",
    "resource-rolls/probability/ResourceProbability.llbc",
    "resource-rolls/probability/charon.log",
)
REVIEWED_GATE = "092f8da4c8fdbbfcb330b60e6caf155945d62145a934174e67dc082d8eb4d4c8"
REVIEWED_CAPTURE_HELPERS = "26ca96303b1467763a749d07936e6770fe8d922cad6ea48d9879fe4c9a545950"
REVIEWED_COMPLETION_HELPERS = "85099e0d71ea723c88139a3afb9b22f5b6e5ccea23d83e94a5b0463470a3e4c9"
REVIEWED_POST_SETTLEMENT = {
    "PostSettlementProof.lean": "85dc307627b1e30776f720a71b2a4c5bd2336919de93865bff0604199799aa7d",
    "render_post_settlement.py": "ab7d92e60c783e3da2b99e9489305efe81edbd2c2c6225169551260ea5524157",
}
PROOF_AUDITS = {
    "VillagePruningProof.lean": ("PolyfishVillagePruning", (
        "distance_spec", "prune_exact", "prune_shrinks", "pruning_trace",
    )),
    RULE_PROOF: ("VillageEligibility", RULE_AUDITS),
    BOARD_PROOF: ("VillageEligibility", BOARD_AUDITS),
    **{file: AUDITS[file] for file in (
        "InitialCandidatesProof.lean", "OuterVillageRng.lean", "VillageWritesProof.lean",
        "BoardVillagePlacementProof.lean", "BoardVillagePlacementRng.lean",
    )},
}


def check_release_village_capture(gate):
    geometry = gate.parent
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE:
        raise ValueError("Reviewed release village capture, dependency, proof, mutation or completion binding changed")
    if helper_digest(geometry / "verify.py", SHARED_HELPERS | {"compile_model"}) != REVIEWED_CAPTURE_HELPERS:
        raise ValueError("Reviewed release village toolchain, translation or proof helper changed")
    for file, digest in REVIEWED_POST_SETTLEMENT.items():
        if hashlib.sha256((geometry / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reviewed post-settlement proof or renderer changed in {file}")
    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["release"].count(RELEASE_VILLAGE_EVIDENCE) != 1
        or RELEASE_VILLAGE_EVIDENCE in LANES["development"]
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The release village claim requires current-attempt release completion evidence")


def check_release_village_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    aeneas = geometry.parent
    source = repo / "polyfish-rs/src"
    writes = source / "mapgen/village_writes.rs"
    generator = source / "mapgen.rs"
    expected_links = [
        ("`village_writes::place_post_terrain`", writes),
        ("`generate_map` call site", generator),
        ("`DotNetRandom::next_index`", source / "dotnet_rng.rs"),
        ("`VillageEligibility.candidate_exact`", geometry / RULE_PROOF),
        ("`VillageEligibility.collect_board_exact`", geometry / BOARD_PROOF),
        ("`VillageEligibility.collected_capital_clearance`", geometry / BOARD_PROOF),
        ("`OuterVillage.nextIndex_valid`", geometry / "OuterVillageRng.lean"),
        ("`VillageWrites.mark_exact`", geometry / "VillageWritesProof.lean"),
        ("`VillageWrites.finish_exact`", geometry / "VillageWritesProof.lean"),
        ("`BoardVillagePlacement.place_post_terrain_exact`", geometry / "BoardVillagePlacementProof.lean"),
        ("`BoardVillagePlacement.place_post_terrain_seeded`", geometry / "BoardVillagePlacementRng.lean"),
        ("Release RNG gate", aeneas / "rng/verify_release.py"),
        ("Release range gate", aeneas / "range_sampling/verify_release.py"),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The release village claim must link the production entries, theorem audits and release gates")
    if not production_phase_is_bound(generator.read_text(encoding="utf-8"), writes.read_text(encoding="utf-8")):
        raise ValueError("The release village claim requires the production call and callback sequence")
    check_release_village_capture(gate)
    upload = re.search(
        rf"^          name: {RELEASE_VILLAGE_EVIDENCE}-attempt-.*\n          path: \|\n((?: +[^\n]*\n)+?)"
        r"^          if-no-files-found:", workflow.read_text(encoding="utf-8"), re.M,
    )
    paths = set(map(str.strip, upload[1].splitlines())) if upload else set()
    prefix = f"${{{{ runner.temp }}}}/{RELEASE_VILLAGE_EVIDENCE}/"
    if any(f"{prefix}{path}" not in paths for path in PROBABILITY_ARTIFACTS):
        raise ValueError("The release village artifact must include the resource probability capture and provenance")

    for filename, (namespace, names) in PROOF_AUDITS.items():
        check_lean_audits(geometry / filename, namespace, {f"{namespace}.{name}" for name in names}, "release village")


def check_village_coverage_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    source = repo / "polyfish-rs/src"
    proof = geometry / COVERAGE_PROOF
    expected_links = [
        ("`village_writes::place_post_terrain`", source / "mapgen/village_writes.rs"),
        ("`VillageEligibility.collect_board_exact`", geometry / BOARD_PROOF),
        ("`PolyfishVillagePruning.prune_exact`", geometry / "VillagePruningProof.lean"),
        ("`BoardVillagePlacement.place_post_terrain_exact`", geometry / "BoardVillagePlacementProof.lean"),
        ("`OuterVillage.nextIndex_valid`", geometry / "OuterVillageRng.lean"),
        *((f"`{theorem}`", proof) for theorem in COVERAGE_THEOREMS),
        (COVERAGE_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The village coverage claim must link the production phase, supporting proofs, audits and release gate")
    check_release_village_capture(gate)
    check_lean_audits(proof, COVERAGE_NAMESPACE, set(COVERAGE_THEOREMS), "village coverage")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_COVERAGE_PROOF:
        raise ValueError("Reviewed village coverage proof changed")
    return proof
