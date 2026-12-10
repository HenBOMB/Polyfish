import hashlib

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
RELEASE_VILLAGE_EVIDENCE = "aeneas-village-release-evidence"
REVIEWED_GATE = "2a692f325228ed3ccd124410dc6d4800eff1c579c740785e0beae67fab495868"
REVIEWED_CAPTURE_HELPERS = "26ca96303b1467763a749d07936e6770fe8d922cad6ea48d9879fe4c9a545950"
REVIEWED_COMPLETION_HELPERS = "85099e0d71ea723c88139a3afb9b22f5b6e5ccea23d83e94a5b0463470a3e4c9"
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

    for filename, (namespace, names) in PROOF_AUDITS.items():
        check_lean_audits(geometry / filename, namespace, {f"{namespace}.{name}" for name in names}, "release village")
