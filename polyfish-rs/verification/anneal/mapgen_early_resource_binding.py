import hashlib

from mapgen_release_village_binding import check_release_village_capture


EARLY_RESOURCE_ENTRY = "`EarlyResourceCarry.run`"
EARLY_RESOURCE_CLAIM = (
    "In the pinned Cargo development and release configurations on `x86_64-unknown-linux-gnu` "
    "with default features, "
    "`EarlyResourceCarry.run` is a Lean sequence that runs supplied ordered lists of starting resource, "
    "settlement visit, fairness, and primary trim jobs in that order. The release gate captures production "
    "village placement, the square helper, and those four resource writers together and checks the sequence "
    "against that capture. The modeled settlement step uses the historical `FnMut` writer as a reference. "
    "The generator source calls the separate explicit-state writer. The width must be 1 through 30, "
    "and the placement input tile and settlement slices must each have length `width²`. The sequence "
    "starts with the output tiles of a checked `BoardVillagePlacement.phaseResult` at that width and "
    "tile count. The supplied visit centers must equal the row-major list of positions with positive "
    "status in that placement output. Each captured settlement visit runs radius one followed by radius "
    "two and passes the updated chooser state from the first visit to the second. Preparing the chooser "
    "must succeed and retain the incoming RNG "
    "for every current tile slice of that length, in-bounds center, and valid RNG state. For every valid "
    "chooser state, both inner flags and every terrain, the chooser must successfully return an optional "
    "string tag and leave a valid RNG state. The initial resource RNG must be valid. The sequence uses "
    "the checked `next_index` from the same configuration for the supplied starting resource, fairness, and trim jobs. "
    "Each job center must be in bounds. Every fairness and trim center must have status 2 in the placement "
    "input settlement slice. Each fairness score must be at most `i32::MAX - 4`, and its maximum score "
    "must be below `i32::MAX`. The starting resource and fairness tag callbacks must successfully return "
    "strings for the supplied states, and each trim matcher must succeed for every optional tag. "
    "The sequence completes in the Lean model, whose vector operations assume successful allocation. "
    "It retains the tile slice length and a valid RNG state, and preserves the "
    "full placement output tile at each position whose settlement status changed from 0 to 1. "
    "Separate proof obligations cover the generator's actual dispatch, jobs and callback implementations, "
    "and final board materialization."
)
EARLY_RESOURCE_PROOF = "EarlyResourceCarry.lean"
REVIEWED_WRITERS = {
    "starting_resources.rs": "a55454b7fd151178e02e0ec304d5718a5d4f087fb771f540581d6ab5a5b9abe5",
    "resources.rs": "7ed92488edc96fb41b332f7e699e745ca59d2d64d4f7c40abd16f109fac4b4b0",
    "fairness.rs": "50064ed0a7ebe5530879aebac14d371e9c7558e4014fe0d8aae7b81ee25f1bab",
    "trim_resources.rs": "406b1a075a0fbab23aa9a3cc4a67da67bdfe5b13ef767470d6edc549ed5aea0a",
}
REVIEWED_DRAW_SOURCE = "ad67841da498d63cff103a7c5e369b95d3cc9184394b745d5d4f8194b3cc9df1"
REVIEWED_DEPENDENCIES = {
    "ResourceVisitProof.lean": "110f169ec98c091ccc9f8b97959f2ef0ca2f4818bd4f28d67d1bda82eea27767",
    "StartingResourceRng.lean": "d6fd95f32182fe472ff3991a8aaacba836cf83d412187551f37475c0dfae1cf5",
    "CapitalFairnessRng.lean": "9b680a9a639ea77d232e20874902524a599224aca0802f962ed8318d03c71572",
    "PrimaryTrimSquare.lean": "789d4cf291ef31e75bddb641e416bf5e1837b562102c7fa77d1d6ca0cb074d97",
    "OuterVillageRng.lean": "bf8aa8522c108dfa295414e32705128f6fcdd36a43c3e426b2d4cb220b846479",
    "BoardVillagePlacementProof.lean": "ea83a963ae78422a18563bc44f14bf3fdc6ddbe3e9f9016214168c4ad1e85f6a",
    "VillagePruningProof.lean": "89bcda82bec4120f8196c0874c07f370eac2a6b339804f00455396a159774c97",
    "GeometryUniversal.lean": "626864eb07a7ea89f1553ea8c5621d0c3f3d34311561369726118e26e7be4e4d",
}
AUDITED_PROOFS = {
    "SettlementResourceProof.lean": (
        "SettlementResource", ("visit_settlement_exact", "visit_settlement_preserves"),
        "85e7967e2ac81068a7971cdc8f7c3a4ec516098ea237957a4ce1bd0cd9ff6eb6",
    ),
    EARLY_RESOURCE_PROOF: (
        "EarlyResourceCarry", ("phase_carry",),
        "1f8fc775b78cf095feaa3794b5cd4a63fea410480e3c94f28e5579108de8a385",
    ),
}


def check_early_resource_binding(links, repo, gate, workflow, check_lean_audits, check_square_source):
    geometry = gate.parent
    release_gate = geometry / "verify_village_release.py"
    src = repo / "polyfish-rs/src"
    mapgen = src / "mapgen"
    square_source = src / "functions.rs"
    rng_source = src / "dotnet_rng.rs"
    proof = geometry / EARLY_RESOURCE_PROOF
    expected_links = [
        (EARLY_RESOURCE_ENTRY, proof),
        ("`starting_resources::place_drylands_from_square`", mapgen / "starting_resources.rs"),
        ("`resources::visit_settlement`", mapgen / "resources.rs"),
        ("`fairness::inject`", mapgen / "fairness.rs"),
        ("`trim_resources::trim_primary`", mapgen / "trim_resources.rs"),
        ("`get_square_indices`", square_source),
        ("`DotNetRandom::next_index`", rng_source),
        ("`PolyfishGeometry.square_indices_correct`", geometry / "GeometryUniversal.lean"),
        ("`OuterVillage.nextIndex_valid`", geometry / "OuterVillageRng.lean"),
        ("`BoardVillagePlacement.phaseResult`", geometry / "BoardVillagePlacementProof.lean"),
        ("`StartingResources.radius_one_seeded`", geometry / "StartingResourceRng.lean"),
        ("`CapitalFairness.inject_seeded`", geometry / "CapitalFairnessRng.lean"),
        ("`PrimaryTrim.trim_preserves`", geometry / "PrimaryTrimSquare.lean"),
        *((f"`{namespace}.{theorem}`", geometry / filename)
          for filename, (namespace, theorems, _) in AUDITED_PROOFS.items() for theorem in theorems),
        ("Release resource Aeneas gate", release_gate),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The early resource claim must link its captured writers, sequence, proofs and gate")
    for filename, reviewed in REVIEWED_WRITERS.items():
        production = (mapgen / filename).read_bytes().partition(b"#[cfg(test)]")[0]
        if hashlib.sha256(production).hexdigest() != reviewed:
            raise ValueError(f"Reviewed early resource source changed in {filename}")
    check_square_source(square_source)
    if hashlib.sha256(rng_source.read_bytes()).hexdigest() != REVIEWED_DRAW_SOURCE:
        raise ValueError("The early resource claim requires the reviewed production draw source")
    for filename, reviewed in REVIEWED_DEPENDENCIES.items():
        if hashlib.sha256((geometry / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed early resource proof dependency changed in {filename}")
    for filename, (namespace, theorems, reviewed) in AUDITED_PROOFS.items():
        path = geometry / filename
        audited = (*theorems, "visit_settlement_preserves_and_tags") if namespace == "SettlementResource" else theorems
        check_lean_audits(path, namespace, {f"{namespace}.{theorem}" for theorem in audited}, "early resource")
        if hashlib.sha256(path.read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed early resource proof changed in {filename}")
    check_release_village_capture(release_gate)
    return proof
