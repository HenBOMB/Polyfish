import hashlib


EARLY_RESOURCE_ENTRY = "`EarlyResourceCarry.run`"
EARLY_RESOURCE_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, "
    "`EarlyResourceCarry.run` is a Lean sequence that runs supplied ordered lists of starting resource, "
    "settlement visit, fairness, and primary trim jobs in that order. The width must be 1 through 30, "
    "and the placement input tile and settlement slices must each have length `width²`. The sequence "
    "starts with the output tiles of a checked `BoardVillagePlacement.phaseResult` at that width and "
    "tile count. The supplied visit centers must equal the row-major list of positions with positive "
    "status in that placement output. Each captured settlement visit runs radius one followed by radius "
    "two and passes the updated chooser state from the first visit to the second. Preparing the chooser "
    "must succeed and retain the incoming RNG "
    "for every current tile slice of that length, in-bounds center, and valid RNG state. For every valid "
    "chooser state, both inner flags and every terrain, the chooser must successfully return an optional "
    "string tag and leave a valid RNG state. The initial resource RNG must be valid. The sequence uses "
    "the checked development `next_index` for the supplied starting resource, fairness, and trim jobs. "
    "Each job center must be in bounds. Every fairness and trim center must have status 2 in the placement "
    "input settlement slice. Each fairness score must be at most `i32::MAX - 4`, and its maximum score "
    "must be below `i32::MAX`. The starting resource and fairness tag callbacks must successfully return "
    "strings for the supplied states, and each trim matcher must succeed for every optional tag. "
    "The sequence completes in the Lean model, whose vector operations assume successful allocation. "
    "It retains the tile slice length and a valid RNG state, and preserves the "
    "full placement output tile at each position whose settlement status changed from 0 to 1. "
    "Separate proof obligations cover the generator's actual dispatch, jobs and callback implementations, "
    "and this composition under the Cargo release configuration."
)
EARLY_RESOURCE_PROOF = "EarlyResourceCarry.lean"
REVIEWED_WRITERS = {
    "starting_resources.rs": "86517b90c0be97ecacb8e27a45a45e1e4747996c5898f9c52755ea878c572647",
    "resources.rs": "66ed23e8cfe25ef81eea161057d4de4081bd0b05ef4c47d8384ef3be4c8808c1",
    "fairness.rs": "8fa55fe6814fd5eea6667890f1996e29a28be4cb497b3e298770f7ccf5a2b72e",
    "trim_resources.rs": "405a3ff37d3a2898f714d246cca5d4e632d0034679682f000185932d12ac73b5",
}
REVIEWED_DRAW_SOURCE = "ad67841da498d63cff103a7c5e369b95d3cc9184394b745d5d4f8194b3cc9df1"
REVIEWED_DEPENDENCIES = {
    "ResourceVisitProof.lean": "2d8459193e6828b9f6c1b51e0635445a08bdd0859d0e7240e3512af870ca7e2c",
    "StartingResourceRng.lean": "d6fd95f32182fe472ff3991a8aaacba836cf83d412187551f37475c0dfae1cf5",
    "CapitalFairnessRng.lean": "0bfeeaabe5abef2e1d3a50acb974a910b488e7c77ee72b2a5682fb149c8a4f9f",
    "PrimaryTrimSquare.lean": "4b88b36159e3eb97e8d150af7cf5965d447543237e9f66a16aca6709b4cbafe4",
    "OuterVillageRng.lean": "bf8aa8522c108dfa295414e32705128f6fcdd36a43c3e426b2d4cb220b846479",
    "BoardVillagePlacementProof.lean": "ea83a963ae78422a18563bc44f14bf3fdc6ddbe3e9f9016214168c4ad1e85f6a",
    "GeometryUniversal.lean": "a3e538c3de7b157f00e2063ac5c4952310fcedbd049dbe31940da7d6dc2aa5f3",
}
AUDITED_PROOFS = {
    "SettlementResourceProof.lean": (
        "SettlementResource", ("visit_settlement_exact", "visit_settlement_preserves"),
        "dbfc01ce38290ab992c4028597eb6d2408385197d02260cd9e87d6325810b7de",
    ),
    EARLY_RESOURCE_PROOF: (
        "EarlyResourceCarry", ("phase_carry",),
        "e35f87eb88868045b00be7615f1b6046e06a9b25ce5024c4fa47e3e5ef362f2e",
    ),
}


def check_early_resource_binding(links, repo, gate, workflow, check_lean_audits, check_square_source):
    geometry = gate.parent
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
        ("`BoardVillagePlacement.phaseResult`", geometry / "BoardVillagePlacementProof.lean"),
        ("`StartingResources.radius_one_seeded`", geometry / "StartingResourceRng.lean"),
        ("`CapitalFairness.inject_seeded`", geometry / "CapitalFairnessRng.lean"),
        ("`PrimaryTrim.trim_preserves`", geometry / "PrimaryTrimSquare.lean"),
        *((f"`{namespace}.{theorem}`", geometry / filename)
          for filename, (namespace, theorems, _) in AUDITED_PROOFS.items() for theorem in theorems),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The early resource claim must link its captured writers, sequence, proofs and gate")
    for filename, reviewed in REVIEWED_WRITERS.items():
        production = (mapgen / filename).read_bytes().partition(b"#[cfg(test)]")[0]
        if hashlib.sha256(production).hexdigest() != reviewed:
            raise ValueError(f"Reviewed early resource production source changed in {filename}")
    check_square_source(square_source)
    if hashlib.sha256(rng_source.read_bytes()).hexdigest() != REVIEWED_DRAW_SOURCE:
        raise ValueError("The early resource claim requires the reviewed production draw source")
    for filename, reviewed in REVIEWED_DEPENDENCIES.items():
        if hashlib.sha256((geometry / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed early resource proof dependency changed in {filename}")
    for filename, (namespace, theorems, reviewed) in AUDITED_PROOFS.items():
        path = geometry / filename
        check_lean_audits(path, namespace, {f"{namespace}.{theorem}" for theorem in theorems}, "early resource")
        if hashlib.sha256(path.read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed early resource proof changed in {filename}")
    return proof
