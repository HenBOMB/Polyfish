import hashlib


STARTING_RESOURCE_ENTRY = "`starting_resources::place_drylands_from_square`"
STARTING_RESOURCE_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, "
    "`starting_resources::place_drylands_from_square` completes for a supplied list of at most "
    "900 in-bounds indices, a nonnegative capital index, any signed 32-bit required count, "
    "and any target terrain. The tag callback must successfully return a string for the supplied state. "
    "The initial draw state must be valid. For every valid draw state and length from 1 through 900, "
    "the draw must succeed, return an index below that length, and leave a valid state. "
    "The result preserves the tile slice length and the full contents of the capital tile if present, "
    "every tile tagged on entry, and every tile outside the supplied list. The final draw state is valid. "
    "The seeded theorem sequences the captured `get_square_indices` at radius one with this helper "
    "and uses the checked development `DotNetRandom::next_index`. For a row-major tile slice of length "
    "`width²`, width 1 through 30, and an in-bounds capital, it preserves the same tiles relative to the "
    "clipped radius-one square, given a valid input RNG state and a successful tag callback. "
    "The vector model assumes successful allocation. Separate proof obligations cover "
    "generator execution, its resource count and callback arguments, the presence of earlier village "
    "tags on entry, and preservation on the final board."
)
STARTING_RESOURCE_PROOF = "StartingResourceSquareProof.lean"
REVIEWED_STARTING_RESOURCE_SOURCE = "3ccb85c770aec0cafc5ece7efd29ca51a24c3f2ede75678719c570627c8bfe51"
REVIEWED_DRAW_SOURCE = "ad67841da498d63cff103a7c5e369b95d3cc9184394b745d5d4f8194b3cc9df1"
REVIEWED_GEOMETRY_PROOF = "626864eb07a7ea89f1553ea8c5621d0c3f3d34311561369726118e26e7be4e4d"
STARTING_RESOURCE_AUDITS = {
    "StartingResourceOrder.lean": (
        "StartingResources", ("remove_preserves_order",),
        "5f889428002498a007f08a879aeebf704d840857298f255c02acc637094165e8",
    ),
    "StartingResourceProof.lean": (
        "StartingResources", ("place_preserves_tagged",),
        "ae040d16b672fe60abf5924c76446efa8eaad3c2e516859468d087944abd9b9c",
    ),
    STARTING_RESOURCE_PROOF: (
        "StartingResources", ("collect_preserves_membership", "square_preserves_tagged_and_capital"),
        "3d6b25f312c13d62a2b914c665d48c3abbb112a3255e4cc19d7b363cfe51f13e",
    ),
    "OuterVillageRng.lean": (
        "OuterVillage", ("nextIndex_valid",),
        "bf8aa8522c108dfa295414e32705128f6fcdd36a43c3e426b2d4cb220b846479",
    ),
    "StartingResourceRng.lean": (
        "StartingResources", ("radius_one_seeded",),
        "d6fd95f32182fe472ff3991a8aaacba836cf83d412187551f37475c0dfae1cf5",
    ),
}
STARTING_RESOURCE_KEY_AUDITS = {
    "StartingResourceProof.lean": {"StartingResources.place_preserves_keys_and_tagged"},
    STARTING_RESOURCE_PROOF: {"StartingResources.square_preserves_keys_tagged_and_capital"},
}


def check_starting_resource_binding(links, repo, gate, workflow, check_lean_audits, check_square_source):
    geometry = gate.parent
    src = repo / "polyfish-rs/src"
    source = src / "mapgen/starting_resources.rs"
    square_source = src / "functions.rs"
    rng_source = src / "dotnet_rng.rs"
    geometry_proof = geometry / "GeometryUniversal.lean"
    expected_links = [
        (STARTING_RESOURCE_ENTRY, source),
        ("`get_square_indices`", square_source),
        ("`DotNetRandom::next_index`", rng_source),
        ("`PolyfishGeometry.square_indices_correct`", geometry_proof),
        *((f"`{namespace}.{theorem}`", geometry / filename)
          for filename, (namespace, theorems, _) in STARTING_RESOURCE_AUDITS.items()
          for theorem in theorems),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The starting resource claim must link the captured collector, writer, square, draw and gate")
    production = source.read_bytes().partition(b"#[cfg(test)]")[0]
    if hashlib.sha256(production).hexdigest() != REVIEWED_STARTING_RESOURCE_SOURCE:
        raise ValueError("The starting resource claim requires the reviewed production collector and writer")
    check_square_source(square_source)
    if hashlib.sha256(rng_source.read_bytes()).hexdigest() != REVIEWED_DRAW_SOURCE:
        raise ValueError("The starting resource claim requires the reviewed production draw source")
    if hashlib.sha256(geometry_proof.read_bytes()).hexdigest() != REVIEWED_GEOMETRY_PROOF:
        raise ValueError("Reviewed starting resource geometry proof changed")
    for filename, (namespace, theorems, reviewed) in STARTING_RESOURCE_AUDITS.items():
        proof = geometry / filename
        expected_audits = {f"{namespace}.{theorem}" for theorem in theorems}
        expected_audits |= STARTING_RESOURCE_KEY_AUDITS.get(filename, set())
        check_lean_audits(proof, namespace, expected_audits, "starting resource")
        if hashlib.sha256(proof.read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed starting resource proof changed in {filename}")
    return geometry / STARTING_RESOURCE_PROOF
