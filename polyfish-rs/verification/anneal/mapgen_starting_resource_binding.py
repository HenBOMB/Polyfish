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
REVIEWED_STARTING_RESOURCE_SOURCE = "86517b90c0be97ecacb8e27a45a45e1e4747996c5898f9c52755ea878c572647"
REVIEWED_DRAW_SOURCE = "ad67841da498d63cff103a7c5e369b95d3cc9184394b745d5d4f8194b3cc9df1"
REVIEWED_GEOMETRY_PROOF = "a3e538c3de7b157f00e2063ac5c4952310fcedbd049dbe31940da7d6dc2aa5f3"
STARTING_RESOURCE_AUDITS = {
    "StartingResourceOrder.lean": (
        "StartingResources", ("remove_preserves_order",),
        "3aff183c6ee30fb8c78906a5ba4a120d56f5156ffb8431263b4d8a539509c197",
    ),
    "StartingResourceProof.lean": (
        "StartingResources", ("place_preserves_tagged",),
        "d5037efa70ee4b55162267e03978bcc19d18a097347aed9e3fa761822516c608",
    ),
    STARTING_RESOURCE_PROOF: (
        "StartingResources", ("collect_preserves_membership", "square_preserves_tagged_and_capital"),
        "aebfaac4c573cd0d31a493ffd9b7e441e9fc9eb324a8160d9e3c3b709234e50d",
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
        check_lean_audits(proof, namespace, {f"{namespace}.{theorem}" for theorem in theorems}, "starting resource")
        if hashlib.sha256(proof.read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed starting resource proof changed in {filename}")
    return geometry / STARTING_RESOURCE_PROOF
