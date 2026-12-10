import hashlib


PRIMARY_TRIM_ENTRY = "`trim_resources::trim_primary`"
PRIMARY_TRIM_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, "
    "`trim_resources::trim_primary` completes on a row-major tile slice of length `width²` for "
    "width 1 through 30 and an in-bounds capital index. The matching callback must successfully return "
    "a Boolean for each queried tag. The initial draw state must be valid. For every valid draw state "
    "and length from 1 through 900, the draw must succeed, return an index below that length, "
    "and leave a valid state. With these premises, the result preserves the tile slice length "
    "and the full contents of every tile outside the clipped radius-one square. If the callback "
    "returns true only at permitted positions, the full contents of every tile at the other "
    "positions are also preserved. The final draw state is valid. "
    "For a valid initial RNG state and a matching callback that succeeds for every optional tag, "
    "the seeded theorem uses the checked development `DotNetRandom::next_index`. Given a checked "
    "`BoardVillagePlacement.phaseResult` for the same width and status 2 at the capital index in "
    "that phase's input settlement slice, it preserves the full contents at the selected village indices "
    "as they stood on entry to this trim. The vector model assumes successful "
    "allocation. Separate proof obligations cover the generator's per-capital call sequence, its "
    "capital-marker correspondence and matching callback, and preservation on the final board."
)
PRIMARY_TRIM_PROOF = "PrimaryTrimPhase.lean"
REVIEWED_TRIM_SOURCE = "406b1a075a0fbab23aa9a3cc4a67da67bdfe5b13ef767470d6edc549ed5aea0a"
REVIEWED_DRAW_SOURCE = "ad67841da498d63cff103a7c5e369b95d3cc9184394b745d5d4f8194b3cc9df1"
REVIEWED_DEPENDENCIES = {
    "CapitalFairnessRng.lean": "9b680a9a639ea77d232e20874902524a599224aca0802f962ed8318d03c71572",
    "GeometryUniversal.lean": "626864eb07a7ea89f1553ea8c5621d0c3f3d34311561369726118e26e7be4e4d",
    "BoardVillagePlacementProof.lean": "ea83a963ae78422a18563bc44f14bf3fdc6ddbe3e9f9016214168c4ad1e85f6a",
}
PRIMARY_TRIM_AUDITS = {
    "PrimaryTrimProof.lean": (
        "PrimaryTrim", ("clear_preserves",),
        "877650158bb1af54506d12882f802fba806619d5352477454549379bb74569f0",
    ),
    "PrimaryTrimSquare.lean": (
        "PrimaryTrim", ("collect_sound", "trim_preserves"),
        "789d4cf291ef31e75bddb641e416bf5e1837b562102c7fa77d1d6ca0cb074d97",
    ),
    "CapitalResourceSquaresProof.lean": (
        "CapitalResourceSquares", ("excludes_selected_villages",),
        "073a8cc65147bc5833f1fb41ed377f8151a102f7f8d701133c77dc97fff77c8a",
    ),
    "OuterVillageRng.lean": (
        "OuterVillage", ("nextIndex_valid",),
        "bf8aa8522c108dfa295414e32705128f6fcdd36a43c3e426b2d4cb220b846479",
    ),
    PRIMARY_TRIM_PROOF: (
        "PrimaryTrim", ("trim_seeded_preserves_selected",),
        "225fb0b37e59341eb5691ff8c687fe888dec39305cccc674db555f82113dcfb8",
    ),
}
PRIMARY_TRIM_FIELD_AUDITS = {
    "PrimaryTrimProof.lean": ("clear_preserves_non_tag",),
    "PrimaryTrimSquare.lean": ("trim_preserves_non_tag",),
}


def check_primary_trim_binding(links, repo, gate, workflow, check_lean_audits, check_square_source):
    geometry = gate.parent
    src = repo / "polyfish-rs/src"
    source = src / "mapgen/trim_resources.rs"
    square_source = src / "functions.rs"
    rng_source = src / "dotnet_rng.rs"
    expected_links = [
        (PRIMARY_TRIM_ENTRY, source),
        ("`get_square_indices`", square_source),
        ("`DotNetRandom::next_index`", rng_source),
        ("`PolyfishGeometry.square_indices_correct`", geometry / "GeometryUniversal.lean"),
        ("`BoardVillagePlacement.phaseResult`", geometry / "BoardVillagePlacementProof.lean"),
        *((f"`{namespace}.{theorem}`", geometry / filename)
          for filename, (namespace, theorems, _) in PRIMARY_TRIM_AUDITS.items()
          for theorem in theorems),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The primary trim claim must link the captured collector, writer, square, draw and gate")
    production = source.read_bytes().partition(b"#[cfg(test)]")[0]
    if hashlib.sha256(production).hexdigest() != REVIEWED_TRIM_SOURCE:
        raise ValueError("The primary trim claim requires the reviewed production collector and writer")
    check_square_source(square_source)
    if hashlib.sha256(rng_source.read_bytes()).hexdigest() != REVIEWED_DRAW_SOURCE:
        raise ValueError("The primary trim claim requires the reviewed production draw source")
    for filename, reviewed in REVIEWED_DEPENDENCIES.items():
        if hashlib.sha256((geometry / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed primary trim proof dependency changed in {filename}")
    for filename, (namespace, theorems, reviewed) in PRIMARY_TRIM_AUDITS.items():
        proof = geometry / filename
        audits = {f"{namespace}.{theorem}" for theorem in (*theorems, *PRIMARY_TRIM_FIELD_AUDITS.get(filename, ()))}
        check_lean_audits(proof, namespace, audits, "primary trim")
        if hashlib.sha256(proof.read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed primary trim proof changed in {filename}")
    return geometry / PRIMARY_TRIM_PROOF
