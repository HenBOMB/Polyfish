import hashlib


STARFISH_ENTRY = "`starfish::place`"
STARFISH_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, `starfish::place` "
    "completes on a tile slice of length `tile_count` for any signed 32-bit requested starfish count "
    "under the following premises. The initial draw state must be valid. A draw at `tile_count` "
    "must succeed from every valid draw state, return an index in `[0, tile_count)`, and leave a valid state. "
    "The proximity callback must successfully return a Boolean for every tile slice of the same length "
    "and every index in that range. The tag callback must successfully return a string for the supplied state. "
    "The result preserves the tile slice length, all non-tag fields of every tile, and the full contents "
    "of every tile tagged on entry. The final draw state is valid. For a positive `tile_count` and a valid "
    "input RNG state, the seeded theorem satisfies the draw premise with the checked development "
    "`DotNetRandom::next_range(0, tile_count)`. This covers one captured pass. Separate proof obligations "
    "cover generator dispatch, the supplied count and callback behavior, and preservation on the final board."
)
STARFISH_PROOF = "StarfishProof.lean"
REVIEWED_STARFISH_SOURCE = "c66aa54ca2e8731c092df55ede670738c12dd095973b755113d7ee6d75d1d2dc"
REVIEWED_DRAW_SOURCE = "ad67841da498d63cff103a7c5e369b95d3cc9184394b745d5d4f8194b3cc9df1"
STARFISH_AUDITS = {
    STARFISH_PROOF: (
        ("try_place_preserves_tagged", "place_preserves_tagged"),
        "79949c21a9f93f65f4438274dabf4bf6008eab7fd8a069e466b8b1c203182b0b",
    ),
    "StarfishRng.lean": (
        ("place_seeded_preserves_tagged",),
        "0eccd48f60a4a050acef00e074ed027a1fa81d8787b11bc8d439a8f04c2bd213",
    ),
}


def check_starfish_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    src = repo / "polyfish-rs/src"
    source = src / "mapgen/starfish.rs"
    rng_source = src / "dotnet_rng.rs"
    expected_links = [
        (STARFISH_ENTRY, source),
        ("`DotNetRandom::next_range`", rng_source),
        *((f"`Starfish.{theorem}`", geometry / filename)
          for filename, (theorems, _) in STARFISH_AUDITS.items()
          for theorem in theorems),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The starfish claim must link the captured writer, draw, proofs and gate")
    production = source.read_bytes().partition(b"#[cfg(test)]")[0]
    if hashlib.sha256(production).hexdigest() != REVIEWED_STARFISH_SOURCE:
        raise ValueError("The starfish claim requires the reviewed production writer")
    if hashlib.sha256(rng_source.read_bytes()).hexdigest() != REVIEWED_DRAW_SOURCE:
        raise ValueError("The starfish claim requires the reviewed production draw source")
    for filename, (theorems, reviewed) in STARFISH_AUDITS.items():
        proof = geometry / filename
        check_lean_audits(proof, "Starfish", {f"Starfish.{theorem}" for theorem in theorems}, "starfish")
        if hashlib.sha256(proof.read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed starfish proof changed in {filename}")
    return geometry / STARFISH_PROOF
