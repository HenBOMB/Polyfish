import hashlib

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_release_capital_binding import SHARED_HELPERS, helper_digest
from mapgen_release_village_binding import (
    REVIEWED_CAPTURE_HELPERS, REVIEWED_COMPLETION_HELPERS, REVIEWED_GATE as REVIEWED_CAPTURE,
)
from mapgen_start_board_binding import start_board_dispatch_is_bound, start_board_sources


CAPITAL_WRITES_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, `capital_writes::stamp_capitals` "
    "terminates for supplied nonnegative positions within both the tile and land-flag "
    "slices. The tribe slice must have at least one entry per supplied position, "
    "and the tag callback must successfully return `\"capital\"`. In input order, "
    "the helper sets each supplied tile's terrain to Field, applies the capital tag, "
    "sets both tribe affinities from the corresponding tribe entry, and sets its "
    "land flag to true. It preserves tile indices, slice lengths, and all entries "
    "outside the supplied positions. If a position repeats, its last corresponding "
    "tribe entry determines both affinities. "
    "Given nonnegative positions within the settlement slice, `capital_writes::mark_capitals` "
    "terminates, keeps its length, writes status 2 at those positions, and preserves "
    "other entries. From a zero-filled settlement slice the result is 2 exactly at "
    "the supplied positions and zero elsewhere. The generator link checks the call "
    "and callback shapes in the source. Capital selection, whether the generator "
    "executes the calls with these inputs, and later board phases are separate proof "
    "obligations. The binding trusts the pinned compiler, Charon, Aeneas, and its "
    "slice and integer models."
)
CAPITAL_WRITES_INVOCATION = (
    'python3 "$gate/verify_capital_writes_release.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-capital-writes-release-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
)
NAMESPACE = "CapitalWritesProof"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in (
    "stamp_capitals_exact", "mark_capitals_exact", "markers_from_empty", "flag_at",
))
EVIDENCE = "aeneas-capital-writes-release-evidence"
REVIEWED_GATE = "d28a0ec194e87b0280b467b2e6f797c8f25afe9d3888267ef40902c594ed24ea"
REVIEWED_PROOF = "0d87cd4523339e5db0bda90dc0dca72a846920b224e8213e22365776c405f7b4"
REVIEWED_SOURCE = "edb0f8e6adab23c84dc13eddbfadd13cda2c2e4fda0b975f42afe7dbc26f4884"


def check_capital_writes_binding(links, repo, gate, workflow, check_lean_audits):
    source = repo / "polyfish-rs/src/mapgen/capital_writes.rs"
    generator = source.parent.with_suffix(".rs")
    geometry = gate.parent
    proof = geometry / "CapitalWritesProof.lean"
    expected_links = [
        ("`capital_writes::stamp_capitals`", source),
        ("`capital_writes::mark_capitals`", source),
        ("`generate_map` write sites", generator),
        *((f"`{name}`", proof) for name in THEOREMS),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The capital writes claim must link the production entries, theorem proofs and release gate")
    generator_body, prefix_body = start_board_sources(generator)
    tag = '&mut |low, high| rng.next_range(low, high), &|| "capital".to_string(), );'
    stamp = 'capital_writes::stamp_capitals(&capital_cells, tribes, &mut map, &mut is_land, capital_tag);'
    markers = (
        "let mut village_map = board_init::empty_settlements(tile_count); "
        "capital_writes::mark_capitals(&capital_cells, &mut village_map);"
    )
    if (not start_board_dispatch_is_bound(generator_body)
            or generator_body.count(tag) != 1 or prefix_body.count(stamp) != 1 or prefix_body.count(markers) != 1):
        raise ValueError("The capital writes claim requires the production write call sites and tag callback")
    if hashlib.sha256(source.read_bytes()).hexdigest() != REVIEWED_SOURCE:
        raise ValueError("Reviewed production capital write source changed")
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE:
        raise ValueError("Reviewed release capital write capture, proof or mutation binding changed")
    if (
        hashlib.sha256((geometry / "verify_village_release.py").read_bytes()).hexdigest() != REVIEWED_CAPTURE
        or helper_digest(geometry / "verify.py", SHARED_HELPERS | {"compile_model"}) != REVIEWED_CAPTURE_HELPERS
    ):
        raise ValueError("Reviewed capital write capture or proof helper changed")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "capital writes")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_PROOF:
        raise ValueError("Reviewed capital write contract changed")
    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["release"].count(EVIDENCE) != 1
        or EVIDENCE in LANES["development"]
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The capital writes claim requires current-attempt release completion evidence")
