import hashlib
import re

from mapgen_release_village_binding import check_release_village_capture


SETTLEMENT_SCHEDULE_GATE = "Release settlement schedule Aeneas gate"
SETTLEMENT_SCHEDULE_PROOF = "EarlyResourceSchedule.lean"
SETTLEMENT_SCHEDULE_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "the captured `settlement_centers::collect` takes a count from 0 through 900 and a settlement status "
    "slice of that length. It returns each index with strictly positive status once, in row-major order. "
    "The collector takes no RNG. The release gate captures the collector with the placement and resource "
    "writers, audits the generator source call and visit-loop shape, and checks that the collector proof "
    "rejects a recaptured predicate that skips status 1. "
    "The Lean schedule theorem calls the captured collector on the settlement slice of a checked "
    "`BoardVillagePlacement.phaseResult` and passes the resulting list to `EarlyResourceCarry.run`. "
    "Its width must be 1 through 30, the tile count must be `width²`, and the placement input tile "
    "and settlement slices must have that length. It takes a valid initial resource RNG and supplied "
    "ordered lists of starting resource, fairness, and primary trim jobs. Each job center must be in bounds. "
    "Every fairness and trim center must have status 2 in the placement input settlement slice. "
    "Each fairness score must be at most `i32::MAX - 4`, and its maximum score must be below `i32::MAX`. "
    "Preparing the chooser must succeed and retain the incoming RNG for every current tile slice of that "
    "length, in-bounds center, and valid RNG state. For every chooser state with valid RNG, both inner flags, "
    "and every terrain, the chooser must successfully return an optional string tag and leave a valid RNG state. "
    "Starting resource and fairness tag callbacks must successfully return strings for the supplied states, "
    "and trim matchers must succeed for every optional tag. "
    "The Lean sequence completes, retains the tile slice length and a valid RNG state, and preserves "
    "the full placement output tile at each position whose settlement status changed from 0 to 1. "
    "The vector model assumes successful allocation. Separate proof obligations cover generator dispatch "
    "and its placement inputs and resource RNG, the correspondence of its job lists and capital markers, "
    "its chooser preparation and callbacks, later writes, and final board materialization and lookup."
)
PROOF_AUDITS = {
    "SettlementCentersProof.lean": (
        "SettlementCenters", "collect_exact", "6829c8500cb2f3e80eb16baf7a86adfdd84ecd1bd7fa9e9d6b060fea562ed716",
    ),
    SETTLEMENT_SCHEDULE_PROOF: (
        "EarlyResourceSchedule", "phase_carry", "12731822b8e22c8144204fac271feeaccb649e145bb1b02632333b5e95a0aada",
    ),
}
REVIEWED_COLLECTOR_PROOF = "e83996b4d0dccb764dad3573c88f8605c1aadd2ff9305e789e66f30711192e99"
REVIEWED_SOURCES = {
    "settlement_centers.rs": "06989953bbb1179fc7738b89dac00b610e0090bf812d004e1f172137b1bfd50d",
    "village_placement.rs": "20915c78c6887e29ae879fabb1bca4956af48c5caee6f52eb20a9ee4f992d364",
}


def check_settlement_schedule_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    generator = repo / "polyfish-rs/src/mapgen.rs"
    mapgen = generator.with_suffix("")
    collector_proof = geometry / "InitialCandidatesProof.lean"
    expected_links = [
        ("`settlement_centers::collect`", mapgen / "settlement_centers.rs"),
        ("`generate_map` settlement visit call site", generator),
        ("`village_placement::collect`", mapgen / "village_placement.rs"),
        ("`OuterVillage.collect_exact`", collector_proof),
        ("`BoardVillagePlacement.phaseResult`", geometry / "BoardVillagePlacementProof.lean"),
        ("`EarlyResourceCarry.phase_carry`", geometry / "EarlyResourceCarry.lean"),
        *((f"`{namespace}.{theorem}`", geometry / filename)
          for filename, (namespace, theorem, _) in PROOF_AUDITS.items()),
        (SETTLEMENT_SCHEDULE_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The settlement schedule claim must link its source, proofs and release gate")
    check_release_village_capture(gate)
    function = re.search(r"^fn generate_map\([^\n]*\{\n(.*?)^\}",
                         generator.read_text(encoding="utf-8"), re.M | re.S)
    call = ("let village_positions = settlement_centers::collect(tile_count, &village_map); "
            "for &v in &village_positions {")
    if function is None or " ".join(function[1].split()).count(call) != 1:
        raise ValueError("The settlement schedule claim requires the production collector and visit-loop call site")
    for filename, reviewed in REVIEWED_SOURCES.items():
        production = (mapgen / filename).read_bytes().partition(b"#[cfg(test)]")[0]
        if hashlib.sha256(production).hexdigest() != reviewed:
            raise ValueError(f"Reviewed settlement schedule source changed in {filename}")
    if hashlib.sha256(collector_proof.read_bytes()).hexdigest() != REVIEWED_COLLECTOR_PROOF:
        raise ValueError("Reviewed settlement schedule collector proof dependency changed")
    for filename, (namespace, theorem, reviewed) in PROOF_AUDITS.items():
        proof = geometry / filename
        check_lean_audits(proof, namespace, {f"{namespace}.{theorem}"}, "settlement schedule")
        if hashlib.sha256(proof.read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed settlement schedule proof changed in {filename}")
    return geometry / SETTLEMENT_SCHEDULE_PROOF
