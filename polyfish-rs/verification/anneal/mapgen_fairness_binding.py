import hashlib


FAIRNESS_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, "
    "`fairness::inject` completes on a row-major tile slice of length `width²` "
    "for width 1 through 30 and an in-bounds center index. The input score must be at most "
    "`i32::MAX - 4`, and the maximum score must be below `i32::MAX`. The tag callback must "
    "successfully return a string for the supplied state. The initial draw state must be valid. "
    "For every valid draw state and length from 1 through 900, the draw must succeed, return an "
    "index below that length, and leave a valid state. With these premises, the result preserves "
    "the tile slice length and every tile outside the center's radius-two square, and leaves a valid "
    "draw state. Given a valid input RNG state, the seeded theorem satisfies the draw premises using "
    "the checked development `next_index` model. Given a result satisfying `BoardVillagePlacement.phaseResult` "
    "for the same width and status 2 at the center index in that phase's input settlement slice, the helper "
    "preserves the contents of its selected village indices as they stood on entry to fairness. "
    "Separate proof obligations cover generator execution, its score computations and capital-marker "
    "correspondence, prior changes at selected indices, and later board phases."
)
FAIRNESS_PROOF = "CapitalFairnessProof.lean"
REVIEWED_FAIRNESS_SOURCE = "8fa55fe6814fd5eea6667890f1996e29a28be4cb497b3e298770f7ccf5a2b72e"
FAIRNESS_AUDITS = {
    FAIRNESS_PROOF: (
        "CapitalFairness", "inject_preserves_outside",
        "910334db7e1a50c11712d5d3dc23c6d74799a41216be9f0e87ed4e3de6f1658c",
    ),
    "OuterVillageRng.lean": (
        "OuterVillage", "nextIndex_valid",
        "bf8aa8522c108dfa295414e32705128f6fcdd36a43c3e426b2d4cb220b846479",
    ),
    "CapitalFairnessRng.lean": (
        "CapitalFairness", "inject_seeded",
        "0bfeeaabe5abef2e1d3a50acb974a910b488e7c77ee72b2a5682fb149c8a4f9f",
    ),
    "CapitalFairnessPhase.lean": (
        "CapitalFairness", "preserves_selected_villages",
        "a5303d261c8d10ed978b82c11f68390c3c839ea8fdc8458a0bbd6b16a7cced93",
    ),
}


def check_fairness_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    src = repo / "polyfish-rs/src"
    source = src / "mapgen/fairness.rs"
    expected_links = [
        ("`fairness::inject`", source),
        ("`DotNetRandom::next_index`", src / "dotnet_rng.rs"),
        *((f"`{namespace}.{theorem}`", geometry / filename)
          for filename, (namespace, theorem, _) in FAIRNESS_AUDITS.items()),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The fairness claim must link the captured writer, draw callback, proofs and gate")
    production = source.read_bytes().partition(b"#[cfg(test)]")[0]
    if hashlib.sha256(production).hexdigest() != REVIEWED_FAIRNESS_SOURCE:
        raise ValueError("The fairness claim requires the reviewed production shuffle and writer")
    for filename, (namespace, theorem, reviewed) in FAIRNESS_AUDITS.items():
        proof = geometry / filename
        audits = {f"{namespace}.{theorem}"}
        if filename == FAIRNESS_PROOF:
            audits.add("CapitalFairness.inject_preserves_non_tag")
        check_lean_audits(proof, namespace, audits, "fairness")
        if hashlib.sha256(proof.read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed fairness proof changed in {filename}")
    return geometry / FAIRNESS_PROOF
