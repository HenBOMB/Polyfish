import hashlib

from mapgen_late_features_binding import check_late_feature_source_guards
from mapgen_late_features_source import check_late_feature_sources
from mapgen_resource_chooser_binding import REVIEWED_WIRING
from mapgen_settlement_resource_loop_binding import BRIDGE_PROOF, check_settlement_resource_evidence


POST_SETTLEMENT_GATE = "Release post-settlement continuation Aeneas gate"
POST_SETTLEMENT_PROOF = "PostSettlementProof.lean"
POST_SETTLEMENT_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "the captured `post_settlement::run` has exactly the result of the concrete settlement-resource visit, "
    "then fairness, then primary trimming, then a supplied late-feature dispatch. "
    "Each stage receives the tile slice and RNG returned by the preceding stage. "
    "The equality includes modeled failures and uses the same-attempt concrete settlement bridge and checked release "
    "`next_index`. The late-feature adapter is an opaque call represented by a supplied operation. "
    "When the supplied capital slice has at least two entries, fairness collects scores on its input tile slice, "
    "then computes one maximum and passes the score vector and maximum to the injection loop. "
    "If the captured scorer succeeds for every supplied center, the score vector's center indices equal the capital "
    "list in order, including duplicates. Given the first score from slot zero, the maximum loop returns one of the "
    "recorded scores and every recorded score is at most that value. "
    "At a supplied in-range score slot where the recorded score plus four equals the maximum under signed "
    "32-bit wrapping arithmetic, the injection step advances the slot with the same tile slice and RNG. "
    "The models assume successful vector and string allocation. The binding trusts the pinned compiler, Charon, "
    "Aeneas, the checked bridge's dependencies, the reviewed standard-library UTF-8 byte equality, view and copy "
    "models, and the renderer that compares reused generated declaration bodies and links the reviewed external calls. "
    "The release gate recaptures source changes that put trimming before fairness, admit equality at the injection "
    "threshold, and record the slot-zero capital for every score, and requires Lean to reject the corresponding proofs. "
    "The generator binding verifies the reviewed call and its arguments in source. Runtime reachability with valid "
    "inputs, per-tile scoring and score bounds, preservation through the combined phases, concrete late-feature "
    "callbacks, symmetry, and the returned `GameState` remain separate proof obligations."
)
NAMESPACE = "PostSettlementOrder"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in (
    "draw_is_next_index", "exact_order", "exact_order_concrete_visit", "fairness_snapshot_before_writes",
    "threshold_does_not_draw", "snapshot_each_capital", "maximum_of_scores",
))


def check_post_settlement_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    generator = repo / "polyfish-rs/src/mapgen.rs"
    mapgen = generator.with_suffix("")
    continuation = mapgen / "post_settlement.rs"
    source_check = repo / "polyfish-rs/verification/anneal/mapgen_late_features_source.py"
    enclosing_source_gate = geometry / "verify_structure_materialization_release.py"
    string_model = geometry / "ResourceWiringPrimitives.lean"
    proof = geometry / POST_SETTLEMENT_PROOF
    expected_links = [
        ("`post_settlement::run`", continuation),
        ("`settlement_resources::visit_all`", mapgen / "settlement_resources.rs"),
        ("`fairness::inject`", mapgen / "fairness.rs"),
        ("`trim_resources::trim_primary`", mapgen / "trim_resources.rs"),
        ("`DotNetRandom::next_index`", generator.with_name("dotnet_rng.rs")),
        ("Reviewed continuation call site", generator),
        ("Reviewed continuation dispatch", source_check),
        ("Whole-generator source check", enclosing_source_gate),
        ("`SettlementResourceBridge.visit_all_exact`", geometry / BRIDGE_PROOF),
        ("Reviewed UTF-8 byte models", string_model),
        *((f"`{theorem}`", proof) for theorem in THEOREMS),
        ("Continuation capture validator and renderer", geometry / "render_post_settlement.py"),
        ("Pinned Lean and capture tools", repo / ".github/actions/setup-aeneas/action.yml"),
        (POST_SETTLEMENT_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The continuation claim must link the production operations, concrete visit, audited proofs and release gate")
    check_late_feature_source_guards(source_check, enclosing_source_gate)
    if hashlib.sha256(string_model.read_bytes()).hexdigest() != REVIEWED_WIRING[string_model.relative_to(repo).as_posix()]:
        raise ValueError("Reviewed post-settlement string model changed")
    generator_source = generator.read_bytes()
    check_late_feature_sources(generator_source, (mapgen / "late_features.rs").read_bytes(), continuation.read_bytes())
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "post-settlement continuation")
    check_settlement_resource_evidence(repo, gate, workflow, check_lean_audits)
    return proof
