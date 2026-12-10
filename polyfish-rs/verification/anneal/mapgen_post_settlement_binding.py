import hashlib

from mapgen_late_features_binding import check_late_feature_source_guards
from mapgen_late_features_source import check_late_feature_sources
from mapgen_release_capital_binding import helper_digest
from mapgen_resource_chooser_binding import REVIEWED_WIRING
from mapgen_settlement_resource_loop_binding import BRIDGE_PROOF, check_settlement_resource_evidence
from mapgen_structure_tag_binding import REVIEWED_LEAN_HELPER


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
    "inputs, the exact per-tile score formula, concrete late-feature callbacks, symmetry, and the "
    "returned `GameState` remain separate proof obligations."
)
NAMESPACE = "PostSettlementOrder"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in (
    "draw_is_next_index", "exact_order", "exact_order_concrete_visit", "fairness_snapshot_before_writes",
    "threshold_does_not_draw", "snapshot_each_capital", "maximum_of_scores",
))
PRESERVATION_GATE = "Release post-settlement preservation Aeneas gate"
PRESERVATION_PROOF = "PostSettlementCarry.lean"
PRESERVATION_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "the captured `post_settlement::run` prefix performs the concrete settlement-resource visit, "
    "fairness, and primary trimming in order, threading the board and RNG through each phase. The "
    "width must be 1 through 30 and the tile count must be `width²`. The continuation input tile slice, "
    "placement input tile slice, and placement output settlement slice must each have that length. "
    "A supplied `BoardVillagePlacement.phaseResult` relates the placement inputs and outputs for "
    "the same tile count, width, profile, land flags, and placement draw-validity predicate. The "
    "prefix uses that result's output settlement slice. The input resource RNG must be valid. "
    "At each slot whose settlement status changed from 0 to 1 in the placement result, the "
    "continuation input must contain the same complete tile as the placement output. Every supplied "
    "capital index must point to a status-2 entry in the supplied pre-placement settlement slice. "
    "Each present continuation input tag must have UTF-8 byte length at most `usize::MAX`. After the "
    "concrete visit and fairness succeed, every present tag must also meet that bound on the initial "
    "trim board and every board reached by successful trim loop iterations. "
    "Under these premises, the prefix completes with the same tile slice length and a valid RNG. "
    "Every slot whose status changed from 0 to 1 retains the complete tile from the placement output. "
    "For each supplied in-bounds capital, the captured radius-two score scan on a board of length "
    "`width²` with the tag-byte bound returns a score from 0 through 100. Fairness snapshots these "
    "scores before writing when its capital slice has at least two entries. "
    "The vector and string models assume successful allocation. The binding trusts the pinned compiler, "
    "Charon, Aeneas, and the same-attempt concrete settlement bridge. It trusts the renderer that compares "
    "reused generated declaration bodies and links the reviewed external calls. "
    "The bridge relies on the reviewed standard-library UTF-8 byte equality, view and copy models, "
    "including `alloc/src/str.rs` and `core/src/str/converts.rs`. The binding also relies on signed-index "
    "and RNG models, local LLBC float translations, checksum-pinned binary32 and binary64 models, and "
    "standard-library `f32::from_bits` semantics. Fresh Rust recaptures that record the slot-zero capital "
    "for every score or clear tile zero after a per-capital trim call must fail the corresponding proof. "
    "The generator binding checks the reviewed `generate_map` call, its arguments, and the enclosing "
    "source text. Runtime reachability, actual generator capital and placement inputs, and carry from "
    "earlier phases remain open. The opaque late dispatch follows the proved prefix. Its concrete "
    "callbacks, symmetry, materialization, and the returned `GameState`, including real `IndexMap` "
    "lookup, remain separate proof obligations."
)
PRESERVATION_AUDITS = {
    "PostSettlementFrames": ("slot_increments", "valid_draw", "fairness_loop_carries"),
    "PostSettlementScores": ("score_capital_bounds", "snapshot_scores_bounded"),
    "PostSettlementTrim": ("succeeds", "trim_all_carries"),
    "PostSettlementCarry": ("apply_fairness_carries", "fairness_then_trim_carries", "concrete_visits_fairness_and_trim",
                            "captured_run_through_trim", "newly_marked_villages_through_trim"),
}
REVIEWED_PRESERVATION = {
    PRESERVATION_PROOF: "c2304302ae54a8a01a117aa2f115123a41ad142151329629a7eebb29a93ef8a8",
    "PostSettlementFrames.lean": "80d43e2d6157f6dca4806ef74e2ce259e27da3f870cd96c5839dfa5c8ee0559c",
    "PostSettlementScores.lean": "79d94fe9da9a8020f9f64f51bc6ea228f3555128ae2743f705033e6649f45c72",
    "PostSettlementTrim.lean": "a2d7a7e6a304871789d6ea81e813df39ad84f0efd46d37f7525856725b6f3da5",
    "CapitalFairnessRng.lean": "9b680a9a639ea77d232e20874902524a599224aca0802f962ed8318d03c71572",
    "CapitalFairnessProof.lean": "54fb65f15a83527f15b4f3998986292fb06c6f8d0d7140c43ff502575ea1ddc8",
    "PrimaryTrimSquare.lean": "789d4cf291ef31e75bddb641e416bf5e1837b562102c7fa77d1d6ca0cb074d97",
    "PrimaryTrimProof.lean": "877650158bb1af54506d12882f802fba806619d5352477454549379bb74569f0",
    "GenTileFrame.lean": "dd82a486b110fc843282831ee910734e0753f29dacab3cad592d1f808363f86e",
    "BoardVillagePlacementProof.lean": "ea83a963ae78422a18563bc44f14bf3fdc6ddbe3e9f9016214168c4ad1e85f6a",
    "GeometryUniversal.lean": "626864eb07a7ea89f1553ea8c5621d0c3f3d34311561369726118e26e7be4e4d",
    "VillagePruningProof.lean": "89bcda82bec4120f8196c0874c07f370eac2a6b339804f00455396a159774c97",
    "OuterVillageRng.lean": "bf8aa8522c108dfa295414e32705128f6fcdd36a43c3e426b2d4cb220b846479",
}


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
    check_post_settlement_evidence(repo, gate, workflow, check_lean_audits)
    return proof


def check_post_settlement_preservation_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    generator = repo / "polyfish-rs/src/mapgen.rs"
    proof = geometry / PRESERVATION_PROOF
    expected_links = [
        ("`post_settlement::run`", generator.with_suffix("") / "post_settlement.rs"),
        ("Reviewed continuation call site", generator),
        ("Reviewed continuation dispatch", repo / "polyfish-rs/verification/anneal/mapgen_late_features_source.py"),
        ("Whole-generator source check", geometry / "verify_structure_materialization_release.py"),
        ("`BoardVillagePlacement.phaseResult`", geometry / "BoardVillagePlacementProof.lean"),
        ("`SettlementResourceBridge.visit_all_carry`", geometry / BRIDGE_PROOF),
        ("`PostSettlementScores.score_capital_bounds`", geometry / "PostSettlementScores.lean"),
        ("`PostSettlementScores.snapshot_scores_bounded`", geometry / "PostSettlementScores.lean"),
        ("`PostSettlementFrames.fairness_loop_carries`", geometry / "PostSettlementFrames.lean"),
        ("`PostSettlementTrim.trim_all_carries`", geometry / "PostSettlementTrim.lean"),
        ("`PostSettlementCarry.captured_run_through_trim`", proof),
        ("`PostSettlementCarry.newly_marked_villages_through_trim`", proof),
        ("Reviewed UTF-8 byte models", geometry / "ResourceWiringPrimitives.lean"),
        ("Continuation capture validator and renderer", geometry / "render_post_settlement.py"),
        ("Pinned Lean and capture tools", repo / ".github/actions/setup-aeneas/action.yml"),
        (PRESERVATION_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The post-settlement preservation claim must link the placement premise, concrete prefix, proofs and release gate")
    check_post_settlement_evidence(repo, gate, workflow, check_lean_audits)
    for namespace, names in PRESERVATION_AUDITS.items():
        check_lean_audits(geometry / f"{namespace}.lean", namespace,
                          {f"{namespace}.{name}" for name in names}, "post-settlement preservation")
    for filename, reviewed in REVIEWED_PRESERVATION.items():
        if hashlib.sha256((geometry / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed post-settlement preservation proof dependency changed in {filename}")
    if helper_digest(geometry / "verify_village_placement.py", {"compile_proof"}) != REVIEWED_LEAN_HELPER:
        raise ValueError("Reviewed post-settlement preservation Lean proof helper changed")
    return proof


def check_post_settlement_evidence(repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    generator = repo / "polyfish-rs/src/mapgen.rs"
    mapgen = generator.with_suffix("")
    continuation = mapgen / "post_settlement.rs"
    source_check = repo / "polyfish-rs/verification/anneal/mapgen_late_features_source.py"
    enclosing_source_gate = geometry / "verify_structure_materialization_release.py"
    string_model = geometry / "ResourceWiringPrimitives.lean"
    check_late_feature_source_guards(source_check, enclosing_source_gate)
    if hashlib.sha256(string_model.read_bytes()).hexdigest() != REVIEWED_WIRING[string_model.relative_to(repo).as_posix()]:
        raise ValueError("Reviewed post-settlement string model changed")
    generator_source = generator.read_bytes()
    check_late_feature_sources(generator_source, (mapgen / "late_features.rs").read_bytes(), continuation.read_bytes())
    check_lean_audits(geometry / POST_SETTLEMENT_PROOF, NAMESPACE, set(THEOREMS), "post-settlement continuation")
    check_settlement_resource_evidence(repo, gate, workflow, check_lean_audits)
