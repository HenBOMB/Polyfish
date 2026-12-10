import hashlib

from mapgen_aeneas_completion import LANES, WORKERS
from mapgen_release_village_binding import RELEASE_VILLAGE_EVIDENCE, check_release_village_capture
from mapgen_resource_choice_binding import check_choice_call_sites, check_choice_workflow
from mapgen_resource_chooser_binding import check_chooser_artifact
from mapgen_resource_chooser_source import check_settlement_resource_bridge_source
from mapgen_resource_roll_binding import REVIEWED_SETUP


SETTLEMENT_RESOURCE_LOOP_GATE = "Release settlement resource loop Aeneas gate"
SETTLEMENT_RESOURCE_LOOP_PROOF = "SettlementResourceLoopProof.lean"
SETTLEMENT_RESOURCE_LOOP_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "the gate captures `settlement_resources::visit_all` and `settlement_resources::prepare_center`. "
    "For a square of width 1 through 30, a tile count of `width²`, and a supplied status slice of that length, "
    "the captured loop visits every index with a strictly positive status once in row-major order. "
    "Each visit receives the board and RNG returned by the previous visit. The order theorem assumes an "
    "initial invariant and a successful supplied visit preserving it for every state satisfying that invariant "
    "and every in-bounds positive-status center. With no positive statuses the loop returns the input board "
    "and RNG without a visit. The captured preparation takes an in-bounds center and a tile slice of length "
    "`width²`, reads affinity from the current center tile with a Luxidoor fallback, looks up the primary tag, "
    "and returns the exact primary-resource preparation count, at most 9. "
    "The order and conditional carry proofs use a slice in which the Rust `settlement_resources::visit_center` call "
    "is opaque. Its correspondence to the "
    "model of the borrowed mutable callback is an explicit premise. For every current board of length "
    "`width²` with representable tag byte lengths, every valid RNG state, and every in-bounds center, "
    "the supplied visit must equal the model that prepares the center and uses the historical `FnMut` reference "
    "to visit radii one and two with the checked chooser. This equality includes both the updated tile slice and the "
    "updated RNG. The conditional theorem takes the equality as an input. "
    "Under that premise and a supplied initial board of length `width²` with representable tags and valid RNG, "
    "the loop completes, preserves its tile slice length, all non-tag fields and the full contents of each tile "
    "tagged on entry, leaves valid RNG, and adds only tags from `{fruit, crop, spores, game, metal, fish}`. The modeled fold "
    "with the collected visit order equals the settlement-visit section of `EarlyResourceCarry` with this "
    "preparation and chooser. The gate recaptures a reversed-index visit loop and requires the order proof "
    "to reject it. "
    "The vector and string models assume successful allocation of the center vector, site vectors and owned "
    "tags. Preparation requires each present tile tag to have UTF-8 byte length at most `usize::MAX`. "
    "The modeled carry requires the same byte bound on the initial tile slice. The binding trusts the pinned "
    "compiler, Charon, Aeneas, and the renderer that links the captured collector and chooser preparation calls "
    "to their checked models and turns the opaque visit into a parameter. It trusts standard-library string "
    "byte equality, view and copy semantics, including `alloc/src/str.rs` and `core/src/str/converts.rs`. "
    "The checked probability, cap, binary32 roll and same-attempt `next_float` "
    "models rely on the local LLBC float translation, checksum-pinned binary32 and binary64 models, and "
    "standard-library `f32::from_bits` semantics. "
    "The `generate_map` binding checks the call and its arguments and the route to the explicit-state writer in source. "
    "Separate proof obligations cover "
    "whether the generator reaches the helper with its actual tile and status slices and resource RNG, "
    "composition with starting-resource, fairness and trim work, later writes, and the returned `GameState`."
)
NAMESPACE = "SettlementResourceLoop"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in (
    "visit_all_ordered", "visit_all_no_centers", "prepare_center_exact", "modeled_center_carry",
    "orderedVisits_earlyResource", "visit_all_modeled_carry",
))
BRIDGE_PROOF = "SettlementResourceBridgeProof.lean"
BRIDGE_NAMESPACE = "SettlementResourceBridge"
BRIDGE_AUDITS = {f"{BRIDGE_NAMESPACE}.{name}" for name in (
    "visit_settlement_exact", "visit_center_exact", "visit_all_exact", "visit_all_carry",
)}
REVIEWED_DEPENDENCIES = {
    SETTLEMENT_RESOURCE_LOOP_PROOF: "8b2f33635a2420cc9f06ab72287eabb30831595b54159930334000ebdf538df3",
    "render_settlement_resource_loop.py": "09a70b809da9695f3601eab6927e0d8c4a70d1aafe414c1da5bcd7946c4d2696",
    "InitialCandidatesProof.lean": "e83996b4d0dccb764dad3573c88f8605c1aadd2ff9305e789e66f30711192e99",
    "SettlementCentersProof.lean": "6829c8500cb2f3e80eb16baf7a86adfdd84ecd1bd7fa9e9d6b060fea562ed716",
    "ResourceVisitProof.lean": "110f169ec98c091ccc9f8b97959f2ef0ca2f4818bd4f28d67d1bda82eea27767",
    "SettlementResourceProof.lean": "85e7967e2ac81068a7971cdc8f7c3a4ec516098ea237957a4ce1bd0cd9ff6eb6",
    "EarlyResourceCarry.lean": "5fb2ce8f8240c1a36c303d3ebc0fc0841f826427d92e605c66c949aa27add1d9",
    BRIDGE_PROOF: "d0212d723a9e1b38da34db5df58990a62ad9437a92f8f2531bca4a9405c6c894",
    "render_settlement_resource_bridge.py": "3f79cbd8a5e0c6b9469bb28cd5785a009c5c7b5fac1e704a077010491c2d0e79",
}


def check_settlement_resource_loop_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    generator = repo / "polyfish-rs/src/mapgen.rs"
    mapgen = generator.with_suffix("")
    loop = mapgen / "settlement_resources.rs"
    proof = geometry / SETTLEMENT_RESOURCE_LOOP_PROOF
    setup = repo / ".github/actions/setup-aeneas/action.yml"
    expected_links = [
        ("`settlement_resources::visit_all`", loop),
        ("`settlement_resources::prepare_center`", loop),
        ("Opaque `settlement_resources::visit_center`", loop),
        ("`settlement_centers::collect`", mapgen / "settlement_centers.rs"),
        ("`resources::visit_settlement`", mapgen / "resources.rs"),
        ("Reviewed `generate_map` settlement resource call", generator),
        ("`SettlementCenters.collect_exact`", geometry / "SettlementCentersProof.lean"),
        ("`ResourceChooserWiring.prepare_exact`", geometry / "ResourceChooserWiringProof.lean"),
        ("`ResourceChooserWiring.choose_carry`", geometry / "ResourceChooserWiringProof.lean"),
        ("`SettlementResource.visit_settlement_preserves_and_tags`", geometry / "SettlementResourceProof.lean"),
        ("Early-resource visit model", geometry / "EarlyResourceCarry.lean"),
        *((f"`{theorem}`", proof) for theorem in THEOREMS),
        ("Settlement resource capture validator and renderer", geometry / "render_settlement_resource_loop.py"),
        ("Pinned Lean and capture tools", setup),
        (SETTLEMENT_RESOURCE_LOOP_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The settlement resource loop claim must link its source, opaque visit, proofs and release gate")
    check_choice_call_sites(generator)
    check_settlement_resource_bridge_source(generator, loop, mapgen / "resources.rs")
    check_release_village_capture(gate)
    check_choice_workflow(workflow)
    check_chooser_artifact(workflow)
    if [lane for lane in WORKERS if RELEASE_VILLAGE_EVIDENCE in LANES[lane]] != ["release-rng"]:
        raise ValueError("The settlement resource loop claim requires current-attempt release-rng evidence")
    if hashlib.sha256(setup.read_bytes()).hexdigest() != REVIEWED_SETUP:
        raise ValueError("Reviewed settlement resource loop toolchain setup changed")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "settlement resource loop")
    check_lean_audits(geometry / BRIDGE_PROOF, BRIDGE_NAMESPACE, BRIDGE_AUDITS, "settlement resource bridge")
    for filename, reviewed in REVIEWED_DEPENDENCIES.items():
        if hashlib.sha256((geometry / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed settlement resource loop dependency changed in {filename}")
    return proof
