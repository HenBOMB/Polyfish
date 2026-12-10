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
    "updated RNG. The conditional theorem takes the equality as an input for an arbitrary supplied visit. "
    "The separate bridge theorem establishes it for the concrete writer. "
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
BRIDGE_GATE = "Release concrete settlement resource Aeneas gate"
BRIDGE_THEOREMS = tuple(f"{BRIDGE_NAMESPACE}.{name}" for name in (
    "visit_settlement_exact", "visit_center_exact", "visit_all_exact", "visit_all_carry",
))
BRIDGE_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "a second capture of `settlement_resources::visit_all` includes the concrete `visit_center` and "
    "`resources::visit_settlement_with_roll`. The concrete chooser holds immutable tribe and primary-tag context "
    "and passes RNG and count as separate mutable arguments to `resource_chooser::choose`. The two-radius writer "
    "passes the RNG and count from radius one to radius two. Its captured result agrees with the historical "
    "`FnMut` reference model, including the tile slice, RNG and local count. The captured center visit starts "
    "with the preparation result on the current board and agrees with the reference center model in its "
    "returned board and RNG. These equalities include modeled failures. The captured outer loop equals the "
    "prior parameterized loop instantiated with this concrete visit. The center equality supplies the callback "
    "correspondence premise of the earlier carry theorem for this concrete instance. "
    "For width 1 through 30, the tile count must be `width²`, and the input tile and settlement status slices "
    "must each have that length. The initial resource RNG must be valid, and each present input tile tag must "
    "have UTF-8 byte length at most `usize::MAX`. Under these premises and successful allocation, the concrete "
    "loop completes and visits each strictly positive status index once in row-major order. It threads the "
    "current tile slice and RNG through those visits. It preserves the tile slice length, all non-tag fields "
    "and the full contents of each tile tagged on entry, leaves a valid RNG, and adds only tags from "
    "`{fruit, crop, spores, game, metal, fish}`. The gate recaptures a reset of the count between the two "
    "radii and requires the exact settlement theorem to reject it. "
    "The binding trusts the pinned compiler, Charon, Aeneas, and the renderer that retains the translated "
    "concrete visit, radius writers, chooser dispatch and outer loop and links their calls to the checked preparation, square "
    "geometry, collector and chooser models with shared board and RNG types. The vector and string models "
    "assume successful allocation of the center vector, site vectors and owned tags. The binding also trusts standard-library "
    "UTF-8 byte equality, view and copy semantics, including `alloc/src/str.rs` and `core/src/str/converts.rs`. "
    "The probability, cap, binary32 roll and same-attempt `next_float` models rely on the local LLBC float "
    "translation, checksum-pinned binary32 and binary64 models, and standard-library `f32::from_bits` semantics. "
    "The reviewed `generate_map` source binds the call arguments and the route through the explicit-state writer. "
    "Runtime reachability with the actual board, status slice and resource RNG, composition with starting-resource, "
    "fairness and trim work, later writes, and the returned `GameState` remain separate proof obligations."
)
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
    _check_settlement_resource_evidence(repo, gate, workflow, check_lean_audits)
    return proof


def check_settlement_resource_bridge_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    generator = repo / "polyfish-rs/src/mapgen.rs"
    mapgen = generator.with_suffix("")
    loop = mapgen / "settlement_resources.rs"
    writer = mapgen / "resources.rs"
    proof = geometry / BRIDGE_PROOF
    expected_links = [
        ("`settlement_resources::visit_all`", loop),
        ("Concrete `settlement_resources::visit_center`", loop),
        ("`resources::visit_settlement_with_roll`", writer),
        ("Reference `resources::visit_settlement`", writer),
        ("`resource_chooser::choose`", mapgen / "resource_chooser.rs"),
        ("Reviewed explicit-state dispatch", generator),
        ("Settlement resource source guard", repo / "polyfish-rs/verification/anneal/mapgen_resource_chooser_source.py"),
        ("Parameterized order and carry proofs", geometry / SETTLEMENT_RESOURCE_LOOP_PROOF),
        *((f"`{theorem}`", proof) for theorem in BRIDGE_THEOREMS),
        ("Concrete capture validator and renderer", geometry / "render_settlement_resource_bridge.py"),
        ("Pinned Lean and capture tools", repo / ".github/actions/setup-aeneas/action.yml"),
        (BRIDGE_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The concrete settlement resource claim must link its production and reference writers, "
                         "bridge proofs, renderer and release gate")
    _check_settlement_resource_evidence(repo, gate, workflow, check_lean_audits)
    return proof


def _check_settlement_resource_evidence(repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    generator = repo / "polyfish-rs/src/mapgen.rs"
    mapgen = generator.with_suffix("")
    setup = repo / ".github/actions/setup-aeneas/action.yml"
    check_choice_call_sites(generator)
    check_settlement_resource_bridge_source(generator, mapgen / "settlement_resources.rs", mapgen / "resources.rs")
    check_release_village_capture(gate)
    check_choice_workflow(workflow)
    check_chooser_artifact(workflow)
    if [lane for lane in WORKERS if RELEASE_VILLAGE_EVIDENCE in LANES[lane]] != ["release-rng"]:
        raise ValueError("The settlement resource loop claim requires current-attempt release-rng evidence")
    if hashlib.sha256(setup.read_bytes()).hexdigest() != REVIEWED_SETUP:
        raise ValueError("Reviewed settlement resource loop toolchain setup changed")
    check_lean_audits(geometry / SETTLEMENT_RESOURCE_LOOP_PROOF, NAMESPACE, set(THEOREMS), "settlement resource loop")
    check_lean_audits(geometry / BRIDGE_PROOF, BRIDGE_NAMESPACE, set(BRIDGE_THEOREMS), "settlement resource bridge")
    for filename, reviewed in REVIEWED_DEPENDENCIES.items():
        if hashlib.sha256((geometry / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed settlement resource loop dependency changed in {filename}")
