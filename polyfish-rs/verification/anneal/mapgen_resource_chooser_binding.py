import hashlib
import re

from mapgen_release_village_binding import RELEASE_VILLAGE_EVIDENCE, check_release_village_capture
from mapgen_resource_choice_binding import check_choice_call_sites, check_choice_workflow
from mapgen_resource_roll_binding import REVIEWED_SETUP


RESOURCE_CHOOSER_GATE = "Release resource chooser wiring Aeneas gate"
RESOURCE_CHOOSER_PROOF = "ResourceChooserWiringProof.lean"
RESOURCE_CHOOSER_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "the gate captures the production `resource_chooser::prepare` and `resource_chooser::choose` helpers. "
    "For a square of width 1 through 30, an in-bounds center, and a tile slice of length width squared, "
    "preparation returns zero for an empty primary tag. Otherwise it counts exactly the present tags with "
    "the same UTF-8 bytes as the supplied primary tag in the radius-one square. Preparation requires each "
    "present tile tag to have byte length at most `usize::MAX` and assumes successful site-vector allocation. "
    "Its result is at most 9. "
    "The chooser's Field branch uses fruit and either spores for Cymanti or crop for every other tribe. "
    "Forest uses game, Mountain uses metal, and Water uses fish. The fruit, farm, game, and fish count flags "
    "are true exactly when the inner flag is true and the corresponding tag bytes equal the supplied primary tag. "
    "The release gate recaptures a mutation that uses the inner flag alone for fruit and requires the exact plan "
    "theorem to reject it. "
    "The capture passes the typed thresholds, tags, count, and flags to the roll models, using the cap wrapper "
    "for Field, Forest, and Water. Field, Forest, Mountain, and Water each use one modeled `next_float` call. "
    "Mountain uses its uncapped threshold and retains the supplied count. The other terrains return no tag "
    "with unchanged RNG and count. Starting with valid RNG, the chooser "
    "completes, leaves valid RNG, and returns a count at most `max(3, count)`. Any returned owned tag belongs "
    "to `{fruit, crop, spores, game, metal, fish}`. The preparation followed by one chooser call gives the same "
    "tag and RNG guarantees with a count at most 9 under the preparation and chooser premises. "
    "The binding trusts the pinned compiler, Charon, Aeneas and the local model wiring. The gate checks the "
    "pinned sysroot sources for byte equality, emptiness, borrowing string bytes, and copying a borrowed tag "
    "into an owned string. The model trusts the standard-library byte-copy and byte-view semantics, including "
    "the transitive `str::to_owned` implementation in `alloc/src/str.rs` and the UTF-8 view in "
    "`core/src/str/converts.rs`. Owned-tag conversion assumes successful string allocation. "
    "The opaque numeric and RNG calls are linked to the checked probability, "
    "cap, binary32 roll and same-attempt `next_float` models. The float bridge relies on the checksum-pinned "
    "Lean binary64 and binary32 models and the standard-library `f32::from_bits` semantics. "
    "The counter bridge uses the roll model's wrapping `UInt64` representation for 64-bit `usize`. "
    "The generator source guard checks the reviewed preparation and chooser calls and their arguments. The helper "
    "proofs start with supplied inputs. Separate proof obligations cover reachability through the generator's "
    "enclosing control flow, its actual inputs and resource RNG, the complete generator resource phases, and the final board."
)

NAMESPACE = "ResourceChooserWiring"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in (
    "plan_exact", "matches_primary_exact", "prepare_exact", "own_borrowed_resource", "choose_wiring",
    "choose_carry", "choose_skips", "prepare_then_choose",
))
REVIEWED_WIRING = {
    "polyfish-rs/verification/aeneas/geometry/ResourceChooserWiringProof.lean": "9c10cf3f052a8aff7cb00ebd35297fd5bae9a3633be812e6eefdee999fcf85c2",
    "polyfish-rs/verification/aeneas/geometry/ResourceWiringPrimitives.lean": "5859e5e40c21bfe0fd1d157fccbb1304b30ebad837c994e122884d54e8226c23",
    "polyfish-rs/verification/aeneas/geometry/render_chooser_wiring.py": "ee60644f82de04cdb17378be4389f19461eac00900075dbdbcf157e38ec191b2",
    "polyfish-rs/verification/anneal/mapgen_resource_chooser_source.py": "48f04e561c1f961018580b75d05978fb651f5932bb9f9bd0a01146dbf8dfbec0",
}


def check_chooser_artifact(workflow):
    artifact = re.search(
        rf"^          name: {RELEASE_VILLAGE_EVIDENCE}-attempt-.*\n          path: \|\n((?: +[^\n]*\n)+?)"
        r"^          if-no-files-found:", workflow.read_text(encoding="utf-8"), re.M,
    )
    paths = set(map(str.strip, artifact[1].splitlines())) if artifact else set()
    prefix = f"${{{{ runner.temp }}}}/{RELEASE_VILLAGE_EVIDENCE}/"
    if any(f"{prefix}{path}" not in paths for path in ("*/capture.json", "*/*.llbc", "*/*.lean", "*/*.log")):
        raise ValueError("The resource chooser release artifact must include its capture, models and logs")


def check_resource_chooser_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    source = repo / "polyfish-rs/src"
    generator = source / "mapgen.rs"
    chooser = source / "mapgen/resource_chooser.rs"
    setup = repo / ".github/actions/setup-aeneas/action.yml"
    proof = geometry / RESOURCE_CHOOSER_PROOF
    expected_links = [
        ("`resource_chooser::prepare`", chooser),
        ("`resource_chooser::choose`", chooser),
        ("Reviewed generator chooser call sites", generator),
        *((f"`{name}`", proof) for name in THEOREMS),
        ("Chooser model wiring", geometry / "ResourceWiringPrimitives.lean"),
        ("Chooser capture and sysroot validator", geometry / "render_chooser_wiring.py"),
        ("Pinned Lean and capture tools", setup),
        (RESOURCE_CHOOSER_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The resource chooser claim must link its production helpers, wiring proof, validator and release gate")
    check_release_village_capture(gate)
    check_choice_workflow(workflow)
    check_chooser_artifact(workflow)
    check_choice_call_sites(generator)
    if hashlib.sha256(setup.read_bytes()).hexdigest() != REVIEWED_SETUP:
        raise ValueError("Reviewed resource chooser toolchain setup changed")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "resource chooser wiring")
    for path, digest in REVIEWED_WIRING.items():
        if hashlib.sha256((repo / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reviewed resource chooser wiring dependency changed in {path}")
    return proof
