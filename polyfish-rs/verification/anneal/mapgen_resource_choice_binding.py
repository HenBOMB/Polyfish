import hashlib
import re

from mapgen_release_village_binding import check_release_village_capture
from mapgen_resource_roll_binding import REVIEWED_SETUP


RESOURCE_CHOICE_GATE = "Release resource choice Aeneas gate"
RESOURCE_CHOICE_PROOF = "PreparedFieldProof.lean"
RESOURCE_CHOICE_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "the gate captures the production typed probability table, multiplication and cap wrappers, and ordered "
    "counting loop. The probability model returns a nonnegative finite value for each typed resource, tribe, "
    "and inner flag. The cap substitutes positive binary32 zero when the supplied count flag is true and the "
    "count is at least the captured cap of 3, and otherwise retains the supplied threshold. The fruit threshold "
    "before and after the cap belongs to the roll proof's admissible set. "
    "The release gate recaptures multiplication changed to addition and a cap of 4 and requires distinct "
    "instruction and constant diagnostics. "
    "The lowering trusts the pinned compiler, Charon and its pretty printer for instructions, borrows and storage "
    "lifetimes, Aeneas for translated Rust, and the local validators and translators. The arithmetic uses "
    "the checksum-pinned Lean 4.36.0 `Init.Data.Float.Model` library, including the binary64 sample model and "
    "binary32 narrowing, multiplication, addition and ordered comparison. The multiplication wrapper relies "
    "on the standard-library bit reinterpretation semantics of the pinned sysroot `core::f32::from_bits` "
    "declaration identified by the validator. The modeled tags are Lean strings and the release "
    "roll counts are wrapping `UInt64` values. "
    "With a valid input RNG state, the release `next_float` model completes with a nonnegative finite sample "
    "and a valid state. The chooser gate requires that draw evidence from the same commit, run, and attempt. "
    "The Lean Field composition takes a supplied farm kind and uses the "
    "typed probabilities, cap and roll. The single composition takes a supplied probability and uses the cap "
    "and roll. With valid RNG and supplied count flags, the Field composition requires a farm tag of `crop` or "
    "`spores`, and the single composition requires a tag of `game`, `metal`, or `fish`. Each completes, "
    "preserves RNG validity, bounds the returned count by `max(3, count)`, and projects exactly the RNG state "
    "of one `internal_sample` call. Any returned tag belongs to `{fruit, crop, spores, game, metal, fish}`, "
    "which excludes village and capital tags. "
    "Given in-bounds indices and a matcher that succeeds and returns the specified predicate for every input "
    "tag, the counting loop returns the number of matches in the supplied ordered site list, including "
    "repeated indices. The combined Lean preparation and Field model uses a square of radius one, a width "
    "from 1 through 30, an in-bounds center, and a tile slice of length width squared. With the matcher and "
    "Field premises and successful allocation of the site vector, it completes with count at most 9, valid RNG, "
    "and the same tag restriction. "
    "The generator link binds helper call sites by source shape. Separate proof obligations cover the public "
    "string-to-resource adapter, the actual generator terrain dispatch and its callbacks, the empty-primary-resource "
    "branch, the preparation radius, matcher and count flags, correspondence of the real chooser probabilities, "
    "tags, counts and RNG, conversion to owned strings, and the resulting board."
)

PROOF_AUDITS = {
    "range_sampling/ResourceProbabilityProof.lean": ("ResourceProbability", (
        "fruit_threshold", "capped_fruit_threshold", "probability_nonnegative_finite",
    )),
    "range_sampling/ResourceSampleProof.lean": ("ResourceSample", ("next_float_nonnegative_finite",)),
    "range_sampling/ResourceChoiceProof.lean": ("ResourceChoice", (
        "field_carry", "single_carry", "draw_outcome_state", "field_state", "resource_tags_exclude_settlements",
    )),
    "geometry/ResourcePreparationProof.lean": ("ResourcePreparation", ("count_exact", "radius_one_count")),
    f"geometry/{RESOURCE_CHOICE_PROOF}": ("PreparedField", ("draw_carry",)),
}
REVIEWED_DEPENDENCIES = {
    "polyfish-rs/src/mapgen/resource_preparation.rs": "f584fdecc36ed9d6a13d608fde47e2977f73de3e9d350688d4123ac88dc50599",
    "polyfish-rs/src/mapgen/resource_probability.rs": "c37794251655258308930be3a2a36c91469818f0a6ca486edfa88ec54fb1410f",
    "polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean": "626864eb07a7ea89f1553ea8c5621d0c3f3d34311561369726118e26e7be4e4d",
    "polyfish-rs/verification/aeneas/geometry/PreparedFieldProof.lean": "dfec7a0616f902bf1896026f94e7f87a74ae690772ab1db88a6bc12a062028ff",
    "polyfish-rs/verification/aeneas/geometry/ResourcePreparationProof.lean": "6f1bc4ef6bb1ea0561e373e110e4afb0b9042e9f4f771e7f0f766010d4c71c42",
    "polyfish-rs/verification/aeneas/geometry/verify_capital_release.py": "e6a793722287f72fdadfba2d0337568f07a8b40b8f4d02b8ba28d487eb70e330",
    "polyfish-rs/verification/aeneas/geometry/verify_completion.py": "540d14dbe4048f1c47137ba13adb0bb74df368edb6d7d5ba3d879c4cff131a34",
    "polyfish-rs/verification/aeneas/geometry/verify_village_placement.py": "702d221c55e2f0e88cf501578290e841fca0b21e0e86c40e8aa1ed78ee1d9857",
    "polyfish-rs/verification/aeneas/range_sampling/Binary64Reference.lean": "33d2531bcf7eced935a91c977c464e10a86c7c49bc9fb9cb3569e8cfcc763c23",
    "polyfish-rs/verification/aeneas/range_sampling/CapturedFloatProof.lean": "45f5204d583837c1e2ec11843f769653e1eaf538234f318b026c90624fdac76a",
    "polyfish-rs/verification/aeneas/range_sampling/FloatPositiveRange.lean": "a010273da8bbbce25fe3bbadd17fc36e23d2449e0e9710742f33afbd62fc9f3b",
    "polyfish-rs/verification/aeneas/range_sampling/FloatRangePrimitives.lean": "d0d882fd92c5e398e272925d55cefe7cfbfe3a1561560b93c0ce8c9bd28e4005",
    "polyfish-rs/verification/aeneas/range_sampling/FloatRoundBounds.lean": "f5d380d3a0c1d07c69547ff12f1a2d74c9570da6bcff58981cad832a13d83450",
    "polyfish-rs/verification/aeneas/range_sampling/NextFloatProof.lean": "9a84e89e2ee4a43688b766c19473aedeaea74eee12e5fd1e93e30907894ca578",
    "polyfish-rs/verification/aeneas/range_sampling/RangeArithmetic.lean": "7f32a1eb334b35971908d29db83e1daed96e96b3b16a962f5e2ee8353979df5b",
    "polyfish-rs/verification/aeneas/range_sampling/ResourceChoiceProof.lean": "c7ad95a46a810d75f7cddd01830b2d071670283646300ddafb138792a87f8f87",
    "polyfish-rs/verification/aeneas/range_sampling/ResourceProbabilityProof.lean": "3e77b581379793ccd64134365bd342992decd0a1941cf67c74c08df414d6e147",
    "polyfish-rs/verification/aeneas/range_sampling/ResourceRollProof.lean": "332903c19fdeef43e4db9b76f3e20f38be5673dad0369d417d05e8399bcfe705",
    "polyfish-rs/verification/aeneas/range_sampling/ResourceRolls.llbc.txt": "472a78141592e8fde91ab4c88a11ecd3941db0b10493de62453bb76149d126be",
    "polyfish-rs/verification/aeneas/range_sampling/ResourceSampleProof.lean": "af619b0236c9111738cb41d2a08d7a050931973913c66838a2cb6ee91aef8407",
    "polyfish-rs/verification/aeneas/range_sampling/audit_range_llbc.py": "41b07d666c873dc3f08d2f93f72faf8509b084fa89ec9af73f62a628b0abb0c9",
    "polyfish-rs/verification/aeneas/range_sampling/map_range_slice.py": "68cbe8dba0b2ca216d180f40cacc1ac58be4469db9b08d714d91e7fc0a0bc232",
    "polyfish-rs/verification/aeneas/range_sampling/render_resource_probability.py": "a8ae4ec28f54d63e0e5845f168f340fa88f15fcf70f4c71831c5cb902753fd68",
    "polyfish-rs/verification/aeneas/range_sampling/render_resource_rolls.py": "038cd3418f5a72f903601ad4425018307a93221010aa272a5e07f09027f5ca4b",
    "polyfish-rs/verification/aeneas/range_sampling/verify_float.py": "4bba1e3aabd955ce14eaa7eb1a9e9e5fad11ecd1dea5526d6afaae52736a4899",
    "polyfish-rs/verification/aeneas/range_sampling/verify_next_float_release.py": "569ff4af9bb2be98e0ec0e1d11ae9049dc309268d53d6da99c4555615a26d80f",
    "polyfish-rs/verification/aeneas/range_sampling/verify_release.py": "84ab3ac9a6aa1764df454973427c0cf1de6337cda2ed6032a0de415c117b8105",
    "polyfish-rs/verification/aeneas/rng/RngConstructorProof.lean": "7dfafb56d57a0a723ffa23a3fc63df90033ebc7003b1b5ccfccdd9f3afbddbd2",
    "polyfish-rs/verification/aeneas/rng/RngSampleProof.lean": "5a7b3f877f586895c08061d76b11ffe9c3b795391f49b1910c65c56c6d1429d5",
    "polyfish-rs/verification/aeneas/rng/RngSeedZero.lean": "ef87fe598296b123030c0942925f4894cabfb5ccee5b1a9f0b895ff30dbf00db",
    "polyfish-rs/verification/aeneas/rng/RngState.lean": "b32b4e1f3488be2e065fb1d2fc7f0558ff5b7fee7a09df4ac5fa8b20ec8721b6",
    "polyfish-rs/verification/aeneas/rng/verify.py": "441b79bff67aeaef1e763f90888fe7088e75f3ecff22032220acd4db20932cad",
    "polyfish-rs/verification/aeneas/rng/verify_release.py": "3798693f70301998db2fe88272dbae26e491247f966f9ff3150b3d7d45ed9b53",
}


def check_choice_call_sites(generator):
    source = generator.read_text(encoding="utf-8")
    function = re.search(r"^fn generate_map\([^\n]*\{\n(.*?)^\}", source, re.M | re.S)
    normalized = " ".join(function[1].split()) if function else ""
    resources = ("Fruit", "Crop", "Spores", "Game", "Metal", "Fish")
    calls = re.findall(r"resource_probability::chance\(ResourceType::(\w+), tribe, inner\)", normalized)
    counted = "resource_preparation::count_matching(&map, &r1, &|tag| tag.as_deref() == Some(primary_res))"
    if (source.count("\nconst PRIMARY_RESOURCE_CAP: usize = 3;\n") != 1
            or sorted(calls) != sorted(resources)
            or normalized.count("resource_probability::chance(") != len(resources)
            or normalized.count("resource_probability::capped(") != 4
            or normalized.count(counted) != 1):
        raise ValueError("The resource choice claim requires the production probability, cap and preparation calls")


def check_choice_workflow(workflow):
    job = re.search(r"^  geometry-release-rng:\n(.*?)(?=^  [\w-]+:\n|\Z)",
                    workflow.read_text(encoding="utf-8"), re.M | re.S)
    commands = re.findall(r'^ +python3 "\$gate/(verify_next_float_release|verify_village_release)\.py"',
                          job[1] if job else "", re.M)
    if commands != ["verify_next_float_release", "verify_village_release"]:
        raise ValueError("The resource choice release gate requires the preceding same-job next_float gate")


def check_resource_choice_binding(links, repo, gate, workflow, check_lean_audits):
    geometry = gate.parent
    aeneas = geometry.parent
    source = repo / "polyfish-rs/src"
    generator = source / "mapgen.rs"
    setup = repo / ".github/actions/setup-aeneas/action.yml"
    expected_links = [
        ("Typed resource probability and cap", source / "mapgen/resource_probability.rs"),
        ("`resource_preparation::count_matching`", source / "mapgen/resource_preparation.rs"),
        ("`generate_map` resource choice call sites", generator),
        *((f"`{namespace}.{name}`", aeneas / file)
          for file, (namespace, names) in PROOF_AUDITS.items() for name in names),
        ("Probability wrapper validator and translator", aeneas / "range_sampling/render_resource_probability.py"),
        ("Pinned Lean and capture tools", setup),
        ("Release next-float Aeneas gate", aeneas / "range_sampling/verify_next_float_release.py"),
        (RESOURCE_CHOICE_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The resource choice claim must link its source, model proofs, translator and release gates")
    check_release_village_capture(gate)
    check_choice_workflow(workflow)
    check_choice_call_sites(generator)
    if hashlib.sha256(setup.read_bytes()).hexdigest() != REVIEWED_SETUP:
        raise ValueError("Reviewed resource choice toolchain setup changed")
    for file, (namespace, names) in PROOF_AUDITS.items():
        check_lean_audits(aeneas / file, namespace, {f"{namespace}.{name}" for name in names}, "resource choice")
    for file, reviewed in REVIEWED_DEPENDENCIES.items():
        if hashlib.sha256((repo / file).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed resource choice dependency changed in {file}")
    return geometry / RESOURCE_CHOICE_PROOF
