import hashlib
import re

from mapgen_release_village_binding import check_release_village_capture
from mapgen_resource_chooser_source import check_resource_chooser_source


RESOURCE_ROLL_GATE = "Release resource roll Aeneas gate"
RESOURCE_ROLL_PROOF = "ResourceRollProof.lean"
RESOURCE_ROLL_CLAIM = (
    "In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features, "
    "the gate captures `resource_rolls::field` and `resource_rolls::single` with their shared helper. "
    "The validator checks the captured instruction shapes and the promoted `\"fruit\"` literal. "
    "On recaptured Rust mutations, the opcode audit rejects an inclusive fruit comparison and the exact "
    "instruction snapshot check rejects a counter increment of two. "
    "The lowering trusts the pinned compiler, Charon and its pretty printer for the instructions and "
    "storage lifetimes, and the local LLBC validator and translator. It uses `Float32.Model` from the "
    "checksum-pinned Lean 4.36.0 `Init.Data.Float.Model` library for IEEE binary32 ordered less-than "
    "and round-to-nearest, ties-to-even addition, with canonical NaN "
    "in the model. Borrowed UTF-8 tags are modeled as Lean strings, and release `usize` is modeled by "
    "wrapping `UInt64`. "
    "Given a supplied sample and two thresholds, the Field helper returns `Some(\"fruit\")` when "
    "the sample is strictly below the fruit threshold. Otherwise it returns the supplied farm tag "
    "when the sample is strictly below the binary32 sum of the two thresholds, or `None`. "
    "Given a sample and one threshold, the single-threshold helper returns the supplied tag when "
    "the sample is strictly below that threshold, or `None`. With `count.toNat + 1 < 2^64`, each helper "
    "increments the supplied count by one exactly when it takes a tag branch whose count flag is true, "
    "and otherwise retains the count. "
    "Each cap theorem bounds the next count by `max(3, count)` given a nonnegative finite sample. "
    "When the incoming count is at least 3, each true count flag requires its corresponding input threshold "
    "to equal positive zero. The Field cap theorem also requires the fruit threshold to be positive zero or the "
    "modeled binary32 product of `0.06f32` or `0.18f32` with one of `0.1f32`, `0.5f32`, `1.0f32`, "
    "`1.5f32`, or `2.0f32`. "
    "The generator link audits the source shape of the roll calls. Separate proof obligations cover "
    "the actual chooser and its preparation, probability lookup and multiplication, composition with "
    "the captured `next_float`, the real cap and count inputs, and conversion of borrowed tags to owned strings."
)
LINKED_THEOREMS = (
    "field_exact", "single_exact", "field_count_step", "single_count_step", "field_primary_cap", "single_primary_cap",
)
AUDITED_THEOREMS = {f"ResourceRoll.{name}" for name in (
    *LINKED_THEOREMS, "selected_exact", "field_capped", "single_capped", "nonnegative_sample_not_lt_zero",
    "fruit_threshold_add_zero",
)}
REVIEWED_SOURCE = "763a02af9f5fbbbba713d74baf61a7b9a7733d9cf8ea8ed7b42dee6430b60684"
REVIEWED_CAPTURE = {
    "ResourceRolls.llbc.txt": "472a78141592e8fde91ab4c88a11ecd3941db0b10493de62453bb76149d126be",
    "render_resource_rolls.py": "038cd3418f5a72f903601ad4425018307a93221010aa272a5e07f09027f5ca4b",
    "audit_range_llbc.py": "41b07d666c873dc3f08d2f93f72faf8509b084fa89ec9af73f62a628b0abb0c9",
}
REVIEWED_PROOF = "332903c19fdeef43e4db9b76f3e20f38be5673dad0369d417d05e8399bcfe705"
REVIEWED_SETUP = "bafb61faaac137a754c5c6ba1f1937a74aa0e8226826b43c2446d046a771b99f"


def check_resource_roll_binding(links, repo, gate, workflow, check_lean_audits):
    range_sampling = gate.parent.parent / "range_sampling"
    proof = range_sampling / RESOURCE_ROLL_PROOF
    generator = repo / "polyfish-rs/src/mapgen.rs"
    source = generator.with_suffix("") / "resource_rolls.rs"
    setup = repo / ".github/actions/setup-aeneas/action.yml"
    expected_links = [
        ("`resource_rolls::field`", source),
        ("`resource_rolls::single`", source),
        ("`generate_map` resource roll call sites", generator),
        *((f"`ResourceRoll.{name}`", proof) for name in LINKED_THEOREMS),
        ("Captured roll instructions", range_sampling / "ResourceRolls.llbc.txt"),
        ("Resource roll validator and translator", range_sampling / "render_resource_rolls.py"),
        ("Pinned Lean and capture tools", setup),
        (RESOURCE_ROLL_GATE, gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The resource roll claim must link the helpers, proofs, instruction validator and release gate")
    check_release_village_capture(gate)
    if hashlib.sha256(setup.read_bytes()).hexdigest() != REVIEWED_SETUP:
        raise ValueError("Reviewed resource roll toolchain setup changed")
    chooser = check_resource_chooser_source(generator, source.with_name("resource_chooser.rs"))
    if re.findall(r"resource_rolls::(field|single)\s*\(", chooser) != [
        "field", "single", "single", "single",
    ]:
        raise ValueError("The resource roll claim requires the production roll call sites")
    production = source.read_bytes().partition(b"#[cfg(test)]")[0]
    if hashlib.sha256(production).hexdigest() != REVIEWED_SOURCE:
        raise ValueError("Reviewed resource roll source changed")
    for filename, reviewed in REVIEWED_CAPTURE.items():
        if hashlib.sha256((range_sampling / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed resource roll capture or translation changed in {filename}")
    check_lean_audits(proof, "ResourceRoll", AUDITED_THEOREMS, "resource roll")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_PROOF:
        raise ValueError("Reviewed resource roll proof changed")
    return proof
