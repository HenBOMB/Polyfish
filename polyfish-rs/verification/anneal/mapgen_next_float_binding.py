import hashlib
import re

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_range_binding import check_reviewed_translation
from mapgen_release_capital_binding import helper_digest
from mapgen_release_village_binding import REVIEWED_COMPLETION_HELPERS


NEXT_FLOAT_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, `DotNetRandom::next_float` "
    "completes from a valid RNG state and returns valid RNG state. Its state "
    "projection equals one `internal_sample` call. For the maximum permitted "
    "raw integer sample `2147483646`, the binary32 result model yields "
    "`0x3f800000` (`1.0f32`). This witness begins with the raw sample value. "
    "Its reachability from a seed and the generator's use of the draw are "
    "separate proof obligations. The source binding trusts the pinned compiler, "
    "Charon and its pretty printer, Aeneas for the RNG dependency, and the local "
    "LLBC validators and float models. It relies on the compiler and Charon "
    "for well-formed borrows and storage lifetimes."
)
NAMESPACE = "PolyfishNextFloat"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in (
    "nextFloat_valid", "exact_state_projection", "maximum_integer_sample_rounds_to_one",
))
EVIDENCE = "aeneas-next-float-release-evidence"
REVIEWED_GATE = "569ff4af9bb2be98e0ec0e1d11ae9049dc309268d53d6da99c4555615a26d80f"
REVIEWED_PROOF = "9a84e89e2ee4a43688b766c19473aedeaea74eee12e5fd1e93e30907894ca578"


def check_next_float_binding(links, repo, gate, workflow, check_lean_audits):
    directory = gate.parent
    aeneas = directory.parent
    source = repo / "polyfish-rs/src/dotnet_rng.rs"
    proof = directory / "NextFloatProof.lean"
    expected_links = [
        ("`DotNetRandom::next_float`", source),
        ("`DotNetRandom::sample`", source),
        *((f"`{name}`", proof) for name in THEOREMS),
        ("Release RNG gate", aeneas / "rng/verify_release.py"),
        ("Release range gate", directory / "verify_release.py"),
        ("LLBC validator", directory / "audit_range_llbc.py"),
        ("LLBC translator", directory / "map_range_slice.py"),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The next-float claim must link the production entries, theorem proofs, translator and release gates")
    wrapper = r"^    pub fn next_float\(&mut self\) -> f32 \{\s+self\.sample\(\) as f32\s+\}"
    if len(re.findall(wrapper, source.read_text(encoding="utf-8"), re.MULTILINE)) != 1:
        raise ValueError("The next-float claim requires the production sample and narrowing wrapper")
    check_reviewed_translation(directory)
    if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_GATE:
        raise ValueError("Reviewed next-float capture, wrapper validation or mutation binding changed")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "next-float")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_PROOF:
        raise ValueError("Reviewed next-float projection or binary32 witness changed")

    completion = aeneas.parent / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["release"].count(EVIDENCE) != 1
        or EVIDENCE in LANES["development"]
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The next-float claim requires current-attempt release completion evidence")
