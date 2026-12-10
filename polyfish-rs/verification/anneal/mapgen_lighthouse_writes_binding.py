import hashlib


LIGHTHOUSE_WRITES_PROOF = "LighthouseWritesProof.lean"
LIGHTHOUSE_WRITES_CLAIM = (
    "In the gate's checked Cargo development configuration on x86-64 Linux, "
    "`lighthouses::place` completes on a row-major tile slice of length `width²` for "
    "widths 1 through 30. Below version 114 it returns the unchanged slice. At version "
    "114 and above, the tag callback must successfully return the specified string for "
    "the supplied state. The helper sets that tag at the four corner indices, keeps all "
    "other fields and entries unchanged, and preserves the slice length. Given a result "
    "satisfying `BoardVillagePlacement.phaseResult` for the same width, the helper preserves "
    "the contents of the selected village indices as they stood on entry to the lighthouse "
    "pass. Generator execution and later board phases remain separate proof obligations."
)
LIGHTHOUSE_WRITES_AUDITS = ("LighthouseWrites.place_exact", "LighthouseWrites.place_preserves_selected")
REVIEWED_LIGHTHOUSE_WRITES = "5d88ea2d563a5864ac683d46663828fb935a46e570f043d4188adc8f8ee07bc4"
REVIEWED_LIGHTHOUSE_PROOF = "8666e80a270e21ee4429882ed36d37b266e7aea511b7021610a9e5cbe391f9f2"


def check_lighthouse_writes_binding(links, repo, gate, workflow, check_lean_audits):
    source = repo / "polyfish-rs/src/mapgen/lighthouses.rs"
    proof = gate.parent / LIGHTHOUSE_WRITES_PROOF
    expected_links = [
        ("`lighthouses::place`", source),
        *((f"`{theorem}`", proof) for theorem in LIGHTHOUSE_WRITES_AUDITS),
        ("Village placement Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The lighthouse write claim must link the captured writer, proofs and gate")
    production = source.read_bytes().partition(b"#[cfg(test)]")[0]
    if hashlib.sha256(production).hexdigest() != REVIEWED_LIGHTHOUSE_WRITES:
        raise ValueError("The lighthouse write claim requires the reviewed production writer")
    check_lean_audits(proof, "LighthouseWrites", set(LIGHTHOUSE_WRITES_AUDITS), "lighthouse write")
    if hashlib.sha256(proof.read_bytes()).hexdigest() != REVIEWED_LIGHTHOUSE_PROOF:
        raise ValueError("Reviewed lighthouse write proof changed")
    return proof
