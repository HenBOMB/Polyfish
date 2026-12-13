from pathlib import Path

from check_mapgen_claims import PROOF_LEDGER as SHEET

SOURCE = Path('polyfish-rs/src/mapgen/structure_tag.rs')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
PROOF = GEOMETRY / 'StructureTagProof.lean'
GATE = GEOMETRY / 'verify_structure_tag_release.py'
WORKFLOW_COMPLETION = Path('polyfish-rs/verification/anneal/mapgen_aeneas_completion.py')


class StructureTagClaimTests:
    def test_structure_tag_requires_reviewed_scope(self):
        for old, new in (
            ('`x86_64-unknown-linux-gnu` with default features, `structure_tag::from_tag`',
             '`x86_64-unknown-linux-gnu` with all features, `structure_tag::from_tag`'),
            ('All other strings return `None`.', 'All other strings return `Some`.'),
            ('`founded` both zero.', '`founded` initially one.'),
            ('declaration with equality of Aeneas byte slices, based on the pinned Rust\n'
             '  `str` equality and `as_bytes` implementations.',
             'declaration with a verified translation of the Rust compiler.'),
            ('Generator execution and materialization and lookup through `BoardStructures` remain separate proof obligations.',
             'The generator always inserts the same structure in `BoardStructures`.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')
        self.assert_rejected(SHEET, 'capital sampling, structure tag classification,',
                             'capital sampling,', 'Aeneas compilation scope')

    def test_structure_tag_requires_bound_source_and_evidence(self):
        gate_changed = 'Reviewed release structure tag capture, byte equality model, proof or mutation binding changed'
        for path, old, new, diagnostic in (
            (SHEET, '`StructureTagProof.village_constructor`', '`StructureTagProof.from_tag_exact`',
             'must link the production classifier'),
            (SOURCE, '"village" | "capital"', '"town" | "capital"', 'Reviewed production structure tag classifier changed'),
            (PROOF, '#print axioms village_constructor', '',
             'Every structure tag theorem must have exactly one Lean axiom audit'),
            (PROOF, 'level := 0#i32', 'level := 1#i32', 'Reviewed structure tag contract changed'),
            (GATE, 'ok (decide (a = b))', 'ok true', gate_changed),
            (GATE, "'StructureType.Ruin'))", "'StructureType.Village'))", gate_changed),
            (WORKFLOW_COMPLETION, "        'aeneas-structure-tag-release-evidence',\n", '',
             'The structure tag claim requires current-attempt release completion evidence'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)
