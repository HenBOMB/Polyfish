from pathlib import Path


SHEET = Path('Specifications/mapgen.md')
SOURCE = Path('polyfish-rs/src/mapgen/materialize.rs')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
PROOF = GEOMETRY / 'StructureMaterializationProof.lean'
VIEW = GEOMETRY / 'StringByteView.lean'
GATE = GEOMETRY / 'verify_structure_materialization_release.py'
WORKFLOW_COMPLETION = Path('polyfish-rs/verification/anneal/mapgen_aeneas_completion.py')


class StructureMaterializationClaimTests:
    def test_structure_materialization_requires_reviewed_scope(self):
        for old, new in (
            ('`x86_64-unknown-linux-gnu` with default features, `materialize::visit_materialization`',
             '`x86_64-unknown-linux-gnu` with all features, `materialize::visit_materialization`'),
            ('UTF-8 byte length at most `usize::MAX`', 'unbounded UTF-8 byte length'),
            ('The prepare callback must succeed for every state and tile.', 'The prepare callback may fail.'),
            ('append exactly the supplied tile and optional structure to its trace',
             'append any tile and optional structure to its trace'),
            ('input order, preserving every field including keys and tags', 'sorted key order'),
            ('models for Rust `String::as_str` and `str` equality.', 'verified translation of the Rust compiler.'),
            ('The generator\'s execution, its real callback effects, and final `IndexMap` insertion and lookup\n'
             '  remain separate proof obligations.', 'The returned `IndexMap` contains every emitted structure.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')
        self.assert_rejected(SHEET, 'board initialization, structure materialization traversal,',
                             'board initialization,', 'Aeneas compilation scope')

    def test_structure_materialization_requires_bound_source_and_evidence(self):
        gate_changed = 'Reviewed release materialization capture, proof or mutation binding changed'
        for path, old, new, diagnostic in (
            (SHEET, '[String view model]', '[Owned vector iterator]',
             'must link the production traversal'),
            (SOURCE, 'emit(tile, prepared, structure);', 'emit(tile, prepared, None);',
             'Reviewed production materialization traversal changed'),
            (PROOF, '#print axioms visit_exact', '',
             'Every structure materialization theorem must have exactly one Lean axiom audit'),
            (PROOF, 'tiles.val.map expectedRow', 'tiles.val.reverse.map expectedRow',
             'Reviewed materialization contract changed'),
            (VIEW, 'if fits : text.toByteArray.size ≤ Usize.max', 'if fits : text.toByteArray.size < Usize.max + 1',
             'Reviewed materialization string view model changed'),
            (GATE, ":= PolyfishStringView.view'", ":= fun _ => ok (toStr \"\")'", gate_changed),
            (GATE, 'tile.idx.wrapping_add(1)', 'tile.idx.wrapping_add(2)', gate_changed),
            (WORKFLOW_COMPLETION, "        'aeneas-materialization-release-evidence',\n", '',
             'The materialization claim requires current-attempt release completion evidence'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)
