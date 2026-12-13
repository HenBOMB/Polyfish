from pathlib import Path

from check_mapgen_claims import PROOF_LEDGER as SHEET

SOURCE = Path('polyfish-rs/src/mapgen/materialize.rs')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
PROOF = GEOMETRY / 'StructureMaterializationProof.lean'
LOOKUP_MODEL = GEOMETRY / 'StructureLookupModel.lean'
INSERTION_PROOF = GEOMETRY / 'StructureInsertionProof.lean'
FRAME_PROOF = GEOMETRY / 'FinalStructureFrameProof.lean'
FRAME_SOURCE = SOURCE.with_name('final_structure_frame.rs')
VIEW = GEOMETRY / 'StringByteView.lean'
GATE = GEOMETRY / 'verify_structure_materialization_release.py'
WORKFLOW_COMPLETION = Path('polyfish-rs/verification/anneal/mapgen_aeneas_completion.py')


class StructureMaterializationClaimTests:
    def test_structure_materialization_requires_reviewed_scope(self):
        claim = '[String view model]('
        for old, new in (
            ('`x86_64-unknown-linux-gnu` with default features, `materialize::visit_materialization`',
             '`x86_64-unknown-linux-gnu` with all features, `materialize::visit_materialization`'),
            ('UTF-8 byte length at most `usize::MAX`', 'unbounded UTF-8 byte length'),
            ('The prepare callback must succeed for every state and tile.', 'The prepare callback may fail.'),
            ('append exactly the supplied tile and optional structure to its trace',
             'append any tile and optional structure to its trace'),
            ('input order, preserving every field including keys and tags', 'sorted key order'),
            ('models for Rust `String::as_str` and `str` equality.', 'verified translation of the Rust compiler.'),
            ('Generator execution, the concrete callback effects, and lookup through `BoardStructures`\n'
             '  remain separate proof obligations.', 'The returned board contains every emitted structure.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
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
            (GATE, '    audit_generator_source(sources[GENERATOR])\n', '', gate_changed),
            (GATE, '    audit_layout_source(layout_source)\n', '', gate_changed),
            (GATE, '        compile_proof(args, baseline, lean_env, INSERTION_PROOF, INSERTION_THEOREMS)\n',
             '', gate_changed),
            (GATE, 'index.wrapping_add(1)', 'index.wrapping_add(2)', gate_changed),
            (WORKFLOW_COMPLETION, "        'aeneas-materialization-release-evidence',\n", '',
             'The materialization claim requires current-attempt release completion evidence'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_structure_lookup_model_requires_reviewed_scope(self):
        for old, new in (
            ('with default features uses a Lean model writer in this proof.',
             'with all features uses a Lean model writer in this proof.'),
            ('must have distinct signed 32-bit keys', 'may repeat signed 32-bit keys'),
            ('The writer applies the ordered structure events to an initially empty model store.',
             'The writer updates the real `BoardStructures`.'),
            ('`Some(v)` when looking up `k` and preserves lookup at every other key.',
             '`Some(v)` at every key.'),
            ('the modeled raw lookup returns `Some(Some(value))`', 'the modeled raw lookup returns `Some(value)`'),
            ('The proof uses the checked traversal and its UTF-8 byte models.',
             'The proof uses the checked traversal and verified Rust string conversion.'),
            ('Allocation success, the concrete\n  generator callbacks, and lookup through `BoardStructures` '
             'in the returned `GameState` remain\n  separate proof obligations.',
             'The Rust generator guarantees lookup in the returned `GameState`.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')
        self.assert_rejected(SHEET, 'modeled structure lookup, capital sampling,',
                             'capital sampling,', 'Aeneas compilation scope')

    def test_structure_lookup_model_requires_audited_model_and_fresh_gate(self):
        for path, old, new, diagnostic in (
            (SHEET, '`StructureLookupModel.findStructure_of_event`', '`StructureLookupModel.lookup_from_empty_unique`',
             'must link the traversal, modeled lookup proofs and release gate'),
            (LOOKUP_MODEL, '#print axioms lookup_after_materialization', '',
             'Every structure lookup model theorem must have exactly one Lean axiom audit'),
            (LOOKUP_MODEL, 'laws.insert emission.store row.1.idx (some value)',
             'laws.insert emission.store row.1.idx none', 'Reviewed structure lookup laws, modeled writer or proof changed'),
            (GATE, "        compile_proof(args, baseline, lean_env, 'StructureLookupModel', LOOKUP_THEOREMS)\n", '',
             'Reviewed release materialization capture, proof or mutation binding changed'),
            (WORKFLOW_COMPLETION, "        'aeneas-materialization-release-evidence',\n", '',
             'The materialization claim requires current-attempt release completion evidence'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_structure_insertion_requires_the_reviewed_premises(self):
        claim = '[`StructureInsertionProof.lookup_after_visit`]('
        for old, new in (
            ('In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features,',
             'In every Cargo build,'),
            ('stored `GenTile.idx` and `Some(structure)`', 'current traversal counter and `Some(structure)`'),
            ('starts from an empty model store.', 'starts from any existing store.'),
            ('must have stored keys equal to its zero-based slot indices, so the keys are distinct.',
             'may have repeated keys and any order.'),
            ('have UTF-8 byte length at most `usize::MAX`, and preparation must succeed for every prepare state and tile.',
             'have unbounded byte lengths, and preparation may fail.'),
            ('give `Some(v)` in raw lookup at `k` and preserve lookup at every other key.',
             'give `Some(v)` at any key.'),
            ('raw lookup in the model returns `Some(Some(value))`', 'the real `BoardStructures` returns `Some(value)`'),
            ('generator link pins its production source.', 'generator link proves it reaches both callbacks.'),
            ('row-major keys on the actual input, actual preparation and allocation, and composition '
             "with the generator's concrete callbacks through the returned `GameState`.",
             'the supplied input. Every returned `GameState` contains the exact structures.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(SHEET, 'structure materialization traversal, modeled structure insertion,',
                             'structure materialization traversal,', 'Aeneas compilation scope')

    def test_structure_insertion_requires_reviewed_callbacks_and_proof(self):
        for path, old, new, diagnostic in (
            (SHEET, '`StructureInsertionProof.lookup_at_classified_row`', '`StructureInsertionProof.lookup_after_visit`',
             'The structure insertion claim must link the helper, generator source, proofs and release gate'),
            (Path('polyfish-rs/src/mapgen.rs'), 'materialize::insert_structure(tile.idx, structure,',
             'materialize::insert_structure(0, structure,', 'Reviewed generator materialization source changed'),
            (Path('polyfish-rs/src/mapgen.rs'), '\n    materialize::visit_materialization(',
             '\n    #[cfg(any())]\n    materialize::visit_materialization(', 'Reviewed generator materialization source changed'),
            (SOURCE.with_name('board.rs'), 'self.structure_order.push(key);',
             'self.structure_order.push(0);', 'Reviewed board layout materialization source changed'),
            (INSERTION_PROOF, '#print axioms row_major_key_at', '',
             'Every structure insertion theorem must have exactly one Lean axiom audit'),
            (INSERTION_PROOF, '(List.range tiles.val.length).map Int.ofNat',
             '(List.range (tiles.val.length + 1)).map Int.ofNat', 'Reviewed structure insertion proof changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_final_structure_frame_requires_reviewed_scope(self):
        claim = '[`FinalStructureFrameProof.preserve_exact`]('
        for old, new in (
            ('`x86_64-unknown-linux-gnu` with default features', '`x86_64-unknown-linux-gnu` with all features'),
            ('calls the supplied finish callback once.', 'may skip the supplied finish callback.'),
            ('If the callback succeeds,', 'Even when the callback fails,'),
            ("The translated result also carries the callback's updated state.",
             'The translated result carries the original callback state.'),
            ('uses no `IndexMap` operations or laws.', 'establishes the real Rust `IndexMap` laws.'),
            ('This wiring is checked by source pins.', 'This wiring is proved from captured Rust.'),
            ('Generator reachability, concrete callback success and effects, actual store contents, and lookup '
             'through `BoardStructures` remain separate proof obligations.', 'The generator always reaches the helper, '
             'and final lookup returns every materialized structure.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(SHEET, 'final structure-field frame, ', '', 'Aeneas compilation scope')

    def test_final_structure_frame_requires_bound_source_and_evidence(self):
        for path, old, new, diagnostic in (
            (SHEET, '`FinalStructureFrameProof.preserve_success`', '`FinalStructureFrameProof.preserve_exact`',
             'The final structure-frame claim must link the helper, generator return source, proof and release gate'),
            (Path('polyfish-rs/src/mapgen.rs'), 'board::prepare(settings, profile, layout, &capitals, symmetric)',
             'board::prepare(settings, profile, board::Layout::new(0), &capitals, symmetric)',
             'Reviewed generator materialization source changed'),
            (FRAME_SOURCE, '    finish();\n    structures', '    structures',
             'Reviewed final structure-frame source changed'),
            (FRAME_PROOF, '#print axioms preserve_success', '',
             'Every final structure frame theorem must have exactly one Lean axiom audit'),
            (FRAME_PROOF, 'ok (structures, after)) := by rfl', 'ok (structures, initial)) := by rfl',
             'Reviewed final structure-frame proof changed'),
            (GATE, '        compile_proof(args, baseline, lean_env, FRAME_PROOF, FRAME_THEOREMS)\n', '',
             'Reviewed release materialization capture, proof or mutation binding changed'),
            (GATE, "('frame-skip-finish-mutation', FRAME_SOURCE,", "('frame-skip-finish-mutation', SOURCE,",
             'Reviewed release materialization capture, proof or mutation binding changed'),
            (WORKFLOW_COMPLETION, "        'aeneas-materialization-release-evidence',\n", '',
             'The materialization claim requires current-attempt release completion evidence'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)
