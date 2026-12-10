from pathlib import Path

from check_mapgen_claims import PROOF_LEDGER as SHEET

GENERATOR = Path('polyfish-rs/src/mapgen.rs')
SOURCE = GENERATOR.parent / 'mapgen/start_board.rs'
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
PROOF = GEOMETRY / 'StartBoardProof.lean'
GATE = GEOMETRY / 'verify_start_board_release.py'
ANNEAL = Path('polyfish-rs/verification/anneal')
COMPLETION = ANNEAL / 'mapgen_aeneas_completion.py'
BINDING = ANNEAL / 'mapgen_start_board_binding.py'


class StartBoardClaimTests:
    def test_start_board_requires_exact_seeded_scope(self):
        for old, new in (
            ('composition terminates for Drylands, exactly two tribe entries,', 'composition terminates for all map types,'),
            ('on each call. Every signed 64-bit seed', 'on each call. Every signed 32-bit seed'),
            ('The tag callback must successfully return `"capital"`\n  on each call.',
             'The tag callback may return any tag.'),
            ('11, 14, 16, 18, 20, and 30. The tag callback', 'any positive width. The tag callback'),
            ("state is valid and equals the selector's\n  state after its draws.", 'state may change after selection.'),
            ('Later generator phases and the returned `GameState` are outside the proof.',
             'The proof covers the returned `GameState`.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')
        self.assert_rejected(
            SHEET, 'Drylands duel capital initialization,\nquadrant score filtering,',
            'quadrant score filtering,', 'Aeneas compilation scope',
        )

    def test_start_board_requires_bound_calls_and_theorems(self):
        for path, old, new, diagnostic in (
            (SHEET, '[`StartBoardProof.initializeFromSeed_exact`]', '[`StartBoardProof.initialize_drylands_duel`]',
             'The start-board claim must link the production entries'),
            (GENERATOR, 'start_board::rng_seed(settings.seed)', 'start_board::rng_seed(0)',
             "The start-board claim requires the production generator's initial call and callbacks"),
            (SOURCE, 'seed as i32', '0',
             'Reviewed production start-board source changed'),
            (SOURCE, 'MapType::Drylands | MapType::Lakes', 'MapType::Lakes',
             'Reviewed production start-board source changed'),
            (PROOF, 'seed.val.bmod 4294967296', 'seed.val.bmod 2147483648',
             'Reviewed start-board theorem or premises changed'),
            (PROOF, 'htribes : tribes.length = 2', 'htribes : tribes.length = 1',
             'Reviewed start-board theorem or premises changed'),
            (PROOF, 'htag : tag.call tagState () = ok "capital"', 'htag : tag.call tagState () = ok "village"',
             'Reviewed start-board theorem or premises changed'),
            (PROOF, '#print axioms initializeFromSeed_exact', '',
             'Every start-board theorem must have exactly one Lean axiom audit'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_start_board_requires_capture_mutation_and_current_completion(self):
        for path, old, new, diagnostic in (
            (GATE, 'dependencies = require_dependencies(args, commit)', 'dependencies = []',
             'Reviewed release start-board capture, proof or mutation binding changed'),
            (GATE, "'--locked', '--release', '--target', TARGET", "'--locked', '--target', TARGET",
             'Reviewed release start-board capture, proof or mutation binding changed'),
            (GATE, 'compile_proof(args, baseline, lean_env, PROOF, THEOREMS)', 'pass',
             'Reviewed release start-board capture, proof or mutation binding changed'),
            (GATE, 'expected_errors=("\'change\' tactic failed", \'quadrant_capitals.select\')', 'expected_errors=()',
             'Reviewed release start-board capture, proof or mutation binding changed'),
            (BINDING, 'return prefix.count(boundary) == 1', 'return True',
             'Reviewed start-board source, capture or proof helper changed'),
            (COMPLETION, "        'aeneas-start-board-release-evidence',\n", '',
             'The start-board claim requires current-attempt release completion evidence'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)
