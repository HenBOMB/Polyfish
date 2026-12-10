from pathlib import Path

from check_mapgen_claims import PROOF_LEDGER as SHEET

RUST = Path('polyfish-rs/src')
SOURCE = RUST / 'mapgen/quadrant_capitals.rs'
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
PROOF = GEOMETRY / 'QuadrantScoreProof.lean'
GATE = GEOMETRY / 'verify_quadrant_scores_release.py'
COMPLETION = Path('polyfish-rs/verification/anneal/mapgen_aeneas_completion.py')


class QuadrantScoresClaimTests:
    def test_quadrant_scores_require_the_reviewed_premises(self):
        for old, new in (
            ('terminates for a square board of width 2\n  through 30',
             'terminates for a square board of any width'),
            ('a 2×2 quadrant grid with span `floor(width / 2)`', 'any quadrant grid and span'),
            ('capital slice whose indices satisfy `0 ≤ index < width²`', 'capital slice with any indices'),
            ('If at least one of the four IDs is unused, the', 'For any used-flag array, the'),
            ('nonempty subsequence of the unused IDs', 'list containing all unused IDs'),
            ("Exact score magnitudes, the outer selector's flag updates\n"
             '  and RNG draws, and generator execution remain separate proof obligations.',
             'The generator always produces two distinct capitals.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')
        self.assert_rejected(
            SHEET, 'structure tag classification, quadrant candidate scoring,',
            'structure tag classification,', 'Aeneas compilation scope',
        )

    def test_quadrant_scores_require_bound_sources_theorems_and_gate(self):
        for path, old, new, diagnostic in (
            (SHEET, '`QuadrantScoreProof.candidates_nonempty`', '`QuadrantScoreProof.score_scan`',
             'must link the production entries'),
            (SOURCE, 'if !used[quad as usize] {', 'if used[quad as usize] {',
             'Reviewed quadrant score production entry changed: `quadrant_capitals::candidates`'),
            (RUST / 'functions.rs', 'dx * dx + dy * dy', 'dx + dy',
             'Reviewed quadrant score production entry changed: `get_squared_euclidean_distance`'),
            (PROOF, '#print axioms candidates_nonempty', '',
             'Every quadrant score theorem must have exactly one Lean axiom audit'),
            (PROOF, 'used.val[quad]? = some false) :', 'used.val[quad]? = some true) :',
             'Reviewed quadrant score contract changed'),
            (GATE, "replacement=b'if used[quad as usize] {'", "replacement=b'if !used[quad as usize] {'",
             'Reviewed release quadrant score capture, proof or mutation binding changed'),
            (GEOMETRY / 'verify_village_placement.py', 'check_axioms(output, audits)', 'pass',
             'Reviewed village loop capture, translation or audit changed'),
            (COMPLETION, "        'aeneas-quadrant-scores-release-evidence',\n", '',
             'The quadrant score claim requires current-attempt release completion evidence'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_quadrant_scores_do_not_bind_the_outer_choice(self):
        self.assert_rejected(
            SOURCE, 'draw(0, quad_count)', 'draw(0, quad_count - 1)',
            'Reviewed quadrant selector production entry changed',
        )
