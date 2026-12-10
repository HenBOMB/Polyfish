from pathlib import Path


SHEET = Path('Specifications/mapgen.md')
SOURCE = Path('polyfish-rs/src/mapgen/quadrant_capitals.rs')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
PROOF = GEOMETRY / 'QuadrantFilterProof.lean'
GATE = GEOMETRY / 'verify_quadrant_filter_release.py'
WORKFLOW_COMPLETION = Path('polyfish-rs/verification/anneal/mapgen_aeneas_completion.py')


class QuadrantFilterClaimTests:
    def test_quadrant_filter_requires_reviewed_scope(self):
        for old, new in (
            ('`x86_64-unknown-linux-gnu` with default features,\n  `quadrant_capitals::filter_candidates`',
             '`x86_64-unknown-linux-gnu` with all features,\n  `quadrant_capitals::filter_candidates`'),
            ('and every signed 32-bit threshold.', 'and every signed 64-bit threshold.'),
            ('greater than or equal to\n  the threshold', 'strictly greater than\n  the threshold'),
            ('preserving input order and repetitions.', 'in sorted order with duplicates removed.'),
            ('Computing the supplied\n  scores and threshold, choosing or sampling a quadrant, and generator execution\n'
             '  are separate proof obligations.', 'The generator always produces a valid quadrant.'),
            ('Aeneas, and its integer and vector models. The vector model assumes\n  successful allocation.',
             'Aeneas, and its integer and vector models. Allocation can fail.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')
        self.assert_rejected(
            SHEET, 'quadrant score filtering, capital writes, and post-terrain village release claims apply',
            'capital writes and post-terrain village release claims apply', 'Aeneas compilation scope',
        )

    def test_quadrant_filter_requires_bound_source_and_evidence(self):
        for path, old, new, diagnostic in (
            (SHEET, '`QuadrantFilterProof.filter_retains_witness`', '`QuadrantFilterProof.filter_exact`',
             'must link the production filter'),
            (SOURCE, 'if dist >= threshold {', 'if dist > threshold {',
             'Reviewed production quadrant filter changed'),
            (PROOF, '#print axioms filter_retains_witness', '',
             'Every quadrant filter theorem must have exactly one Lean axiom audit'),
            (PROOF, 'decide (row.2 ≥ threshold)', 'decide (row.2 > threshold)',
             'Reviewed quadrant filter contract changed'),
            (GATE, "'if dist > threshold'))", "'if dist >= threshold'))",
             'Reviewed release quadrant filter capture, proof or mutation binding changed'),
            (WORKFLOW_COMPLETION, "        'aeneas-quadrant-filter-release-evidence',\n", '',
             'The quadrant filter claim requires current-attempt release completion evidence'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_quadrant_filter_does_not_bind_score_computation(self):
        path = self.repo / SOURCE
        content = path.read_text(encoding='utf-8')
        original = 'filter_candidates(scores, max_min_dist / 2)'
        self.assertIn(original, content)
        path.write_text(content.replace(original, 'filter_candidates(scores, max_min_dist / 3)', 1), encoding='utf-8')
        try:
            result = self.run_checker()
        finally:
            path.write_text(content, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
