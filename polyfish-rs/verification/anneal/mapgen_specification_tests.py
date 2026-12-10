import re

from mapgen_specification import SPECIFICATION, read_properties


class PublicSpecificationTests:
    def test_public_specification_requires_numbered_and_labeled_properties(self):
        self.assert_rejected(SPECIFICATION, '1. **TODO — Supported settings.**',
                             '1. **Supported settings.**', 'one explicit Verified or TODO status')
        self.assert_rejected(SPECIFICATION, '1. **TODO — Supported settings.**',
                             '0. **TODO — Supported settings.**', 'numbered consecutively from 1')
        content = (self.repo / SPECIFICATION).read_text(encoding='utf-8')
        count = len(read_properties(content))
        extra_properties = ''.join(
            f'\n{number}. **TODO — Extra property.** Define it.' for number in range(count + 1, 22)
        )
        self.assert_rejected(SPECIFICATION, content, content.rstrip() + extra_properties, '1 to 20 numbered properties')

    def test_public_specification_requires_the_reviewed_claims_and_links(self):
        for before, after in (
            ('**TODO — Capital placement.**', '**Verified — Capital placement.**'),
            ('This does not prove where capitals are ultimately placed.',
             'This also proves where capitals are ultimately placed.'),
            ('[proof](../polyfish-rs/verification/anneal/village-spacing/Proof.lean)', ''),
            ('[proof](../polyfish-rs/verification/anneal/tile-rotation/Proof.lean)',
             '[proof](../polyfish-rs/verification/anneal/village-spacing/Proof.lean)'),
        ):
            with self.subTest(before=before):
                self.assert_rejected(SPECIFICATION, before, after, 'unique reviewed wording and Lean links')
        self.assert_rejected(
            SPECIFICATION, '**TODO — Capital placement.**',
            '**TODO — Capital placement.** '
            '[Partial proof](../polyfish-rs/verification/anneal/capital-quadrants/Proof.lean)',
            'TODO and cannot include Lean proof links',
        )
        content = (self.repo / SPECIFICATION).read_text(encoding='utf-8')
        rotation = re.search(r'\*\*Verified — Rotation decision\.\*\*[^\n]*(?:\n[ \t][^\n]*)*', content)
        self.assertIsNotNone(rotation)
        self.assert_rejected(SPECIFICATION, rotation.group(),
                             '**TODO — Rotation decision.** Prove the index rotation.',
                             'missing a reviewed Verified property')

    def test_public_specification_allows_reflow_and_todo_edits(self):
        path = self.repo / SPECIFICATION
        original = path.read_text(encoding='utf-8')
        mutated = original.replace('This does not prove where capitals', 'This does not prove\n   where capitals')
        mutated = mutated.replace('Define the valid board sizes', 'Specify the supported board sizes')
        self.assertNotEqual(mutated, original)
        path.write_text(mutated, encoding='utf-8')
        try:
            result = self.run_checker()
            self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            path.write_text(original, encoding='utf-8')
