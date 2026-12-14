import re

from mapgen_specification import SPECIFICATION, read_properties


class PublicSpecificationTests:
    def test_public_v2_witness_and_scope_are_reviewed(self):
        for old, new in (
            ('on distinct, owned tiles adjacent to their capital', 'anywhere on the board'),
            ('in its assigned region', 'on any eligible terrain'),
            ('[Public proofs](../polyfish-rs/verification/aeneas/geometry/V2Public.lean)',
             '[Public proofs](../polyfish-rs/verification/aeneas/geometry/V2Contract.lean)'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SPECIFICATION, old, new, 'unique reviewed wording and Lean links')

    def unverified_row(self, content):
        row = re.search(r'^\| ([0-9]+) \| ([^|]+) \| (?:TODO|In progress \([0-9]+%\)) \| ([^|]+) \|$', content, re.M)
        self.assertIsNotNone(row)
        return row

    def test_public_specification_requires_numbered_and_labeled_properties(self):
        content = (self.repo / SPECIFICATION).read_text(encoding='utf-8')
        row = self.unverified_row(content)
        number = row.group(1)
        for status in ('Unverified', 'TODO **In progress (10%) — Duplicate status.**'):
            with self.subTest(status=status):
                self.assert_rejected(SPECIFICATION, row.group(), f'| {number} | Property | {status} | Details |',
                                     'one explicit Verified, In progress, or TODO status')
        self.assert_rejected(SPECIFICATION, row.group(), '| 0 | Property | TODO | Details |',
                             'numbered consecutively from 1')
        count = len(read_properties(content))
        extra = ''.join(f'\n| {n} | Extra property | TODO | Define it. |' for n in range(count + 1, 22))
        self.assert_rejected(SPECIFICATION, content, content.rstrip() + extra, '1 to 20 numbered properties')
        self.assert_rejected(SPECIFICATION, row.group(), '| malformed row |', 'numbered property rows')
        for replacement in (f'\n{row.group()}', f'    {row.group()}',
                            f'| {number} |   | TODO | Details |',
                            f'| {number} | Property \\| hidden | TODO | Details |'):
            with self.subTest(replacement=replacement):
                self.assert_rejected(SPECIFICATION, row.group(), replacement, 'numbered property rows')

    def test_public_specification_requires_a_percentage_only_for_in_progress(self):
        content = (self.repo / SPECIFICATION).read_text(encoding='utf-8')
        row = self.unverified_row(content)
        for label in ('In progress', 'In progress (0%)', 'In progress (100%)', 'In progress (-5%)',
                      'In progress (05%)', 'In progress (5.5%)', 'In progress (10)'):
            with self.subTest(label=label):
                self.assert_rejected(SPECIFICATION, row.group(), f'| {row.group(1)} | Property | {label} | Details |',
                                     'needs a progress percentage from 1% to 99%')
        for label in ('TODO (0%)', 'Verified (100%)'):
            with self.subTest(label=label):
                self.assert_rejected(SPECIFICATION, row.group(), f'| {row.group(1)} | Property | {label} | Details |',
                                     'can only include a percentage with In progress')

    def test_public_specification_requires_the_reviewed_claims_and_links(self):
        content = (self.repo / SPECIFICATION).read_text(encoding='utf-8')
        row = self.unverified_row(content)
        for before, after in (
            (row.group(), f'| {row.group(1)} | Property | Verified | Details |'),
            ('This does not prove where capitals are ultimately placed.',
             'This also proves where capitals are ultimately placed.'),
            ('[proof](../polyfish-rs/verification/anneal/village-spacing/Proof.lean)', ''),
            ('[proof](../polyfish-rs/verification/anneal/capital-quadrants/Proof.lean)',
             '[proof](../polyfish-rs/verification/anneal/village-spacing/Proof.lean)'),
        ):
            with self.subTest(before=before):
                self.assert_rejected(SPECIFICATION, before, after, 'unique reviewed wording and Lean links')
        capital = re.search(r'^\| 5 \| Capital placement \| Verified \|.*$', content, re.M)
        self.assertIsNotNone(capital)
        self.assert_rejected(SPECIFICATION, capital.group(),
                             '| 5 | Capital placement | In progress (99%) | Verify public generation. |',
                             'missing a reviewed Verified property')

    def test_public_specification_rejects_proof_links_for_unverified_properties(self):
        content = (self.repo / SPECIFICATION).read_text(encoding='utf-8')
        row = self.unverified_row(content)
        for label in ('TODO', 'In progress (25%)'):
            with self.subTest(label=label):
                self.assert_rejected(
                    SPECIFICATION, row.group(),
                    f'| {row.group(1)} | Property | {label} | [Partial proof](../polyfish-rs/verification/anneal/capital-quadrants/Proof.lean) |',
                    'cannot include Lean proof links',
                )

    def test_public_specification_allows_unverified_edits(self):
        path = self.repo / SPECIFICATION
        original = path.read_text(encoding='utf-8')
        row = self.unverified_row(original)
        try:
            for label in ('TODO', 'In progress (1%)', 'In progress (99%)'):
                with self.subTest(label=label):
                    mutated = original.replace(row.group(), f'| {row.group(1)} | Changed property | {label} | Changed details. |')
                    self.assertNotEqual(mutated, original)
                    path.write_text(mutated, encoding='utf-8')
                    result = self.run_checker()
                    self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            path.write_text(original, encoding='utf-8')
