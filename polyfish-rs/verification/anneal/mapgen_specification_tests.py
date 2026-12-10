import re

from mapgen_specification import SPECIFICATION, read_properties


class PublicSpecificationTests:
    def unverified_heading(self, content):
        heading = re.search(r'^[0-9]+[.)] \*\*(?:TODO|In progress \([0-9]+%\)) — [^*\n]+\*\*', content, re.M)
        self.assertIsNotNone(heading)
        return heading.group()

    def test_public_specification_requires_numbered_and_labeled_properties(self):
        content = (self.repo / SPECIFICATION).read_text(encoding='utf-8')
        heading = self.unverified_heading(content)
        number, _ = heading.split(maxsplit=1)
        for replacement in (
            f'{number} **Unverified property.**',
            f'{number} **TODO — Unverified property.** **In progress (10%) — Duplicate status.**',
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(SPECIFICATION, heading, replacement,
                                     'one explicit Verified, In progress, or TODO status')
        self.assert_rejected(SPECIFICATION, heading, '0. **TODO — Unverified property.**',
                             'numbered consecutively from 1')
        count = len(read_properties(content))
        extra_properties = ''.join(
            f'\n{number}. **TODO — Extra property.** Define it.' for number in range(count + 1, 22)
        )
        self.assert_rejected(SPECIFICATION, content, content.rstrip() + extra_properties, '1 to 20 numbered properties')

    def test_public_specification_requires_a_percentage_only_for_in_progress(self):
        content = (self.repo / SPECIFICATION).read_text(encoding='utf-8')
        heading = self.unverified_heading(content)
        number, _ = heading.split(maxsplit=1)
        for label in ('In progress', 'In progress (0%)', 'In progress (100%)', 'In progress (-5%)',
                      'In progress (05%)', 'In progress (5.5%)', 'In progress (10)'):
            with self.subTest(label=label):
                self.assert_rejected(SPECIFICATION, heading, f'{number} **{label} — Unverified property.**',
                                     'needs a progress percentage from 1% to 99%')
        for label in ('TODO (0%)', 'Verified (100%)'):
            with self.subTest(label=label):
                self.assert_rejected(SPECIFICATION, heading, f'{number} **{label} — Unverified property.**',
                                     'can only include a percentage with In progress')

    def test_public_specification_requires_the_reviewed_claims_and_links(self):
        content = (self.repo / SPECIFICATION).read_text(encoding='utf-8')
        heading = self.unverified_heading(content)
        number, _ = heading.split(maxsplit=1)
        for before, after in (
            (heading, f'{number} **Verified — Unverified property.**'),
            ('This does not prove where capitals are ultimately placed.',
             'This also proves where capitals are ultimately placed.'),
            ('[proof](../polyfish-rs/verification/anneal/village-spacing/Proof.lean)', ''),
            ('[proof](../polyfish-rs/verification/anneal/tile-rotation/Proof.lean)',
             '[proof](../polyfish-rs/verification/anneal/village-spacing/Proof.lean)'),
        ):
            with self.subTest(before=before):
                self.assert_rejected(SPECIFICATION, before, after, 'unique reviewed wording and Lean links')
        rotation = re.search(r'\*\*Verified — Rotation decision\.\*\*[^\n]*(?:\n[ \t][^\n]*)*', content)
        self.assertIsNotNone(rotation)
        self.assert_rejected(SPECIFICATION, rotation.group(),
                             '**In progress (99%) — Rotation decision.** Prove the index rotation.',
                             'missing a reviewed Verified property')

    def test_public_specification_rejects_proof_links_for_unverified_properties(self):
        content = (self.repo / SPECIFICATION).read_text(encoding='utf-8')
        heading = self.unverified_heading(content)
        number, _ = heading.split(maxsplit=1)
        for label in ('TODO', 'In progress (25%)'):
            with self.subTest(label=label):
                self.assert_rejected(
                    SPECIFICATION, heading,
                    f'{number} **{label} — Unverified property.** '
                    '[Partial proof](../polyfish-rs/verification/anneal/capital-quadrants/Proof.lean)',
                    'cannot include Lean proof links',
                )

    def test_public_specification_allows_reflow_and_unverified_edits(self):
        path = self.repo / SPECIFICATION
        original = path.read_text(encoding='utf-8')
        heading = self.unverified_heading(original)
        number, _ = heading.split(maxsplit=1)
        reflowed = original.replace('This does not prove where capitals', 'This does not prove\n   where capitals')
        try:
            for label in ('TODO', 'In progress (1%)', 'In progress (99%)'):
                with self.subTest(label=label):
                    mutated = reflowed.replace(heading, f'{number} **{label} — Changed property.**')
                    self.assertNotEqual(mutated, original)
                    path.write_text(mutated, encoding='utf-8')
                    result = self.run_checker()
                    self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            path.write_text(original, encoding='utf-8')
