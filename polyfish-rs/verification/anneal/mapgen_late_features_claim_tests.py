import re
from pathlib import Path
from unittest.mock import patch

from check_mapgen_claims import LINK, check_lean_audits
from mapgen_late_features_binding import LANES, LATE_FEATURE_GATE, check_late_features_binding


SHEET = Path('Specifications/mapgen.md')
ANNEAL = Path('polyfish-rs/verification/anneal')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
RELEASE = GEOMETRY / 'verify_village_release.py'
WORKFLOW = Path('.github/workflows/aeneas-geometry.yml')
CLAIM = f'[{LATE_FEATURE_GATE}]'


class LateFeaturesClaimTests:
    def test_late_feature_claim_requires_exact_order_and_preservation_premises(self):
        for old, new in (
            ('then the supplied starfish count callback, then the starfish helper',
             'then the starfish helper, then the supplied starfish count callback'),
            ('failures at any stage.', 'successful calls.'),
            ('land\n  flags, and placement draw-validity predicate.', 'and land flags.'),
            ('from 0 to 1 in the placement', 'from 0 to any positive value in the placement'),
            ('complete finished tile recorded there.', 'finished tile tag recorded there.'),
            ('ruin limit must be zero', 'ruin limit may be positive'),
            ('the count callback must succeed with the supplied starfish count.', 'the starfish count is arbitrary.'),
            ('return an in-bounds index, and leave a valid state.', 'return an in-bounds index.'),
            ('at version 114 and above the lighthouse tag callback', 'at every version the lighthouse tag callback'),
            ('callback text. A separate whole-generator source check guards the enclosing code.',
             'callback execution. A separate whole-generator proof verifies invocation.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=CLAIM)

    def test_late_feature_claim_requires_audited_theorems_and_source_binding(self):
        diagnostic = 'must link its source, audited theorems and both capture gates'
        for path, old, new, expected in (
            (SHEET, '[`LateFeatures.place_exact`]', '[`LateFeatures.place_in_order`]', diagnostic),
            (SHEET, '[Late-feature sequencer development Aeneas gate]', '[Development gate]', diagnostic),
            (GEOMETRY / 'LateFeaturesOrder.lean', '#print axioms place_exact', '',
             'Every late-feature sequencer theorem must have exactly one Lean axiom audit'),
            (GEOMETRY / 'LateFeaturesProof.lean', '#print axioms place_preserves_selected', '',
             'Every late-feature sequencer theorem must have exactly one Lean axiom audit'),
            (ANNEAL / 'mapgen_late_features_source.py', 'import hashlib\n', 'import hashlib\n\n# Source check.\n',
             'Reviewed late-feature source, capture or completion binding changed in mapgen_late_features_source.py'),
            (GEOMETRY / 'development_capture.py', "DEVELOPMENT_TARGET = 'x86_64-unknown-linux-gnu'",
             "DEVELOPMENT_TARGET = 'aarch64-unknown-linux-gnu'",
             'Reviewed float capture, translation or audit changed in ../geometry/development_capture.py'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, expected, claim=CLAIM if path == SHEET else None)

    def test_late_feature_claim_requires_current_evidence_from_both_workers(self):
        sheet = self.repo / SHEET
        claim = next(paragraph for paragraph in sheet.read_text().split('\n\n') if CLAIM in paragraph)
        links = [(label, (sheet.parent / relative).resolve()) for label, relative in re.findall(LINK, claim)]
        for lane, evidence in (
            ('development', 'aeneas-village-placement-evidence'),
            ('release-rng', 'aeneas-village-release-evidence'),
        ):
            wrong_lane = {
                lane: tuple(name for name in LANES[lane] if name != evidence),
                'release-independent': (*LANES['release-independent'], evidence),
            }
            with self.subTest(lane=lane), patch.dict(LANES, wrong_lane):
                with self.assertRaisesRegex(ValueError, f'current-attempt {lane} evidence'):
                    check_late_features_binding(links, self.repo, self.repo / RELEASE, self.repo / WORKFLOW,
                                                check_lean_audits)
