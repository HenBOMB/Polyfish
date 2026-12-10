import re
from pathlib import Path
from unittest.mock import patch

from check_mapgen_claims import LINK, check_lean_audits
from mapgen_aeneas_completion import LANES
from mapgen_claim_mutation_tests import verified_claim_span
from mapgen_post_settlement_binding import POST_SETTLEMENT_GATE, POST_SETTLEMENT_PROOF, check_post_settlement_binding
from mapgen_release_village_binding import RELEASE_VILLAGE_EVIDENCE


SHEET = Path('Specifications/mapgen.md')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
RELEASE = GEOMETRY / 'verify_village_release.py'
WORKFLOW = Path('.github/workflows/aeneas-geometry.yml')
CLAIM = f'[{POST_SETTLEMENT_GATE}]('


class PostSettlementClaimTests:
    def test_post_settlement_requires_exact_sequence_and_premises(self):
        for before, after in (
            ('the pinned Cargo release configuration', 'the pinned Cargo development configuration'),
            ('the concrete settlement-resource visit, then fairness, then primary trimming',
             'an arbitrary visit, then primary trimming, then fairness'),
            ('The late-feature adapter is an opaque call represented by a supplied operation.',
             'The proof verifies the actual late-feature adapter and its callbacks.'),
            ('The equality includes modeled failures', 'The equality assumes success'),
            ('When the supplied capital slice has at least two entries', 'For any supplied capital slice'),
            ('If the captured scorer succeeds for every supplied center', 'Without a scorer success premise'),
            ("the score vector's center indices equal the capital list in order, including duplicates.",
             'the score vector equals the exact Rust resource values at all centers.'),
            ('Given the first score from slot zero', 'Given an arbitrary first value'),
            ('under signed 32-bit wrapping arithmetic', 'in mathematical integers'),
            ('the injection step advances the slot with the same tile slice and RNG.',
             'the entire continuation leaves the tile slice and RNG unchanged.'),
            ('The models assume successful vector and string allocation.', 'The models cover allocation failure.'),
            ('the renderer that compares reused generated declaration bodies and links the reviewed external calls.',
             'a verified Rust-to-Lean compiler.'),
            ('The generator binding verifies the reviewed call and its arguments in source.',
             'The proof establishes generator runtime reachability for the call.'),
        ):
            with self.subTest(before=before):
                self.assert_rejected(SHEET, before, after, 'reviewed wording', claim=CLAIM)

    def test_post_settlement_binds_source_renderer_proofs_and_controls(self):
        for before, after in (
            ('[`SettlementResourceBridge.visit_all_exact`]', '[Assumed settlement visit]'),
            ('[`PostSettlementOrder.exact_order_concrete_visit`]', '[Unbound concrete visit]'),
            ('[Reviewed UTF-8 byte models]', '[Unbound string models]'),
            ('[Continuation capture validator and renderer]', '[Unbound renderer]'),
            ('[Reviewed continuation dispatch]', '[Unbound caller]'),
        ):
            with self.subTest(before=before):
                self.assert_rejected(SHEET, before, after, 'must link the production operations', claim=CLAIM)
        self.assert_rejected(GEOMETRY / POST_SETTLEMENT_PROOF,
                             '#print axioms exact_order_concrete_visit\n', '',
                             'Reviewed post-settlement proof or renderer changed')
        self.assert_rejected(RELEASE,
                             '        check_post_settlement(args, commit, source_bytes, env, bridge_env, baseline, scratch)',
                             '        pass', 'Reviewed release village capture')
        text = (self.repo / SHEET).read_text(encoding='utf-8')
        start, end = verified_claim_span(text, CLAIM)
        self.assert_rejected(SHEET, text[start:end], '', 'Reviewed wording must match the verified claims', claim=CLAIM)
        self.assert_rejected(SHEET, 'captured post-settlement continuation,', '', 'Aeneas compilation scope')

    def test_post_settlement_requires_current_attempt_release_rng_worker(self):
        sheet = self.repo / SHEET
        content = sheet.read_text(encoding='utf-8')
        start, end = verified_claim_span(content, CLAIM)
        links = [(label, (sheet.parent / relative).resolve())
                 for label, relative in re.findall(LINK, content[start:end])]
        wrong_worker = {
            'release-rng': tuple(name for name in LANES['release-rng'] if name != RELEASE_VILLAGE_EVIDENCE),
            'release-independent': (*LANES['release-independent'], RELEASE_VILLAGE_EVIDENCE),
        }
        with patch.dict(LANES, wrong_worker):
            with self.assertRaisesRegex(ValueError, 'current-attempt release-rng evidence'):
                check_post_settlement_binding(links, self.repo, self.repo / RELEASE, self.repo / WORKFLOW,
                                              check_lean_audits)
