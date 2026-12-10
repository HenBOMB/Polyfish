import re
from pathlib import Path
from unittest.mock import patch

from check_mapgen_claims import LINK, check_lean_audits
from mapgen_aeneas_completion import LANES
from mapgen_claim_mutation_tests import verified_claim_span
from mapgen_post_settlement_binding import (
    POST_SETTLEMENT_GATE, POST_SETTLEMENT_PROOF, check_post_settlement_binding,
    PRESERVATION_GATE, PRESERVATION_PROOF, check_post_settlement_preservation_binding,
)
from mapgen_release_village_binding import RELEASE_VILLAGE_EVIDENCE


SHEET = Path('Specifications/mapgen.md')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
RELEASE = GEOMETRY / 'verify_village_release.py'
WORKFLOW = Path('.github/workflows/aeneas-geometry.yml')
CLAIM = f'[{POST_SETTLEMENT_GATE}]('
PRESERVATION = f'[{PRESERVATION_GATE}]('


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

    def test_post_settlement_preservation_requires_reviewed_hypotheses(self):
        for before, after in (
            ('with default features,', 'with every feature,'),
            ('the concrete settlement-resource visit, fairness, and primary trimming in order,',
             'an assumed settlement-resource callback and arbitrarily ordered fairness and primary trimming,'),
            ('width must be 1 through 30', 'width must be positive'),
            ('placement input tile slice, and placement output settlement slice must each have that length.',
             'placement input tile slice, and placement output settlement slice may have different lengths.'),
            ('A supplied `BoardVillagePlacement.phaseResult`', 'An arbitrary placement output'),
            ("prefix uses that result's output settlement slice.", "prefix uses that result's input settlement slice."),
            ('The input resource RNG must be valid.', 'The input resource RNG may be invalid.'),
            ('continuation input must contain the same complete tile as the placement output.',
             'continuation input must contain the same village tag as the placement output.'),
            ('capital index must point to a status-2 entry in the supplied pre-placement settlement slice.',
             'capital index may point to a status-1 entry in the supplied post-placement settlement slice.'),
            ('Each present continuation input tag must have UTF-8 byte length at most `usize::MAX`.',
             'The continuation input may have arbitrary tag byte lengths.'),
            ('trim board and every board reached by successful trim loop iterations.',
             'trim board only.'),
            ('Every slot whose status changed from 0 to 1 retains the complete tile from the placement output.',
             'Every occupied slot of the final board retains its tile from the placement output.'),
            ('The vector and string models assume successful allocation.', 'Allocation cannot fail.'),
            ('The generator binding checks the reviewed `generate_map` call, its arguments, and the enclosing source text.',
             'The generator binding proves runtime reachability.'),
            ('The opaque late dispatch follows the proved prefix.', 'The proof executes the concrete late dispatch.'),
            ('the returned `GameState`, including real `IndexMap` lookup, remain separate proof obligations.',
             'the returned `GameState` and lookup are covered by this proof.'),
        ):
            with self.subTest(before=before):
                self.assert_rejected(SHEET, before, after, 'reviewed wording', claim=PRESERVATION)
        self.assert_rejected(SHEET, 'captured preservation through primary trimming,', '', 'Aeneas compilation scope')

    def test_post_settlement_preservation_requires_proof_sources_and_mutations(self):
        for before, after in (
            ('[`BoardVillagePlacement.phaseResult`]', '[Any earlier board]'),
            ('[`PostSettlementCarry.captured_run_through_trim`]', '[Unbound sequential model]'),
            ('[`PostSettlementTrim.trim_all_carries`]', '[Assumed trim callback]'),
        ):
            with self.subTest(before=before):
                self.assert_rejected(SHEET, before, after, 'must link the placement premise', claim=PRESERVATION)
        for path, before, after, diagnostic in (
            (GEOMETRY / PRESERVATION_PROOF, '#print axioms newly_marked_villages_through_trim\n', '',
             'Every post-settlement preservation theorem must have exactly one Lean axiom audit'),
            (GEOMETRY / 'PostSettlementTrim.lean', '#print axioms succeeds\n', '',
             'Every post-settlement preservation theorem must have exactly one Lean axiom audit'),
            (GEOMETRY / 'PostSettlementScores.lean', 'score.val ≤ 100 ⦄ := by', 'score.val ≤ 101 ⦄ := by',
             'Reviewed post-settlement preservation proof dependency changed in PostSettlementScores.lean'),
            (GEOMETRY / PRESERVATION_PROOF, 'result.2.val[pos]? = phaseOutput.1.val[pos]? ⦄ := by',
             'result.2.val[pos]?.map GenTile.above = phaseOutput.1.val[pos]?.map GenTile.above ⦄ := by',
             'Reviewed post-settlement preservation proof dependency changed in PostSettlementCarry.lean'),
            (RELEASE, '        compile_proof(args, dest, lean_env, module, theorems)\n\n    first =',
             '        pass\n\n    first =', 'Reviewed release village capture'),
            (RELEASE, 'map[0].above = None;', 'map[1].above = None;', 'Reviewed release village capture'),
        ):
            with self.subTest(path=path, before=before):
                self.assert_rejected(path, before, after, diagnostic)

    def test_post_settlement_preservation_requires_current_attempt_release_rng_worker(self):
        sheet = self.repo / SHEET
        content = sheet.read_text(encoding='utf-8')
        start, end = verified_claim_span(content, PRESERVATION)
        links = [(label, (sheet.parent / relative).resolve())
                 for label, relative in re.findall(LINK, content[start:end])]
        wrong_worker = {
            'release-rng': tuple(name for name in LANES['release-rng'] if name != RELEASE_VILLAGE_EVIDENCE),
            'release-independent': (*LANES['release-independent'], RELEASE_VILLAGE_EVIDENCE),
        }
        with patch.dict(LANES, wrong_worker):
            with self.assertRaisesRegex(ValueError, 'current-attempt release-rng evidence'):
                check_post_settlement_preservation_binding(links, self.repo, self.repo / RELEASE, self.repo / WORKFLOW,
                                                           check_lean_audits)
