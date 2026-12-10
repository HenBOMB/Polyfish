import re
from pathlib import Path
from unittest.mock import patch

from check_mapgen_claims import LINK, check_lean_audits
from mapgen_claim_mutation_tests import verified_claim_span
from mapgen_settlement_resource_loop_binding import (
    BRIDGE_GATE, BRIDGE_PROOF, check_settlement_resource_bridge_binding,
    LANES, RELEASE_VILLAGE_EVIDENCE, SETTLEMENT_RESOURCE_LOOP_GATE, check_settlement_resource_loop_binding,
)


SHEET = Path('Specifications/mapgen.md')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
RELEASE = GEOMETRY / 'verify_village_release.py'
WORKFLOW = Path('.github/workflows/aeneas-geometry.yml')
CLAIM = f'[{SETTLEMENT_RESOURCE_LOOP_GATE}]('
BRIDGE_CLAIM = f'[{BRIDGE_GATE}]('


class SettlementResourceLoopClaimTests:
    def test_settlement_resource_loop_preserves_scope_and_premises(self):
        for original, replacement in (
            ('width 1 through 30', 'any width'),
            ('and a supplied status slice of that length,', 'and a status slice of arbitrary length,'),
            ('`settlement_resources::visit_center` call is opaque.',
             '`settlement_resources::visit_center` call is proved in that slice.'),
            ('model of the borrowed mutable callback is an explicit premise.',
             'model of the borrowed mutable callback follows from the capture.'),
            ('takes the equality as an input for an arbitrary supplied visit.',
             'proves the equality for every supplied visit.'),
            ('both the updated tile slice and the updated RNG.', 'only the updated tile slice.'),
            ('of length `width²` with representable tags and valid RNG,', 'with any length, tags and RNG,'),
            ('the full contents of each tile tagged on entry,', 'the original tags alone,'),
            ('The vector and string models assume successful allocation of the center vector, site vectors and owned tags.',
             'The result permits allocation failure.'),
            ('at most `usize::MAX`.', 'of any length.'),
            ('standard-library `f32::from_bits` semantics.', 'arbitrary float conversion.'),
            ('and turns the opaque visit into a parameter.', 'and proves the opaque visit body.'),
            ('The `generate_map` binding checks the call and its arguments and the route to the explicit-state writer in source.',
             'The `generate_map` binding proves the call executes with these arguments.'),
            ('equals the settlement-visit section of `EarlyResourceCarry`', 'equals all of `EarlyResourceCarry`'),
        ):
            with self.subTest(original=original):
                self.assert_rejected(SHEET, original, replacement, 'reviewed wording', claim=CLAIM)
        self.assert_rejected(SHEET, 'settlement resource loop ordering and modeled carry,', '',
                             'Aeneas compilation scope')

    def test_settlement_resource_loop_binds_opaque_call_proofs_and_renderer(self):
        self.assert_rejected(SHEET, '[Opaque `settlement_resources::visit_center`]', '[Proved visit body]',
                             'must link its source, opaque visit, proofs and release gate', claim=CLAIM)
        self.assert_rejected(SHEET, '[`SettlementResourceLoop.visit_all_modeled_carry`]', '[Unconditional carry]',
                             'must link its source, opaque visit, proofs and release gate', claim=CLAIM)
        self.assert_rejected(GEOMETRY / 'SettlementResourceLoopProof.lean',
                             'visit board center width state = modeledVisitCenter board center width state', 'True',
                             'Reviewed settlement resource loop dependency changed in SettlementResourceLoopProof.lean')
        self.assert_rejected(GEOMETRY / 'render_settlement_resource_loop.py',
                             "'crate::mapgen::settlement_resources::visit_center'",
                             "'crate::mapgen::resources::visit_settlement'",
                             'Reviewed settlement resource loop dependency changed in render_settlement_resource_loop.py')

    def test_settlement_resource_loop_requires_current_release_rng_worker(self):
        sheet = self.repo / SHEET
        content = sheet.read_text(encoding='utf-8')
        evidence = RELEASE_VILLAGE_EVIDENCE
        wrong_worker = {
            'release-rng': tuple(name for name in LANES['release-rng'] if name != evidence),
            'release-independent': (*LANES['release-independent'], evidence),
        }
        for claim, check in ((CLAIM, check_settlement_resource_loop_binding),
                             (BRIDGE_CLAIM, check_settlement_resource_bridge_binding)):
            start, end = verified_claim_span(content, claim)
            links = [(label, (sheet.parent / relative).resolve())
                     for label, relative in re.findall(LINK, content[start:end])]
            with self.subTest(claim=claim), patch.dict(LANES, wrong_worker):
                with self.assertRaisesRegex(ValueError, 'current-attempt release-rng evidence'):
                    check(links, self.repo, self.repo / RELEASE, self.repo / WORKFLOW, check_lean_audits)

    def test_settlement_resource_bridge_requires_exact_contract(self):
        for original, replacement in (
            ('the pinned Cargo release configuration', 'the pinned Cargo development configuration'),
            ('the concrete `visit_center` and `resources::visit_settlement_with_roll`.',
             'an arbitrary supplied visit.'),
            ('passes the RNG and count from radius one to radius two.', 'resets the count between the radii.'),
            ('historical `FnMut` reference model, including the tile slice, RNG and local count.',
             'pre-refactor generator on all inputs.'),
            ('These equalities include modeled failures.', 'These equalities assume success.'),
            ('for this concrete instance.', 'for every supplied callback.'),
            ('For width 1 through 30,', 'For any width,'),
            ('status slices must each have that length.', 'status slices may differ in length.'),
            ('The initial resource RNG must be valid,', 'The initial resource RNG is unrestricted,'),
            ('UTF-8 byte length at most `usize::MAX`.', 'any UTF-8 byte length.'),
            ('The vector and string models assume successful allocation', 'The vector and string models allow allocation failure'),
            ('full contents of each tile tagged on entry,', 'original tags alone,'),
            ('`{fruit, crop, spores, game, metal, fish}`.', '`{fruit, crop, spores, game, metal, fish, village}`.'),
            ('links their calls to the checked preparation, square geometry, collector and chooser models',
             'proves all Rust library calls directly'),
            ('standard-library `f32::from_bits` semantics.', 'arbitrary float conversion.'),
            ('Runtime reachability with the actual board, status slice and resource RNG,',
             'The proof covers actual runtime reachability with the board, status slice and RNG.'),
        ):
            with self.subTest(original=original):
                self.assert_rejected(SHEET, original, replacement, 'reviewed wording', claim=BRIDGE_CLAIM)
        self.assert_rejected(SHEET, 'concrete settlement resource bridge and carry,', '', 'Aeneas compilation scope')

    def test_settlement_resource_bridge_requires_reviewed_evidence(self):
        for old, new in (
            ('[Concrete `settlement_resources::visit_center`]', '[Opaque visit]'),
            ('[Reference `resources::visit_settlement`]', '[Verified former generator]'),
            ('[`SettlementResourceBridge.visit_center_exact`]', '[Assumed callback equality]'),
            ('[Concrete capture validator and renderer]', '[Unreviewed renderer]'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'must link its production and reference writers', claim=BRIDGE_CLAIM)
        self.assert_rejected(GEOMETRY / BRIDGE_PROOF, '#print axioms visit_center_exact', '',
                             'Every settlement resource bridge theorem must have exactly one Lean axiom audit')
        self.assert_rejected(GEOMETRY / 'render_settlement_resource_bridge.py',
                             "'crate::dotnet_rng', 'crate::mapgen::resource_chooser'",
                             "'crate::dotnet_rng', 'crate::mapgen::settlement_resources::visit_center'",
                             'Reviewed settlement resource loop dependency changed in render_settlement_resource_bridge.py')
        content = (self.repo / SHEET).read_text(encoding='utf-8')
        start, end = verified_claim_span(content, BRIDGE_CLAIM)
        self.assert_rejected(SHEET, content[start:end], '', 'Reviewed wording must match the verified claims',
                             claim=BRIDGE_CLAIM)
