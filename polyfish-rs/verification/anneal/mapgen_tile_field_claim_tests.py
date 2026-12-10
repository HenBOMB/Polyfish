import re
from pathlib import Path
from unittest.mock import patch

from check_mapgen_claims import LINK, check_lean_audits
from mapgen_tile_field_binding import LANES, TILE_FIELD_GATE, check_tile_field_binding


SHEET = Path('Specifications/mapgen.md')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
WORKFLOW = Path('.github/workflows/aeneas-geometry.yml')
RELEASE = GEOMETRY / 'verify_village_release.py'
CLAIM = f'[{TILE_FIELD_GATE}]'


class TileFieldClaimTests:
    def test_tile_field_claim_requires_exact_frames_and_premises(self):
        for old, new in (
            ('development and release captures on x86-64 Linux', 'release captures on every target'),
            ('every slot after erasing the tag.', 'every slot including its original tag.'),
            ('score at most `i32::MAX - 4`, a maximum score below', 'unrestricted scores, with a maximum below'),
            ('return true only at permitted slots.', 'return true at any slot.'),
            ('both slices must match the supplied tile count', 'the tile count may differ from both slice lengths'),
            ('its phases, and preservation in the returned `GameState`.',
             'its phases. The returned `GameState` is proved.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=CLAIM)

    def test_tile_field_claim_requires_audits_and_real_mutation_gate(self):
        for path, old, new, diagnostic in (
            (SHEET, '[`RuinPass.place_preserves_non_tag_and_settled`]', '[`RuinPass.place_preserves_settled_tiles`]',
             'must link its production helpers, audited frames and both capture gates'),
            (SHEET, '[Tile field frames development Aeneas gate]', '[Development gate]',
             'must link its production helpers, audited frames and both capture gates'),
            (GEOMETRY / 'GenTileFrame.lean', '#print axioms keys_and_terrain', '',
             'Every village loop theorem must have exactly one Lean axiom audit'),
            (RELEASE, '        check_tile_field_mutations(args, commit, source_bytes, env, dependencies, scratch)',
             '        pass', 'Reviewed release village capture, dependency, proof, mutation or completion binding changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic, claim=CLAIM if path == SHEET else None)

    def test_tile_field_claim_requires_current_release_worker(self):
        sheet = self.repo / SHEET
        claim = next(paragraph for paragraph in sheet.read_text().split('\n\n') if CLAIM in paragraph)
        links = [(label, (sheet.parent / relative).resolve()) for label, relative in re.findall(LINK, claim)]
        evidence = 'aeneas-village-release-evidence'
        wrong_worker = {
            'release-rng': tuple(name for name in LANES['release-rng'] if name != evidence),
            'release-independent': (*LANES['release-independent'], evidence),
        }
        with patch.dict(LANES, wrong_worker), self.assertRaisesRegex(ValueError, 'current-attempt release-rng evidence'):
            check_tile_field_binding(links, self.repo, self.repo / RELEASE, self.repo / WORKFLOW, check_lean_audits)
