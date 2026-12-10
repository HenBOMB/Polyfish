import re
from pathlib import Path

from check_mapgen_claims import LINK, claim_bullets, check_lean_audits
from mapgen_quadrant_select_binding import check_quadrant_select_binding


SHEET = Path('Specifications/mapgen.md')
RUST = Path('polyfish-rs/src')
SOURCE = RUST / 'mapgen/quadrant_capitals.rs'
GENERATOR = RUST / 'mapgen.rs'
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
PROOF = GEOMETRY / 'QuadrantSelectProof.lean'
RNG_PROOF = GEOMETRY / 'QuadrantSelectRng.lean'
GATE = GEOMETRY / 'verify_quadrant_select_release.py'
WORKFLOW = Path('.github/workflows/aeneas-geometry.yml')
COMPLETION = Path('polyfish-rs/verification/anneal/mapgen_aeneas_completion.py')


class QuadrantSelectClaimTests:
    def test_quadrant_selector_requires_exact_scope(self):
        claim = '[`QuadrantSelectRng.select_seeded`]('
        for old, new in (
            ('terminates for two players and widths 11, 14, 16, 18, 20, and 30.',
             'terminates for any number of players and any width.'),
            ('`lo < hi`, each draw must complete with an integer in `[lo, hi)`',
             '`lo ≤ hi`, each draw must complete with an integer in `[lo, hi]`'),
            ('returns exactly two in-bounds capital indices', 'can return two capital indices'),
            ('whose replay classifier returns distinct quadrants.', 'in adjacent quadrants.'),
            ('signed 32-bit seed. The source check', 'signed 64-bit seed. The source check'),
            ('Generator dispatch, its conversion of the\n'
             '  map seed to `i32`, and later board writes remain separate proof obligations.',
             'Every generated game state has two distinct capitals.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(
            SHEET, 'two-player quadrant selection, Drylands duel capital initialization,',
            'Drylands duel capital initialization,', 'Aeneas compilation scope',
        )

    def test_quadrant_selector_requires_bound_source_and_evidence(self):
        for path, old, new, diagnostic in (
            (SHEET, '`QuadrantSelectRng.select_seeded`', '`QuadrantSelectProof.select_two`',
             'must link the production entries'),
            (SOURCE, 'used[quad as usize] = true;', 'used[quad as usize] = false;',
             'Reviewed quadrant selector production entry changed'),
            (GENERATOR, 'rng.next_range(low, high)', 'rng.next_range(high, low)',
             'requires the two production capital draws'),
            (PROOF, 'result.1.val = [first, second]', 'result.1.val = [first]',
             'Reviewed quadrant selector contract changed: QuadrantSelectProof'),
            (RNG_PROOF, '#print axioms select_seeded', '',
             'Every quadrant selector theorem must have exactly one Lean axiom audit'),
            (RNG_PROOF, 'call_mut := fun rng bounds => nextRange rng bounds.1 bounds.2',
             'call_mut := fun rng bounds => nextRange rng bounds.2 bounds.1',
             'Reviewed quadrant selector contract changed: QuadrantSelectRng'),
            (GATE, 'dependencies = require_dependencies(args, commit)', 'dependencies = []',
             'Reviewed release quadrant selector capture or proof binding changed'),
            (COMPLETION, "        'aeneas-quadrant-select-release-evidence',\n", '',
             'The quadrant selector claim requires current-attempt release completion evidence'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_quadrant_selector_does_not_bind_generator_dispatch(self):
        repo = self.repo.resolve()
        bullet = next(bullet for bullet in claim_bullets() if GATE.name in bullet)
        links = [(label, (repo / SHEET.parent / path).resolve()) for label, path in re.findall(LINK, bullet)]
        source = repo / SOURCE.parent / 'start_board.rs'
        content = source.read_text(encoding='utf-8')
        dispatch = 'MapType::Drylands | MapType::Lakes | MapType::Archipelago | MapType::WaterWorld'
        self.assertIn(dispatch, content)
        source.write_text(content.replace(dispatch, 'MapType::Lakes | MapType::Archipelago | MapType::WaterWorld', 1),
                          encoding='utf-8')
        try:
            check_quadrant_select_binding(links, repo, repo / GATE, repo / WORKFLOW, check_lean_audits)
        finally:
            source.write_text(content, encoding='utf-8')
