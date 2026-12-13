from pathlib import Path

from check_mapgen_claims import PROOF_LEDGER as SHEET

GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
COMPLETION = Path('polyfish-rs/verification/anneal/mapgen_aeneas_completion.py')
CLAIM = '[Stored-key materialization release Aeneas gate]'


class TileKeyClaimTests:
    def test_tile_key_claim_requires_exact_scope_and_premises(self):
        for old, new in (
            ('with exactly two tribe entries returns stored', 'with any tribe count returns stored'),
            ('for at most 900 supplied in-bounds indices and a nonnegative capital index',
             'for any supplied index list and capital index'),
            ('Preparation must succeed for every prepare state and tile.', 'Preparation may fail.'),
            ('successful allocation. The captures use separate models.', 'any allocation outcome.'),
            ('generator reachability and model composition, and lookup through `BoardStructures` in the returned',
             'The result covers the actual generator, `IndexMap` and returned'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=CLAIM)

    def test_tile_key_claim_requires_audited_proofs_and_gate_links(self):
        for path, old, new, diagnostic in (
            (SHEET, '[Stored-key village release Aeneas gate]', '[Village release gate]',
             'must link all production helpers, audited corollaries and proof gates'),
            (SHEET, '[`MaterializationKeys.visit_emits_stored_keys`]', '[`StructureMaterializationProof.visit_exact`]',
             'must link all production helpers, audited corollaries and proof gates'),
            (GEOMETRY / 'StartBoardKeysProof.lean', '#print axioms initialized_from_seed_keys', '',
             'Stored-key axiom audits changed in StartBoardKeysProof.lean'),
            (GEOMETRY / 'VillageBoardKeysProof.lean',
             'storedKeys result.1 = storedKeys map ∧ valid result.2', 'valid result.2',
             'Reviewed stored-key theorem or premises changed in VillageBoardKeysProof.lean'),
            (GEOMETRY / 'MaterializationKeysProof.lean', 'result.2).map (fun row => row.1.idx.val)',
             'result.2).map (fun row => row.1.idx.val + 1)',
             'Reviewed stored-key theorem or premises changed in MaterializationKeysProof.lean'),
            (GEOMETRY / 'verify_structure_materialization_release.py',
             "('MaterializationKeys.visit_emits_stored_keys',)", '()',
             'release materialization capture, proof or mutation binding'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic, claim=CLAIM if path == SHEET else None)

    def test_tile_key_claim_requires_current_profile_receipts(self):
        release_independent = (
            "    'release-independent': (\n"
            "        'aeneas-board-init-release-evidence',\n"
            "        'aeneas-capital-writes-release-evidence',\n"
            "        'aeneas-quadrant-filter-release-evidence',\n"
            "        'aeneas-structure-tag-release-evidence',\n"
            "        'aeneas-quadrant-scores-release-evidence',\n"
        )
        self.assert_rejected(
            COMPLETION, "    ),\n" + release_independent + "        'aeneas-materialization-release-evidence',\n",
            "        'aeneas-materialization-release-evidence',\n    ),\n" + release_independent,
            'requires current-attempt release-independent evidence from verify_structure_materialization_release.py',
        )
