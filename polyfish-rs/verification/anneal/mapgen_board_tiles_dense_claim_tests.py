from pathlib import Path

from check_mapgen_claims import PROOF_LEDGER as SHEET
from mapgen_claim_mutation_tests import verified_claim_span


STATES = Path("polyfish-rs/src/states")
GEOMETRY = Path("polyfish-rs/verification/aeneas/geometry")
COMPLETION = Path("polyfish-rs/verification/anneal/mapgen_aeneas_completion.py")
WORKFLOW = Path(".github/workflows/aeneas-geometry.yml")
CLAIM = "[Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_board_tiles_dense_release.py)"


class BoardTilesDenseClaimTests:
    def test_dense_board_claim_requires_reviewed_scope(self):
        for old, new in (
            ("Cargo release capture", "Cargo development capture"),
            ("When stored keys equal their zero-based positions", "For arbitrary stored keys"),
            ("with fewer than 900 rows", "with any number of rows"),
            ("signed 32-bit keys from 0 through 900", "every signed 32-bit key"),
            ("with successful allocation", "for every allocation outcome"),
            ("bound by source review only", "fully proved as executed"),
            ("of these helpers remain separate proof obligations.", "of these helpers are verified."),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, "reviewed wording", claim=CLAIM)
        original = (self.repo / SHEET).read_text(encoding="utf-8")
        start, end = verified_claim_span(original, CLAIM)
        self.assert_rejected(SHEET, original[start:end], "", "Reviewed wording must match the verified claims",
                             claim=CLAIM)
        self.assert_rejected(SHEET, "captured resource chooser wiring, dense tile storage,",
                             "captured resource chooser wiring,",
                             "Aeneas compilation scope")

    def test_dense_board_claim_binds_helpers_wrapper_and_audits(self):
        for path, old, new, diagnostic in (
            (SHEET, "[`BoardTiles` reviewed wrapper]", "[`BoardTiles` verified execution]",
             "must link the production helpers, reviewed wrapper"),
            (STATES / "board_tiles/indexed.rs", "tiles.push((key, tile));", "tiles.push((0, tile));",
             "Reviewed production dense BoardTiles helpers changed"),
            (STATES / "board_tiles.rs", "Storage::Indexed(indexed::empty())", "Storage::Ordered(IndexMap::new())",
             "Reviewed dense BoardTiles wrapper forwarding changed"),
            (GEOMETRY / "BoardTilesDenseProof.lean", "#print axioms replace_exact", "",
             "Every dense BoardTiles theorem must have exactly one Lean axiom audit"),
            (GEOMETRY / "BoardTilesDenseProof.lean", "bounded : tiles.length < 900", "bounded : tiles.length < 901",
             "Reviewed dense BoardTiles theorem or premises changed"),
            (GEOMETRY / "verify_board_tiles_dense_release.py", "replacement=b'tiles.push((0, tile));'",
             "replacement=boundary", "Reviewed dense BoardTiles release capture, proof or mutation binding changed"),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic, claim=CLAIM if path == SHEET else None)

    def test_dense_board_claim_requires_the_release_workflow_and_fresh_receipt(self):
        self.assert_rejected(
            WORKFLOW, 'python3 "$gate/verify_board_tiles_dense_release.py"',
            'python3 "$gate/verify_board_init_release.py"', "with a later completion check",
        )
        self.assert_rejected(
            COMPLETION, "        'aeneas-board-tiles-dense-release-evidence',\n", "",
            "requires current-attempt release-independent completion evidence",
        )
