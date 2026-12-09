import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
CHECKER = Path('polyfish-rs/verification/anneal/check_mapgen_claims.py')
WORKFLOW = Path('.github/workflows/aeneas-geometry.yml')
SHEET = Path('Specifications/mapgen.md')
ROTATION = Path('polyfish-rs/verification/anneal/tile-rotation/Spec.lean')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean')
CAPITAL = Path('polyfish-rs/verification/aeneas/geometry/CapitalContract.lean')
PLACEMENT = Path('polyfish-rs/verification/aeneas/geometry/PlacementProof.lean')
RNG_STEP = '      - name: Verify the production RNG bounds\n'


class ClaimsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        cls.repo = Path(workspace.name)
        for path in ('polyfish-rs/src', 'polyfish-rs/verification'):
            shutil.copytree(REPO / path, cls.repo / path)
        for path in (SHEET, WORKFLOW):
            (cls.repo / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / path, cls.repo / path)

    def run_checker(self):
        return subprocess.run([sys.executable, '-B', str(self.repo / CHECKER)], text=True, capture_output=True)

    def assert_rejected(self, path, original, replacement, diagnostic):
        file = self.repo / path
        content = file.read_text(encoding='utf-8')
        self.assertIn(original, content)
        file.write_text(content.replace(original, replacement, 1), encoding='utf-8')
        try:
            result = self.run_checker()
        finally:
            file.write_text(content, encoding='utf-8')
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(diagnostic, result.stderr)

    def test_existing_bindings_emit_the_matrix(self):
        result = self.run_checker()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('tile-rotation', {item['name'] for item in json.loads(result.stdout)['proof']})

    def test_rejects_prose_that_disagrees_with_proof(self):
        self.assert_rejected(SHEET, 'in `[0, 2147483647)` per call.', 'in `[1, 10)` per call.', 'reviewed wording')
        self.assert_rejected(
            SHEET, 'For widths 11, 14, 16, 18, 20, and 30,', 'For all supported widths,', 'reviewed wording',
        )

    def test_rejects_research_gate_as_verified_claim(self):
        self.assert_rejected(
            SHEET,
            'aeneas/rng/verify.py)',
            'aeneas/range_sampling/verify_model.py)',
            'Geometry claim must link to the Aeneas gate',
        )

    def test_rejects_shortened_input_domains(self):
        for path, old, new in (
            (ROTATION, 'width ≤ 30', 'width ≤ 29'),
            (GEOMETRY, '(hr : 0 ≤ radius.val ∧ radius.val ≤ 30)\n    (hi :',
             '(hr : 0 ≤ radius.val ∧ radius.val ≤ 29)\n    (hi :'),
            (CAPITAL, '#[11, 14, 16, 18, 20, 30]', '#[11, 14, 16, 18, 20, 29]'),
        ):
            with self.subTest(path=path):
                self.assert_rejected(path, old, new, 'Formal input domain changed')

    def test_rejects_a_mismatched_target_width(self):
        self.assert_rejected(
            ROTATION.with_name('request.json'), 'x86_64-unknown-linux-gnu', 'i686-unknown-linux-gnu',
            'documented x86-64 Anneal compilation target',
        )

    def test_rejects_disabled_or_failure_tolerant_steps(self):
        for setting in ('if: ${{ false }}', '"if": ${{ false }}', 'continue-on-error: true'):
            with self.subTest(setting=setting):
                self.assert_rejected(
                    WORKFLOW, RNG_STEP, RNG_STEP + f'        {setting}\n',
                    'rng/verify.py in an unconditional bash step',
                )

    def test_rejects_disabled_or_failure_tolerant_jobs(self):
        for setting in ('if: ${{ false }}', 'continue-on-error: true'):
            with self.subTest(setting=setting):
                self.assert_rejected(
                    WORKFLOW, '  geometry:\n', f'  geometry:\n    {setting}\n', 'in an unconditional bash step',
                )

    def test_rejects_a_gate_command_with_a_failure_override(self):
        tail = '            --lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"\n'
        self.assert_rejected(
            WORKFLOW, tail, tail.rstrip() + ' || true\n', 'geometry/verify.py in an unconditional bash step',
        )

    def test_rejects_a_gate_command_with_a_reassigned_path(self):
        gate = '          gate="$GITHUB_WORKSPACE/polyfish-rs/verification/aeneas/rng"\n'
        other_gate = '          gate="$GITHUB_WORKSPACE/polyfish-rs/verification/aeneas/geometry"\n'
        self.assert_rejected(WORKFLOW, gate, gate + other_gate, 'rng/verify.py in an unconditional bash step')

    def test_rejects_placement_claim_and_gate_drift(self):
        self.assert_rejected(
            SHEET, 'accepts only Field and\n  Forest.', 'accepts any land terrain.', 'reviewed wording',
        )
        self.assert_rejected(PLACEMENT, '30#iscalar]', '31#iscalar]', 'configuration and terrain contracts')
        self.assert_rejected(
            WORKFLOW, 'python3 "$gate/verify_placement.py" --repo', 'echo "$gate/verify_placement.py" --repo',
            'geometry/verify_placement.py in an unconditional bash step',
        )
        placement_call = (
            '          python3 "$gate/verify_placement.py" --repo "$GITHUB_WORKSPACE" \\\n'
            '            --out "$RUNNER_TEMP/aeneas-placement-evidence" --aeneas "$tools/aeneas" \\\n'
            '            --lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"\n'
        )
        self.assert_rejected(
            WORKFLOW, placement_call, placement_call.rstrip() + ' || true\n',
            'geometry/verify_placement.py in an unconditional bash step',
        )


if __name__ == '__main__':
    unittest.main()
