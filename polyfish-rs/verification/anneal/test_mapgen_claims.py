import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from check_mapgen_claims import ACTIVE_GATES, PROOF_LEDGER as SHEET
from mapgen_aeneas_completion_tests import AENEAS_OUTPUTS, CompletionTests
from mapgen_board_tiles_dense_claim_tests import BoardTilesDenseClaimTests
from mapgen_claim_mutation_tests import ClaimMutationTests
from mapgen_specification import SPECIFICATION
from mapgen_specification_tests import PublicSpecificationTests


REPO = Path(__file__).resolve().parents[3]
CHECKER = Path('polyfish-rs/verification/anneal/check_mapgen_claims.py')
COMPLETION = Path('polyfish-rs/verification/aeneas/geometry/verify_completion.py')
WORKFLOW = Path('.github/workflows/aeneas-geometry.yml')
SETUP = Path('.github/actions/setup-aeneas/action.yml')
SPACING = Path('polyfish-rs/verification/anneal/village-spacing/Spec.lean')
AXIS_REQUEST = Path('polyfish-rs/verification/anneal/capital-axis-start/request.json')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean')
CAPITAL = Path('polyfish-rs/verification/aeneas/geometry/CapitalContract.lean')
PLACEMENT = Path('polyfish-rs/verification/aeneas/geometry/PlacementProof.lean')
RNG_RELEASE = Path('polyfish-rs/verification/aeneas/rng/verify_release.py')
RNG_STEP = '      - name: Verify the production RNG bounds\n'
RNG_RELEASE_STEP = '      - name: Verify the production release RNG bounds\n'


class ClaimsTest(CompletionTests, ClaimMutationTests, BoardTilesDenseClaimTests,
                 PublicSpecificationTests, unittest.TestCase):
    def test_workflow_action_revisions_are_full_commit_ids(self):
        workflow = (REPO / WORKFLOW).read_text()
        refs = re.findall(r'^\s*- uses: ([^\s]+)', workflow, re.M)
        remote = [ref for ref in refs if not ref.startswith('./')]
        self.assertTrue(remote)
        for ref in remote:
            self.assertRegex(ref, r'@[0-9a-f]{40}$')

    @classmethod
    def setUpClass(cls):
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        cls.repo = Path(workspace.name).resolve()
        for path in ('polyfish-rs/src', 'polyfish-rs/verification'):
            shutil.copytree(REPO / path, cls.repo / path)
        for path in (SPECIFICATION, SHEET, WORKFLOW, SETUP):
            (cls.repo / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / path, cls.repo / path)

    def run_checker(self):
        return subprocess.run([sys.executable, '-B', str(self.repo / CHECKER)], text=True, capture_output=True)

    def test_existing_bindings_emit_the_matrix(self):
        result = self.run_checker()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({item['name'] for item in json.loads(result.stdout)['proof']}, {
            'map-bounds', 'village-spacing', 'capital-quadrants', 'capital-axis-start', 'capital-axis-end',
        })

    def test_rejects_prose_that_disagrees_with_proof(self):
        self.assert_rejected(
            SHEET, 'in `[0, 2147483647)` per call.', 'in `[1, 10)` per call.', 'reviewed wording',
            claim='[Aeneas gate](../polyfish-rs/verification/aeneas/rng/verify.py)',
        )
        self.assert_rejected(
            SHEET, 'For widths 11, 14, 16, 18, 20, and 30,', 'For all supported widths,', 'reviewed wording',
            claim='[Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_capital.py)',
        )

    def test_rejects_unrelated_gate_on_the_integer_rng_claim(self):
        self.assert_rejected(
            SHEET, 'aeneas/rng/verify.py)', 'aeneas/geometry/verify_placement.py)',
            'placement claim must link each production function',
        )

    def test_rejects_shortened_input_domains(self):
        for path, old, new, diagnostic in (
            (SPACING, '∀ relaxed capital : Bool,', '∀ relaxed : Bool, let capital := false;', 'Formal input domain changed'),
            (GEOMETRY, '(hr : 0 ≤ radius.val ∧ radius.val ≤ 30)\n    (hi :',
             '(hr : 0 ≤ radius.val ∧ radius.val ≤ 29)\n    (hi :', 'Formal input domain changed'),
            (CAPITAL, '#[11, 14, 16, 18, 20, 30]', '#[11, 14, 16, 18, 20, 29]', 'Formal input domain changed'),
        ):
            with self.subTest(path=path):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_a_mismatched_target_width(self):
        self.assert_rejected(
            SPACING.with_name('request.json'), 'x86_64-unknown-linux-gnu', 'i686-unknown-linux-gnu',
            'documented x86-64 Anneal compilation target',
        )

    def test_requires_separate_compilation_scopes(self):
        self.assert_rejected(
            SHEET, 'proofs apply to the pinned Cargo development configuration',
            'proofs also apply to the Cargo release configuration', 'Aeneas compilation scope',
        )
        self.assert_rejected(
            SHEET, 'Anneal checks standalone `selected_unit` requests.',
            'Anneal checks the Cargo release library.', 'Anneal compilation scope',
        )

    def test_rejects_release_rng_claim_scope_and_link_drift(self):
        self.assert_rejected(
            SHEET, '`x86_64-unknown-linux-gnu` with default features, starting from',
            '`x86_64-unknown-linux-gnu` with any features, starting from',
            'reviewed wording',
        )
        self.assert_rejected(
            SHEET, '[Aeneas gate](../polyfish-rs/verification/aeneas/rng/verify_release.py)',
            '[Aeneas gate](../polyfish-rs/verification/aeneas/rng/verify.py)', 'reviewed wording',
        )

    def test_rejects_release_rng_capture_profile_and_provenance_drift(self):
        for original, replacement, diagnostic in (
            ("TARGET = 'x86_64-unknown-linux-gnu'", "TARGET = 'aarch64-unknown-linux-gnu'", 'x86-64 Cargo release'),
            ("'--locked', '--release', '--target'", "'--locked', '--target'", 'x86-64 Cargo release'),
            ("options.append('--offline')", "options.append('--all-features')", 'x86-64 Cargo release'),
            ("prefixes = ('CARGO_PROFILE_',", "prefixes = ('CARGO_UNKNOWN_',", 'live production capture'),
            ("crate = args.repo / 'polyfish-rs'", "crate = args.repo / 'probe'", 'live production capture'),
            ("model['runtime_checks'] == RELEASE_CHECKS", 'True', 'runtime checks and source bytes'),
            ("sources == [source.decode('utf-8')]", 'bool(sources)', 'runtime checks and source bytes'),
            ("data['has_errors'] is False", "data['has_errors'] is not None", 'complete capture'),
            ("require(rc == 0, f'Aeneas release", "require(rc in (0, 1), f'Aeneas release", 'incomplete translation'),
            ("compile_module('Rng', dest, args, lean_env, set())", 'pass', 'complete capture as Rng.lean'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(RNG_RELEASE, original, replacement, diagnostic)

    def test_rejects_release_rng_proof_or_axiom_audit_bypass(self):
        self.assert_rejected(
            RNG_RELEASE, 'shutil.copy2(GATE_DIR / path.name, path)', 'path.touch()',
            'compile and audit every linked proof module',
        )
        self.assert_rejected(
            RNG_RELEASE, '        check_proofs(dest, args, lean_env)\n', '        pass\n', 'live production capture',
        )
        self.assert_rejected(
            RNG_RELEASE, "if mutant and name == 'RngSequenceProof':", "if name == 'RngSequenceProof':",
            'compile and audit every linked proof module',
        )
        self.assert_rejected(
            RNG_RELEASE, '    check_proofs(dest, args, lean_env, mutant=True)', '    pass', 'release-only mutation',
        )
        self.assert_rejected(
            RNG_RELEASE.with_name('verify.py'), 'check_axioms(output, expected_axioms)', 'pass',
            'audit the axioms reported by Lean',
        )
        self.assert_rejected(
            RNG_RELEASE.with_name('RngSequenceProof.lean'),
            'xs.length = n ∧ ∀ x ∈ xs, 0 ≤ x.val ∧ x.val < 2147483647 ⦄ := by',
            'xs.length = n ∧ ∀ x ∈ xs, 0 ≤ x.val ∧ x.val < 2147483648 ⦄ := by',
            'sequence theorem must cover',
        )

    def test_rejects_anneal_compilation_config_drift(self):
        request = SPACING.with_name('request.json')
        for original, replacement in (
            ('"edition": "2024"', '"edition": "2021"'),
            ('"edition": "2024"', '"edition": "2024", "overflow_checks": true'),
            ('"source_files": ["village_spacing.rs"]', '"source_files": ["village_spacing.rs", "extra.rs"]'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(request, original, replacement, 'standalone Rust 2024 Anneal compilation')

    def test_rejects_profile_overrides_in_aeneas_capture_gates(self):
        for path, current_options in (
            (GEOMETRY.with_name('verify.py'), "['--lib', '--locked']"),
            (GEOMETRY.with_name('verify_placement.py'), "['--lib', '--locked']"),
            (Path('polyfish-rs/verification/aeneas/rng/verify.py'), "['--lib', '--locked']"),
        ):
            with self.subTest(gate=path):
                self.assert_rejected(
                    path, current_options, current_options[:-1] + ", '--release']",
                    'documented Cargo development configuration',
                )
        self.assert_rejected(
            WORKFLOW, '          export CARGO_HOME="$tools/cargo"',
            '          export CARGO_HOME="$tools/cargo"\n          export CARGO_PROFILE_DEV_DEBUG_ASSERTIONS=false',
            'documented Cargo development configuration',
        )
        self.assert_rejected(
            SETUP, '        export CARGO_HOME="$tools/cargo"',
            '        export CARGO_HOME="$tools/cargo"\n        export CARGO_PROFILE_DEV_DEBUG_ASSERTIONS=false',
            'documented Cargo development configuration',
        )
        placement = '          python3 "$gate/verify_placement.py"'
        for override in ('CARGO_BUILD_TARGET=x86_64-unknown-linux-musl', 'CARGO_BUILD_RUSTFLAGS=-g',
                         'CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS=-g', 'RUSTC_WORKSPACE_WRAPPER=wrapper'):
            with self.subTest(override=override):
                self.assert_rejected(
                    WORKFLOW, placement, f'          export {override}\n' + placement,
                    'documented Cargo development configuration',
                )

    def test_rejects_disabled_or_failure_tolerant_steps(self):
        for setting in ('if: ${{ false }}', '"if": ${{ false }}', 'continue-on-error: true'):
            with self.subTest(setting=setting):
                self.assert_rejected(
                    WORKFLOW, RNG_STEP, RNG_STEP + f'        {setting}\n',
                    'rng/verify.py in an unconditional bash step',
                )
        self.assert_rejected(
            WORKFLOW, RNG_RELEASE_STEP, RNG_RELEASE_STEP + '        continue-on-error: true\n',
            'rng/verify_release.py in an unconditional bash step',
        )

    def test_rejects_disabled_or_failure_tolerant_jobs(self):
        for setting in ('if: ${{ false }}', 'continue-on-error: true'):
            for lane in ('development', 'release-rng', 'release-independent'):
                with self.subTest(setting=setting, lane=lane):
                    job = f'  geometry-{lane}:\n'
                    self.assert_rejected(WORKFLOW, job, job + f'    {setting}\n', 'in an unconditional bash step')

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

    def test_rejects_early_exits_before_each_gate(self):
        for gate, (_, marker) in ACTIVE_GATES.items():
            with self.subTest(gate=gate):
                call = (f'          python3 "$gate/{gate.name}" --repo "$GITHUB_WORKSPACE" \\\n'
                        f'            --out "$RUNNER_TEMP/{marker}"')
                self.assert_rejected(WORKFLOW, call, '          exit 0\n' + call, 'with a later completion check')

    def test_rejects_filtered_pull_requests(self):
        self.assert_rejected(
            WORKFLOW, '  pull_request:\n', "  pull_request:\n    paths:\n      - 'docs/**'\n",
            'must run on unfiltered pull requests',
        )

    def test_rejects_missing_terminal_writer(self):
        for gate in ACTIVE_GATES:
            with self.subTest(gate=gate):
                self.assert_rejected(
                    gate.relative_to(REPO), '    record_completion(args.out, commit)', '    return',
                    'must record completion after its proof checks',
                )

    def test_rejects_axis_proof_dependency_drift(self):
        self.assert_rejected(AXIS_REQUEST, '"module": "CapitalAxisRun"', '"module": "Unused"',
                             'Expected Unused.lean within the Lean proof root')
        self.assert_rejected(AXIS_REQUEST, '"path": "CapitalAxisRun.lean"',
                             '"path": "../aeneas/geometry/CapitalContract.lean"',
                             'Expected CapitalAxisRun.lean within the Lean proof root')

    def test_rejects_non_selected_or_multiple_roots(self):
        self.assert_rejected(AXIS_REQUEST, '"kind": "selected_unit"', '"kind": "crate"',
                             'Expected a selected_unit scope with one Rust entry point')
        self.assert_rejected(AXIS_REQUEST, '"capital_axis_start"', '"capital_axis_start", "capital_axis_end"',
                             'Expected a selected_unit scope with one Rust entry point')
        self.assert_rejected(AXIS_REQUEST, '"capital_axis_start"', '"capital_axis_end"',
                             'Anneal request must capture capital_axis_start from mapgen/capital_geometry.rs')

    def test_rejects_public_proof_not_checked_by_release_gate(self):
        self.assert_rejected(GEOMETRY.with_name('verify_quota.py'), 'profile_verified', 'unchecked_profile',
                             'release quota gate must check the three public V2 theorems')
        self.assert_rejected(GEOMETRY.with_name('verify_quota.py'), "audit(output, 'V2', names)", 'pass',
                             'release quota gate must compile and audit its linked V2 proof modules')
        source = GEOMETRY.with_name('V2Public.lean')
        audit = re.search(r'^#print axioms (?:V2\.)?profile_verified$', (self.repo / source).read_text(), re.M)
        self.assertIsNotNone(audit)
        self.assert_rejected(source, audit.group(), '',
                             'Every public V2 theorem must have exactly one Lean axiom audit')

    def test_terminal_check_requires_fresh_evidence_from_each_gate(self):
        with tempfile.TemporaryDirectory() as output_dir:
            env = dict(os.environ, GITHUB_RUN_ID='42', GITHUB_RUN_ATTEMPT='2')
            expected = {'commit': 'correct-sha', 'run_id': '42', 'run_attempt': '2'}
            markers = [Path(output_dir) / name / 'completion.json' for name in AENEAS_OUTPUTS]
            for marker in markers:
                marker.parent.mkdir()
                marker.write_text(json.dumps(expected), encoding='utf-8')
            command = [
                sys.executable, '-B', str(self.repo / COMPLETION), '--run-dir', output_dir,
                '--commit', 'correct-sha', *AENEAS_OUTPUTS,
            ]
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for marker in markers:
                with self.subTest(output=marker.parent.name):
                    marker.unlink()
                    result = subprocess.run(command, env=env, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertIn('Missing or invalid proof completion record', result.stderr)
                    marker.write_text(json.dumps(expected), encoding='utf-8')
            for marker in markers:
                for stale in (dict(expected, commit='stale-sha'), dict(expected, run_id='41'),
                              dict(expected, run_attempt='1')):
                    with self.subTest(output=marker.parent.name, record=stale):
                        marker.write_text(json.dumps(stale), encoding='utf-8')
                        result = subprocess.run(command, env=env, text=True, capture_output=True)
                        self.assertEqual(result.returncode, 1, result.stdout)
                        self.assertIn('different checkout or run attempt', result.stderr)
                marker.write_text(json.dumps(expected), encoding='utf-8')


if __name__ == '__main__':
    unittest.main()
