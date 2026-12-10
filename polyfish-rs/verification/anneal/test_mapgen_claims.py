import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mapgen_quadrant_filter_claim_tests import QuadrantFilterClaimTests
from mapgen_quadrant_scores_claim_tests import QuadrantScoresClaimTests
from mapgen_quadrant_select_claim_tests import QuadrantSelectClaimTests
from mapgen_resource_claim_tests import ResourceClaimTests
from mapgen_start_board_claim_tests import StartBoardClaimTests
from mapgen_structure_materialization_claim_tests import StructureMaterializationClaimTests
from mapgen_structure_tag_claim_tests import StructureTagClaimTests


REPO = Path(__file__).resolve().parents[3]
CHECKER = Path('polyfish-rs/verification/anneal/check_mapgen_claims.py')
COMPLETION = Path('polyfish-rs/verification/aeneas/geometry/verify_completion.py')
WORKFLOW_COMPLETION = Path('polyfish-rs/verification/anneal/mapgen_aeneas_completion.py')
DEVELOPMENT_OUTPUTS = (
    'aeneas-geometry-evidence', 'aeneas-capital-evidence', 'aeneas-placement-evidence', 'aeneas-rng-evidence',
    'aeneas-village-pruning-evidence', 'aeneas-range-model-evidence', 'aeneas-village-placement-evidence',
    'aeneas-village-eligibility-evidence',
)
RELEASE_OUTPUTS = (
    'aeneas-rng-release-evidence', 'aeneas-range-release-evidence', 'aeneas-capital-release-evidence',
    'aeneas-village-release-evidence', 'aeneas-next-float-release-evidence',
    'aeneas-board-init-release-evidence',
    'aeneas-capital-writes-release-evidence',
    'aeneas-quadrant-filter-release-evidence',
    'aeneas-structure-tag-release-evidence',
    'aeneas-quadrant-scores-release-evidence',
    'aeneas-materialization-release-evidence',
    'aeneas-quadrant-select-release-evidence',
    'aeneas-start-board-release-evidence',
)
AENEAS_OUTPUTS = DEVELOPMENT_OUTPUTS + RELEASE_OUTPUTS
WORKFLOW = Path('.github/workflows/aeneas-geometry.yml')
SETUP = Path('.github/actions/setup-aeneas/action.yml')
SHEET = Path('Specifications/mapgen.md')
ROTATION = Path('polyfish-rs/verification/anneal/tile-rotation/Spec.lean')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry/GeometryUniversal.lean')
CAPITAL = Path('polyfish-rs/verification/aeneas/geometry/CapitalContract.lean')
PLACEMENT = Path('polyfish-rs/verification/aeneas/geometry/PlacementProof.lean')
PRUNING = PLACEMENT.with_name('VillagePruningProof.lean')
PRUNING_GATE = PLACEMENT.with_name('verify_village_pruning.py')
OUTER_VILLAGE_GATE = PLACEMENT.with_name('verify_village_placement.py')
RELEASE_VILLAGE_GATE = PLACEMENT.with_name('verify_village_release.py')
ELIGIBILITY_GATE = PLACEMENT.with_name('verify_village_eligibility.py')
ELIGIBILITY_RULES = PLACEMENT.with_name('VillageEligibilityProof.lean')
ELIGIBILITY_BOARD = PLACEMENT.with_name('BoardEligibilityProof.lean')
ELIGIBILITY_SOURCE = Path('polyfish-rs/src/mapgen/village_eligibility.rs')
COLLECTION = PLACEMENT.with_name('InitialCandidatesProof.lean')
BOARD_PLACEMENT = PLACEMENT.with_name('BoardVillagePlacementProof.lean')
BOARD_PLACEMENT_RNG = PLACEMENT.with_name('BoardVillagePlacementRng.lean')
WRITES_PROOF = PLACEMENT.with_name('VillageWritesProof.lean')
LIGHTHOUSE_PROOF = PLACEMENT.with_name('LighthouseCornersProof.lean')
RUIN_PROOF = PLACEMENT.with_name('RuinTargetProof.lean')
RUIN_PASS_PROOF = PLACEMENT.with_name('RuinPassProof.lean')
RUIN_PASS_RNG = PLACEMENT.with_name('RuinPassRng.lean')
PRIMARY_RESOURCE_PROOF = PLACEMENT.with_name('PrimaryResourceProof.lean')
RANGE = Path('polyfish-rs/verification/aeneas/range_sampling')
NEXT_FLOAT_PROOF = RANGE / 'NextFloatProof.lean'
NEXT_FLOAT_GATE = RANGE / 'verify_next_float_release.py'
BOARD_INIT_PROOF = GEOMETRY.with_name('InitialBoardProof.lean')
BOARD_INIT_GATE = GEOMETRY.with_name('verify_board_init_release.py')
BOARD_INIT_SOURCE = Path('polyfish-rs/src/mapgen/board_init.rs')
CAPITAL_WRITES_PROOF = GEOMETRY.with_name('CapitalWritesProof.lean')
CAPITAL_WRITES_GATE = GEOMETRY.with_name('verify_capital_writes_release.py')
CAPITAL_WRITES_SOURCE = Path('polyfish-rs/src/mapgen/capital_writes.rs')
RNG_RELEASE = Path('polyfish-rs/verification/aeneas/rng/verify_release.py')
MAPGEN = Path('polyfish-rs/src/mapgen.rs')
START_BOARD = Path('polyfish-rs/src/mapgen/start_board.rs')
WRITES = Path('polyfish-rs/src/mapgen/village_writes.rs')
LIGHTHOUSES = Path('polyfish-rs/src/mapgen/lighthouses.rs')
RUINS = Path('polyfish-rs/src/mapgen/ruins.rs')
RNG_STEP = '      - name: Verify the production RNG bounds\n'
RNG_RELEASE_STEP = '      - name: Verify the production release RNG bounds\n'


class ClaimsTest(QuadrantFilterClaimTests, QuadrantScoresClaimTests, QuadrantSelectClaimTests, ResourceClaimTests,
                 StartBoardClaimTests, StructureMaterializationClaimTests, StructureTagClaimTests,
                 unittest.TestCase):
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
        cls.repo = Path(workspace.name)
        for path in ('polyfish-rs/src', 'polyfish-rs/verification'):
            shutil.copytree(REPO / path, cls.repo / path)
        for path in (SHEET, WORKFLOW, SETUP):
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

    def test_rejects_range_gate_on_the_integer_rng_claim(self):
        self.assert_rejected(
            SHEET,
            'aeneas/rng/verify.py)',
            'aeneas/range_sampling/verify_model.py)',
            'The ranged claim must link the production entries',
        )

    def test_rejects_shortened_input_domains(self):
        for path, old, new, diagnostic in (
            (ROTATION, 'width ≤ 30', 'width ≤ 29', 'Formal input domain changed'),
            (GEOMETRY, '(hr : 0 ≤ radius.val ∧ radius.val ≤ 30)\n    (hi :',
             '(hr : 0 ≤ radius.val ∧ radius.val ≤ 29)\n    (hi :', 'Reviewed capital resource square proof changed'),
            (CAPITAL, '#[11, 14, 16, 18, 20, 30]', '#[11, 14, 16, 18, 20, 29]', 'Formal input domain changed'),
        ):
            with self.subTest(path=path):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_a_mismatched_target_width(self):
        self.assert_rejected(
            ROTATION.with_name('request.json'), 'x86_64-unknown-linux-gnu', 'i686-unknown-linux-gnu',
            'documented x86-64 Anneal compilation target',
        )

    def test_requires_separate_compilation_scopes(self):
        self.assert_rejected(
            SHEET, 'The other Aeneas\nclaims apply to the pinned Cargo development configuration',
            'The other Aeneas claims also apply to the Cargo release configuration', 'Aeneas compilation scope',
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
        request = ROTATION.with_name('request.json')
        for original, replacement in (
            ('"edition": "2024"', '"edition": "2021"'),
            ('"edition": "2024"', '"edition": "2024", "overflow_checks": true'),
            ('"source_files": ["symmetry.rs"]', '"source_files": ["symmetry.rs", "extra.rs"]'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(request, original, replacement, 'standalone Rust 2024 Anneal compilation')

    def test_rejects_profile_overrides_in_aeneas_capture_gates(self):
        for path, current_options in (
            (GEOMETRY.with_name('verify.py'), "['--lib', '--locked']"),
            (GEOMETRY.with_name('verify_placement.py'), "['--lib', '--locked']"),
            (Path('polyfish-rs/verification/aeneas/rng/verify.py'), "['--lib', '--locked']"),
            (RANGE / 'verify_model.py', "['--locked']"),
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

    def test_rejects_disabled_or_failure_tolerant_steps(self):
        for setting in ('if: ${{ false }}', '"if": ${{ false }}', 'continue-on-error: true'):
            with self.subTest(setting=setting):
                self.assert_rejected(
                    WORKFLOW, RNG_STEP, RNG_STEP + f'        {setting}\n',
                    'rng/verify.py in an unconditional bash step',
                )
        range_step = '      - name: Verify the captured floating range and capital sampling\n'
        self.assert_rejected(
            WORKFLOW, range_step, range_step + '        if: ${{ false }}\n',
            'range_sampling/verify_model.py in an unconditional bash step',
        )
        self.assert_rejected(
            WORKFLOW, RNG_RELEASE_STEP, RNG_RELEASE_STEP + '        continue-on-error: true\n',
            'rng/verify_release.py in an unconditional bash step',
        )

    def test_rejects_disabled_or_failure_tolerant_jobs(self):
        for setting in ('if: ${{ false }}', 'continue-on-error: true'):
            for lane in ('development', 'release'):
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
        gates = (
            'verify.py" --repo "$GITHUB_WORKSPACE" \\\n'
            '            --out "$RUNNER_TEMP/aeneas-geometry-evidence"',
            'verify_capital.py" --repo "$GITHUB_WORKSPACE"',
            'verify_capital_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_village_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_next_float_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_board_init_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_capital_writes_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_quadrant_filter_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_quadrant_scores_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_quadrant_select_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_start_board_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_structure_tag_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_structure_materialization_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_placement.py" --repo "$GITHUB_WORKSPACE"',
            'verify_village_pruning.py" --repo "$GITHUB_WORKSPACE"',
            'verify_village_placement.py" --repo "$GITHUB_WORKSPACE"',
            'verify_village_eligibility.py" --repo "$GITHUB_WORKSPACE"',
            'verify.py" --repo "$GITHUB_WORKSPACE" \\\n'
            '            --out "$RUNNER_TEMP/aeneas-rng-evidence"',
            'verify_model.py" --repo "$GITHUB_WORKSPACE"',
            'verify_release.py" --repo "$GITHUB_WORKSPACE" \\\n'
            '            --out "$RUNNER_TEMP/aeneas-rng-release-evidence"',
            'verify_release.py" --repo "$GITHUB_WORKSPACE" \\\n'
            '            --out "$RUNNER_TEMP/aeneas-range-release-evidence"',
        )
        for gate in gates:
            with self.subTest(gate=gate):
                call = f'          python3 "$gate/{gate}'
                self.assert_rejected(WORKFLOW, call, '          exit 0\n' + call, 'with a later completion check')

    def test_requires_completion_check_for_each_gate(self):
        for lane, groups in ((DEVELOPMENT_OUTPUTS, (DEVELOPMENT_OUTPUTS[:4], DEVELOPMENT_OUTPUTS[4:7],
                                                     DEVELOPMENT_OUTPUTS[7:])),
                             (RELEASE_OUTPUTS, (RELEASE_OUTPUTS[:3], RELEASE_OUTPUTS[3:6], RELEASE_OUTPUTS[6:8],
                                                RELEASE_OUTPUTS[8:10], RELEASE_OUTPUTS[10:12], RELEASE_OUTPUTS[12:]))):
            outputs = ' \\\n            '.join(' '.join(group) for group in groups)
            for name in lane:
                with self.subTest(output=name):
                    self.assert_rejected(
                        WORKFLOW, outputs, ' '.join(item for item in lane if item != name),
                        'with a later completion check',
                    )

    def test_requires_aggregate_dependencies_and_export(self):
        for old, new in (
            ('needs: [geometry-development, geometry-release]', 'needs: [geometry-development]'),
            ('AENEAS_RELEASE_RESULT: ${{ needs.geometry-release.result }}', 'AENEAS_RELEASE_RESULT: success'),
            ('AENEAS_RELEASE_MARKERS: ${{ needs.geometry-release.outputs.completions }}',
             'AENEAS_RELEASE_MARKERS: ${{ needs.geometry-development.outputs.completions }}'),
            ('check --commit "$GITHUB_SHA"', 'check --commit "unrelated"'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(WORKFLOW, old, new, 'geometry aggregate must require both proof jobs')
        self.assert_rejected(
            WORKFLOW, 'export release --run-dir', 'export development --run-dir',
            'release proof job must export its checked completion records',
        )

    def test_aggregate_requires_success_and_current_attempt_on_both_lanes(self):
        with tempfile.TemporaryDirectory() as output_dir:
            run_dir = Path(output_dir)
            payload = {'commit': 'correct-sha', 'run_id': '42', 'run_attempt': '2'}
            runner_output = run_dir / 'job-output.txt'
            env = dict(os.environ, GITHUB_RUN_ID='42', GITHUB_RUN_ATTEMPT='2', GITHUB_OUTPUT=str(runner_output))
            script = [sys.executable, '-B', str(self.repo / WORKFLOW_COMPLETION)]
            for lane, names in (('development', DEVELOPMENT_OUTPUTS), ('release', RELEASE_OUTPUTS)):
                for name in names:
                    marker = run_dir / name / 'completion.json'
                    marker.parent.mkdir()
                    marker.write_text(json.dumps(payload), encoding='utf-8')
                runner_output.write_text('', encoding='utf-8')
                export = [*script, 'export', lane, '--run-dir', output_dir, '--commit', 'correct-sha']
                result = subprocess.run(export, env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                markers = runner_output.read_text(encoding='utf-8').removeprefix('markers=').strip()
                self.assertEqual(json.loads(markers), {name: payload for name in names})
                env[f'AENEAS_{lane.upper()}_RESULT'] = 'success'
                env[f'AENEAS_{lane.upper()}_MARKERS'] = markers

            check = [*script, 'check', '--commit', 'correct-sha']
            result = subprocess.run(check, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            stale = json.loads(env['AENEAS_RELEASE_MARKERS'])
            stale[RELEASE_OUTPUTS[0]]['run_attempt'] = '1'
            stale_placement = json.loads(env['AENEAS_DEVELOPMENT_MARKERS'])
            stale_placement['aeneas-village-placement-evidence']['run_attempt'] = '1'
            for overrides, diagnostic in (
                ({'GITHUB_RUN_ATTEMPT': '3'}, 'different checkout or run attempt'),
                ({'GITHUB_RUN_ID': '43'}, 'different checkout or run attempt'),
                ({'AENEAS_RELEASE_MARKERS': json.dumps(stale)}, 'different checkout or run attempt'),
                ({'AENEAS_DEVELOPMENT_MARKERS': json.dumps(stale_placement)},
                 'aeneas-village-placement-evidence is for a different checkout or run attempt'),
                ({'AENEAS_DEVELOPMENT_MARKERS': ''}, 'Missing completion records for development'),
                ({'AENEAS_DEVELOPMENT_MARKERS': env['AENEAS_RELEASE_MARKERS']}, 'unexpected completion records'),
                ({'AENEAS_RELEASE_RESULT': 'cancelled'}, 'release proof job must succeed'),
            ):
                with self.subTest(overrides=overrides):
                    result = subprocess.run(check, env=dict(env, **overrides), text=True, capture_output=True)
                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertIn(diagnostic, result.stderr)

            marker = run_dir / RELEASE_OUTPUTS[-1] / 'completion.json'
            marker.write_text(json.dumps(dict(payload, commit='stale-sha')), encoding='utf-8')
            runner_output.write_text('', encoding='utf-8')
            export_release = [*script, 'export', 'release', '--run-dir', output_dir, '--commit', 'correct-sha']
            result = subprocess.run(export_release, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn('different checkout or run attempt', result.stderr)
            self.assertEqual(runner_output.read_text(encoding='utf-8'), '')
        step = '      - name: Require completed proof gates\n        if: always()'
        self.assert_rejected(WORKFLOW, step, step.replace('always()', 'false'), 'with a later completion check')

    def test_rejects_filtered_pull_requests(self):
        self.assert_rejected(
            WORKFLOW, '  pull_request:\n', "  pull_request:\n    paths:\n      - 'docs/**'\n",
            'must run on unfiltered pull requests',
        )

    def test_rejects_missing_terminal_writer(self):
        for path in (
            'aeneas/geometry/verify.py', 'aeneas/geometry/verify_capital.py',
            'aeneas/geometry/verify_capital_release.py',
            'aeneas/geometry/verify_village_release.py',
            'aeneas/range_sampling/verify_next_float_release.py',
            'aeneas/geometry/verify_board_init_release.py',
            'aeneas/geometry/verify_capital_writes_release.py',
            'aeneas/geometry/verify_quadrant_filter_release.py',
            'aeneas/geometry/verify_quadrant_scores_release.py',
            'aeneas/geometry/verify_quadrant_select_release.py',
            'aeneas/geometry/verify_start_board_release.py',
            'aeneas/geometry/verify_structure_tag_release.py',
            'aeneas/geometry/verify_structure_materialization_release.py',
            'aeneas/geometry/verify_placement.py', 'aeneas/geometry/verify_village_pruning.py',
            'aeneas/geometry/verify_village_placement.py',
            'aeneas/geometry/verify_village_eligibility.py',
            'aeneas/rng/verify.py',
            'aeneas/rng/verify_release.py',
            'aeneas/range_sampling/verify_release.py',
        ):
            with self.subTest(gate=path):
                self.assert_rejected(
                    Path('polyfish-rs/verification') / path, '    record_completion(args.out, commit)', '    return',
                    'must record completion after its proof checks',
                )

    def test_rejects_pruning_claim_or_binding_drift(self):
        self.assert_rejected(
            SHEET, 'whose selections come from\n  their current lists', 'for every generated board', 'reviewed wording',
        )
        self.assert_rejected(
            PRUNING, '(hw : 0 < width.val ∧ width.val ≤ 30) {candidates remaining : Candidates}',
            '(hw : 0 < width.val ∧ width.val ≤ 29) {candidates remaining : Candidates}', 'trace contracts',
        )
        self.assert_rejected(
            PRUNING, '(member : a ∈ candidates.val)', '(member : True)', 'trace contracts',
        )
        self.assert_rejected(
            PRUNING_GATE, 'MapgenProfile::prune_village_candidates', 'MapgenProfile::blocks_village',
            'capture the production method',
        )
        self.assert_rejected(
            WRITES, 'profile.prune_village_candidates(&mut candidates, selected, width);',
            '// profile.prune_village_candidates(&mut candidates, selected, width);', 'production village selection loop',
        )

    def test_rejects_overstated_ranged_claim_and_missing_trust_boundary(self):
        self.assert_rejected(
            SHEET, 'already selected valid quadrant', 'generated final board', 'reviewed wording',
        )
        self.assert_rejected(
            SHEET, "borrows and storage lifetimes.", 'operations.', 'reviewed wording',
        )
        self.assert_rejected(
            SHEET, "gate's checked Cargo development configuration", 'production release configuration',
            'reviewed wording',
        )

    def test_rejects_broader_village_loop_claims(self):
        for old, new in (
            ('and an eligibility callback that returns the\n  specified Boolean on each index, the candidate scan',
             'the candidate scan'),
            ('the draw callback `|len| rng.next_index(len)`\n'
             '  using the captured `DotNetRandom::next_index` from a valid initial RNG state',
             'any draw callback'),
            ('and a tag callback that successfully returns `"village"` on each call', 'for every final board'),
            ('callback that successfully returns `"village"`', 'callback that returns any string'),
            ("gate's checked Cargo development configuration on x86-64 Linux", 'deployed release configuration'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')

    def test_rejects_village_loop_contract_and_audit_changes(self):
        for path, old, new, diagnostic in (
            (COLLECTION, 'keepInst.call keep i = .ok (eligible i.val)', 'keepInst.call keep i = .ok false',
             'Village loop contract changed'),
            (BOARD_PLACEMENT, '(hlen : candidates.length ≤ 900)', '(hlen : candidates.length ≤ 899)',
             'Village loop contract changed'),
            (BOARD_PLACEMENT, 'recorded map finishedTile chosen r.1', 'recorded map finishedTile [] r.1',
             'Village loop contract changed'),
            (WRITES_PROOF, 'above := some "village"', 'above := none',
             'Village loop contract changed'),
            (BOARD_PLACEMENT_RNG, 'call_mut := OuterVillage.nextIndex', 'call_mut := fun rng len => ok (len, rng)',
             'Village loop contract changed'),
            (BOARD_PLACEMENT_RNG, '#print axioms place_post_terrain_seeded', '',
             'Every village loop theorem must have exactly one Lean axiom audit'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_unbound_village_loop_source_or_evidence(self):
        for before, after in (
            (
                'if self::packs_post_terrain_villages(settings.map_type, shape_water) {',
                'if self::packs_post_terrain_villages(settings.map_type, false) {',
            ),
            (
                'if self::packs_post_terrain_villages(settings.map_type, shape_water) {',
                'let packs_post_terrain_villages = |_: MapType, _: bool| true;\n'
                '    if packs_post_terrain_villages(settings.map_type, shape_water) {',
            ),
            (
                'uses_capital_quadrants(map_type) && (!shape_water || map_type == MapType::Lakes)',
                'uses_capital_quadrants(map_type) || (!shape_water || map_type == MapType::Lakes)',
            ),
            (
                'MapType::Drylands | MapType::Lakes | MapType::Archipelago | MapType::WaterWorld\n    )',
                'MapType::Drylands | MapType::Lakes | MapType::Archipelago | MapType::Continents\n    )',
            ),
        ):
            with self.subTest(before=before):
                self.assert_rejected(MAPGEN, before, after, 'production village selection loop')
        self.assert_rejected(
            MAPGEN, '&|| "village".to_string()', '&|| "ruin".to_string()',
            'production village selection loop',
        )
        self.assert_rejected(
            WRITES, 'settlements[index as usize] = 1;', 'settlements[index as usize] = 2;',
            'production tile and settlement writes',
        )
        self.assert_rejected(
            OUTER_VILLAGE_GATE, "compile_proof(args, baseline, baseline_env, 'OuterVillageRng', DRAW_THEOREMS)",
            'pass', 'Reviewed village loop capture, translation or audit changed',
        )
        self.assert_rejected(
            WORKFLOW, '--range "$RUNNER_TEMP/aeneas-range-model-evidence"',
            '--range "$RUNNER_TEMP/aeneas-range-model-evidence/mutation"',
            'geometry/verify_village_placement.py in an unconditional bash step',
        )

    def test_rejects_unbound_lighthouse_corner_claim(self):
        for path, old, new, diagnostic in (
            (SHEET, 'selects none of these indices and preserves the tile and settlement entries',
             'preserves every village on the final board and preserves the tile and settlement entries',
             'reviewed wording'),
            (SHEET, 'at each one. For a nonnegative',
             "at each one. The generator's lighthouse pass uses those indices at version\n"
             '  114 and above. For a nonnegative', 'reviewed wording'),
            (SHEET, '`LighthouseCorners.placement_excludes_lighthouse_corners`',
             '`LighthouseCorners.corners_only`', 'must link the production entries'),
            (LIGHTHOUSE_PROOF, 'theorem corners_exact (width : I32) (hw : 0 < width.val ∧ width.val ≤ 30)',
             'theorem corners_exact (width : I32) (hw : 0 < width.val ∧ width.val ≤ 29)',
             'Village loop contract changed'),
            (LIGHTHOUSE_PROOF, '#print axioms placement_excludes_lighthouse_corners', '',
             'Every village loop theorem must have exactly one Lean axiom audit'),
            (LIGHTHOUSES, 'size * size - 1', 'size + 1', 'production lighthouse corner targets and call site'),
            (MAPGEN, 'lighthouses::place(&mut map, size, settings.version,',
             'lighthouses::place(&mut map, size - 1, settings.version,',
             'production lighthouse corner targets and call site'),
            (OUTER_VILLAGE_GATE, "compile_proof(args, baseline, baseline_env, 'LighthouseCornersProof', CORNER_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_broader_ruin_or_primary_resource_claims(self):
        for old, new in (
            ('`ruins::try_place` helper returns', "generator's complete ruin pass returns"),
            ('When the adjacency\n  callback successfully returns a Boolean for the supplied slices and index\n'
             '  and the tag callback successfully returns a string, one attempt', 'For any callbacks, one attempt'),
            ('the same board size, an attempt at a recorded selection', 'any board size, an attempt at a recorded selection'),
            ('captured `primary_resource` selector returns a tag different from',
             'resource removal preserves every structure tagged'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')

    def test_rejects_unbound_ruin_and_primary_resource_evidence(self):
        for path, old, new, diagnostic in (
            (SHEET, '`RuinTarget.try_place_preserves_all_positive_statuses`',
             '`RuinTarget.target_excluded_exact`', 'must link the production entries'),
            (RUINS, 'settlements[index as usize] > 0', 'settlements[index as usize] > 1',
             'reviewed production ruin attempt helpers'),
            (MAPGEN, 'TribeType::Bardur | TribeType::Elyrion | TribeType::Hoodrick => "game",',
             'TribeType::Bardur | TribeType::Elyrion | TribeType::Hoodrick => "village",',
             'reviewed production primary resource selector'),
            (RUIN_PROOF, '(hruinMap : (ruinMap.length : Int) = tileCount.val)',
             '(hruinMap : (ruinMap.length : Int) ≤ tileCount.val)', 'Village loop contract changed'),
            (RUIN_PROOF, '#print axioms selected_villages_reject_ruin_targets', '',
             'Every village loop theorem must have exactly one Lean axiom audit'),
            (PRIMARY_RESOURCE_PROOF, 'tag ≠ toStr "village"', 'tag ≠ toStr "lighthouse"',
             'Village loop contract changed'),
            (OUTER_VILLAGE_GATE, "compile_proof(args, baseline, baseline_env, 'RuinTargetProof', RUIN_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE,
             "compile_proof(args, baseline, baseline_env, 'PrimaryResourceProof', PRIMARY_RESOURCE_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_broader_ruin_pass_claims(self):
        for old, new in (
            ('`ruins::place` loop takes tile and settlement-status slices of length',
             'generator produces a final board with tile and settlement-status slices of length'),
            ('return an in-bounds index, and leave a valid\n  state.',
             'return any index and leave any draw state.'),
            ('The tag callback must successfully return a\n  string.', 'The tag callback may fail.'),
            ('For positive `tile_count` and a valid initial RNG\n  state',
             'For any `tile_count` and RNG state'),
            ('using the checked\n  development `next_range(0, tile_count)` model',
             'using the release `next_range(0, tile_count)` model'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')

    def test_rejects_unbound_ruin_pass_evidence(self):
        for path, old, new, diagnostic in (
            (SHEET, '`RuinPass.place_seeded_preserves_settled_tiles`',
             '`RuinPass.place_preserves_settled_tiles`', 'must link the production entries'),
            (RUINS, 'attempted += 1;', 'attempted += 0;', 'reviewed production ruin loop'),
            (RUIN_PASS_PROOF, '(hmap : (map.length : Int) = tileCount.val)',
             '(hmap : (map.length : Int) ≤ tileCount.val)', 'Village loop contract changed'),
            (RUIN_PASS_RNG, '#print axioms place_seeded_preserves_settled_tiles', '',
             'Every village loop theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE, "compile_proof(args, baseline, baseline_env, 'RuinPassProof', RUIN_PASS_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "compile_proof(args, baseline, baseline_env, 'RuinPassRng', SEEDED_RUIN_PASS_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_broader_eligibility_claims(self):
        for old, new in (
            ('settlement-status slices must each contain exactly', 'the settlement-status slice may contain up to'),
            ('status 2 is a capital marker', 'status 1 is a capital marker'),
            ('post-terrain collector', 'final board generator'),
            ("gate's checked Cargo development configuration on x86-64 Linux, for\n  any profile",
             'deployed release binaries, for any profile'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')

    def test_rejects_eligibility_contract_and_audit_changes(self):
        for path, old, new, diagnostic in (
            (ELIGIBILITY_BOARD, '(htiles : tileCount.val = width.val * width.val)',
             '(htiles : tileCount.val ≤ width.val * width.val)', 'Village eligibility contract changed'),
            (ELIGIBILITY_BOARD, '(hmap : (map.length : Int) = tileCount.val)',
             '(hmap : (map.length : Int) = tileCount.val + 1)', 'Village eligibility contract changed'),
            (ELIGIBILITY_BOARD, '(hland : (land.length : Int) = tileCount.val)',
             '(hland : (land.length : Int) = tileCount.val + 1)', 'Village eligibility contract changed'),
            (ELIGIBILITY_BOARD, '(hsettlements : (settlements.length : Int) = tileCount.val)',
             '(hsettlements : (settlements.length : Int) = tileCount.val + 1)', 'Village eligibility contract changed'),
            (ELIGIBILITY_BOARD, "settlements.val[capital.val]'capital.isLt = 2#i32",
             "settlements.val[capital.val]'capital.isLt = 1#i32", 'Village eligibility contract changed'),
            (ELIGIBILITY_RULES, 'threshold profile (status = 2#i32)',
             'threshold profile (status = 1#i32)', 'Village eligibility contract changed'),
            (ELIGIBILITY_RULES, 'edge ≠ 3', 'edge ≠ 4', 'Village eligibility contract changed'),
            (ELIGIBILITY_BOARD, '#print axioms collected_capital_clearance', '',
             'Every village eligibility theorem must have exactly one Lean axiom audit'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_unbound_eligibility_source_or_evidence(self):
        self.assert_rejected(
            BOARD_INIT_SOURCE,
            'let tile_count = size * size;', 'let tile_count = size * size - 1;',
            'production square-board collection call',
        )
        self.assert_rejected(
            START_BOARD, 'board_init::initial_board(map_size)', 'board_init::initial_board(MapSize::Tiny)',
            'production square-board collection call',
        )
        self.assert_rejected(
            ELIGIBILITY_SOURCE, 'map[index as usize].terrain_type,', 'map[0].terrain_type,',
            'production candidate callback and array reads',
        )
        self.assert_rejected(
            ELIGIBILITY_GATE, "compile_proof(args, baseline, baseline_env, 'BoardEligibilityProof', BOARD_THEOREMS)",
            'pass', 'Reviewed eligibility capture or audit changed',
        )
        self.assert_rejected(
            WORKFLOW, '--out "$RUNNER_TEMP/aeneas-village-eligibility-evidence"',
            '--out "$RUNNER_TEMP/aeneas-village-pruning-evidence"',
            'geometry/verify_village_eligibility.py in an unconditional bash step',
        )

    def test_rejects_range_contract_scope_or_audit_changes(self):
        for path, old, new, diagnostic in (
            ('CertifiedRange.lean', '(ordered : lo.val < hi.val)', '(ordered : lo.val + 1 < hi.val)',
             'Float range or capital sampling contract changed'),
            ('CapturedFloatProof.lean', 'r = (lo, rng) ⦄', 'r.1 = lo ⦄',
             'Float range or capital sampling contract changed'),
            ('CertifiedCapital.lean', 'nextRange next yr.start yr.end', 'nextRange rng yr.start yr.end',
             'Float range or capital sampling contract changed'),
            ('CertifiedCapital.lean', '#print axioms from_seed_recovers_quadrant', '',
             'Every range theorem must have exactly one Lean axiom audit'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(RANGE / path, old, new, diagnostic)

    def test_rejects_drift_in_reviewed_capture_translator_and_audit(self):
        for path, old, new in (
            ('verify_model.py', 'DotNetRandom::next_range', 'DotNetRandom::next_index'),
            ('audit_range_llbc.py', "file['contents'].encode('utf-8') == source_bytes", 'True'),
            ('map_range_slice.py', "lambda a, b: f'{a} * {b}'", "lambda a, b: f'{a} + {b}'"),
            ('FloatRangePrimitives.lean', 'Float.Model.ofInt value.val', 'Float.Model.ofInt 0'),
            ('verify_float.py', 'check_axioms(output, theorems)', 'pass'),
        ):
            with self.subTest(path=path):
                self.assert_rejected(RANGE / path, old, new, 'Reviewed float capture, translation or audit changed')

    def test_rejects_unbound_capital_call_path_or_workflow_inputs(self):
        self.assert_rejected(
            MAPGEN.parent / 'mapgen/quadrant_capitals.rs',
            'draw(y_range.start, y_range.end)', 'draw(x_range.start, x_range.end)',
            'requires the two production capital draws',
        )
        self.assert_rejected(
            WORKFLOW, '--rng "$RUNNER_TEMP/aeneas-rng-evidence/baseline"',
            '--rng "$RUNNER_TEMP/aeneas-rng-evidence/mutation"',
            'range_sampling/verify_model.py in an unconditional bash step',
        )

    def test_release_range_requires_the_release_rng_receipt(self):
        self.assert_rejected(
            WORKFLOW, '--rng "$RUNNER_TEMP/aeneas-rng-release-evidence"',
            '--rng "$RUNNER_TEMP/aeneas-rng-evidence"',
            'range_sampling/verify_release.py in an unconditional bash step',
        )

    def test_release_capital_requires_release_range_evidence(self):
        self.assert_rejected(
            WORKFLOW, '--range "$RUNNER_TEMP/aeneas-range-release-evidence"',
            '--range "$RUNNER_TEMP/aeneas-range-model-evidence"',
            'geometry/verify_capital_release.py in an unconditional bash step',
        )

    def test_release_capital_rejects_broader_wording_and_wrong_links(self):
        for original, replacement in (
            ('`x86_64-unknown-linux-gnu` with default features, for widths',
             '`aarch64-unknown-linux-gnu` with default features, for widths'),
            ('Starting with an already selected valid quadrant', 'Starting before choosing a quadrant'),
            ('index whose replay classification recovers that quadrant', 'index that the final capital occupies'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(SHEET, original, replacement, 'reviewed wording')
        self.assert_rejected(
            SHEET, '`ReleaseCapitalSampling.from_seed_recovers_quadrant`',
            '`CapturedFloatRange.from_seed_recovers_quadrant`', 'must link the production entries',
        )
        self.assert_rejected(
            SHEET, '[Release range gate](../polyfish-rs/verification/aeneas/range_sampling/verify_release.py)',
            '[Release range gate](../polyfish-rs/verification/aeneas/range_sampling/verify_model.py)',
            'must link the production entries',
        )

    def test_release_capital_rejects_capture_dependency_and_mutation_drift(self):
        gate = GEOMETRY.with_name('verify_capital_release.py')
        for original, replacement in (
            ("'--locked', '--release', '--target', TARGET", "'--locked', '--target', TARGET"),
            ('crate::mapgen::capital_spawn_quadrant', 'crate::mapgen::generate'),
            ("file['contents'].encode('utf-8') == sources[source]", 'True'),
            ("json.loads((evidence / 'completion.json').read_text()) == completion_record(commit)", 'True'),
            ('dependencies = require_dependencies(args, commit)', 'dependencies = []'),
            ("replacement=b'range.start <= coordinate && coordinate <= range.end'",
             "replacement=b'range.start <= coordinate && coordinate < range.end'"),
            ("expected_errors=('unsolved goals', 'axisStop')", 'expected_errors=()'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(gate, original, replacement, 'Reviewed release capital capture')
        self.assert_rejected(
            GEOMETRY.with_name('CapitalChecks.lean'),
            '857#i32 30#i32 5#usize = Result.ok none', '857#i32 30#i32 5#usize = Result.ok (some 7#i32)',
            'mutation must check the original exclusive endpoint',
        )
        self.assert_rejected(
            GEOMETRY.with_name('verify.py'), 'source.write_bytes(source_bytes.replace(boundary, replacement))',
            'source.write_bytes(source_bytes)', 'Reviewed release capital toolchain, audit or mutation helper',
        )
        self.assert_rejected(
            COMPLETION, 'if record != expected:', 'if False:', 'Reviewed release capital capture, proof or completion',
        )

    def test_release_capital_rejects_changed_draws_and_missing_axiom_audit(self):
        proof = RANGE / 'ReleaseCapitalSampling.lean'
        self.assert_rejected(
            proof, 'nextRange next yr.start yr.end', 'nextRange rng yr.start yr.end', 'two-draw contract changed',
        )
        self.assert_rejected(
            proof, 'I32.wrapping_mul y (i32 w)', 'I32.wrapping_mul x (i32 w)', 'two-draw contract changed',
        )
        self.assert_rejected(
            proof, '#print axioms from_seed_recovers_quadrant', '', 'Every release capital theorem',
        )

    def test_release_village_requires_its_profile_inputs_and_intermediate_scope(self):
        for original, replacement in (
            ('with default features, the post-terrain village', 'with any features, the post-terrain village'),
            ('for every profile and width 1 through 30. It requires a tile',
             'for every profile and positive width. It requires a tile'),
            ('that length, the draw callback `|len| rng.next_index(len)` using the captured\n'
             '  `DotNetRandom::next_index` from a valid initial RNG state',
             'any length, any input RNG state'),
            ('the draw callback `|len| rng.next_index(len)` using the captured\n'
             '  `DotNetRandom::next_index` from a valid initial RNG state',
             'any draw callback with a valid initial RNG state'),
            ('and a tag callback\n  that successfully returns `"village"` on each call', 'and any tag callback'),
            ('This claim ends at the phase\'s returned arrays.', 'These statements hold for the final board.'),
            ('Whether that branch executes\n  with these inputs is a separate proof obligation.',
             'The generator always executes this branch with these inputs.'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(SHEET, original, replacement, 'reviewed wording')
        self.assert_rejected(
            SHEET, '[Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py)',
            '[Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_placement.py)',
            'must link',
        )

    def test_release_village_requires_the_reviewed_capture_and_negative_controls(self):
        for original, replacement in (
            ("'--locked', '--release', '--target', RELEASE_TARGET",
             "'--locked', '--target', RELEASE_TARGET"),
            ('== source_bytes[path].decode(\'utf-8\')', 'is not None'),
            ('dependencies = require_dependencies(args, commit)', 'dependencies = []'),
            ('        check_mutations(args, commit, source_bytes, env, dependencies, scratch)\n', ''),
            ('baseline, env, source_bytes, dependencies, tail=True)',
             'baseline, env, source_bytes, dependencies, tail=False)'),
            ("('AsymmetricTailProof', TAIL_THEOREMS),", ''),
            ('        check_tail_mutation(args, commit, source_bytes, env, dependencies, scratch)\n', ''),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(RELEASE_VILLAGE_GATE, original, replacement, 'Reviewed release village capture')
        self.assert_rejected(
            GEOMETRY.with_name('verify.py'), "require(rc == 0, f'Generated model failed to check:",
            "require(True, f'Generated model failed to check:", 'Reviewed release village toolchain',
        )

    def test_release_village_requires_same_attempt_release_completion(self):
        self.assert_rejected(
            WORKFLOW_COMPLETION, "        'aeneas-village-release-evidence',\n", '',
            'requires current-attempt release completion evidence',
        )
        self.assert_rejected(
            WORKFLOW_COMPLETION, 'if records[name] != expected:', 'if False:',
            'requires current-attempt release completion evidence',
        )
        self.assert_rejected(
            WORKFLOW, 'verify_village_release.py" --repo "$GITHUB_WORKSPACE"',
            'verify_village_placement.py" --repo "$GITHUB_WORKSPACE"',
            'geometry/verify_village_release.py in an unconditional bash step',
        )

    def test_next_float_claim_requires_exact_scope_witness_and_links(self):
        for original, replacement in (
            ('with default features, `DotNetRandom::next_float`',
             'with all Cargo features, `DotNetRandom::next_float`'),
            ('completes from a valid RNG state and returns valid RNG state.',
             'completes for any RNG state.'),
            ('raw integer sample `2147483646`, the binary32 result model yields',
             'raw integer sample `2147483645`, the binary32 result model yields'),
            ('Its reachability from a seed and the generator\'s use of the draw are\n'
             '  separate proof obligations.',
             'This proves the generator reaches the draw from every seed.'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(SHEET, original, replacement, 'reviewed wording')
        self.assert_rejected(
            SHEET, '[`PolyfishNextFloat.exact_state_projection`]',
            '[`PolyfishNextFloat.seeded_generation`]', 'must link the production entries',
        )

    def test_next_float_claim_requires_bound_source_projection_and_capture(self):
        self.assert_rejected(
            Path('polyfish-rs/src/dotnet_rng.rs'), '        self.sample() as f32',
            '        self.internal_sample();\n        self.sample() as f32',
            'requires the production sample and narrowing wrapper',
        )
        self.assert_rejected(
            NEXT_FLOAT_PROOF, '#print axioms exact_state_projection', '',
            'Every next-float theorem must have exactly one Lean axiom audit',
        )
        self.assert_rejected(
            NEXT_FLOAT_PROOF, '0x3f800000 := by decide', '0x3f7fffff := by decide',
            'Reviewed next-float projection or binary32 witness changed',
        )
        for original, replacement in (
            ("'--locked', '--release', '--target', TARGET", "'--locked', '--target', TARGET"),
            ('dependencies = require_dependencies(args, commit)', 'dependencies = []'),
            ('check_mutation(args, commit, source_bytes, env, scratch)\n    require', 'pass\n    require'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(NEXT_FLOAT_GATE, original, replacement, 'Reviewed next-float capture')

    def test_next_float_claim_requires_the_current_release_attempt(self):
        self.assert_rejected(
            WORKFLOW_COMPLETION, "        'aeneas-next-float-release-evidence',\n", '',
            'The next-float claim requires current-attempt release completion evidence',
        )

    def test_board_initialization_claim_requires_exact_widths_fields_and_scope(self):
        for original, replacement in (
            ('with default features, `board_init::initial_board`',
             'with any Cargo features, `board_init::initial_board`'),
            ('widths 11, 14, 16, 18, 20, and 30 respectively.',
             'all widths from 11 through 30.'),
            ('tribe affinity, or original tribe affinity, and every land flag is false.',
             'or tribe affinity, and every land flag is true.'),
            ('an integer count from 0 through 900, `board_init::empty_settlements`',
             'any signed count, `board_init::empty_settlements`'),
            ("A structural check matches the generator's allocation call sites. Their\n"
             '  execution and the later generator phases are separate proof obligations.',
             'This proves the generator initializes and returns a final board.'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(SHEET, original, replacement, 'reviewed wording')
        self.assert_rejected(
            SHEET, '[`InitialBoardProof.empty_settlements_exact`]', '[`InitialBoardProof.final_board_exact`]',
            'must link the production entries',
        )

    def test_board_initialization_requires_source_theorems_and_capture(self):
        self.assert_rejected(
            START_BOARD, 'board_init::empty_settlements(tile_count)', 'board_init::empty_settlements(tile_count - 1)',
            'requires the production allocation call sites',
        )
        self.assert_rejected(
            BOARD_INIT_SOURCE, 'vec![false; tile_count as usize]', 'vec![true; tile_count as usize]',
            'Reviewed production board initialization source changed',
        )
        self.assert_rejected(
            BOARD_INIT_PROOF, '#print axioms empty_settlements_exact', '',
            'Every board initialization theorem must have exactly one Lean axiom audit',
        )
        self.assert_rejected(
            BOARD_INIT_PROOF, '| .Massive => 30#i32', '| .Massive => 31#i32',
            'Reviewed board initialization contract changed',
        )
        for original, replacement in (
            ("'--locked', '--release', '--target', TARGET", "'--locked', '--target', TARGET"),
            ('    audit_capture(crate, llbc, sources)', '    pass'),
            ('expected_errors=("\'change\' tactic failed", \'idx := 0#i32\')', 'expected_errors=()'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(BOARD_INIT_GATE, original, replacement, 'Reviewed release board initialization')

    def test_board_initialization_requires_the_current_release_attempt(self):
        self.assert_rejected(
            WORKFLOW_COMPLETION, "        'aeneas-board-init-release-evidence',\n", '',
            'The board initialization claim requires current-attempt release completion evidence',
        )

    def test_capital_writes_require_exact_inputs_marker_scope_and_links(self):
        for original, replacement in (
            ('with default features, `capital_writes::stamp_capitals`',
             'with all Cargo features, `capital_writes::stamp_capitals`'),
            ('terminates for supplied nonnegative positions within both the tile and land-flag',
             'terminates for all possible positions in the tile'),
            ('and the tag callback must successfully return `"capital"`.',
             'and the tag callback may return any tag.'),
            ('From a zero-filled settlement slice the result is 2 exactly at',
             'From any settlement slice the result is 2 exactly at'),
            ('Capital selection, whether the generator\n'
             '  executes the calls with these inputs, and later board phases are separate proof\n'
             '  obligations.',
             'The generator selects and marks every final capital.'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(SHEET, original, replacement, 'reviewed wording')
        self.assert_rejected(
            SHEET, '[`CapitalWritesProof.markers_from_empty`]', '[`CapitalWritesProof.final_capital_positions`]',
            'must link the production entries',
        )

    def test_capital_writes_require_source_theorems_and_capture(self):
        self.assert_rejected(
            MAPGEN, '&|| "capital".to_string(),', '&|| "village".to_string(),',
            'requires the production write call sites and tag callback',
        )
        self.assert_rejected(
            START_BOARD, 'capital_writes::mark_capitals(&capital_cells, &mut village_map);',
            'capital_writes::mark_capitals(&[], &mut village_map);',
            'requires the production write call sites and tag callback',
        )
        self.assert_rejected(
            CAPITAL_WRITES_SOURCE, 'settlements[capitals[i] as usize] = 2;',
            'settlements[capitals[i] as usize] = 1;', 'Reviewed production capital write source changed',
        )
        self.assert_rejected(
            CAPITAL_WRITES_PROOF, '#print axioms stamp_capitals_exact', '',
            'Every capital writes theorem must have exactly one Lean axiom audit',
        )
        self.assert_rejected(
            CAPITAL_WRITES_PROOF, 'if cell ∈ capitals.val.map Position then 2#i32 else 0#i32',
            'if cell ∈ capitals.val.map Position then 1#i32 else 0#i32',
            'Reviewed capital write contract changed',
        )
        self.assert_rejected(
            CAPITAL_WRITES_GATE, "'current.update cell 1#i32'", "'current.update cell 2#i32'",
            'Reviewed release capital write capture',
        )

    def test_capital_writes_require_current_release_completion(self):
        self.assert_rejected(
            WORKFLOW_COMPLETION, "        'aeneas-capital-writes-release-evidence',\n", '',
            'The capital writes claim requires current-attempt release completion evidence',
        )

    def test_release_range_rejects_broader_wording_and_wrong_theorem_links(self):
        for original, replacement in (
            ('`x86_64-unknown-linux-gnu` with default features, for ordered signed 32-bit',
             '`aarch64-unknown-linux-gnu` with default features, for ordered signed 32-bit'),
            ('endpoints `lo < hi` and a valid RNG state, `next_range` completes',
             'endpoints `lo < hi` and any RNG state, `next_range` completes'),
            ('When `hi ≤ lo`, it returns `lo` and leaves the state unchanged.\n  The source binding',
             'Both release capital draws recover the quadrant.\n  The source binding'),
            ('printer, Aeneas for the RNG dependency, and the local LLBC validator and',
             'printer, and the local LLBC validator and'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(SHEET, original, replacement, 'reviewed wording')
        self.assert_rejected(
            SHEET, '`PolyfishBinary64.seeded_nextRange_positive`',
            '`CapturedFloatRange.from_seed_recovers_quadrant`', 'must link the production entries',
        )
        self.assert_rejected(
            SHEET, '[Release RNG gate](../polyfish-rs/verification/aeneas/rng/verify_release.py) ·\n  [LLBC validator]',
            '[Release RNG gate](../polyfish-rs/verification/aeneas/rng/verify.py) ·\n  [LLBC validator]',
            'must link the production entries',
        )

    def test_release_range_rejects_unreviewed_capture_and_proof_bindings(self):
        for original, replacement in (
            ("'--locked', '--release', '--target', TARGET", "'--locked', '--target', TARGET"),
            ("crate = args.repo / 'polyfish-rs'", "crate = args.repo / 'probe'"),
            ('DotNetRandom::next_range', 'DotNetRandom::next_index'),
            ("json.loads(marker.read_text()) == completion_record(commit)", 'marker.exists()'),
            ("'source_sha256': digest(source)", "'source_sha256': digest(baseline / 'Rng.lean')"),
            ("profile='release', target=TARGET, crate_name='polyfish'", "profile='development', target=TARGET"),
            ('    check_range(args, source, rust_env, lean_env)', '    pass'),
        ):
            with self.subTest(replacement=replacement):
                self.assert_rejected(
                    RANGE / 'verify_release.py', original, replacement, 'Reviewed release range capture',
                )
        self.assert_rejected(
            RANGE / 'CertifiedRange.lean', '#print axioms seeded_nextRange_positive', '',
            'Every range theorem must have exactly one Lean axiom audit',
        )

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
            village_placement = markers[AENEAS_OUTPUTS.index('aeneas-village-placement-evidence')]
            for marker in (markers[2], village_placement, markers[-2], markers[-1]):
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
