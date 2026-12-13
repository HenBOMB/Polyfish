import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


WORKFLOW = Path('.github/workflows/aeneas-geometry.yml')
WORKFLOW_COMPLETION = Path('polyfish-rs/verification/anneal/mapgen_aeneas_completion.py')
DEVELOPMENT = (
    'aeneas-geometry-evidence', 'aeneas-capital-evidence', 'aeneas-placement-evidence',
    'aeneas-rng-evidence', 'aeneas-village-pruning-evidence', 'aeneas-range-model-evidence',
    'aeneas-village-placement-evidence', 'aeneas-village-eligibility-evidence',
)
RELEASE_RNG = (
    'aeneas-rng-release-evidence', 'aeneas-range-release-evidence', 'aeneas-capital-release-evidence',
    'aeneas-village-release-evidence', 'aeneas-next-float-release-evidence', 'aeneas-quadrant-select-release-evidence',
    'aeneas-start-board-release-evidence',
)
RELEASE_INDEPENDENT = (
    'aeneas-board-init-release-evidence', 'aeneas-capital-writes-release-evidence',
    'aeneas-quadrant-filter-release-evidence', 'aeneas-quadrant-scores-release-evidence',
    'aeneas-structure-tag-release-evidence', 'aeneas-materialization-release-evidence',
    'aeneas-board-tiles-dense-release-evidence',
    'aeneas-reserved-start-evidence',
    'aeneas-board-resources-dense-evidence',
    'aeneas-quota-evidence',
)
AENEAS_OUTPUTS = DEVELOPMENT + RELEASE_RNG + RELEASE_INDEPENDENT


class CompletionTests:
    def test_requires_completion_check_for_each_gate(self):
        heading = '      - name: Require completed proof gates\n'
        workflow = (self.repo / WORKFLOW).read_text()
        completion_steps = workflow.split(heading)[1:]
        for block, names in zip(completion_steps, (DEVELOPMENT, RELEASE_RNG, RELEASE_INDEPENDENT), strict=True):
            step = heading + block.partition('\n\n')[0]
            configured = set(step.split()) & set(AENEAS_OUTPUTS)
            self.assertEqual(configured, set(names))
            for name in names:
                with self.subTest(output=name):
                    self.assert_rejected(
                        WORKFLOW, step, step.replace(name, '', 1),
                        'with a later completion check',
                    )
        step = '      - name: Require completed proof gates\n        if: always()'
        self.assert_rejected(WORKFLOW, step, step.replace('always()', 'false'), 'with a later completion check')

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
        for old, new in (
            ('needs: [geometry-release-rng, geometry-release-independent]', 'needs: [geometry-release-rng]'),
            ('AENEAS_RELEASE_INDEPENDENT_RESULT: ${{ needs.geometry-release-independent.result }}',
             'AENEAS_RELEASE_INDEPENDENT_RESULT: success'),
            ('AENEAS_RELEASE_RNG_MARKERS: ${{ needs.geometry-release-rng.outputs.completions }}',
             'AENEAS_RELEASE_RNG_MARKERS: ${{ needs.geometry-release-independent.outputs.completions }}'),
            ('merge-release --commit "$GITHUB_SHA"', 'merge-release --commit "unrelated"'),
            ('        id: merge-completion\n        if: always()', '        id: merge-completion\n        if: false'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(WORKFLOW, old, new, 'release aggregate must require both release workers')
        for lane in ('release-rng', 'release-independent'):
            self.assert_rejected(
                WORKFLOW, f'export {lane} --run-dir', 'export development --run-dir',
                f'{lane} proof job must export its checked completion records',
            )

    def test_requires_reviewed_job_receipt_validation(self):
        self.assert_rejected(
            WORKFLOW_COMPLETION,
            "if os.environ.get(f'{prefix}_RESULT') != 'success':",
            'if False:',
            'requires current-attempt release completion evidence',
        )

    def test_aggregate_requires_success_and_current_attempt_on_every_worker(self):
        with tempfile.TemporaryDirectory() as output_dir:
            run_dir = Path(output_dir)
            payload = {'commit': 'correct-sha', 'run_id': '42', 'run_attempt': '2'}
            runner_output = run_dir / 'job-output.txt'
            env = dict(os.environ, GITHUB_RUN_ID='42', GITHUB_RUN_ATTEMPT='2', GITHUB_OUTPUT=str(runner_output))
            script = [sys.executable, '-B', str(self.repo / WORKFLOW_COMPLETION)]

            def run(command, updates=None, error=None):
                runner_output.write_text('', encoding='utf-8')
                result = subprocess.run(
                    [*script, *command, '--commit', 'correct-sha'], env=dict(env, **(updates or {})),
                    text=True, capture_output=True,
                )
                output = runner_output.read_text(encoding='utf-8')
                if error:
                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertIn(error, result.stderr)
                    self.assertEqual(output, '')
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                return output.removeprefix('markers=').strip()

            for lane, names in (('development', DEVELOPMENT), ('release-rng', RELEASE_RNG),
                                ('release-independent', RELEASE_INDEPENDENT)):
                for name in names:
                    marker = run_dir / name / 'completion.json'
                    marker.parent.mkdir()
                    marker.write_text(json.dumps(payload), encoding='utf-8')
                markers = run(['export', lane, '--run-dir', output_dir])
                self.assertEqual(json.loads(markers), {name: payload for name in names})
                prefix = f'AENEAS_{lane.replace("-", "_").upper()}'
                env[f'{prefix}_RESULT'] = 'success'
                env[f'{prefix}_MARKERS'] = markers

            stale = json.loads(env['AENEAS_RELEASE_RNG_MARKERS'])
            stale[RELEASE_RNG[0]]['run_attempt'] = '1'
            for overrides, diagnostic in (
                ({'AENEAS_RELEASE_RNG_MARKERS': json.dumps(stale)}, 'different checkout or run attempt'),
                ({'GITHUB_RUN_ID': '43'}, 'different checkout or run attempt'),
                ({'AENEAS_RELEASE_INDEPENDENT_MARKERS': ''}, 'Missing completion records for release-independent'),
                ({'AENEAS_RELEASE_INDEPENDENT_MARKERS': '{broken'}, 'Invalid completion records for release-independent'),
                ({'AENEAS_RELEASE_INDEPENDENT_MARKERS': env['AENEAS_RELEASE_RNG_MARKERS']},
                 'unexpected completion records for release-independent'),
                ({'AENEAS_RELEASE_INDEPENDENT_RESULT': 'skipped'}, 'release-independent proof job must succeed'),
                ({'AENEAS_RELEASE_RNG_RESULT': 'failure', 'AENEAS_RELEASE_INDEPENDENT_RESULT': 'cancelled'},
                 'release-rng proof job must succeed\nThe release-independent proof job must succeed'),
            ):
                with self.subTest(overrides=overrides):
                    run(['merge-release'], overrides, diagnostic)

            env['AENEAS_RELEASE_MARKERS'] = run(['merge-release'])
            self.assertEqual(json.loads(env['AENEAS_RELEASE_MARKERS']),
                             {name: payload for name in RELEASE_RNG + RELEASE_INDEPENDENT})
            env['AENEAS_RELEASE_RESULT'] = 'success'
            run(['check'])
            stale_placement = json.loads(env['AENEAS_DEVELOPMENT_MARKERS'])
            stale_placement['aeneas-village-placement-evidence']['run_attempt'] = '1'
            for overrides, diagnostic in (
                ({'GITHUB_RUN_ATTEMPT': '3'}, 'different checkout or run attempt'),
                ({'GITHUB_RUN_ID': '43'}, 'different checkout or run attempt'),
                ({'AENEAS_DEVELOPMENT_MARKERS': json.dumps(stale_placement)},
                 'aeneas-village-placement-evidence is for a different checkout or run attempt'),
                ({'AENEAS_RELEASE_MARKERS': env['AENEAS_RELEASE_RNG_MARKERS']}, 'unexpected completion records for release'),
                ({'AENEAS_DEVELOPMENT_MARKERS': ''}, 'Missing completion records for development'),
                ({'AENEAS_RELEASE_RESULT': 'cancelled'}, 'release proof job must succeed'),
            ):
                with self.subTest(overrides=overrides):
                    run(['check'], overrides, diagnostic)

            marker = run_dir / RELEASE_INDEPENDENT[-1] / 'completion.json'
            marker.write_text(json.dumps(dict(payload, commit='stale-sha')), encoding='utf-8')
            export_independent = ['export', 'release-independent', '--run-dir', output_dir]
            run(export_independent, error='different checkout or run attempt')
            marker.unlink()
            run(export_independent, error='No such file or directory')
