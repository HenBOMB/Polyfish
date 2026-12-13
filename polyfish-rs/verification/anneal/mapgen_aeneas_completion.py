"""Verify that every proof job completed on the current workflow attempt."""

import argparse
import json
import os
import re
import sys
from pathlib import Path


LANES = {
    'development': (
        'aeneas-geometry-evidence', 'aeneas-capital-evidence', 'aeneas-placement-evidence',
        'aeneas-rng-evidence', 'aeneas-village-pruning-evidence', 'aeneas-range-model-evidence',
        'aeneas-village-placement-evidence', 'aeneas-village-eligibility-evidence',
    ),
    'release-rng': (
        'aeneas-rng-release-evidence', 'aeneas-range-release-evidence', 'aeneas-capital-release-evidence',
        'aeneas-village-release-evidence',
        'aeneas-next-float-release-evidence',
        'aeneas-quadrant-select-release-evidence',
        'aeneas-start-board-release-evidence',
    ),
    'release-independent': (
        'aeneas-board-init-release-evidence',
        'aeneas-capital-writes-release-evidence',
        'aeneas-quadrant-filter-release-evidence',
        'aeneas-structure-tag-release-evidence',
        'aeneas-quadrant-scores-release-evidence',
        'aeneas-materialization-release-evidence',
        'aeneas-board-tiles-dense-release-evidence',
        'aeneas-reserved-start-evidence',
        'aeneas-board-resources-dense-evidence',
        'aeneas-quota-evidence',
    ),
}
RELEASE_WORKERS = ('release-rng', 'release-independent')
WORKERS = ('development', *RELEASE_WORKERS)
LANES['release'] = tuple(output for lane in RELEASE_WORKERS for output in LANES[lane])
CHECK_LANES = ('development', 'release')
COMPLETION_HELPERS = {
    'aggregate', 'check_parallel_completion', 'check_records', 'env_prefix',
    'export_records', 'main', 'read_job_records',
}
SCRIPT = '"$GITHUB_WORKSPACE/polyfish-rs/verification/anneal/mapgen_aeneas_completion.py"'
SETUP = '      - uses: ./.github/actions/setup-aeneas\n'
CHECKOUT = (
    '      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2\n'
    '        with:\n'
    '          persist-credentials: false\n'
)


def env_prefix(lane):
    return f'AENEAS_{lane.replace("-", "_").upper()}'


def aggregate(lanes, name, command, *, export=False):
    needs = ', '.join(f'geometry-{lane}' for lane in lanes)
    lines = [
        '    runs-on: ubuntu-24.04',
        f'    needs: [{needs}]',
        '    if: always()',
    ]
    if export:
        lines += ['    outputs:', '      completions: ${{ steps.merge-completion.outputs.markers }}']
    lines += ['    steps:', CHECKOUT, f'      - name: {name}']
    if export:
        lines.append('        id: merge-completion')
    lines += ['        if: always()', '        env:']
    for lane in lanes:
        prefix = env_prefix(lane)
        lines += [
            f'          {prefix}_RESULT: ${{{{ needs.geometry-{lane}.result }}}}',
            f'          {prefix}_MARKERS: ${{{{ needs.geometry-{lane}.outputs.completions }}}}',
        ]
    lines += ['        shell: bash', '        run: |', f'          python3 {SCRIPT} {command} --commit "$GITHUB_SHA"']
    return '\n'.join(lines)


def check_parallel_completion(workflow: str) -> None:
    job_text = workflow.partition('\njobs:\n')[2]
    blocks = re.split(r'^  ([\w-]+):[ \t]*\n', job_text, flags=re.MULTILINE)[1:]
    jobs = dict(zip(blocks[::2], blocks[1::2]))
    if jobs.get('geometry', '').rstrip() != aggregate(
            CHECK_LANES, 'Require current-attempt proof completion', 'check'):
        raise ValueError('The geometry aggregate must require both proof jobs and their current-attempt completions')
    if jobs.get('geometry-release', '').rstrip() != aggregate(
            RELEASE_WORKERS, 'Require current-attempt release proof completion', 'merge-release', export=True):
        raise ValueError('The release aggregate must require both release workers and their current-attempt completions')

    for lane in WORKERS:
        job = jobs.get(f'geometry-{lane}', '')
        output = '    outputs:\n      completions: ${{ steps.export-completion.outputs.markers }}\n'
        export = (
            '      - name: Export verified completion records\n'
            '        id: export-completion\n'
            '        shell: bash\n'
            '        run: |\n'
            f'          python3 {SCRIPT} export {lane} --run-dir "$RUNNER_TEMP" --commit "$GITHUB_SHA"'
        )
        if (job.count(output) != 1 or job.count(CHECKOUT + '\n' + SETUP) != 1
                or not job.rstrip().endswith(export) or job.count('        id: export-completion\n') != 1):
            raise ValueError(f'The {lane} proof job must export its checked completion records')


def check_records(lane, records, expected):
    if not isinstance(records, dict) or set(records) != set(LANES[lane]):
        raise ValueError(f'Missing or unexpected completion records for {lane}')
    for name in LANES[lane]:
        if records[name] != expected:
            raise ValueError(f'{name} is for a different checkout or run attempt. Rerun all proof jobs.')


def read_job_records(lanes, expected):
    records = {}
    errors = []
    for lane in lanes:
        prefix = env_prefix(lane)
        try:
            if os.environ.get(f'{prefix}_RESULT') != 'success':
                raise ValueError(f'The {lane} proof job must succeed')
            raw = os.environ.get(f'{prefix}_MARKERS')
            if not raw:
                raise ValueError(f'Missing completion records for {lane}. Rerun all proof jobs.')
            lane_records = json.loads(raw)
            check_records(lane, lane_records, expected)
            records.update(lane_records)
        except json.JSONDecodeError as error:
            errors.append(f'Invalid completion records for {lane}: {error.msg}')
        except ValueError as error:
            errors.append(str(error))
    if errors:
        raise ValueError('\n'.join(errors))
    return records


def export_records(records):
    with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as output:
        output.write('markers=' + json.dumps(records, separators=(',', ':')) + '\n')


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aeneas/geometry'))
    from verify_completion import MARKER, completion_record

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('lane', choices=WORKERS)
    export.add_argument('--run-dir', required=True, type=Path)
    export.add_argument('--commit', required=True)
    check = commands.add_parser('check')
    check.add_argument('--commit', required=True)
    merge = commands.add_parser('merge-release')
    merge.add_argument('--commit', required=True)
    args = parser.parse_args()
    expected = completion_record(args.commit)
    if not expected['run_id'] or not expected['run_attempt']:
        parser.error('Expected a GitHub Actions run ID and attempt')

    if args.command == 'export':
        records = {name: json.loads((args.run_dir / name / MARKER).read_text(encoding='utf-8'))
                   for name in LANES[args.lane]}
        check_records(args.lane, records, expected)
        export_records(records)
    elif args.command == 'merge-release':
        records = read_job_records(RELEASE_WORKERS, expected)
        check_records('release', records, expected)
        export_records(records)
    else:
        read_job_records(CHECK_LANES, expected)
        print('Confirmed current-attempt development and release proof completion')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f'Aeneas workflow completion: {error}')
