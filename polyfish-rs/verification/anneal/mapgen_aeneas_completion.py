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
    'release': (
        'aeneas-rng-release-evidence', 'aeneas-range-release-evidence', 'aeneas-capital-release-evidence',
        'aeneas-village-release-evidence',
        'aeneas-next-float-release-evidence',
        'aeneas-board-init-release-evidence',
        'aeneas-capital-writes-release-evidence',
        'aeneas-quadrant-filter-release-evidence',
        'aeneas-structure-tag-release-evidence',
        'aeneas-quadrant-scores-release-evidence',
        'aeneas-materialization-release-evidence',
        'aeneas-quadrant-select-release-evidence',
        'aeneas-start-board-release-evidence',
    ),
}
SCRIPT = '"$GITHUB_WORKSPACE/polyfish-rs/verification/anneal/mapgen_aeneas_completion.py"'
SETUP = '      - uses: ./.github/actions/setup-aeneas\n'
CHECKOUT = (
    '      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2\n'
    '        with:\n'
    '          persist-credentials: false\n'
)
AGGREGATE = (
    '    runs-on: ubuntu-24.04\n'
    '    needs: [geometry-development, geometry-release]\n'
    '    if: always()\n'
    '    steps:\n'
    + CHECKOUT
    + '\n'
    '      - name: Require current-attempt proof completion\n'
    '        if: always()\n'
    '        env:\n'
    '          AENEAS_DEVELOPMENT_RESULT: ${{ needs.geometry-development.result }}\n'
    '          AENEAS_DEVELOPMENT_MARKERS: ${{ needs.geometry-development.outputs.completions }}\n'
    '          AENEAS_RELEASE_RESULT: ${{ needs.geometry-release.result }}\n'
    '          AENEAS_RELEASE_MARKERS: ${{ needs.geometry-release.outputs.completions }}\n'
    '        shell: bash\n'
    '        run: |\n'
    f'          python3 {SCRIPT} check --commit "$GITHUB_SHA"'
)


def check_parallel_completion(workflow: str) -> None:
    job_text = workflow.partition('\njobs:\n')[2]
    blocks = re.split(r'^  ([\w-]+):[ \t]*\n', job_text, flags=re.MULTILINE)[1:]
    jobs = dict(zip(blocks[::2], blocks[1::2]))
    if jobs.get('geometry', '').rstrip() != AGGREGATE:
        raise ValueError('The geometry aggregate must require both proof jobs and their current-attempt completions')

    for lane in LANES:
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


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aeneas/geometry'))
    from verify_completion import MARKER, completion_record

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('lane', choices=LANES)
    export.add_argument('--run-dir', required=True, type=Path)
    export.add_argument('--commit', required=True)
    check = commands.add_parser('check')
    check.add_argument('--commit', required=True)
    args = parser.parse_args()
    expected = completion_record(args.commit)
    if not expected['run_id'] or not expected['run_attempt']:
        parser.error('Expected a GitHub Actions run ID and attempt')

    if args.command == 'export':
        records = {name: json.loads((args.run_dir / name / MARKER).read_text(encoding='utf-8'))
                   for name in LANES[args.lane]}
        check_records(args.lane, records, expected)
        with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as output:
            output.write('markers=' + json.dumps(records, separators=(',', ':')) + '\n')
        return

    for lane in LANES:
        prefix = f'AENEAS_{lane.upper()}'
        if os.environ.get(f'{prefix}_RESULT') != 'success':
            raise ValueError(f'The {lane} proof job must succeed')
        raw = os.environ.get(f'{prefix}_MARKERS')
        if not raw:
            raise ValueError(f'Missing completion records for {lane}. Rerun all proof jobs.')
        check_records(lane, json.loads(raw), expected)
        print(f'Confirmed current-attempt {lane} proof completion')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f'Aeneas workflow completion: {error}')
