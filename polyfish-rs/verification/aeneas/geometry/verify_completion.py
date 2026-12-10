#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path


MARKER = 'completion.json'


def completion_record(commit):
    return {
        'commit': commit,
        'run_id': os.environ.get('GITHUB_RUN_ID'),
        'run_attempt': os.environ.get('GITHUB_RUN_ATTEMPT'),
    }


def record_completion(output_dir, commit):
    (output_dir / MARKER).write_text(json.dumps(completion_record(commit)) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Require proof completion for this CI checkout and run attempt')
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    parser.add_argument('outputs', nargs='+')
    args = parser.parse_args()
    expected = completion_record(args.commit)
    for name in args.outputs:
        marker = args.run_dir / name / MARKER
        try:
            record = json.loads(marker.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise SystemExit(f'Missing or invalid proof completion record: {marker}: {error}') from error
        if record != expected:
            raise SystemExit(f'Proof completion record is for a different checkout or run attempt: {marker}')
        print(f'Confirmed proof completion: {name}')


if __name__ == '__main__':
    main()
