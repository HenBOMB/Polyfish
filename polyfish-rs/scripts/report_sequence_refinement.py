#!/usr/bin/env python3
"""Summarize raw sequence audits against an independent fixed-root oracle.

Example: python3 scripts/report_sequence_refinement.py --audit AUDIT.json \
    --oracle sequence_decode_audit/exact.json --output report.json
Run separately per panel; counts are request-level unless labeled board-level.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

END_TURN = 10


def identity(row):
    return (row['id'], row['seed'], row['turn'], row['seat'],
            json.dumps(row['goal'], sort_keys=True, separators=(',', ':')))


def root_key(row, index, code):
    return (*identity(row), index, tuple(code))


def summarize(paths):
    n = len(paths)
    full = [p for p in paths if len(p['moves']) == 5]
    duplicate = lambda p: len({tuple(c) for c in p['moves']}) < len(p['moves'])
    strict = lambda p: (len(p['moves']) == 5 and p['legal_prefix'] == 5
                        and all(c[0] != END_TURN for c in p['moves']))
    illegal = Counter()
    repeated_failure = 0
    for p in paths:
        statuses = p['position_status']
        if 'illegal' in statuses:
            bad = statuses.index('illegal')
            illegal[str(bad + 1)] += 1
            repeated_failure += p['moves'][bad] in p['moves'][:bad]
    prefixes = Counter(str(p['legal_prefix']) for p in paths)
    return {
        'requests': n,
        'draft_length': dict(sorted(Counter(str(len(p['moves'])) for p in paths).items())),
        'duplicate_any': sum(duplicate(p) for p in paths),
        'full_five': len(full), 'duplicate_full_five': sum(duplicate(p) for p in full),
        'first_illegal_position': dict(sorted(illegal.items())),
        'duplicate_at_first_illegal': repeated_failure,
        'short_draft': n - len(full),
        'legal_prefix_length': dict(sorted(prefixes.items())),
        'mean_legal_prefix': sum(p['legal_prefix'] for p in paths) / n if n else None,
        'strict_no_endturn_exact_five': sum(strict(p) for p in paths),
        'strict_no_endturn_exact_five_rate': sum(strict(p) for p in paths) / n if n else None,
        'stop_reason': dict(sorted(Counter(p['stop_reason'] for p in paths).items())),
        'proposed_endturn': sum(any(c[0] == END_TURN for c in p['moves']) for p in paths),
        'fully_legal_goal_paths': sum(p['legal_prefix'] == len(p['moves']) and p['fulfilled'] for p in paths),
    }


def report(audit, oracle):
    oracle_by_key = {}
    for row in oracle['rows']:
        key = root_key(row, row['root_index'], row['root'])
        if key in oracle_by_key:
            raise ValueError(f'duplicate oracle root: {key}')
        oracle_by_key[key] = row
    all_paths, feasible, matched, end_roots = [], [], set(), 0
    boards = set()
    offered = achieved = 0
    for row in audit['rows']:
        board = identity(row)
        if board in boards:
            raise ValueError(f'duplicate audit board: {board}')
        boards.add(board)
        paths = row['paths']
        offered += any(p['legal_prefix'] == len(p['moves']) and p['fulfilled'] for p in paths)
        achieved += bool(row['played_turn']['achieved'])
        for p in paths:
            if not p['moves']:
                raise ValueError(f'empty draft on {board}')
            if p['moves'][0][0] == END_TURN:
                end_roots += 1
                continue
            key = root_key(row, p['root_index'], p['moves'][0])
            if key not in oracle_by_key:
                raise ValueError(f'audit root missing from oracle: {key}')
            if key in matched:
                raise ValueError(f'duplicate audit root: {key}')
            matched.add(key)
            status = oracle_by_key[key]['restricted']['status']
            if status not in ('found', 'exhausted', 'capped'):
                raise ValueError(f'unknown oracle status: {status}')
            all_paths.append(p)
            if status == 'found':
                feasible.append(p)
    missing = set(oracle_by_key) - matched
    if missing:
        raise ValueError(f'{len(missing)} oracle roots missing from audit; first: {next(iter(missing))}')
    profile = audit.get('fixed_batch_profile') or {}
    batch64 = next((b for b in profile.get('batches', []) if b.get('boards') == 64), None)
    return {
        'definition': 'fixed non-EndTurn root requests, joined on id/seed/turn/seat/goal/root index/code; feasible means restricted oracle found',
        'boards': len(boards), 'excluded_endturn_roots': end_roots,
        'oracle_status': dict(sorted(Counter(oracle_by_key[k]['restricted']['status'] for k in matched).items())),
        'all_fixed_roots': summarize(all_paths), 'oracle_feasible_fixed_roots': summarize(feasible),
        'board_level': {'boards': len(boards), 'initial_legal_goal_offered': offered,
                        'whole_turn_goal_achieved': achieved},
        'fixed_64_board_profile': batch64,
        'fixed_profile_root_ids': profile.get('root_ids'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--oracle', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with args.audit.open() as f:
        audit = json.load(f)
    with args.oracle.open() as f:
        oracle = json.load(f)
    result = report(audit, oracle)
    result['sources'] = {'audit': str(args.audit), 'oracle': str(args.oracle)}
    rendered = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end='')


if __name__ == '__main__':
    main()
