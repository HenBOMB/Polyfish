#!/usr/bin/env python3
import argparse
import os
import re
from pathlib import Path

from verify import MATHLIB_COMMIT, require, run


def import_roots(backend):
    imports = re.compile(r'^\s*(?:(?:public|meta) +)*import +(?:all +)?([\w.]+)', re.M)
    pending = ['Aeneas']
    seen = set()
    external = set()
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        seen.add(module)
        source = backend.joinpath(*module.split('.')).with_suffix('.lean')
        if source.is_file():
            pending.extend(imports.findall(source.read_text()))
        elif module.startswith(('Mathlib.', 'Batteries.')):
            external.add(module)
    return sorted(external)


def main():
    parser = argparse.ArgumentParser(description='Cache only the dependencies reachable from the Aeneas import')
    for arg in ('aeneas', 'lean-bin', 'mathlib'):
        parser.add_argument(f'--{arg}', required=True, type=lambda s: Path(s).resolve())
    args = parser.parse_args()
    require(run(['git', 'rev-parse', 'HEAD'], args.mathlib) == MATHLIB_COMMIT, 'Unexpected Mathlib revision')
    roots = import_roots(args.aeneas / 'backends/lean')
    require(bool(roots), 'No external Lean import roots found')
    roots = sorted(set(roots) | {'Mathlib.Tactic.FinCases'})
    env = dict(os.environ, PATH=f'{args.lean_bin}{os.pathsep}{os.environ["PATH"]}',
               XDG_CACHE_HOME=str(args.mathlib.parent / 'lean-cache'), GIT_TERMINAL_PROMPT='0')
    log = args.mathlib.parent / 'aeneas-import-cache.log'
    print(f'Fetching dependencies of {len(roots)} Aeneas import roots. Log: {log}', flush=True)
    status, _ = run([args.lean_bin / 'lake', 'exe', 'cache', 'get', *roots], args.mathlib, env, log)
    require(status == 0, f'Lean dependency preparation failed: {log}')


if __name__ == '__main__':
    main()
