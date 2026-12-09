#!/usr/bin/env python3
import hashlib
import tempfile
from pathlib import Path

from verify import (
    capture,
    check_axioms,
    check_proof,
    check_toolchain,
    compile_model,
    mutate,
    parse_gate_args,
    record_completion,
    require,
    run,
)


MAPGEN_SOURCE = Path('polyfish-rs/src/mapgen.rs')
CAPITAL_SOURCES = (
    MAPGEN_SOURCE,
    Path('polyfish-rs/src/functions.rs'),
    Path('polyfish-rs/src/mapgen/capital_geometry.rs'),
    Path('polyfish-rs/src/mapgen/quadrants.rs'),
)
CONTRACT_THEOREMS = {
    'CapitalContract.windowsInterior',
    'CapitalContract.windowsOrdered',
    'CapitalContract.flatten_decode',
}
BINDING_THEOREMS = {
    'CapitalBinding.axisDecoder_eq',
    'CapitalBinding.classifier_returns',
    'CapitalBinding.sampled_window_roundtrip',
    'CapitalBinding.sampled_checked_construction',
}
CHECK_THEOREMS = {
    'capped_axis_starts_roundtrip',
    'tiny_grid_inset_roundtrip',
    'far_interior_roundtrip',
    'exclusive_axis_end',
}
PROOFS = Path(__file__).parent


def prepare(crate, dest, env, args):
    capture(crate, dest, env, args, model='CapitalModel',
            target='crate::mapgen::capital_spawn_quadrant', source_path=MAPGEN_SOURCE)
    lean_env = compile_model(dest, args, 'CapitalModel')
    (dest / 'CapitalContract.lean').write_bytes((PROOFS / 'CapitalContract.lean').read_bytes())
    log = dest / 'CapitalContract.log'
    rc, output = run([args.lean, '-o', 'CapitalContract.olean', 'CapitalContract.lean'], dest, lean_env, log)
    require(rc == 0, f'Capital window contract failed: {log}')
    check_axioms(output, CONTRACT_THEOREMS)
    return lean_env


def main():
    args = parse_gate_args('Check the production capital quadrant classifier in Lean')
    repo = args.repo
    source_bytes = {path: (repo / path).read_bytes() for path in CAPITAL_SOURCES}
    commit = run(['git', 'rev-parse', 'HEAD'], repo)
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\n' +
        ''.join(f'Production source SHA-256: {path} {hashlib.sha256(data).hexdigest()}\n'
                for path, data in source_bytes.items()) +
        ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    checks = (PROOFS / 'CapitalChecks.lean').read_text()
    binding = (PROOFS / 'CapitalBinding.lean').read_text()
    old_outcome = '857#i32 30#i32 5#usize = Result.ok none'
    new_outcome = '857#i32 30#i32 5#usize = Result.ok (some 7#i32)'
    require(checks.count(old_outcome) == 1, 'Expected one exclusive-end regression statement')
    mutant_checks = checks.replace(old_outcome, new_outcome)

    with tempfile.TemporaryDirectory(prefix='cargo-target-', dir=args.out) as target_dir:
        env = dict(rust_env, CARGO_TARGET_DIR=target_dir)
        baseline = args.out / 'baseline'
        baseline_env = prepare(repo / 'polyfish-rs', baseline, env, args)
        check_proof(baseline, 'CapitalChecks.lean', checks, baseline_env, args, CHECK_THEOREMS)
        check_proof(baseline, 'CapitalBinding.lean', binding, baseline_env, args, BINDING_THEOREMS)

        mutated = args.out / 'mutation-source'
        mutate(repo, commit, mutated, source_bytes[MAPGEN_SOURCE], args.out,
               source_path=MAPGEN_SOURCE,
               boundary=b'range.start <= coordinate && coordinate < range.end',
               replacement=b'range.start <= coordinate && coordinate <= range.end')
        for path, data in source_bytes.items():
            if path != MAPGEN_SOURCE:
                require((mutated / path).read_bytes() == data, f'Commit and working geometry differ: {path}')
        mutation = args.out / 'mutation'
        mutation_env = prepare(mutated / 'polyfish-rs', mutation, env, args)
        check_proof(mutation, 'CapitalChecks.lean', checks, mutation_env, args,
                    expected_errors=('unsolved goals', 'Result.ok (some'))
        check_proof(mutation, 'CapitalBinding.lean', binding, mutation_env, args,
                    expected_errors=('unsolved goals', 'axisStop'))
        check_proof(mutation, 'MutantResult.lean', mutant_checks, mutation_env, args, CHECK_THEOREMS)

    for path, data in source_bytes.items():
        require((repo / path).read_bytes() == data, f'Production source changed during verification: {path}')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
