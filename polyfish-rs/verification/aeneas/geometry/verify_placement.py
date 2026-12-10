#!/usr/bin/env python3
import hashlib
import re
import tempfile
from pathlib import Path

from verify import (
    check_proof,
    check_toolchain,
    compile_model,
    mutate,
    parse_gate_args,
    record_completion,
    require,
    run,
)


SOURCE = Path('polyfish-rs/src/mapgen/placement.rs')
TYPES = Path('polyfish-rs/src/types.rs')
TARGETS = (
    'crate::mapgen::placement::MapgenProfile::supports',
    'crate::mapgen::placement::village_terrain_allows',
)
GENERATED_TARGETS = (
    'polyfish::mapgen::placement::{polyfish::mapgen::placement::MapgenProfile}::supports',
    'polyfish::mapgen::placement::village_terrain_allows',
)
THEOREMS = {'PolyfishPlacement.profile_supports', 'PolyfishPlacement.village_terrain_eligible'}
CHECK_THEOREMS = {'solo_drylands_rejected', 'mountain_rejected'}
PROOFS = Path(__file__).parent
MUTATIONS = {
    'solo': (
        b'&& players == 2', b'&& players <= 2',
        'MapgenProfile.supports .DenseDrylands (11#32#iscalar) .Drylands 1#usize false = Result.ok false',
    ),
    'mountain': (
        b'matches!(terrain, TerrainType::Field | TerrainType::Forest)',
        b'matches!(terrain, TerrainType::Field | TerrainType::Forest | TerrainType::Mountain)',
        'village_terrain_allows .Mountain = Result.ok false',
    ),
}


def prepare(crate, dest, env, args):
    dest.mkdir()
    llbc = dest / 'PlacementModel.llbc'
    targets = [part for target in TARGETS for part in ('--start-from', target)]
    options = ['--lib', '--locked']
    if args.offline:
        options.append('--offline')
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *targets, '--dest-file', llbc, '--', *options], crate, env, log)
    require(rc == 0 and llbc.is_file(), f'Production capture failed: {log}')
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas translation failed: {log}')
    generated_path = dest / 'PlacementModel.lean'
    generated = generated_path.read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            f'Generated translation contains an assumption: {generated_path}')
    source = re.escape(SOURCE.relative_to('polyfish-rs').as_posix())
    for symbol in GENERATED_TARGETS:
        pattern = rf"\[{re.escape(symbol)}\]:\s*\n\s*Source: '{source}'"
        require(re.search(pattern, generated), f'Translation did not identify {symbol}')
    return compile_model(dest, args, 'PlacementModel')


def main():
    args = parse_gate_args('Check production profile support and village terrain in Lean')
    repo = args.repo
    commit = run(['git', 'rev-parse', 'HEAD'], repo)
    source_bytes = {path: (repo / path).read_bytes() for path in (SOURCE, TYPES)}
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\n' +
        ''.join(f'Production source SHA-256: {path} {hashlib.sha256(data).hexdigest()}\n'
                for path, data in source_bytes.items()) +
        ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    proof = (PROOFS / 'PlacementProof.lean').read_text()
    checks = (PROOFS / 'PlacementChecks.lean').read_text()

    with tempfile.TemporaryDirectory(prefix='cargo-target-', dir=args.out) as target_dir:
        env = dict(rust_env, CARGO_PROFILE_DEV_DEBUG='0', CARGO_PROFILE_DEV_INCREMENTAL='false')
        env.setdefault('CARGO_TARGET_DIR', target_dir)
        baseline = args.out / 'baseline'
        baseline_env = prepare(repo / 'polyfish-rs', baseline, env, args)
        check_proof(baseline, 'PlacementProof.lean', proof, baseline_env, args, THEOREMS)
        check_proof(baseline, 'PlacementChecks.lean', checks, baseline_env, args, CHECK_THEOREMS)

        for label, (boundary, replacement, witness) in MUTATIONS.items():
            require(checks.count(witness) == 1, f'Expected one {label} regression statement')
            mutant_source = args.out / f'{label}-source'
            mutate(repo, commit, mutant_source, source_bytes[SOURCE], args.out,
                   source_path=SOURCE, boundary=boundary, replacement=replacement)
            require((mutant_source / TYPES).read_bytes() == source_bytes[TYPES],
                    'Commit and working enum definitions differ')
            mutation = args.out / label
            mutation_env = prepare(mutant_source / 'polyfish-rs', mutation, env, args)
            check_proof(mutation, 'PlacementChecks.lean', checks, mutation_env, args,
                        expected_errors=('⊢',))
            mutant_checks = checks.replace(witness, witness.replace('Result.ok false', 'Result.ok true'))
            check_proof(mutation, 'MutantChecks.lean', mutant_checks, mutation_env, args, CHECK_THEOREMS)

    for path, data in source_bytes.items():
        require((repo / path).read_bytes() == data, f'Production source changed during verification: {path}')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
