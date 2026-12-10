#!/usr/bin/env python3
import argparse
import hashlib
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path


GATE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GATE_DIR.parent / 'geometry'))
from development_capture import DEVELOPMENT_TARGET, audit_native_development_capture, check_native_capture_environment  # noqa: E402
from verify import (  # noqa: E402
    AENEAS_VERSION, CHARON_VERSION, LEAN_VERSION, LEAN_COMMIT, RUST_NIGHTLY,
    RUST_COMMIT, MATHLIB_COMMIT, check_axioms, record_completion, require, run,
)


SOURCE = Path('polyfish-rs/src/dotnet_rng.rs')
METHODS = ('new', 'internal_sample')
MODULES = {
    'RngState': set(),
    'RngSampleProof': {'PolyfishRandom.internal_sample_bounds'},
    'RngConstructorProof': {
        'PolyfishRandom.new_valid', 'PolyfishRandom.seed_zero_inputs', 'PolyfishRandom.guarded_negation',
    },
    'RngSequenceProof': {'PolyfishRandom.seeded_samples_bounds'},
    'RngSeedZero': {'PolyfishRandom.seed_zero_sample'},
}
CORRECTION = b'        if ret_val < 0 {\n            ret_val += MBIG;\n        }\n'


def capture(crate, dest, env, args):
    dest.mkdir()
    llbc = dest / 'Rng.llbc'
    targets = [part for m in METHODS for part in ('--start-from', f'crate::dotnet_rng::DotNetRandom::{m}')]
    options = ['--lib', '--locked']
    if args.offline:
        options.append('--offline')
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *targets, '--dest-file', llbc, '--', *options], crate, env, log)
    require(rc == 0 and llbc.is_file(), f'Production capture failed: {log}')
    audit_native_development_capture(llbc)
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas translation failed: {log}')
    generated = (dest / 'Rng.lean').read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            f'Generated translation contains an assumption: {dest / "Rng.lean"}')
    for method in METHODS:
        pattern = rf"\[polyfish::dotnet_rng::\{{[^}}]+\}}::{method}\]:\s*\n\s*Source: 'src/dotnet_rng.rs'"
        require(re.search(pattern, generated), f'Translation did not identify production DotNetRandom::{method}')
    backend = args.aeneas / 'backends/lean/.lake/build/lib/lean'
    mathlib = args.mathlib / '.lake/build/lib/lean'
    deps = sorted((args.mathlib / '.lake/packages').glob('*/.lake/build/lib/lean'))
    lean_env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, [dest, backend, mathlib, *deps])))
    compile_module('Rng', dest, args, lean_env, set())
    return lean_env


def compile_module(name, dest, args, env, expected_axioms, *, failing=False):
    log = dest / f'{name}.log'
    rc, output = run([args.lean, '-o', f'{name}.olean', f'{name}.lean'], dest, env, log)
    if failing:
        require(rc == 1 and 'unsolved goals' in output,
                f'Mutation must fail the original sampler proof: {log}')
    else:
        require(rc == 0, f'Lean proof failed: {log}')
        check_axioms(output, expected_axioms)
    print(f'{dest.name} {name}: Lean exit {rc}', flush=True)


def require_versions(args, env):
    rust = run(['rustc', '--version', '--verbose'], args.out, env)
    require(f'commit-hash: {RUST_COMMIT}' in rust.splitlines(), f'Expected Rust {RUST_COMMIT}')
    versions = {
        'Rust': rust.splitlines()[0],
        'Aeneas': run([args.aeneas / 'aeneas', '-version'], args.out),
        'Charon': run([args.aeneas / 'charon', 'version'], args.out),
        'Lean': run([args.lean, '--version'], args.out),
        'Mathlib': run(['git', 'rev-parse', 'HEAD'], args.mathlib),
    }
    require(versions['Aeneas'] == AENEAS_VERSION, f'Expected {AENEAS_VERSION}')
    require(versions['Charon'] == CHARON_VERSION, f'Expected Charon {CHARON_VERSION}')
    require(f'version {LEAN_VERSION},' in versions['Lean'] and LEAN_COMMIT in versions['Lean'],
            f'Expected Lean {LEAN_VERSION} at {LEAN_COMMIT}')
    require(versions['Mathlib'] == MATHLIB_COMMIT, f'Expected Mathlib {MATHLIB_COMMIT}')
    return versions


def run_mutation(crate, scratch, source, args, env):
    mutant = scratch / 'polyfish-rs'
    mutant.mkdir()
    for name in ('src', 'examples', 'tests'):
        shutil.copytree(crate / name, mutant / name)
    for name in ('Cargo.toml', 'Cargo.lock'):
        shutil.copy2(crate / name, mutant / name)
    require(source.count(CORRECTION) == 1, 'Expected one negative-sample correction to remove')
    changed = source.replace(CORRECTION, b'')
    (mutant / SOURCE.relative_to('polyfish-rs')).write_bytes(changed)
    digest = hashlib.sha256(changed).hexdigest()
    (args.out / 'mutation-source-sha256.txt').write_text(f'{digest}  {SOURCE}\n')
    dest = args.out / 'mutation'
    lean_env = capture(mutant, dest, env, args)
    for name in ('RngState', 'RngSampleProof', 'RngConstructorProof'):
        shutil.copy2(GATE_DIR / f'{name}.lean', dest / f'{name}.lean')
        compile_module(name, dest, args, lean_env, MODULES[name], failing=name == 'RngSampleProof')
    proof = (GATE_DIR / 'RngSeedZero.lean').read_text()
    require(proof.count('1559595546') == 3, 'Expected the original seed zero witness and its scalar')
    (dest / 'RngSeedZero.lean').write_text(proof.replace('1559595546', '(-587888101)'))
    compile_module('RngSeedZero', dest, args, lean_env, MODULES['RngSeedZero'])


def main():
    parser = argparse.ArgumentParser(description='Check Polyfish production RNG bounds in Lean')
    for arg in ('repo', 'out', 'aeneas', 'lean', 'mathlib'):
        parser.add_argument(f'--{arg}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    check_native_capture_environment(os.environ)
    args.out.mkdir(parents=True, exist_ok=False)
    source = (args.repo / SOURCE).read_bytes()
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    rust_env = dict(os.environ, RUSTUP_TOOLCHAIN=RUST_NIGHTLY)
    versions = require_versions(args, rust_env)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {DEVELOPMENT_TARGET}\nProduction source: {args.repo / SOURCE}\n'
        f'Production source SHA-256: {hashlib.sha256(source).hexdigest()}\n' +
        ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    crate = args.repo / 'polyfish-rs'
    with tempfile.TemporaryDirectory(prefix='rng-gate-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        dest = args.out / 'baseline'
        lean_env = capture(crate, dest, env, args)
        for name, expected_axioms in MODULES.items():
            shutil.copy2(GATE_DIR / f'{name}.lean', dest / f'{name}.lean')
            compile_module(name, dest, args, lean_env, expected_axioms)
        run_mutation(crate, scratch, source, args, env)
    require((args.repo / SOURCE).read_bytes() == source, 'Production source was modified during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
