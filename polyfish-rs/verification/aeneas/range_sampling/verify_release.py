#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent))
sys.path.insert(0, str(DIRECTORY.parent / 'geometry'))
from rng.verify_release import RELEASE_CHECKS, RELATIVE_SOURCE, SOURCE, TARGET  # noqa: E402
from verify import check_toolchain, require, run  # noqa: E402
from verify_completion import completion_record, record_completion  # noqa: E402
from verify_float import check_float_proof, compile_module  # noqa: E402
from verify_model import THEOREMS  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_rng(args, source, commit):
    marker = args.rng / 'completion.json'
    require(json.loads(marker.read_text()) == completion_record(commit), 'Release RNG checks must come from this run')
    baseline = args.rng / 'baseline'
    capture = json.loads((baseline / 'capture.json').read_text())
    require(capture == {
        'target': TARGET,
        'source_sha256': digest(source),
        'llbc_sha256': digest(baseline / 'Rng.llbc'),
        'runtime_checks': RELEASE_CHECKS,
    }, 'Release RNG capture metadata must match this production source and release target')
    return baseline


def require_range(args, source, commit):
    rng = require_rng(args, source, commit)
    marker = args.range / 'completion.json'
    require(json.loads(marker.read_text()) == completion_record(commit),
            'Release range checks must come from this run')
    provenance = (args.range / 'provenance.txt').read_text().splitlines()
    require(f'Target: {TARGET}' in provenance and all(
        f'Input SHA-256: {path} {digest(path)}' in provenance for path in (source, rng / 'Rng.llbc', rng / 'Rng.lean')
    ), 'Expected the release float proof checked against this release RNG capture')
    return [args.range / 'float-proof', args.range, rng]


def check_reference_models(args):
    backend = args.aeneas / 'backends/lean/.lake/build/lib/lean'
    mathlib = args.mathlib / '.lake/build/lib/lean'
    deps = sorted((args.mathlib / '.lake/packages').glob('*/.lake/build/lib/lean'))
    paths = [args.out, args.rng, backend, mathlib, *deps]
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, paths)))
    for module in ('RangeArithmetic', 'Binary64Reference'):
        filename = f'{module}.lean'
        shutil.copy2(DIRECTORY / filename, args.out / filename)
        compile_module(args, env, args.out, module, THEOREMS[module])
    return env


def capture(args, crate, env, dest):
    dest.mkdir()
    llbc = dest / 'Range.llbc'
    options = ['--lib', '--locked', '--release', '--target', TARGET]
    if args.offline:
        options.append('--offline')
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 '--start-from', 'crate::dotnet_rng::DotNetRandom::next_range', '--dest-file', llbc,
                 '--', *options], crate, env, log)
    require(rc == 0 and llbc.is_file(), f'Release production next_range capture failed: {log}')
    return llbc


def release_mutation(source):
    original = b'        ((sample * (range as f64)) as i64 + (min as i64)) as i32'
    mutated = (
        b'        #[cfg(debug_assertions)]\n'
        b'        let scaled = sample * (range as f64);\n'
        b'        #[cfg(not(debug_assertions))]\n'
        b'        let scaled = sample * sample;\n'
        b'        (scaled as i64 + (min as i64)) as i32'
    )
    require(source.count(original) == 1, 'Expected one captured floating range product')
    return source.replace(original, mutated)


def check_range(args, source, rust_env, lean_env):
    crate = args.repo / 'polyfish-rs'
    original = source.read_bytes()
    with tempfile.TemporaryDirectory(prefix='release-range-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        baseline = capture(args, crate, env, args.out / 'baseline-capture')
        mutant = scratch / 'polyfish-rs'
        mutant.mkdir()
        for name in ('src', 'examples', 'tests'):
            shutil.copytree(crate / name, mutant / name)
        for name in ('Cargo.toml', 'Cargo.lock'):
            shutil.copy2(crate / name, mutant / name)
        mutated_source = mutant / RELATIVE_SOURCE
        mutated_source.write_bytes(release_mutation(original))
        mutation = capture(args, mutant, env, args.out / 'mutation-capture')
        check_float_proof(args, lean_env, source, baseline, mutated_source, mutation,
                          profile='release', target=TARGET, crate_name='polyfish')
        require(source.read_bytes() == original, 'Production source changed during release range verification')


def main():
    parser = argparse.ArgumentParser(description='Check the production floating range in Cargo release on x86-64 Linux')
    for name in ('repo', 'out', 'aeneas', 'lean', 'mathlib', 'rng'):
        parser.add_argument(f'--{name}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The release range gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The release range gate requires default Cargo and compiler environment settings')
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.repo / SOURCE
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    args.rng = require_rng(args, source, commit)
    inputs = [source, args.rng / 'Rng.llbc', args.rng / 'Rng.lean']
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n' +
        ''.join(f'Input SHA-256: {path} {digest(path)}\n' for path in inputs) +
        ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    lean_env = check_reference_models(args)
    check_range(args, source, rust_env, lean_env)
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
