#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rng.verify import (  # noqa: E402
    CORRECTION, GATE_DIR, METHODS, MODULES, RUST_NIGHTLY, SOURCE,
    compile_module, record_completion, require, require_versions, run,
)


TARGET = 'x86_64-unknown-linux-gnu'
RELATIVE_SOURCE = SOURCE.relative_to('polyfish-rs')
RELEASE_CHECKS = {'ub_checks': False, 'overflow_checks': False, 'contract_checks': False}


def audit_capture(llbc, crate, source):
    data = json.loads(llbc.read_text())
    model = data['translated']
    targets = model['target_information']
    require(data['has_errors'] is False and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish',
            f'Expected complete Aeneas LLBC for the production library: {llbc}')
    require(len(targets) == 1 and targets[0]['key'] == TARGET and targets[0]['value']['target_pointer_size'] == 8,
            f'Expected the 64-bit {TARGET} capture: {llbc}')
    require(model['runtime_checks'] == RELEASE_CHECKS, f'Unexpected release runtime checks: {llbc}')
    sources = []
    for file in model['files']:
        if file and 'Local' in file['name'] and (crate / file['name']['Local']).resolve() == crate / RELATIVE_SOURCE:
            sources.append(file['contents'])
    require(sources == [source.decode('utf-8')], f'LLBC must embed the exact captured RNG source: {llbc}')
    (llbc.parent / 'capture.json').write_text(json.dumps({
        'target': TARGET,
        'source_sha256': hashlib.sha256(source).hexdigest(),
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'runtime_checks': model['runtime_checks'],
    }, indent=2) + '\n')


def capture(crate, dest, env, args, source):
    dest.mkdir()
    llbc = dest / 'Rng.llbc'
    targets = [part for m in METHODS for part in ('--start-from', f'crate::dotnet_rng::DotNetRandom::{m}')]
    options = ['--lib', '--locked', '--release', '--target', TARGET]
    if args.offline:
        options.append('--offline')
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *targets, '--dest-file', llbc, '--', *options], crate, env, dest / 'charon.log')
    require(rc == 0 and llbc.is_file(), f'Release production capture failed: {dest / "charon.log"}')
    audit_capture(llbc, crate, source)
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, dest / 'aeneas.log')
    require(rc == 0, f'Aeneas release translation failed: {dest / "aeneas.log"}')
    generated = (dest / 'Rng.lean').read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            f'Generated release translation contains an assumption: {dest / "Rng.lean"}')
    for method in METHODS:
        pattern = rf"\[polyfish::dotnet_rng::\{{[^}}]+\}}::{method}\]:\s*\n\s*Source: 'src/dotnet_rng.rs'"
        require(re.search(pattern, generated), f'Release translation did not identify DotNetRandom::{method}')
    backend = args.aeneas / 'backends/lean/.lake/build/lib/lean'
    mathlib = args.mathlib / '.lake/build/lib/lean'
    deps = sorted((args.mathlib / '.lake/packages').glob('*/.lake/build/lib/lean'))
    lean_env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, [dest, backend, mathlib, *deps])))
    compile_module('Rng', dest, args, lean_env, set())
    return lean_env


def check_proofs(dest, args, env, *, mutant=False):
    for name, theorems in MODULES.items():
        if mutant and name == 'RngSequenceProof':
            continue
        path = dest / f'{name}.lean'
        shutil.copy2(GATE_DIR / path.name, path)
        if mutant and name == 'RngSeedZero':
            proof = path.read_text()
            require(proof.count('1559595546') == 3, 'Expected one fixed positive seed-zero sample')
            path.write_text(proof.replace('1559595546', '(-587888101)'))
        compile_module(name, dest, args, env, theorems, failing=mutant and name == 'RngSampleProof')


def run_mutation(crate, scratch, source, args, env):
    mutant = scratch / 'polyfish-rs'
    mutant.mkdir()
    for name in ('src', 'examples', 'tests'):
        shutil.copytree(crate / name, mutant / name)
    for name in ('Cargo.toml', 'Cargo.lock'):
        shutil.copy2(crate / name, mutant / name)
    require(source.count(CORRECTION) == 1, 'Expected one negative-sample correction to restrict to development')
    changed = source.replace(CORRECTION, b'        #[cfg(debug_assertions)]\n' + CORRECTION)
    (mutant / RELATIVE_SOURCE).write_bytes(changed)
    dest = args.out / 'mutation'
    lean_env = capture(mutant, dest, env, args, changed)
    check_proofs(dest, args, lean_env, mutant=True)


def main():
    parser = argparse.ArgumentParser(description='Check Polyfish production RNG bounds in the x86-64 release capture')
    for arg in ('repo', 'out', 'aeneas', 'lean', 'mathlib'):
        parser.add_argument(f'--{arg}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The release proof gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The release proof gate requires default Cargo and compiler environment settings')
    args.out.mkdir(parents=True, exist_ok=False)
    source = (args.repo / SOURCE).read_bytes()
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    rust_env = dict(os.environ, RUSTUP_TOOLCHAIN=RUST_NIGHTLY)
    versions = require_versions(args, rust_env)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nProduction source: {args.repo / SOURCE}\n'
        f'Production source SHA-256: {hashlib.sha256(source).hexdigest()}\n'
        f'Target: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n' +
        ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    crate = args.repo / 'polyfish-rs'
    with tempfile.TemporaryDirectory(prefix='rng-release-gate-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        dest = args.out / 'baseline'
        lean_env = capture(crate, dest, env, args, source)
        check_proofs(dest, args, lean_env)
        run_mutation(crate, scratch, source, args, env)
    require((args.repo / SOURCE).read_bytes() == source, 'Production source was modified during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
