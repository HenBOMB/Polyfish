#!/usr/bin/env python3
import argparse
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

from verify_completion import record_completion


AENEAS_VERSION = 'aeneas nightly-2026.12.09-0a8562f'
CHARON_VERSION = '0.1.338 (3f69bd9f4c823f77943875ae377a43b7e2c3117a)'
LEAN_VERSION = '4.36.0'
LEAN_COMMIT = '611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9'
RUST_NIGHTLY = 'nightly-2026-11-25'
RUST_COMMIT = '739adecd444342128b4ef32cbbd8352856cb1651'
MATHLIB_COMMIT = 'fc4f59e577feb1a4956671bc04ac18aaaf8cd842'
SOURCE = Path('polyfish-rs/src/functions.rs')
TARGET = 'crate::functions::get_square_indices'
ALLOWED_AXIOMS = {'propext', 'Classical.choice', 'Quot.sound'}
UNIVERSAL_THEOREMS = {
    'PolyfishGeometry.square_indices_correct',
    'PolyfishGeometry.square_indices_returns',
    'PolyfishGeometry.mem_squareSites',
    'PolyfishGeometry.center_mem_squareSites',
    'PolyfishGeometry.squareSites_index_in_bounds',
    'PolyfishGeometry.squareSites_sorted',
    'PolyfishGeometry.length_square_le',
}
EDGE_THEOREM = {'right_edge_neighborhood'}


def run(command, cwd, env=None, log=None):
    if log is None:
        return subprocess.check_output(command, cwd=cwd, env=env, text=True).strip()
    with log.open('w') as stream:
        process = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    return process.returncode, log.read_text()


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_axioms(output, expected_theorems):
    expected_theorems = set(expected_theorems)
    audited = set()
    pattern = r"^'([^']+)' (?:depends on axioms: \[([^\]\n]*)\]|does not depend on any axioms)$"
    for theorem, axioms in re.findall(pattern, output, re.M):
        require(theorem not in audited, f'Duplicate axiom audit for {theorem}')
        audited.add(theorem)
        unexpected = set(axioms.split(', ') if axioms else ()) - ALLOWED_AXIOMS
        require(not unexpected, f'Unexpected proof assumptions for {theorem}: {sorted(unexpected)}')
    require(audited == expected_theorems,
            f'Axiom audit mismatch. Missing: {sorted(expected_theorems - audited)}. '
            f'Unexpected: {sorted(audited - expected_theorems)}.')


def capture(crate, dest, env, args, *, model='Geometry', target=TARGET, source_path=SOURCE,
            generated_target=None, additional_targets=()):
    dest.mkdir()
    llbc = dest / f'{model}.llbc'
    manifest_options = ['--lib', '--locked']
    if args.offline:
        manifest_options.append('--offline')
    roots = [argument for entry in (target, *additional_targets) for argument in ('--start-from', entry)]
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *roots, '--dest-file', llbc, '--', *manifest_options],
                crate, env, dest / 'charon.log')
    require(rc == 0 and llbc.is_file(), f'Production capture failed: {dest / "charon.log"}')
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, dest / 'aeneas.log')
    require(rc == 0, f'Aeneas translation failed: {dest / "aeneas.log"}')
    generated_path = dest / f'{model}.lean'
    generated = generated_path.read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            f'Generated translation contains an assumption: {generated_path}')
    function_name = generated_target or f'polyfish::{target.removeprefix("crate::")}'
    require(function_name in generated and str(source_path.relative_to('polyfish-rs')) in generated,
            'Translation did not identify the production function')
    return dest


def compile_model(dest, args, model='Geometry'):
    backend = args.aeneas / 'backends/lean/.lake/build/lib/lean'
    mathlib = args.mathlib / '.lake/build/lib/lean'
    dependencies = sorted((args.mathlib / '.lake/packages').glob('*/.lake/build/lib/lean'))
    lean_env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, [dest, backend, mathlib, *dependencies])))
    rc, _ = run([args.lean, '-o', f'{model}.olean', f'{model}.lean'], dest, lean_env, dest / 'lean.log')
    require(rc == 0, f'Generated model failed to check: {dest / "lean.log"}')
    return lean_env


def compile_proof(args, dest, env, module, audits):
    filename = f'{module}.lean'
    proof = dest / filename
    if not proof.exists():
        proof.write_bytes(Path(__file__).with_name(filename).read_bytes())
    log = dest / f'{module}.log'
    rc, output = run([args.lean, '-o', f'{module}.olean', filename], dest, env, log)
    require(rc == 0, f'Lean theorem failed: {log}')
    check_axioms(output, audits)


def check_proof(dest, filename, proof, env, args, expected_theorems=(), *, expected_errors=()):
    (dest / filename).write_text(proof)
    log = dest / f'{Path(filename).stem}.log'
    rc, output = run([args.lean, filename], dest, env, log)
    if not expected_errors:
        require(rc == 0, f'Lean theorem failed: {log}')
        check_axioms(output, expected_theorems)
    else:
        require(rc == 1 and all(error in output for error in expected_errors),
                f'Mutation must fail the original theorem: {log}')
    print(f'{dest.name} {filename}: Lean exit {rc}', flush=True)


def mutate(repo, commit, mutated, source_bytes, out, *, source_path=SOURCE,
           boundary=b'if x >= 0 && x < size && y >= 0 && y < size {',
           replacement=b'if x >= 0 && x < size - 1 && y >= 0 && y < size {'):
    archive = out / 'mutation.tar'
    subprocess.run(['git', 'archive', '--output', archive, commit,
                    'polyfish-rs/Cargo.toml', 'polyfish-rs/Cargo.lock', 'polyfish-rs/src',
                    'polyfish-rs/examples', 'polyfish-rs/tests'], cwd=repo, check=True)
    mutated.mkdir()
    subprocess.run(['tar', '-xf', archive, '-C', mutated], cwd=out, check=True)
    archive.unlink()
    source = mutated / source_path
    require(source.read_bytes() == source_bytes, 'Commit and working geometry source differ')
    require(source_bytes.count(boundary) == 1, 'Expected one geometry boundary condition to mutate')
    source.write_bytes(source_bytes.replace(boundary, replacement))


def parse_gate_args(description):
    parser = argparse.ArgumentParser(description=description)
    for arg in ('repo', 'out', 'aeneas', 'lean', 'mathlib'):
        parser.add_argument(f'--{arg}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    return args


def check_toolchain(args):
    rust_env = dict(os.environ, RUSTUP_TOOLCHAIN=RUST_NIGHTLY)
    rust_version = run(['rustc', '--version', '--verbose'], args.out, rust_env)
    require(f'commit-hash: {RUST_COMMIT}' in rust_version.splitlines(), f'Expected Rust {RUST_COMMIT}')
    versions = {
        'Rust': rust_version.splitlines()[0],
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
    return rust_env, versions


def main():
    args = parse_gate_args('Check Polyfish production Rust geometry in Lean')
    repo = args.repo
    source_bytes = (repo / SOURCE).read_bytes()
    commit = run(['git', 'rev-parse', 'HEAD'], repo)
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nProduction source: {repo / SOURCE}\n'
        f'Production source SHA-256: {hashlib.sha256(source_bytes).hexdigest()}\n' +
        ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    proof = Path(__file__).with_name('GeometryGate.lean').read_text()
    universal = Path(__file__).with_name('GeometryUniversal.lean').read_text()
    mutant_proof = proof.replace('[9#i32, 10#i32, 20#i32, 21#i32]', '[9#i32, 20#i32]')
    require(proof != mutant_proof, 'Mutant witness expectation missing')

    with tempfile.TemporaryDirectory(prefix='cargo-target-', dir=args.out) as target_dir:
        env = dict(rust_env, CARGO_TARGET_DIR=target_dir)
        baseline = capture(repo / 'polyfish-rs', args.out / 'baseline', env, args)
        baseline_env = compile_model(baseline, args)
        check_proof(baseline, 'GeometryGate.lean', proof, baseline_env, args, EDGE_THEOREM)
        check_proof(baseline, 'GeometryUniversal.lean', universal, baseline_env, args, UNIVERSAL_THEOREMS)

        mutated = args.out / 'mutation-source'
        mutate(repo, commit, mutated, source_bytes, args.out)
        mutant = capture(mutated / 'polyfish-rs', args.out / 'mutation', env, args)
        mutant_env = compile_model(mutant, args)
        check_proof(mutant, 'GeometryGate.lean', proof, mutant_env, args, expected_errors=('unsolved goals',))
        check_proof(mutant, 'GeometryUniversal.lean', universal, mutant_env, args,
                    expected_errors=('unsolved goals', 'size - 1#i32'))
        check_proof(mutant, 'MutantResult.lean', mutant_proof, mutant_env, args, EDGE_THEOREM)
    require((repo / SOURCE).read_bytes() == source_bytes, 'Production source was modified during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
