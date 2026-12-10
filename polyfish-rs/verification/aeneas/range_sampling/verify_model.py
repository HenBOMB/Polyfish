#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent / 'geometry'))
from development_capture import DEVELOPMENT_TARGET, audit_native_development_capture, check_native_capture_environment  # noqa: E402
from verify import check_axioms, check_toolchain, require, run  # noqa: E402
from verify_capital import BINDING_THEOREMS  # noqa: E402
from verify_completion import record_completion  # noqa: E402
from verify_float import check_float_proof  # noqa: E402


THEOREMS = {
    'CapitalBinding': BINDING_THEOREMS,
    'CapitalPremises': {
        'CapitalPremises.selected_quadrant_axes', 'CapitalPremises.extracted_axis_premises',
    },
    'RangeArithmetic': {
        f'RangeArithmetic.{name}' for name in (
            'scaledOffset_lt_span', 'widths_fit_i64', 'offset_postcondition', 'modeled_next_range',
        )
    },
    'Binary64Reference': {
        f'Binary64Reference.{name}' for name in (
            'reciprocal_bits', 'reciprocal_unpacked', 'wide_rational_floor_differs',
            'wide_dyadic_model_agrees', 'capital_maximum_sample_model_agrees',
        )
    },
    'ModeledCapitalSampling': {
        f'ModeledCapitalSampling.{name}' for name in (
            'draw_spec', 'drawClassify_recovers_quadrant', 'seededDrawClassify_recovers_quadrant',
        )
    },
}


def check_models(args):
    backend = args.aeneas / 'backends/lean/.lake/build/lib/lean'
    mathlib = args.mathlib / '.lake/build/lib/lean'
    deps = sorted((args.mathlib / '.lake/packages').glob('*/.lake/build/lib/lean'))
    paths = [args.out, args.capital, args.rng, backend, mathlib, *deps]
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, paths)))
    for module, theorems in THEOREMS.items():
        sources = DIRECTORY.parent / 'geometry' if module == 'CapitalBinding' else DIRECTORY
        filename = f'{module}.lean'
        shutil.copy2(sources / filename, args.out / filename)
        log = args.out / f'{module}.log'
        rc, output = run([args.lean, '-o', f'{module}.olean', filename], args.out, env, log)
        require(rc == 0, f'Lean model check failed: {log}')
        check_axioms(output, theorems)
        print(f'{module}: Lean exit {rc}', flush=True)
    return env


def capture_range(args, source, crate, env, dest, options):
    dest.mkdir()
    llbc = dest / 'Range.llbc'
    (crate / 'src/lib.rs').write_text(f'#[path = {json.dumps(str(source), ensure_ascii=False)}]\npub mod dotnet_rng;\n')
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 '--start-from', 'crate::dotnet_rng::DotNetRandom::next_range', '--dest-file', llbc,
                 '--', '--lib', *options], crate, env, log)
    require(rc == 0 and llbc.is_file(), f'Production next_range capture failed: {log}')
    audit_native_development_capture(llbc, crate_name='polyfish_range_spike')
    return llbc


def check_next_range(args, source, rust_env, lean_env):
    dest = args.out / 'translator-probe'
    original = source.read_bytes()
    options = ['--locked']
    if args.offline:
        options.append('--offline')
    with tempfile.TemporaryDirectory(prefix='range-probe-', dir=args.out) as temp:
        crate = Path(temp)
        shutil.copytree(DIRECTORY / 'probe', crate, dirs_exist_ok=True)
        env = dict(rust_env, CARGO_TARGET_DIR=str(crate / 'target'),
                   CARGO_PROFILE_DEV_DEBUG='0', CARGO_PROFILE_DEV_INCREMENTAL='false')
        llbc = capture_range(args, source, crate, env, dest, options)
        log = dest / 'aeneas.log'
        rc, output = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                          '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
        expected = ('Invalid inputs for binop', 'Improperly typed constant value', str(source))
        require(rc == 1 and all(fragment in output for fragment in expected),
                f'Translator result differs from the pinned float limitation: {log}')
        print('Production next_range: captured, translation hit the pinned float limitation', flush=True)
        log = dest / 'float-witness.log'
        rc, _ = run(['cargo', 'run', *options, '--bin', 'float_witness'], crate, env, log)
        require(rc == 0, f'Native next_range experiment failed: {log}')
        print(f'Native next_range experiment passed: {log}', flush=True)
        mutant = crate / 'src/mutant_dotnet_rng.rs'
        expression = b'(sample * (range as f64))'
        require(original.count(expression) == 1, 'Expected one captured floating range product')
        mutant.write_bytes(original.replace(expression, b'(sample * sample)'))
        mutation = capture_range(args, mutant, crate, env, args.out / 'mutation-capture', options)
        check_float_proof(args, lean_env, source, llbc, mutant, mutation)
        require(source.read_bytes() == original, 'Production source changed during range verification')


def main():
    parser = argparse.ArgumentParser(description='Check the production range slice and capital sampling in Lean')
    for name in ('repo', 'out', 'aeneas', 'lean', 'mathlib', 'capital', 'rng'):
        parser.add_argument(f'--{name}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    check_native_capture_environment(os.environ)
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.repo / 'polyfish-rs/src/dotnet_rng.rs'
    inputs = [source, args.capital / 'CapitalModel.lean', args.rng / 'Rng.lean', args.rng / 'Rng.llbc']
    for llbc in (args.capital / 'CapitalModel.llbc', args.rng / 'Rng.llbc'):
        audit_native_development_capture(llbc)
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {DEVELOPMENT_TARGET}\n' +
        ''.join(f'Input SHA-256: {path} {hashlib.sha256(path.read_bytes()).hexdigest()}\n'
                for path in inputs) +
        ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    lean_env = check_models(args)
    check_next_range(args, source, rust_env, lean_env)
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
