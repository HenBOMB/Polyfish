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


DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parents[1]))
from aeneas.rng.verify_release import RELEASE_CHECKS, SOURCE as RNG_SOURCE, TARGET  # noqa: E402
from anneal.mapgen_range_binding import check_capital_calls  # noqa: E402
from verify import check_axioms, check_proof, check_toolchain, mutate, record_completion, require, run  # noqa: E402
from verify_capital import BINDING_THEOREMS, CAPITAL_SOURCES, CHECK_THEOREMS, CONTRACT_THEOREMS, MAPGEN_SOURCE  # noqa: E402
from verify_completion import completion_record  # noqa: E402


SAMPLING = DIRECTORY.parent / 'range_sampling'
FUNCTIONS = {
    'mapgen::capital_spawn_quadrant': MAPGEN_SOURCE,
    'mapgen::capital_axis_for_coordinate': MAPGEN_SOURCE,
    'mapgen::capital_axis_range': MAPGEN_SOURCE,
    'functions::idx_to_coords': Path('polyfish-rs/src/functions.rs'),
    'mapgen::capital_geometry::capital_axis_start': Path('polyfish-rs/src/mapgen/capital_geometry.rs'),
    'mapgen::capital_geometry::capital_axis_end': Path('polyfish-rs/src/mapgen/capital_geometry.rs'),
    'mapgen::quadrants::quadrants_per_side': Path('polyfish-rs/src/mapgen/quadrants.rs'),
}
COMPOSITION_THEOREMS = {f'ReleaseCapitalSampling.{name}' for name in (
    'captured_release_range_mode', 'sampled_wrapping_construction',
    'drawClassify_recovers_quadrant', 'from_seed_recovers_quadrant',
)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_dependencies(args, commit):
    for evidence in (args.rng, args.range):
        require(json.loads((evidence / 'completion.json').read_text()) == completion_record(commit),
                f'Expected release evidence from this checkout and run: {evidence}')
    rng = args.rng / 'baseline'
    source = args.repo / RNG_SOURCE
    require(json.loads((rng / 'capture.json').read_text()) == {
        'target': TARGET,
        'source_sha256': digest(source),
        'llbc_sha256': digest(rng / 'Rng.llbc'),
        'runtime_checks': RELEASE_CHECKS,
    }, 'Expected the release RNG capture from this production source and target')
    proof = args.range / 'float-proof'
    provenance = (args.range / 'provenance.txt').read_text().splitlines()
    require(f'Target: {TARGET}' in provenance and all(
        f'Input SHA-256: {path} {digest(path)}' in provenance for path in (source, rng / 'Rng.llbc', rng / 'Rng.lean')
    ), 'Expected the release float proof checked against this release RNG capture')
    return [proof, args.range, rng]


def audit_capture(crate, llbc, sources):
    data = json.loads(llbc.read_text())
    model = data['translated']
    targets = model['target_information']
    require(data['has_errors'] is False and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish',
            f'Expected complete Aeneas LLBC for the production library: {llbc}')
    require(len(targets) == 1 and targets[0]['key'] == TARGET and targets[0]['value']['target_pointer_size'] == 8,
            f'Expected a 64-bit {TARGET} capture: {llbc}')
    require(model['runtime_checks'] == RELEASE_CHECKS, f'Unexpected release runtime checks: {llbc}')
    files = {f['id']: f for f in model['files'] if f is not None}
    for name, source in FUNCTIONS.items():
        path = [{'Ident': [part, 0]} for part in ('polyfish', *name.split('::'))]
        declarations = [f for f in model['fun_decls'] if f and f['item_meta']['name'] == path]
        require(len(declarations) == 1, f'Expected exactly one {name} declaration in {llbc}')
        metadata = declarations[0]['item_meta']['span']['Untagged']['data']
        file = files[metadata['file_id']]
        require(file['name'].get('Local') is not None and
                (crate / file['name']['Local']).resolve() == crate / source.relative_to('polyfish-rs') and
                file['contents'].encode('utf-8') == sources[source], f'Capture source mismatch for {name}: {llbc}')
    (llbc.parent / 'capture.json').write_text(json.dumps({
        'target': TARGET,
        'runtime_checks': model['runtime_checks'],
        'llbc_sha256': digest(llbc),
        'source_sha256': {str(path): hashlib.sha256(data).hexdigest() for path, data in sources.items()},
    }, indent=2) + '\n')


def capture(crate, dest, env, args, sources):
    dest.mkdir()
    llbc = dest / 'CapitalModel.llbc'
    options = ['--lib', '--locked', '--release', '--target', TARGET]
    if args.offline:
        options.append('--offline')
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 '--start-from', 'crate::mapgen::capital_spawn_quadrant', '--dest-file', llbc, '--', *options],
                crate, env, dest / 'charon.log')
    require(rc == 0 and llbc.is_file(), f'Release capital capture failed: {dest / "charon.log"}')
    audit_capture(crate, llbc, sources)
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, dest / 'aeneas.log')
    require(rc == 0, f'Aeneas release capital translation failed: {dest / "aeneas.log"}')
    generated = (dest / 'CapitalModel.lean').read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            f'Generated release capital translation contains an assumption: {dest / "CapitalModel.lean"}')


def compile_module(dest, module, env, args, theorems, source=None):
    filename = f'{module}.lean'
    if source is not None:
        shutil.copy2(source / filename, dest / filename)
    log = dest / f'{module}.log'
    rc, output = run([args.lean, '-o', f'{module}.olean', filename], dest, env, log)
    require(rc == 0, f'Lean release capital proof failed: {log}')
    check_axioms(output, theorems)
    print(f'{dest.name} {module}: Lean exit {rc}', flush=True)


def check_capture(args, crate, dest, sources, rust_env, proof_dirs):
    capture(crate, dest, rust_env, args, sources)
    lean_env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, [dest, *proof_dirs])))
    compile_module(dest, 'CapitalModel', lean_env, args, set())
    compile_module(dest, 'CapitalContract', lean_env, args, CONTRACT_THEOREMS, DIRECTORY)
    return lean_env


def check_capital(args, commit, source_bytes, rust_env, dependencies):
    backend = args.aeneas / 'backends/lean/.lake/build/lib/lean'
    mathlib = args.mathlib / '.lake/build/lib/lean'
    extra = sorted((args.mathlib / '.lake/packages').glob('*/.lake/build/lib/lean'))
    proof_dirs = [*dependencies, backend, mathlib, *extra]
    with tempfile.TemporaryDirectory(prefix='release-capital-', dir=args.out) as temp:
        env = dict(rust_env, CARGO_TARGET_DIR=str(Path(temp) / 'cargo-target'))
        dest = args.out / 'baseline'
        lean_env = check_capture(args, args.repo / 'polyfish-rs', dest, source_bytes, env, proof_dirs)
        compile_module(dest, 'CapitalBinding', lean_env, args, BINDING_THEOREMS, DIRECTORY)
        compile_module(dest, 'CapitalChecks', lean_env, args, CHECK_THEOREMS, DIRECTORY)
        compile_module(dest, 'CapitalPremises', lean_env, args, {
            'CapitalPremises.selected_quadrant_axes', 'CapitalPremises.extracted_axis_premises',
        }, SAMPLING)
        compile_module(dest, 'ReleaseCapitalSampling', lean_env, args, COMPOSITION_THEOREMS, SAMPLING)

        mutation_source = Path(temp) / 'mutation-source'
        mutate(args.repo, commit, mutation_source, source_bytes[MAPGEN_SOURCE], args.out,
               source_path=MAPGEN_SOURCE,
               boundary=b'range.start <= coordinate && coordinate < range.end',
               replacement=b'range.start <= coordinate && coordinate <= range.end')
        changed = {path: (mutation_source / path).read_bytes() for path in CAPITAL_SOURCES}
        require(all(changed[path] == source_bytes[path] for path in CAPITAL_SOURCES if path != MAPGEN_SOURCE),
                'Commit and working geometry differ')
        dest = args.out / 'mutation'
        lean_env = check_capture(args, mutation_source / 'polyfish-rs', dest, changed, env, proof_dirs)
        checks = (DIRECTORY / 'CapitalChecks.lean').read_text()
        binding = (DIRECTORY / 'CapitalBinding.lean').read_text()
        old_case = '857#i32 30#i32 5#usize = Result.ok none'
        require(checks.count(old_case) == 1, 'Expected one exclusive-end regression statement')
        check_proof(dest, 'CapitalChecks.lean', checks, lean_env, args,
                    expected_errors=('unsolved goals', 'Result.ok (some'))
        check_proof(dest, 'CapitalBinding.lean', binding, lean_env, args,
                    expected_errors=('unsolved goals', 'axisStop'))
        check_proof(dest, 'MutantResult.lean', checks.replace(old_case,
                    '857#i32 30#i32 5#usize = Result.ok (some 7#i32)'), lean_env, args, CHECK_THEOREMS)


def main():
    parser = argparse.ArgumentParser(description='Check capital classification and two-draw composition in Cargo release')
    for name in ('repo', 'out', 'aeneas', 'lean', 'mathlib', 'rng', 'range'):
        parser.add_argument(f'--{name}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The release capital gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The release capital gate requires default Cargo and compiler environment settings')
    args.out.mkdir(parents=True, exist_ok=False)
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    dependencies = require_dependencies(args, commit)
    check_capital_calls(args.repo / MAPGEN_SOURCE)
    source_bytes = {path: (args.repo / path).read_bytes() for path in CAPITAL_SOURCES}
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n' +
        ''.join(f'Production source SHA-256: {path} {hashlib.sha256(data).hexdigest()}\n'
                for path, data in source_bytes.items()) +
        ''.join(f'Input SHA-256: {path} {digest(path)}\n'
                for path in (args.rng / 'completion.json', args.range / 'completion.json',
                             dependencies[0] / 'CapturedFloatRange.lean')) +
        ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    check_capital(args, commit, source_bytes, rust_env, dependencies)
    require(all((args.repo / path).read_bytes() == data for path, data in source_bytes.items()),
            'Production capital source changed during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
