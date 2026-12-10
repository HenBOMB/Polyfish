#!/usr/bin/env python3
import argparse
import json
import os
import platform
import re
import shutil
import tempfile
from pathlib import Path

from verify import check_toolchain, compile_model, record_completion, require, run
from verify_capital import BINDING_THEOREMS, CONTRACT_THEOREMS
from verify_capital_release import FUNCTIONS as CAPITAL_FUNCTIONS
from verify_capital_release import MAPGEN_SOURCE, RELEASE_CHECKS, TARGET, check_capital_calls, require_dependencies
from verify_quadrant_filter_release import MODEL, SOURCE, THEOREMS as FILTER_THEOREMS, digest
from verify_quadrant_scores_release import FUNCTIONS as SCORE_FUNCTIONS, THEOREMS as SCORE_THEOREMS
from verify_village_placement import compile_proof


ENTRY = 'mapgen::quadrant_capitals::select'
FUNCTIONS = {ENTRY: SOURCE, **CAPITAL_FUNCTIONS, **SCORE_FUNCTIONS}
PROOFS = (
    ('CapitalContract', CONTRACT_THEOREMS),
    ('CapitalBinding', BINDING_THEOREMS),
    ('CapitalPremises', ('CapitalPremises.selected_quadrant_axes', 'CapitalPremises.extracted_axis_premises')),
    ('QuadrantFilterProof', FILTER_THEOREMS),
    ('QuadrantScoreProof', SCORE_THEOREMS),
    ('QuadrantSelectProof', ('QuadrantSelectProof.select_two',)),
    ('QuadrantSelectRng', ('QuadrantSelectRng.select_seeded',)),
)


def capture(args, crate, dest, env, sources):
    llbc = dest / f'{MODEL}.llbc'
    options = ['--lib', '--locked', '--release', '--target', TARGET]
    if args.offline:
        options.append('--offline')
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 '--start-from', f'crate::{ENTRY}', '--start-from', 'crate::mapgen::capital_spawn_quadrant',
                 '--dest-file', llbc, '--', *options], crate, env, log)
    require(rc == 0 and llbc.is_file(), f'Release quadrant selector capture failed: {log}')
    captured = llbc.read_bytes()
    data = json.loads(captured)
    model = data['translated']
    targets = model['target_information']
    require(data['has_errors'] is False and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish',
            f'Expected complete Aeneas LLBC for the production library: {llbc}')
    require(len(targets) == 1 and targets[0]['key'] == TARGET and targets[0]['value']['target_pointer_size'] == 8,
            f'Expected a 64-bit {TARGET} capture: {llbc}')
    require(model['runtime_checks'] == RELEASE_CHECKS, f'Unexpected release runtime checks: {llbc}')
    files = {f['id']: f for f in model['files'] if f and 'Local' in f['name']}
    for entry, path in FUNCTIONS.items():
        name = [{'Ident': [part, 0]} for part in ('polyfish', *entry.split('::'))]
        functions = [f for f in model['fun_decls'] if f and f['item_meta']['name'] == name]
        require(len(functions) == 1, f'Expected one captured {entry}: {llbc}')
        entry_file = files[functions[0]['item_meta']['span']['Untagged']['data']['file_id']]
        require((crate / entry_file['name']['Local']).resolve() == crate / path.relative_to('polyfish-rs')
                and entry_file.get('contents') == sources[path].decode('utf-8'), f'Captured source mismatch: {path}')
    (dest / 'capture.json').write_text(json.dumps({
        'target': TARGET, 'runtime_checks': model['runtime_checks'],
        'llbc_sha256': digest(captured), 'source_sha256': {str(p): digest(s) for p, s in sources.items()},
    }, indent=2) + '\n')
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas release quadrant selector translation failed: {log}')
    generated = (dest / f'{MODEL}.lean').read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            f'Generated release quadrant selector translation contains an assumption: {log}')


def main():
    parser = argparse.ArgumentParser(description='Check two-player quadrant selection in Cargo release on x86-64 Linux')
    for name in ('repo', 'out', 'aeneas', 'lean', 'mathlib', 'rng', 'range'):
        parser.add_argument(f'--{name}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The quadrant selector gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The quadrant selector gate requires default Cargo and compiler environment settings')
    args.out.mkdir(parents=True, exist_ok=False)
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    dependencies = require_dependencies(args, commit)
    check_capital_calls(args.repo / MAPGEN_SOURCE)
    sources = {p: (args.repo / p).read_bytes() for p in set(FUNCTIONS.values())}
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n'
        + ''.join(f'Production source SHA-256: {path} {digest(content)}\n' for path, content in sorted(sources.items()))
        + ''.join(f'Input SHA-256: {path} {digest(path.read_bytes())}\n' for path in (
            args.rng / 'completion.json', args.range / 'completion.json', dependencies[0] / 'CapturedFloatRange.lean'))
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    with tempfile.TemporaryDirectory(prefix='release-quadrant-select-', dir=args.out) as temp:
        env = dict(rust_env, CARGO_TARGET_DIR=str(Path(temp) / 'cargo-target'))
        dest = args.out / 'baseline'
        dest.mkdir()
        capture(args, args.repo / 'polyfish-rs', dest, env, sources)
        lean_env = compile_model(dest, args, MODEL)
        lean_env['LEAN_PATH'] = os.pathsep.join([lean_env['LEAN_PATH'], *map(str, dependencies)])
        (dest / 'CapitalModel.lean').write_text(f'import {MODEL}\n')
        rc, _ = run([args.lean, '-o', 'CapitalModel.olean', 'CapitalModel.lean'], dest, lean_env, dest / 'alias.log')
        require(rc == 0, 'Lean could not import the combined capital model')
        premises = Path(__file__).parent.parent / 'range_sampling/CapitalPremises.lean'
        shutil.copyfile(premises, dest / premises.name)
        for module, theorems in PROOFS:
            compile_proof(args, dest, lean_env, module, theorems)
    require(all((args.repo / path).read_bytes() == contents for path, contents in sources.items()),
            'Production quadrant selector sources changed during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
