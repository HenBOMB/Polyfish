#!/usr/bin/env python3
import argparse
import json
import os
import platform
import re
import shutil
import tempfile
from pathlib import Path

from verify import check_proof, check_toolchain, compile_model, mutate, record_completion, require, run
from verify_board_init_release import ROOTS as BOARD_ROOTS
from verify_board_init_release import SOURCE as BOARD_SOURCE, THEOREMS as BOARD_THEOREMS
from verify_capital_release import MAPGEN_SOURCE, RELEASE_CHECKS, TARGET, check_capital_calls, require_dependencies
from verify_capital_writes_release import SOURCE as WRITES_SOURCE, THEOREMS as WRITES_THEOREMS
from verify_quadrant_filter_release import digest
from verify_quadrant_select_release import FUNCTIONS as SELECT_FUNCTIONS, PROOFS as SELECT_PROOFS
from verify_village_placement import compile_proof


MODEL = 'StartBoard'
PROOF = 'StartBoardProof'
SOURCE = Path('polyfish-rs/src/mapgen/start_board.rs')
TYPES = Path('polyfish-rs/src/types.rs')
ROOTS = ('mapgen::start_board::initialize', 'mapgen::start_board::rng_seed', 'mapgen::capital_spawn_quadrant')
FUNCTIONS = {
    **SELECT_FUNCTIONS,
    **dict.fromkeys(ROOTS[:2], SOURCE),
    **dict.fromkeys((root.removeprefix('crate::') for root in BOARD_ROOTS), BOARD_SOURCE),
    'mapgen::capital_writes::mark_capitals': WRITES_SOURCE,
    'mapgen::capital_writes::stamp_capitals': WRITES_SOURCE,
}
SOURCES = tuple(sorted(set(FUNCTIONS.values()) | {TYPES}))
THEOREMS = tuple(f'{PROOF}.{name}' for name in (
    'rng_seed_exact', 'initialize_drylands_duel', 'initializeFromSeed_exact',
))
PROOFS = (
    *SELECT_PROOFS,
    ('InitialBoardProof', BOARD_THEOREMS),
    ('CapitalWritesProof', WRITES_THEOREMS),
)


def check_generator_call(path):
    source = path.read_text()
    require(len(re.findall(r'^mod start_board;$', source, re.M)) == 1, 'Expected production start_board module')
    source = re.sub(r'//[^\n]*', '', source)
    prefix = ' '.join(source.split())
    boundary = (
        'fn generate_map(settings: MapGenSettings, profile: MapgenProfile) -> GameState { '
        'let mut rng = DotNetRandom::new(start_board::rng_seed(settings.seed)); '
        'let start_board::InitialBoard { size, tile_count, mut map, mut is_land, mut capital_cells, '
        'mut village_map, } = start_board::initialize( settings.size, settings.map_type, &settings.tribes, '
        '&mut |low, high| rng.next_range(low, high), &|| "capital".to_string(), );'
    )
    require(prefix.count(boundary) == 1, 'Expected the generator to call the captured prefix with its original RNG and tag')


def audit_capture(crate, llbc, sources):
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
    contents = {(crate / f['name']['Local']).resolve(): f.get('contents') for f in files.values()}
    for path, source in sources.items():
        require(contents.get(crate / path.relative_to('polyfish-rs')) == source.decode(),
                f'Captured source mismatch: {path}')
    for name, path in FUNCTIONS.items():
        identifiers = [{'Ident': [part, 0]} for part in ('polyfish', *name.split('::'))]
        declarations = [f for f in model['fun_decls'] if f and f['item_meta']['name'] == identifiers]
        require(len(declarations) == 1, f'Expected one captured {name}: {llbc}')
        entry = files[declarations[0]['item_meta']['span']['Untagged']['data']['file_id']]
        require((crate / entry['name']['Local']).resolve() == crate / path.relative_to('polyfish-rs'),
                f'Expected {name} in its production source: {llbc}')
    (llbc.parent / 'capture.json').write_text(json.dumps({
        'target': TARGET, 'runtime_checks': model['runtime_checks'],
        'llbc_sha256': digest(captured), 'source_sha256': {str(p): digest(s) for p, s in sources.items()},
    }, indent=2) + '\n')


def capture(args, crate, dest, env, sources, dependencies):
    dest.mkdir()
    llbc = dest / f'{MODEL}.llbc'
    options = ['--lib', '--locked', '--release', '--target', TARGET]
    if args.offline:
        options.append('--offline')
    roots = [arg for path in ROOTS for arg in ('--start-from', f'crate::{path}')]
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *roots, '--dest-file', llbc, '--', *options], crate, env, log)
    require(rc == 0 and llbc.is_file(), f'Release start-board capture failed: {log}')
    audit_capture(crate, llbc, sources)
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas release start-board translation failed: {log}')
    generated = (dest / f'{MODEL}.lean').read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            f'Generated release start-board translation contains an assumption: {log}')
    lean_env = compile_model(dest, args, MODEL)
    lean_env['LEAN_PATH'] = os.pathsep.join([lean_env['LEAN_PATH'], *map(str, dependencies)])
    for module in ('CapitalModel', 'QuadrantCapitals', 'InitialBoard', 'CapitalWrites'):
        filename = f'{module}.lean'
        (dest / filename).write_text(f'import {MODEL}\n')
        log = dest / f'{module}-alias.log'
        rc, _ = run([args.lean, '-o', f'{module}.olean', filename], dest, lean_env, log)
        require(rc == 0, f'Lean could not import the combined start-board model: {log}')
    premises = Path(__file__).parent.parent / 'range_sampling/CapitalPremises.lean'
    shutil.copyfile(premises, dest / premises.name)
    for module, theorems in PROOFS:
        compile_proof(args, dest, lean_env, module, theorems)
    return lean_env


def main():
    parser = argparse.ArgumentParser(description='Check production Drylands duel capital initialization in release')
    for name in ('repo', 'out', 'aeneas', 'lean', 'mathlib', 'rng', 'range'):
        parser.add_argument(f'--{name}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The start-board gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The start-board gate requires default Cargo and compiler environment settings')
    args.out.mkdir(parents=True, exist_ok=False)
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    dependencies = require_dependencies(args, commit)
    check_generator_call(args.repo / MAPGEN_SOURCE)
    check_capital_calls(args.repo / MAPGEN_SOURCE)
    sources = {p: (args.repo / p).read_bytes() for p in SOURCES}
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n'
        + ''.join(f'Production source SHA-256: {path} {digest(content)}\n' for path, content in sorted(sources.items()))
        + ''.join(f'Input SHA-256: {path} {digest(path.read_bytes())}\n' for path in (
            args.rng / 'completion.json', args.range / 'completion.json', dependencies[0] / 'CapturedFloatRange.lean'))
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    with tempfile.TemporaryDirectory(prefix='release-start-board-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        baseline = args.out / 'baseline'
        lean_env = capture(args, args.repo / 'polyfish-rs', baseline, env, sources, dependencies)
        compile_proof(args, baseline, lean_env, PROOF, THEOREMS)
        mutated = scratch / 'mutant'
        mutate(args.repo, commit, mutated, sources[SOURCE], args.out, source_path=SOURCE,
               boundary=b'MapType::Drylands | MapType::Lakes | MapType::Archipelago | MapType::WaterWorld',
               replacement=b'MapType::Lakes | MapType::Archipelago | MapType::WaterWorld')
        changed = {p: (mutated / p).read_bytes() for p in sources}
        require(all(changed[p] == sources[p] for p in sources if p != SOURCE),
                'Commit and working start-board sources differ')
        mutant = args.out / 'mutation'
        lean_env = capture(args, mutated / 'polyfish-rs', mutant, env, changed, dependencies)
        filename = f'{PROOF}.lean'
        check_proof(mutant, filename, (Path(__file__).parent / filename).read_text(), lean_env, args,
                    expected_errors=("'change' tactic failed", 'quadrant_capitals.select'))
    require(all((args.repo / path).read_bytes() == contents for path, contents in sources.items()),
            'Production start-board sources changed during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
