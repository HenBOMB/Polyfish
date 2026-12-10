#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import platform
import re
import tempfile
from pathlib import Path

from verify import check_proof, check_toolchain, compile_model, mutate, record_completion, require, run
from verify_capital_release import RELEASE_CHECKS, TARGET
from verify_village_placement import compile_proof


MODEL = 'InitialBoard'
PROOF = 'InitialBoardProof'
ROOTS = ('crate::mapgen::board_init::initial_board', 'crate::mapgen::board_init::empty_settlements')
SOURCE = Path('polyfish-rs/src/mapgen/board_init.rs')
SOURCES = (SOURCE, Path('polyfish-rs/src/mapgen.rs'), Path('polyfish-rs/src/types.rs'))
THEOREMS = tuple(f'{PROOF}.{name}' for name in ('initial_board_exact', 'empty_settlements_exact'))


def audit_capture(crate, llbc, sources):
    data = json.loads(llbc.read_bytes())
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
        require(contents.get(crate / path.relative_to('polyfish-rs')) == source.decode('utf-8'),
                f'Captured source mismatch: {path}')
    for entry in ROOTS:
        name = [{'Ident': [part, 0]} for part in ('polyfish', *entry.split('::')[1:])]
        functions = [f for f in model['fun_decls'] if f and f['item_meta']['name'] == name]
        require(len(functions) == 1, f'Expected one captured {entry} implementation: {llbc}')
        span = functions[0]['item_meta']['span']['Untagged']['data']
        file = files[span['file_id']]
        require((crate / file['name']['Local']).resolve() == crate / SOURCE.relative_to('polyfish-rs')
                and file.get('contents') == sources[SOURCE].decode('utf-8'),
                f'Expected {entry} in its production source: {llbc}')
    (llbc.parent / 'capture.json').write_text(json.dumps({
        'target': TARGET, 'runtime_checks': model['runtime_checks'],
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'source_sha256': {str(p): hashlib.sha256(data).hexdigest() for p, data in sources.items()},
    }, indent=2) + '\n')


def capture(args, crate, dest, env, sources):
    dest.mkdir()
    llbc = dest / f'{MODEL}.llbc'
    options = ['--lib', '--locked', '--release', '--target', TARGET]
    if args.offline:
        options.append('--offline')
    roots = [arg for path in ROOTS for arg in ('--start-from', path)]
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *roots, '--dest-file', llbc, '--', *options], crate, env, log)
    require(rc == 0 and llbc.is_file(), f'Release production board-initialization capture failed: {log}')
    audit_capture(crate, llbc, sources)
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas release board-initialization translation failed: {log}')
    generated = (dest / f'{MODEL}.lean').read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            f'Generated release allocation translation contains an assumption: {log}')
    return compile_model(dest, args, MODEL)


def main():
    parser = argparse.ArgumentParser(description='Check production board initialization in Cargo release on x86-64 Linux')
    for name in ('repo', 'out', 'aeneas', 'lean', 'mathlib'):
        parser.add_argument(f'--{name}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The board-initialization gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The board-initialization gate requires default Cargo and compiler environment settings')
    args.out.mkdir(parents=True, exist_ok=False)
    sources = {p: (args.repo / p).read_bytes() for p in SOURCES}
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n'
        + ''.join(f'Production source SHA-256: {path} {hashlib.sha256(data).hexdigest()}\n'
                  for path, data in sources.items())
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    with tempfile.TemporaryDirectory(prefix='release-board-init-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        baseline = args.out / 'baseline'
        lean_env = capture(args, args.repo / 'polyfish-rs', baseline, env, sources)
        compile_proof(args, baseline, lean_env, PROOF, THEOREMS)
        mutated = scratch / 'mutant'
        mutate(args.repo, commit, mutated, sources[SOURCE], args.out, source_path=SOURCE,
               boundary=b'map.push(GenTile::new(index));', replacement=b'map.push(GenTile::new(0));')
        changed = {p: (mutated / p).read_bytes() for p in SOURCES}
        require(all(changed[p] == sources[p] for p in SOURCES if p != SOURCE),
                'Commit and working board initialization sources differ')
        mutant = args.out / 'mutation'
        lean_env = capture(args, mutated / 'polyfish-rs', mutant, env, changed)
        filename = f'{PROOF}.lean'
        check_proof(mutant, filename, (Path(__file__).parent / filename).read_text(), lean_env, args,
                    expected_errors=("'change' tactic failed", 'idx := 0#i32'))
    require(all((args.repo / p).read_bytes() == data for p, data in sources.items()),
            'Production board initialization source changed during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
