#!/usr/bin/env python3
import hashlib
import json
import os
import platform
import re
import tempfile
from pathlib import Path

from verify import check_proof, check_toolchain, compile_model, mutate, parse_gate_args, record_completion, require, run
from verify_capital_release import RELEASE_CHECKS, TARGET
from verify_village_release import capture


MODEL = 'BoardTilesDense'
PROOF = 'BoardTilesDenseProof'
ROOTS = tuple(f'crate::states::board_tiles::indexed::{name}' for name in ('empty', 'get', 'get_mut', 'insert'))
WRAPPER = Path('polyfish-rs/src/states/board_tiles.rs')
SOURCE = WRAPPER.with_suffix('') / 'indexed.rs'
SOURCES = (SOURCE,)
REVIEWED_WRAPPER = '49b30e495f3db7fbb7cc57748ac5b73804e966225c4d3edb5ccee5d4b889704f'
THEOREMS = tuple(f'{PROOF}.{name}' for name in (
    'empty_exact', 'get_exact', 'key_at_slot', 'get_mut_exact', 'get_mut_miss', 'append_exact', 'replace_exact',
))


def audit_wrapper(source):
    require(hashlib.sha256(source).hexdigest() == REVIEWED_WRAPPER,
            'Reviewed BoardTiles dense forwarding changed')


def audit_capture(crate, llbc, sources):
    capture = json.loads(llbc.read_bytes())
    model = capture['translated']
    targets = model['target_information']
    require(capture['has_errors'] is False and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish',
            f'Expected complete Aeneas LLBC for the production library: {llbc}')
    require(len(targets) == 1 and targets[0]['key'] == TARGET and targets[0]['value']['target_pointer_size'] == 8,
            f'Expected a 64-bit {TARGET} capture: {llbc}')
    require(model['runtime_checks'] == RELEASE_CHECKS, f'Unexpected release runtime checks: {llbc}')
    path = (crate / SOURCE.relative_to('polyfish-rs')).resolve()
    files = [entry for entry in model['files'] if entry and 'Local' in entry['name']
             and (crate / entry['name']['Local']).resolve() == path]
    source = sources[SOURCE]
    require(len(files) == 1 and files[0].get('contents') == source.decode('utf-8'),
            f'Captured source mismatch: {SOURCE}')
    for root in ROOTS:
        name = [{'Ident': [part, 0]} for part in ('polyfish', *root.split('::')[1:])]
        functions = [f for f in model['fun_decls'] if f and f['item_meta']['name'] == name]
        require(len(functions) == 1 and 'Structured' in (functions[0].get('body') or {}),
                f'Expected one executable production {root}: {llbc}')
        span = functions[0]['item_meta']['span']['Untagged']['data']
        require(span['file_id'] == files[0]['id'], f'Expected {root} in its production source: {llbc}')
    (llbc.parent / 'capture.json').write_text(json.dumps({
        'target': TARGET, 'runtime_checks': model['runtime_checks'],
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'source_sha256': {str(SOURCE): hashlib.sha256(source).hexdigest()},
    }, indent=2) + '\n')


def check_capture(args, crate, dest, env, source):
    llbc = capture(args, crate, dest, env, MODEL, ROOTS[0], additional_targets=ROOTS[1:])
    audit_capture(crate, llbc, {SOURCE: source})
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas dense BoardTiles translation failed: {log}')
    generated = dest / f'{MODEL}.lean'
    require(not re.search(r'\b(axiom|opaque|sorry|admit)\b', generated.read_text()),
            f'Generated dense BoardTiles translation contains an assumption: {generated}')
    return compile_model(dest, args, MODEL)


def main():
    args = parse_gate_args(f'Check production dense BoardTiles in Cargo release on {TARGET}')
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The dense BoardTiles gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The dense BoardTiles gate requires default Cargo and compiler environment settings')
    source = (args.repo / SOURCE).read_bytes()
    wrapper = (args.repo / WRAPPER).read_bytes()
    audit_wrapper(wrapper)
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    for path in (SOURCE, WRAPPER):
        require(run(['git', 'hash-object', path], args.repo) == run(['git', 'rev-parse', f'{commit}:{path}'], args.repo),
                f'Expected reviewed checkout source: {path}')
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n'
        + f'Production source SHA-256: {SOURCE} {hashlib.sha256(source).hexdigest()}\n'
        + f'Reviewed source SHA-256: {WRAPPER} {REVIEWED_WRAPPER}\n'
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    filename = f'{PROOF}.lean'
    proof = Path(__file__).with_name(filename).read_text()
    with tempfile.TemporaryDirectory(prefix='release-board-tiles-dense-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        baseline = args.out / 'baseline'
        lean_env = check_capture(args, args.repo / 'polyfish-rs', baseline, env, source)
        check_proof(baseline, filename, proof, lean_env, args, THEOREMS)
        mutated = scratch / 'mutant'
        mutate(args.repo, commit, mutated, source, args.out, source_path=SOURCE,
               boundary=b'tiles.push((key, tile));', replacement=b'tiles.push((0, tile));')
        audit_wrapper((mutated / WRAPPER).read_bytes())
        mutant = args.out / 'append-key-mutation'
        lean_env = check_capture(args, mutated / 'polyfish-rs', mutant, env, (mutated / SOURCE).read_bytes())
        check_proof(mutant, filename, proof, lean_env, args,
                    expected_errors=('Application type mismatch', 'tiles.push (0#i32, tile)',
                                     f"'{PROOF}.append_exact' depends on axioms"))
    require((args.repo / SOURCE).read_bytes() == source and (args.repo / WRAPPER).read_bytes() == wrapper,
            'Production dense BoardTiles sources changed during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
