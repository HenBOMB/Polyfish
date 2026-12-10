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


MODEL = 'QuadrantCapitals'
PROOF = 'QuadrantFilterProof.lean'
MODULE = 'quadrant_capitals'
ENTRY = 'filter_candidates'
SOURCE = Path('polyfish-rs/src/mapgen') / f'{MODULE}.rs'
THEOREMS = ('QuadrantFilterProof.filter_exact', 'QuadrantFilterProof.filter_retains_witness')


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def compile_capture(args, crate, dest, env, source):
    llbc = capture(args, crate, dest, env, MODEL, f'crate::mapgen::{MODULE}::{ENTRY}')
    captured = llbc.read_bytes()
    data = json.loads(captured)
    model = data['translated']
    targets = model['target_information']
    require(data['has_errors'] is False and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish',
            f'Expected complete Aeneas LLBC for the production library: {llbc}')
    require(len(targets) == 1 and targets[0]['key'] == TARGET and targets[0]['value']['target_pointer_size'] == 8,
            f'Expected a 64-bit {TARGET} capture: {llbc}')
    require(model['runtime_checks'] == RELEASE_CHECKS, f'Unexpected release runtime checks: {llbc}')
    name = [{'Ident': [part, 0]} for part in ('polyfish', 'mapgen', MODULE, ENTRY)]
    functions = [f for f in model['fun_decls'] if f and f['item_meta']['name'] == name]
    require(len(functions) == 1, f'Expected one captured score filter: {llbc}')
    files = {f['id']: f for f in model['files'] if f and 'Local' in f['name']}
    entry_file = files[functions[0]['item_meta']['span']['Untagged']['data']['file_id']]
    require((crate / entry_file['name']['Local']).resolve() == crate / SOURCE.relative_to('polyfish-rs')
            and entry_file.get('contents') == source.decode('utf-8'), f'Captured source mismatch: {llbc}')
    (dest / 'capture.json').write_text(json.dumps({
        'target': TARGET, 'runtime_checks': model['runtime_checks'],
        'llbc_sha256': digest(captured), 'source_sha256': {str(SOURCE): digest(source)},
    }, indent=2) + '\n')
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas release quadrant filter translation failed: {log}')
    generated = (dest / f'{MODEL}.lean').read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            f'Generated release quadrant filter translation contains an assumption: {log}')
    return compile_model(dest, args, MODEL)


def main():
    args = parse_gate_args('Check the quadrant score filter in Cargo release on x86-64 Linux')
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The quadrant filter gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The quadrant filter gate requires default Cargo and compiler environment settings')
    source_path = args.repo / SOURCE
    source = source_path.read_bytes()
    proof = (Path(__file__).parent / PROOF).read_text()
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n'
        f'Production source SHA-256: {SOURCE} {digest(source)}\n'
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    with tempfile.TemporaryDirectory(prefix='release-quadrant-filter-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        dest = args.out / 'baseline'
        lean_env = compile_capture(args, args.repo / 'polyfish-rs', dest, env, source)
        check_proof(dest, PROOF, proof, lean_env, args, THEOREMS)
        mutant = scratch / 'mutant'
        mutate(args.repo, commit, mutant, source, args.out, source_path=SOURCE,
               boundary=b'if dist >= threshold {', replacement=b'if dist > threshold {')
        dest = args.out / 'mutation'
        lean_env = compile_capture(args, mutant / 'polyfish-rs', dest, env, (mutant / SOURCE).read_bytes())
        check_proof(dest, PROOF, proof, lean_env, args,
                    expected_errors=("'change' tactic failed", 'if dist > threshold'))
    require(source_path.read_bytes() == source, 'Production quadrant filter source changed during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
