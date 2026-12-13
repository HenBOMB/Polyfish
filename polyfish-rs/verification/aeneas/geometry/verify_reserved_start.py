#!/usr/bin/env python3
import hashlib
import json
import os
import re
from pathlib import Path

from verify_completion import record_completion
from verify import check_toolchain, compile_model, parse_gate_args, require, run
from verify_village_placement import compile_proof


MODULE = 'ReservedStart'
ROOT = 'crate::mapgen::capital_resources::reserved_start'
SOURCE = Path('src/mapgen/capital_resources.rs')


def main():
    args = parse_gate_args('Check the production release fallback start geometry')
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    crate = args.repo / 'polyfish-rs'
    source = (crate / SOURCE).read_bytes()
    rust_env, versions = check_toolchain(args)
    rust_env.setdefault('CARGO_TARGET_DIR', str(args.out / 'cargo-target'))
    llbc = args.out / f'{MODULE}.llbc'
    options = ['--lib', '--locked', '--release']
    if args.offline:
        options.append('--offline')
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 '--start-from', ROOT, '--dest-file', llbc, '--', *options],
                crate, rust_env, args.out / 'charon.log')
    require(rc == 0 and llbc.is_file(), f'Production capture failed: {args.out / "charon.log"}')
    data = json.loads(llbc.read_bytes())
    model = data['translated']
    require(not data['has_errors'] and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish'
            and not model['runtime_checks']['overflow_checks'], 'Expected a complete release capture')
    name = [{'Ident': [part, 0]} for part in ('polyfish', *ROOT.split('::')[1:])]
    captured = [fn for fn in model['fun_decls'] if fn and fn['item_meta']['name'] == name]
    require(len(captured) == 1 and 'Structured' in captured[0]['body'], 'Expected reserved_start body')
    file_id = captured[0]['item_meta']['span']['Untagged']['data']['file_id']
    files = {file['id']: file for file in model['files'] if file and 'Local' in file['name']}
    file = files[file_id]
    require((crate / file['name']['Local']).resolve() == crate / SOURCE
            and file['contents'].encode('utf-8') == source, 'Captured production source mismatch')
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', args.out, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc],
                args.out, rust_env, args.out / 'aeneas.log')
    require(rc == 0, f'Aeneas translation failed: {args.out / "aeneas.log"}')
    generated = (args.out / f'{MODULE}.lean').read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            'Generated model contains an assumption')
    lean_env = compile_model(args.out, args, MODULE)
    compile_proof(args, args.out, lean_env, 'ReservedLattice', ('ReservedLattice.reserved_start_layout',))
    compile_proof(args, args.out, lean_env, 'ReservedStartProof', (
        'ReservedLattice.reserved_start_captured_exact', 'ReservedLattice.reserved_start_captured_layout',
    ))
    require((crate / SOURCE).read_bytes() == source, 'Production source changed during verification')
    (args.out / 'provenance.txt').write_text(
        f'Production source SHA-256: {hashlib.sha256(source).hexdigest()}\n'
        f'Capture target: {model["target_information"][0]["key"]}\n'
        + ''.join(f'{tool}: {version}\n' for tool, version in versions.items()))
    print('Verified the production reserved_start layout')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
