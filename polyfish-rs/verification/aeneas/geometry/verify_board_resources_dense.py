#!/usr/bin/env python3
"""Check the in-bounds dense branch of production BoardResources on the native release target."""

import hashlib
import json
import os
import re
from pathlib import Path

from verify_completion import record_completion
from verify import ALLOWED_AXIOMS, check_toolchain, compile_model, parse_gate_args, require, run


MODEL = 'BoardResourcesDense'
PROOF = 'BoardResourcesDenseProof'
BASE = Path('polyfish-rs/src/states/board_resources.rs')
SLOTS = BASE.with_suffix('') / 'slots.rs'
PREFIX = 'crate::states::board_resources'
WRAPPER_METHODS = ('for_board', 'get', 'insert')
SLOT_FUNCTIONS = ('get', 'put')
OPAQUE_FALLBACK = 'promote_to_sparse'

# The known external declarations come from branches that the dense proofs reduce away.
MAP_TYPE = {'indexmap.map.IndexMap', 'std.hash.random.RandomState'}
HASH = {
    'I32.Insts.CoreHashHash.hash', 'std.hash.random.DefaultHasher',
    'std.hash.random.DefaultHasher.Insts.CoreHashHasher.finish',
    'std.hash.random.DefaultHasher.Insts.CoreHashHasher.write',
    'std.hash.random.RandomState.Insts.CoreHashBuildHasherDefaultHasher.build_hasher',
}
DEFAULT = MAP_TYPE | {'indexmap.map.IndexMapKVRandomState.new'}
GET = MAP_TYPE | HASH | {'indexmap.map.IndexMap.get', 'equivalent.Equivalent.Blanket.equivalent'}
INSERT = MAP_TYPE | HASH | {'indexmap.map.IndexMap.insert', f'states.board_resources.{OPAQUE_FALLBACK}'}
THEOREMS = {
    'dense_constructor': DEFAULT,
    'dense_get_exact': GET,
    'dense_insert_exact': INSERT,
    'dense_read_after_insert': INSERT | GET,
    'first_resource_write': DEFAULT | INSERT | GET,
    'slot_get_exact': set(),
    'slot_put_exact': set(),
}


def matches(parts, module, name):
    prefix = [{'Ident': [part, 0]} for part in ('polyfish', 'states', 'board_resources')]
    return (parts[:3] == prefix and parts[-1] == {'Ident': [name, 0]} and (
        (module == 'wrapper' and len(parts) == 5
         and parts[3].get('Impl', {}).get('Ty', {}).get('kind') == 'InherentImplBlock')
        or (module == 'slots' and len(parts) == 5 and parts[3] == {'Ident': ['slots', 0]})
        or (module == 'fallback' and len(parts) == 4)
    ))


def check_capture(crate, llbc, host, sources):
    capture = json.loads(llbc.read_bytes())
    model = capture['translated']
    info = model['target_information']
    require(capture['has_errors'] is False and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish',
            'Expected a complete production Polyfish Aeneas capture')
    require(len(info) == 1 and info[0]['key'] == host and info[0]['value']['target_pointer_size'] == 8,
            f'Expected capture for the native 64-bit target {host}')
    require(model['runtime_checks'] == {'ub_checks': False, 'overflow_checks': False, 'contract_checks': False},
            'Expected Cargo release compiler checks')
    files = {f['id']: f for f in model['files'] if f and 'Local' in f['name']}
    roots = [('wrapper', name, BASE) for name in WRAPPER_METHODS]
    roots += [('slots', name, SLOTS) for name in SLOT_FUNCTIONS]
    roots.append(('fallback', OPAQUE_FALLBACK, BASE))
    for module, name, path in roots:
        functions = [f for f in model['fun_decls'] if f and matches(f['item_meta']['name'], module, name)]
        require(len(functions) == 1, f'Expected one captured production definition of {name}')
        function = functions[0]
        executable = 'Structured' in (function['body'] or {})
        require(executable == (module != 'fallback'), f'Unexpected capture opacity for {name}')
        source = files[function['item_meta']['span']['Untagged']['data']['file_id']]
        require((crate / source['name']['Local']).resolve() == (crate.parent / path).resolve()
                and source['contents'] == sources[path].decode('utf-8'), f'Captured source mismatch for {name}')


def check_assumptions(model, output):
    external = DEFAULT | GET | INSERT
    assume = set(re.findall(r'^\s*axiom\s+([\w.]+)', model, re.M))
    require(assume <= external and not re.search(r'^\s*opaque\s|\b(sorry|admit)\b', model, re.M),
            f'Unexpected generated assumptions: {sorted(assume - external)}')
    reported = re.findall(rf"^'{PROOF}\.(\w+)' depends on axioms: \[([^\]]*)\]$", output, re.M)
    require(sorted(name for name, _ in reported) == sorted(THEOREMS), 'Incomplete theorem axiom audit')
    for name, axioms in reported:
        observed = {axiom.strip().removeprefix('polyfish.') for axiom in axioms.split(',')}
        if OPAQUE_FALLBACK in observed:
            observed.remove(OPAQUE_FALLBACK)
            observed.add(f'states.board_resources.{OPAQUE_FALLBACK}')
        unexpected = observed - ALLOWED_AXIOMS - THEOREMS[name]
        require(not unexpected, f'Unexpected axioms for {name}: {sorted(unexpected)}')


def main():
    args = parse_gate_args('Check production BoardResources dense storage in Cargo release')
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER',
                 'RUSTC_WORKSPACE_WRAPPER', 'CARGO_BUILD_TARGET'}
    require(not any(k in overrides or k.startswith('CARGO_PROFILE_') for k in os.environ),
            'Expected default Cargo release compiler and target settings')
    crate = args.repo / 'polyfish-rs'
    sources = {path: (args.repo / path).read_bytes() for path in (BASE, SLOTS)}
    env, versions = check_toolchain(args)
    host = next(line.removeprefix('host: ') for line in
                run(['rustc', '--version', '--verbose'], crate, env).splitlines() if line.startswith('host: '))
    require(host in {'aarch64-apple-darwin', 'x86_64-unknown-linux-gnu'}, f'Unsupported native target {host}')
    env.setdefault('CARGO_TARGET_DIR', str(args.out / 'cargo-target'))
    options = ['--lib', '--locked', '--release'] + (['--offline'] if args.offline else [])
    roots = [f'{PREFIX}::BoardResources::{method}' for method in WRAPPER_METHODS]
    roots += [f'{PREFIX}::slots::{name}' for name in SLOT_FUNCTIONS]
    llbc = args.out / f'{MODEL}.llbc'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *(arg for root in roots for arg in ('--start-from', root)),
                 '--opaque', f'{PREFIX}::{OPAQUE_FALLBACK}', '--dest-file', llbc, '--', *options],
                crate, env, args.out / 'charon.log')
    require(rc == 0 and llbc.is_file(), f'Production capture failed: {args.out / "charon.log"}')
    check_capture(crate, llbc, host, sources)
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', args.out, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], args.out, env, args.out / 'aeneas.log')
    require(rc == 0, f'Aeneas translation failed: {args.out / "aeneas.log"}')
    lean_env = compile_model(args.out, args, MODEL)
    proof = f'{PROOF}.lean'
    (args.out / proof).write_text(Path(__file__).with_name(proof).read_text())
    log = args.out / f'{PROOF}.log'
    rc, output = run([args.lean, proof], args.out, lean_env, log)
    require(rc == 0, f'Lean theorem failed: {log}')
    check_assumptions((args.out / f'{MODEL}.lean').read_text(), output)
    require(all((args.repo / path).read_bytes() == data for path, data in sources.items()),
            'Production sources changed during verification')
    (args.out / 'capture.json').write_text(json.dumps({
        'target': host,
        'toolchain': versions,
        'runtime_checks': json.loads(llbc.read_bytes())['translated']['runtime_checks'],
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'source_sha256': {str(path): hashlib.sha256(data).hexdigest() for path, data in sources.items()},
    }, indent=2) + '\n')
    print(f'{host} production BoardResources: Lean and axiom audit passed')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
