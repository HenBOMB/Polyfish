#!/usr/bin/env python3
"""Verify normal return and exact starting unit initialization."""
import hashlib
import json
import re
import shutil
from pathlib import Path

from verify import ALLOWED_AXIOMS, check_toolchain, compile_model, parse_gate_args, require, run
from verify_completion import record_completion


FRAME = Path('src/mapgen/final_structure_frame.rs')
STATES = Path('src/states.rs')
ROOT = 'mapgen::final_structure_frame::starting_unit'


def walk(node, path=()):
    if isinstance(node, dict):
        yield path, node
        for k, value in node.items():
            yield from walk(value, (*path, k))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from walk(value, (*path, i))


def name(path):
    return [{'Ident': [part, 0]} for part in ('polyfish', *path.split('::'))]


def storage_bits(data, crate):
    """Represent only the stored health literal by its original binary32 bits."""
    model = data['translated']
    target, = model['target_information']
    require(not data['has_errors'] and model['preset'] == 'Aeneas'
            and model['crate_name'] == 'polyfish' and not any(model['runtime_checks'].values())
            and target['key'] in {'x86_64-unknown-linux-gnu', 'aarch64-apple-darwin'}
            and target['value']['target_pointer_size'] == 8, 'Expected a complete release capture')
    files = {f['id']: f for f in model['files'] if f and f['name'].get('Local', '').startswith('src/')}
    for f in files.values():
        path = crate / f['name']['Local']
        require(path.resolve().is_relative_to(crate / 'src') and path.read_text() == f['contents'],
                f'Wrong source in capture: {path}')
    functions = [f for f in model['fun_decls'] if f and 'Structured' in (f['body'] or {})]
    root, = [f for f in functions if f['item_meta']['name'] == name(ROOT)]
    unit, = [u for u in model['type_decls'] if u and u['item_meta']['name'] == name('states::UnitState')]
    fields = unit['kind']['Struct']
    index, = [i for i, f in enumerate(fields) if f['name'] == 'health']
    health = fields[index]['ty']
    # A comparison can move the first mention of f32 into trait metadata.
    type_id = health['Value'][0] if 'Value' in health else health['Deduplicated']
    ctor, = [f for f in functions if '"F32"' in json.dumps(f['body'])]
    for func, path in [(root, FRAME), (ctor, STATES)]:
        span = func['item_meta']['span']['Untagged']['data']
        require(files[span['file_id']]['name']['Local'] == str(path), f'Wrong body for {path}')
    require(ctor['item_meta']['name'][-1] == {'Ident': ['default', 0]}, 'Expected Default')
    assignments = [s['kind']['Assign'] for s in ctor['body']['Structured']['body']['statements']
                   if '"F32"' in json.dumps(s['kind'])]
    (lhs, rhs), = assignments
    aggregate, args = rhs['Aggregate']
    require(lhs['kind'] == {'Local': 0} and lhs['ty'] == ctor['signature']['output']
            and aggregate['Adt'][0]['id'] == unit['def_id'] and len(args) == len(fields),
            'Expected a returned UnitState literal')
    const = args[index]['Const']['Value'][1]
    literal = const['kind']['Float']
    bits = int(literal['bits'])
    require(const['ty'] == {'Deduplicated': type_id} and literal['ty'] == 'F32'
            and 0 <= bits < 2**32, 'Invalid binary32 literal')

    # Deduplication IDs for source spans and trait metadata have separate namespaces.
    sections = ('fun_decls', 'type_decls', 'trait_impls', 'trait_decls', 'global_decls')
    for section in sections:
        for pos, node in walk(model[section]):
            if node != {'Deduplicated': type_id} or pos[-1] in ('span', 'impl_trait'):
                continue
            layout = section == 'type_decls' and pos[1] == 'layout' and pos[-1] in (
                'SizeOf', 'AlignOf', 'GuaranteedAlignment', 'guarantee')
            # Switch discriminants are interned constants, separate from type IDs.
            discriminant = pos[-5:-2] == ('Switch', 'data', 'branches') and pos[-1] == 0
            require(node is const['ty'] or layout or discriminant or pos[-1] == 'Const', f'Unsupported use of health: {section} {pos}')
    require(health.get('Value') == [type_id, {'Scalar': {'Float': 'F32'}}], 'Expected binary32 health')
    health['Value'][1]['Scalar'] = {'Integer': {'Unsigned': 'U32'}}
    const['kind'] = {'Integer': {'Unsigned': ['U32', str(bits)]}}
    for section in sections:
        require('"F32"' not in json.dumps(model[section]), 'Additional float use')
    return bits


def capture(args, env, crate, folder):
    folder.mkdir()
    raw = folder / 'StartingUnit.llbc'
    opts = ['--lib', '--release', '--locked'] + (['--offline'] if args.offline else [])
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 '--start-from', 'crate::' + ROOT, '--dest-file', raw, '--', *opts],
                crate, env, folder / 'charon.log')
    require(rc == 0 and raw.is_file(), f'Capture failed in {folder}')
    return raw


def check(args, env, crate, folder, mutation=False):
    raw = capture(args, env, crate, folder)
    data = json.loads(raw.read_bytes())
    bits = storage_bits(data, crate)
    adapted = folder / 'HealthBits.llbc'
    adapted.write_text(json.dumps(data, separators=(',', ':')))
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', folder, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', adapted], folder, env, folder / 'aeneas.log')
    require(rc == 0, f'Unit translation failed in {folder}')
    code = (folder / 'HealthBits.lean').read_text()
    external = set(re.findall(r'^\s*axiom\s+([\w.]+)', code, re.M))
    require(not external and not re.search(r'\b(opaque|sorry|admit)\b', code),
            f'Unexpected generated assumptions: {external}')
    lean_env = compile_model(folder, args, 'HealthBits')
    proof = Path(__file__).with_name('StartingUnit.lean').read_text()
    require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected shortcut')
    (folder / 'StartingUnit.lean').write_text(proof)
    log = folder / 'proof.log'
    rc, output = run([args.lean, 'StartingUnit.lean'], folder, lean_env, log)
    if mutation:
        start = proof[:proof.index('theorem starts_total')].count('\n') + 1
        end = proof[:proof.index('#print axioms starts_total')].count('\n') + 1
        lines = re.findall(r'StartingUnit.lean:(\d+):\d+: error:', output)
        require(rc == 1 and lines and all(start <= int(n) < end for n in lines)
                and '⊢ (Float32.Model.ofBits 1091567616).toBits = (Float32.Model.ofNat 10).toBits' in output,
                f'Expected wrong health to fail starts_total: {log}')
    else:
        require(rc == 0, f'Constructor proof failed: {log}')
        deps, = re.findall(r"'StartingUnit.starts_total' depends on axioms: \[([^\]]+)\]", output)
        names = {s.strip().removeprefix('polyfish.') for s in deps.split(',')}
        require(names <= ALLOWED_AXIOMS, f'Unexpected dependencies: {names}')
    return {'health_bits': hex(bits), 'raw_sha256': hashlib.sha256(raw.read_bytes()).hexdigest(),
            'adapted_sha256': hashlib.sha256(adapted.read_bytes()).hexdigest()}


def reject_comparison(args, env, crate):
    frame = crate / FRAME
    text = frame.read_text()
    site = 'unit.owner = owner;'
    require(text.count(site) == 1, 'Missing comparison mutation site')
    # NaN compares unequal to itself, but its stored bits always compare equal.
    frame.write_text(text.replace(site, site + '\n    unit.moved = unit.health != unit.health;'))
    raw = capture(args, env, crate, args.out / 'comparison')
    try:
        storage_bits(json.loads(raw.read_bytes()), crate)
    except SystemExit as exc:
        require(str(exc).startswith('Unsupported use of health: fun_decls '), str(exc))
        return
    raise SystemExit('Adapter accepted a floating-point comparison')


def main():
    args = parse_gate_args('Verify the starting unit constructor boundary')
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    env, versions = check_toolchain(args)
    env.setdefault('CARGO_TARGET_DIR', str(args.out / 'cargo-target'))
    crate = args.repo / 'polyfish-rs'
    production = check(args, env, crate, args.out / 'production')
    copy = args.out / 'control' / 'polyfish-rs'
    copy.mkdir(parents=True)
    for filename in ('Cargo.toml', 'Cargo.lock'):
        shutil.copyfile(crate / filename, copy / filename)
    for path in ('src', 'tests', 'examples'):
        shutil.copytree(crate / path, copy / path)
    source = copy / STATES
    text = source.read_text()
    require(text.count('health: 10.0,') == 1, 'Missing unit health mutation site')
    source.write_text(text.replace('health: 10.0,', 'health: 9.0,'))
    control = check(args, env, copy, args.out / 'mutant', mutation=True)
    require(production['health_bits'] == '0x41200000' and control['health_bits'] == '0x41100000',
            'Wrong raw health values')
    source.write_text(text)
    reject_comparison(args, env, copy)
    receipt = {'versions': versions, 'production': production, 'control': control,
               'theorem': 'StartingUnit.starts_total', 'nine_health': 'proof_failed',
               'health_comparison': 'adapter_rejected', 'normal_return': 'proved'}
    (args.out / 'starting-unit.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Total starting-unit proof passed. Wrong health and float comparison rejected.')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
