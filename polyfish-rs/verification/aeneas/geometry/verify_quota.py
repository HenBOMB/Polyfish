#!/usr/bin/env python3
"""Total start reservation and partial correctness of public map generation."""
import hashlib
import json
import re
import shutil
from pathlib import Path

from verify_village_placement import compile_proof
from verify import ALLOWED_AXIOMS, check_toolchain, compile_model, parse_gate_args, require, run


ROOTS = ('generate', 'generate_for_simulator', 'generate_with_profile')
CHECKS = ('generate', 'draft', 'fallback', 'select', 'valid', 'player', 'all_seats', 'seat_ok', 'neighbor', 'matches_site', 'compatible')
OPAQUE = (
    'crate::mapgen::quota::prepare_draft', 'crate::mapgen::quota::locate', 'crate::mapgen::quota::canonical::construct',
    'crate::mapgen::validate_player_count', 'serde_json::value::Value', 'crate::states::TechnologyState', 'crate::states::MemUnit',
    'crate::states::UnitState',
    'crate::states::PredictionState', 'crate::settlement::MapBelief',
    'crate::settlement::observation::SettlementMemory', 'crate::states::EndOfTurnAction',
)
# Uninterpreted data and functions only. No laws about their values or success.
EXTERNAL = set("""
Shared0T.Insts.CoreFmtDisplay.fmt Str.Insts.CoreFmtDisplay.fmt I32.Insts.CoreHashHash.hash
core.result.Result.unwrap_or_else std.collections.hash.map.HashMap std.collections.hash.set.HashSet
std.hash.random.RandomState std.hash.random.DefaultHasher
std.hash.random.DefaultHasher.Insts.CoreHashHasher.finish
std.hash.random.DefaultHasher.Insts.CoreHashHasher.write
std.hash.random.RandomState.Insts.CoreHashBuildHasherDefaultHasher.build_hasher
alloc.collections.btree.set.BTreeSet alloc.rcs.arc.Arc equivalent.Equivalent.Blanket.equivalent
indexmap.map.IndexMap indexmap.map.IndexMap.get serde_json.value.Value
states.EndOfTurnAction states.PredictionState states.TechnologyState states.MemUnit states.UnitState
settlement.observation.SettlementMemory settlement.MapBelief
mapgen.quota.prepare_draft mapgen.quota.locate mapgen.quota.canonical.construct mapgen.validate_player_count
""".split())
PLAYERS = {'publish_players', 'draft_players', 'fallback_players'}
PLAYER_TYPES = set("""
settlement.MapBelief EndOfTurnAction MemUnit PredictionState TechnologyState UnitState
indexmap.map.IndexMap serde_json.value.Value settlement.observation.SettlementMemory
alloc.rcs.arc.Arc std.hash.random.RandomState alloc.collections.btree.set.BTreeSet
std.collections.hash.map.HashMap std.collections.hash.set.HashSet
""".split())
PLANS = {'build_total', 'available', 'duel_mirror', 'dispatch'}
THEOREMS = {'generate_returns_quotas', 'simulator_returns_quotas', 'profile_returns_quotas'}


def capture(args, crate, dest, env):
    dest.mkdir()
    llbc = dest / 'Quota.llbc'
    roots = [word for name in ROOTS for word in ('--start-from', f'crate::mapgen::{name}')]
    opaque = [word for name in OPAQUE for word in ('--opaque', name)]
    options = ['--lib', '--locked', '--release'] + (['--offline'] if args.offline else [])
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *roots, *opaque, '--dest-file', llbc, '--', *options], crate, env, dest / 'charon.log')
    require(rc == 0 and llbc.exists(), f'Rust capture failed in {dest}')
    data = json.loads(llbc.read_bytes())
    model = data['translated']
    target = model['target_information'][0]
    require(not data['has_errors'] and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish'
            and target['key'] in {'x86_64-unknown-linux-gnu', 'aarch64-apple-darwin'}
            and target['value']['target_pointer_size'] == 8
            and not any(model['runtime_checks'].values()), 'Expected a complete 64-bit release capture')
    files = {f['id']: f for f in model['files'] if f and 'Local' in f['name']}
    for module, names, path in [('mapgen', ROOTS, 'src/mapgen.rs'),
                                ('mapgen::quota', CHECKS, 'src/mapgen/quota.rs'),
                                ('mapgen::players', ('roster', 'publish'), 'src/mapgen/players.rs'),
                                ('states::board_tribes', ('get', 'position', 'with_capacity', 'push_seat', 'len'),
                                 'src/states/board_tribes.rs'),
                                ('mapgen::quota::reserve', ('sites', 'start', 'build'), 'src/mapgen/quota/reserve.rs'),
                                ('mapgen::capital_resources', ('reserved_start',), 'src/mapgen/capital_resources.rs'),
                                ('functions', ('get_chebyshev_distance',), 'src/functions.rs')]:
        for name in names:
            full = [{'Ident': [s, 0]} for s in ('polyfish', *module.split('::'), name)]
            def matches(parts):
                if module == 'states::board_tribes':
                    return (len(parts) == len(full) + 1 and 'Ty' in parts[-2].get('Impl', {})
                            and parts[:-2] + parts[-1:] == full)
                return parts == full
            functions = [f for f in model['fun_decls'] if f and matches(f['item_meta']['name'])]
            require(len(functions) == 1 and 'Structured' in (functions[0]['body'] or {}),
                    f'Expected production body for {module}::{name}')
            src = files[functions[0]['item_meta']['span']['Untagged']['data']['file_id']]
            require((crate / src['name']['Local']).resolve() == crate / path
                    and src['contents'] == (crate / path).read_text(), f'Wrong source for {name}')
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, dest / 'aeneas.log')
    require(rc == 0, f'Translation failed in {dest}')
    path = dest / 'Quota.lean'
    code = path.read_text()
    external = set(re.findall(r'^\s*axiom\s+([\w.]+)', code, re.M))
    require(external <= EXTERNAL and not re.search(r'^\s*opaque\s|\b(sorry|admit)\b', code, re.M),
            f'Unexpected generated assumptions: {external - EXTERNAL}')
    # Avoid shadowing the coords namespace by the preceding TileState.coords field.
    path.write_text(code.replace('ruling_city_coords : Option coords.Coords',
                                 'ruling_city_coords : Option _root_.polyfish.coords.Coords'))
    return compile_model(dest, args, 'Quota')


def audit(output, namespace, expected):
    audits = re.findall(rf"'{namespace}\.(\w+)' depends on axioms: \[([^\]]+)\]", output)
    require(sorted(name for name, _ in audits) == sorted(expected), f'Incomplete {namespace} theorem audit')
    for name, deps in audits:
        for dep in deps.split(','):
            dep = dep.strip().removeprefix('polyfish.')
            if name in PLAYERS:
                producer = {'draft_players': 'quota.prepare_draft', 'fallback_players': 'quota.canonical.construct'}
                require(dep in ALLOWED_AXIOMS or dep in PLAYER_TYPES or dep == producer.get(name),
                        f'Unexpected player dependency for {name}: {dep}')
                continue
            abstract = namespace == 'QuotaProof' or name == 'dispatch'
            require(dep in ALLOWED_AXIOMS or (abstract and any(
                e == dep or e.endswith('.' + dep) for e in EXTERNAL)), f'Unexpected axiom for {name}: {dep}')


def verify_plan(args, dest, env, mutant):
    compile_proof(args, dest, env, 'ReservedLattice', ('ReservedLattice.reserved_start_layout',))
    proof = Path(__file__).with_name('ReservedStartProof.lean').read_text()
    (dest / 'ReservedStartProof.lean').write_text(proof.replace('import ReservedStart\n', 'import Quota\n'))
    compile_proof(args, dest, env, 'ReservedStartProof', (
        'ReservedLattice.reserved_start_captured_exact', 'ReservedLattice.reserved_start_captured_layout',
    ))
    proof = Path(__file__).with_name('StartPlan.lean').read_text()
    require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected proof shortcut')
    (dest / 'StartPlan.lean').write_text(proof)
    log = dest / 'StartPlan.log'
    rc, output = run([args.lean, 'StartPlan.lean'], dest, env, log)
    if mutant:
        line = proof[:proof.index('private theorem start_exact')].count('\n') + 1
        end = proof[:proof.index('private def prefixOK')].count('\n') + 1
        errors = re.findall(r'StartPlan.lean:(\d+):\d+: error:', output)
        require(rc == 1 and errors and all(line <= int(n) < end for n in errors),
                f'Expected one-fruit reservation to fail start_exact: {log}')
        return
    require(rc == 0, f'Start plan proof failed: {log}')
    audit(output, 'StartPlan', PLANS)


def verify_players(args, dest, env, mutant):
    proof = Path(__file__).with_name('PlayerProof.lean').read_text()
    require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected proof shortcut')
    (dest / 'PlayerProof.lean').write_text(proof)
    log = dest / 'players.log'
    rc, output = run([args.lean, 'PlayerProof.lean'], dest, env, log)
    if mutant:
        errors = [int(n) for n in re.findall(r'PlayerProof.lean:(\d+):\d+: error:', output)]
        def line(token):
            return proof[:proof.index(token)].count('\n') + 1
        lookup = range(line('private theorem lookup_slot'), line('private abbrev Seats'))
        roster = range(line('private theorem roster_exact'), line('def PlayersPublished'))
        require(rc == 1 and any(n in lookup for n in errors) and any(n in roster for n in errors)
                and all(n in lookup or n in roster for n in errors),
                f'Expected wrong lookup and city owner to fail independently: {log}')
        return
    require(rc == 0, f'Player publication proof failed: {log}')
    audit(output, 'QuotaProof', PLAYERS)


def verify(args, crate, dest, env, mutant=None):
    lean_env = capture(args, crate, dest, env)
    if mutant != 'players':
        verify_plan(args, dest, lean_env, mutant == 'fruit')
    proof = Path(__file__).with_name('QuotaProof.lean').read_text()
    require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected proof shortcut')
    (dest / 'QuotaProof.lean').write_text(proof)
    log = dest / 'proof.log'
    rc, output = run([args.lean, '-o', 'QuotaProof.olean', 'QuotaProof.lean'], dest, lean_env, log)
    if mutant == 'fruit':
        line = proof[:proof.index('theorem seat_sound')].count('\n') + 1
        end = proof[:proof.index('def Quotas')].count('\n') + 1
        errors = re.findall(r'QuotaProof.lean:(\d+):\d+: error:', output)
        require(rc == 1 and errors and all(line <= int(n) < end for n in errors),
                f'Expected one-fruit mutation to fail seat_sound: {log}')
        return
    require(rc == 0, f'Quota proof failed: {log}')
    audit(output, 'QuotaProof', THEOREMS)
    verify_players(args, dest, lean_env, mutant == 'players')


def main():
    args = parse_gate_args('Verify per-player starting quotas on successful public mapgen returns')
    env, versions = check_toolchain(args)
    env.setdefault('CARGO_TARGET_DIR', str(args.out / 'cargo-target'))
    crate = args.repo / 'polyfish-rs'
    verify(args, crate, args.out / 'production', env)
    print('All three public return proofs passed', flush=True)
    copy = args.out / 'one-fruit' / 'polyfish-rs'
    copy.mkdir(parents=True)
    for name in ('Cargo.toml', 'Cargo.lock'):
        shutil.copyfile(crate / name, copy / name)
    for folder in ('src', 'examples', 'tests'):
        shutil.copytree(crate / folder, copy / folder)
    source = copy / 'src/mapgen/quota.rs'
    text = source.read_text()
    old = 'Zebasi => neighbor(state, cap, first, pid, tribe),\n        Imperius | Bardur'
    require(text.count(old) == 1, 'Missing Imperius quota mutation point')
    source.write_text(text.replace(old, 'Imperius | Zebasi => neighbor(state, cap, first, pid, tribe),\n        Bardur'))
    source = copy / 'src/mapgen/quota/reserve.rs'
    text = source.read_text()
    old = 'Imperius => (Fruit, Field, 2)'
    require(text.count(old) == 1, 'Missing reservation mutation point')
    source.write_text(text.replace(old, 'Imperius => (Fruit, Field, 1)'))
    verify(args, copy, args.out / 'mutation', env, mutant='fruit')
    for path in ('src/mapgen/quota.rs', 'src/mapgen/quota/reserve.rs'):
        shutil.copyfile(crate / path, copy / path)
    for path, old, new in (
        ('src/mapgen/players.rs', 'city.owner = id;', 'city.owner = 0;'),
        ('src/states/board_tribes.rs', 'return Some(slot);', 'return None;'),
    ):
        source = copy / path
        text = source.read_text()
        require(text.count(old) == 1, f'Missing mutation point in {path}')
        source.write_text(text.replace(old, new))
    verify(args, copy, args.out / 'player-mutation', env, mutant='players')
    receipt = {'versions': versions, 'public_returns': sorted(THEOREMS), 'one_fruit': 'proof_failed',
               'players': sorted(PLAYERS), 'wrong_owner': 'proof_failed', 'missing_player': 'proof_failed',
               'start_plan': sorted(PLANS), 'one_fruit_reservation': 'proof_failed',
               'capture_sha256': hashlib.sha256((args.out / 'production/Quota.llbc').read_bytes()).hexdigest()}
    (args.out / 'quota.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Player lookup and city owner mutations rejected by lookup_slot and roster_exact')
    print('Imperius one-fruit mutations rejected by start_exact and seat_sound')


if __name__ == '__main__':
    main()
