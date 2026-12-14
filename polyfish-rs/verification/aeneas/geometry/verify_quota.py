#!/usr/bin/env python3
"""Total V2 generation, start reservation and partial correctness of public map generation."""
import hashlib
import json
import re
import shutil
from pathlib import Path

from verify_completion import record_completion
from verify_starting_unit import storage_bits
from verify_village_placement import compile_proof
from verify import ALLOWED_AXIOMS, UNIVERSAL_THEOREMS, check_toolchain, compile_model, parse_gate_args, require, run


ROOTS = ('generate', 'generate_for_simulator', 'generate_with_profile')
CHECKS = ('generate', 'draft', 'fallback', 'select', 'valid', 'player', 'all_seats', 'seat_ok', 'locate', 'neighbor', 'matches_site', 'compatible')
OPAQUE = (
    'crate::mapgen::quota::prepare_draft', 'crate::mapgen::quota::canonical::construct',
    'serde_json::value::Value', 'crate::states::MemUnit',
    'crate::states::PredictionState', 'crate::settlement::MapBelief',
    'crate::settlement::observation::SettlementMemory', 'crate::states::EndOfTurnAction',
)
# Uninterpreted data and functions only. No laws about their values or success.
EXTERNAL = set("""
Shared0T.Insts.CoreFmtDisplay.fmt Str.Insts.CoreFmtDisplay.fmt I32.Insts.CoreHashHash.hash
std.collections.hash.set.HashSet
std.hash.random.RandomState std.hash.random.DefaultHasher
std.hash.random.DefaultHasher.Insts.CoreHashHasher.finish
std.hash.random.DefaultHasher.Insts.CoreHashHasher.write
std.hash.random.RandomState.Insts.CoreHashBuildHasherDefaultHasher.build_hasher
alloc.collections.btree.set.BTreeSet alloc.rcs.arc.Arc equivalent.Equivalent.Blanket.equivalent
indexmap.map.IndexMap indexmap.map.IndexMap.get indexmap.map.IndexMap.get_mut serde_json.value.Value
states.EndOfTurnAction states.PredictionState states.MemUnit
settlement.observation.SettlementMemory settlement.MapBelief
mapgen.quota.prepare_draft mapgen.quota.canonical.construct
""".split())
FINISH = {'finish_players', 'draft_players', 'fallback_players', 'no_extra_capitals'}
LAYOUT = {'new_exact', 'push_exact', 'structure_read', 'resource_read'}
SEATS = {'seat_total', 'seats_total', 'prepare_total'}
BOARD = {'distinct', 'assemble_total', 'from_cells'}
READBACK = {'fallback_quotas'}
VALIDATOR = {'validation_exact', 'generate_from_preparation'}
PREPARED = {'generate_prepared', 'simulator_prepared', 'profile_prepared'}
# The generated getters mention the sparse branch, but the proof selects indexed tiles.
TILE_DEPS = set("""
I32.Insts.CoreHashHash.hash equivalent.Equivalent.Blanket.equivalent
indexmap.map.IndexMap.get indexmap.map.IndexMap.get_mut std.hash.random.DefaultHasher
std.hash.random.DefaultHasher.Insts.CoreHashHasher.finish
std.hash.random.DefaultHasher.Insts.CoreHashHasher.write
std.hash.random.RandomState.Insts.CoreHashBuildHasherDefaultHasher.build_hasher
""".split())
PLAYER_TYPES = set("""
settlement.MapBelief EndOfTurnAction MemUnit PredictionState
indexmap.map.IndexMap serde_json.value.Value settlement.observation.SettlementMemory
alloc.rcs.arc.Arc std.hash.random.RandomState alloc.collections.btree.set.BTreeSet
std.collections.hash.set.HashSet
""".split())
PLANS = {'build_total', 'available', 'duel_mirror', 'dispatch'}
THEOREMS = {'generate_returns_quotas', 'simulator_returns_quotas', 'profile_returns_quotas'}
V2 = {
    'V2Frame': {'frame_total', 'site_total', 'axes_return'},
    'V2Home': {'make_home'},
    'V2Core': {'slot_total', 'reserved_total', 'read_total', 'draw_total',
               'at_total', 'index_lt', 'succ_key'},
    'V2Paths': {'continents_separated', 'continent_terrain_of_readback'},
    'V2Bank': {'coords_total', 'bank_total', 'output_total'},
    'V2Layout': {'paint_total'},
    'V2Starts': set(),
    'V2Seats': {'build_seats'},
    'V2Plan': {'choose_total'},
    'V2Surface': {'surface_total', 'seeded_total'},
    'V2Terrain': {'biomes_total', 'villages_total', 'ruins_total'},
    'V2Distribution': {'resources_total', 'balance_total'},
    'V2Valid': {'reservation', 'layout_valid'},
    'V2Generation': {'finish_total', 'generate_total'},
    'V2Contract': {'returned_starts', 'no_players'},
}
V2_BOARD = V2['V2Generation'] | V2['V2Contract'] | V2['V2Paths']


def capture(args, crate, dest, env, *, v2):
    dest.mkdir()
    raw = dest / 'Production.llbc'
    llbc = dest / 'Quota.llbc'
    roots = [word for name in ROOTS for word in ('--start-from', f'crate::mapgen::{name}')]
    if v2:
        roots.extend(['--start-from', 'crate::mapgen::v2::generate',
                      '--start-from', 'crate::states::TileState::is_water_terrain'])
    roots.extend(['--start-from', 'crate::states::board_tiles::indexed::empty',
                  '--start-from', 'crate::states::board_tiles::indexed::insert'])
    for target in ('mapgen::board::prepare', 'mapgen::board::Layout::new', 'mapgen::board::Layout::push',
                   'states::board_structures::BoardStructures::get'):
        roots.extend(['--start-from', 'crate::' + target])
    opaque = [word for name in OPAQUE for word in ('--opaque', name)]
    options = ['--lib', '--locked', '--release'] + (['--offline'] if args.offline else [])
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *roots, *opaque, '--dest-file', raw, '--', *options], crate, env, dest / 'charon.log')
    require(rc == 0 and raw.exists(), f'Rust capture failed in {dest}')
    data = json.loads(raw.read_bytes())
    model = data['translated']
    target = model['target_information'][0]
    require(not data['has_errors'] and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish'
            and target['key'] in {'x86_64-unknown-linux-gnu', 'aarch64-apple-darwin'}
            and target['value']['target_pointer_size'] == 8
            and not any(model['runtime_checks'].values()), 'Expected a complete 64-bit release capture')
    files = {f['id']: f for f in model['files'] if f and 'Local' in f['name']}
    v2_sources = [
        ('mapgen::v2', ('generate', 'choose', 'direct', 'read', 'finish'), 'src/mapgen/v2/mod.rs'),
        ('mapgen::v2::geography', ('bank', 'output', 'surface'), 'src/mapgen/v2/geography.rs'),
        ('mapgen::v2::water_shapes', ('land', 'settlement'), 'src/mapgen/v2/water_shapes.rs'),
        ('mapgen::v2::terrain', ('biomes', 'villages', 'ruins'), 'src/mapgen/v2/terrain.rs'),
        ('mapgen::v2::distribution', ('resources', 'balance', 'inject', 'trim'), 'src/mapgen/v2/distribution.rs'),
        ('states', ('is_water_terrain', 'is_flooded', 'is_algae', 'has_effect'), 'src/states.rs'),
        ('dotnet_rng', ('new', 'internal_sample'), 'src/dotnet_rng.rs'),
    ] if v2 else []
    for module, names, path in [*v2_sources,
                                ('mapgen', (*ROOTS, 'tribe_to_climate', 'validate_player_count'), 'src/mapgen.rs'),
                                ('mapgen::board', ('prepare', 'seat', 'seats', 'push', 'new'), 'src/mapgen/board.rs'),
                                ('states::board_structures', ('get', 'from_rows'), 'src/states/board_structures.rs'),
                                ('states::board_resources', ('get', 'from_rows'), 'src/states/board_resources.rs'),
                                ('states::board_tiles', ('get', 'from_rows'), 'src/states/board_tiles.rs'),
                                ('mapgen::quota', CHECKS, 'src/mapgen/quota.rs'),
                                ('mapgen::players', ('roster', 'publish', 'claim_territory', 'finish'), 'src/mapgen/players.rs'),
                                ('states::board_tribes', ('get', 'position', 'with_capacity', 'push_seat', 'len'),
                                 'src/states/board_tribes.rs'),
                                ('mapgen::quota::reserve', ('sites', 'for_sites', 'start', 'build'), 'src/mapgen/quota/reserve.rs'),
                                ('mapgen::capital_resources', ('reserved_start',), 'src/mapgen/capital_resources.rs'),
                                ('functions', ('get_chebyshev_distance', 'get_square_indices'), 'src/functions.rs')]:
        for name in names:
            full = [{'Ident': [s, 0]} for s in ('polyfish', *module.split('::'), name)]
            def matches(parts):
                if len(parts) == len(full) + 1:
                    return ('Ty' in parts[-2].get('Impl', {})
                            and parts[:-2] + parts[-1:] == full)
                return parts == full
            functions = [f for f in model['fun_decls'] if f and matches(f['item_meta']['name'])]
            require(len(functions) == 1 and 'Structured' in (functions[0]['body'] or {}),
                    f'Expected production body for {module}::{name}')
            src = files[functions[0]['item_meta']['span']['Untagged']['data']['file_id']]
            require((crate / src['name']['Local']).resolve() == crate / path
                    and src['contents'] == (crate / path).read_text(), f'Wrong source for {name}')
    require(storage_bits(data, crate) == 0x41200000, 'Expected 10 health in production')
    llbc.write_text(json.dumps(data, separators=(',', ':')))
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, dest / 'aeneas.log')
    require(rc == 0, f'Translation failed in {dest}')
    path = dest / 'Quota.lean'
    code = path.read_text()
    external = set(re.findall(r'^\s*axiom\s+([\w.]+)', code, re.M))
    require(external <= EXTERNAL and not re.search(r'^\s*opaque\s|\b(sorry|admit)\b', code, re.M),
            f'Unexpected generated assumptions: {external - EXTERNAL}')
    # The pinned Lean attribute accepts naturals only. These writes use named variants,
    # never a numeric TechnologyType cast. Omitting its instance makes a new cast fail to compile.
    code, removed = re.subn(
        r'@\[discriminant i8 \[-1,[0-9,]+\]\]\n(?=inductive types.TechnologyType where)', '', code)
    require(removed == 1, 'Unexpected TechnologyType encoding')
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
            if namespace in {'BoardConstruction', 'BoardSeats', 'LayoutWrites', 'StartingUnit', 'V2'}:
                allowed = ALLOWED_AXIOMS
                if namespace == 'V2' and name in {'paint_total', 'reservation', 'layout_valid'}:
                    allowed = allowed | {'alloc.collections.btree.set.BTreeSet'}
                if namespace not in {'StartingUnit', 'V2'} or name in V2_BOARD:
                    allowed = allowed | PLAYER_TYPES
                if name in {'resource_read', 'structure_read'}:
                    allowed = allowed | (TILE_DEPS - {'indexmap.map.IndexMap.get_mut'})
                if name in {'assemble_total', 'from_cells'} | V2_BOARD:
                    allowed = allowed | TILE_DEPS
                require(dep in allowed, f'Unexpected construction dependency for {name}: {dep}')
                continue
            if name in FINISH | READBACK | VALIDATOR | PREPARED | {'publish_players', 'claimed', 'locate_complete'}:
                allowed = ALLOWED_AXIOMS | PLAYER_TYPES
                if name != 'publish_players':
                    allowed |= TILE_DEPS
                if name == 'draft_players':
                    allowed.add('quota.prepare_draft')
                if name in {'fallback_players', 'fallback_quotas'}:
                    allowed.add('quota.canonical.construct')
                if name in PREPARED:
                    allowed.update({'Shared0T.Insts.CoreFmtDisplay.fmt', 'Str.Insts.CoreFmtDisplay.fmt',
                                    'quota.prepare_draft', 'quota.canonical.construct'})
                if name == 'generate_from_preparation':
                    allowed.update({'prepare_draft', 'canonical.construct'})
                require(dep in allowed, f'Unexpected player dependency for {name}: {dep}')
                continue
            abstract = namespace == 'QuotaProof' or name == 'dispatch'
            require(dep in ALLOWED_AXIOMS or (abstract and any(
                e == dep or e.endswith('.' + dep) for e in EXTERNAL)), f'Unexpected axiom for {name}: {dep}')


def quota_mismatch(output, module, line, end):
    if output.count('error:') != 1:
        return False
    match = re.search(rf'^{module}\.lean:(\d+):\d+: error: Application type mismatch: The argument\s+rfl\b',
                      output, re.M)
    if not match or not line <= int(match[1]) < end:
        return False
    expected = output[match.end():].partition('but is expected to have type')[2]
    goal, sep, application = expected.partition('in the application')
    if not sep:
        return False
    if module == 'StartPlan':
        return ('resource := ResourceType.Fruit' in goal and 'count := 1#i32' in goal
                and goal.strip().endswith('quota TribeType.Imperius'))
    return (module == 'QuotaProof' and goal.strip() == 'TribeType.Imperius = TribeType.Zebasi'
            and application.strip().startswith('ne rfl'))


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
    rc, output = run([args.lean, '-o', 'StartPlan.olean', 'StartPlan.lean'], dest, env, log)
    if mutant:
        line = proof[:proof.index('private theorem start_exact')].count('\n') + 1
        end = proof[:proof.index('private def prefixOK')].count('\n') + 1
        require(rc == 1 and quota_mismatch(output, 'StartPlan', line, end),
                f'Expected one-fruit reservation to fail start_exact: {log}')
        return
    require(rc == 0, f'Start plan proof failed: {log}')
    audit(output, 'StartPlan', PLANS)


def verify_players(args, dest, env, mutant):
    proof = Path(__file__).with_name('PlayerProof.lean').read_text()
    require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected proof shortcut')
    (dest / 'PlayerProof.lean').write_text(proof)
    log = dest / 'players.log'
    rc, output = run([args.lean, '-o', 'PlayerProof.olean', 'PlayerProof.lean'], dest, env, log)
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
    audit(output, 'QuotaProof', {'publish_players'})


def verify_finish(args, dest, env, mutant):
    tiles = ('empty_exact', 'get_exact', 'key_at_slot', 'get_mut_exact', 'get_mut_miss',
             'append_exact', 'replace_exact')
    for module, old, expected in (
        ('BoardTilesDenseProof', 'BoardTilesDense', [f'BoardTilesDenseProof.{t}' for t in tiles]),
        ('GeometryUniversal', 'Geometry', UNIVERSAL_THEOREMS),
    ):
        proof = Path(__file__).with_name(module + '.lean').read_text()
        require(proof.startswith(f'import {old}\n'), f'Unexpected import in {module}')
        (dest / (module + '.lean')).write_text(proof.replace(f'import {old}\n', 'import Quota\n', 1))
        compile_proof(args, dest, env, module, expected)
    for module, namespace, theorems in (
        ('TerritoryProof', 'TerritoryProof', {'claimed'}),
        ('SearchProof', 'QuotaProof', {'locate_complete'}),
        ('FinishProof', 'QuotaProof', FINISH),
        ('ReservedBoard', 'QuotaProof', READBACK),
        ('ValidatorProof', 'QuotaProof', VALIDATOR),
        ('PublicQuota', 'QuotaProof', PREPARED),
        ('StartingUnit', 'StartingUnit', {'starts_total'}),
        ('LayoutWrites', 'LayoutWrites', LAYOUT),
        ('BoardSeats', 'BoardSeats', SEATS),
        ('BoardConstruction', 'BoardConstruction', BOARD),
    ):
        if mutant == 'layout' and module != 'LayoutWrites':
            continue
        proof = Path(__file__).with_name(module + '.lean').read_text()
        require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected proof shortcut')
        if module == 'StartingUnit':
            proof = proof.replace('import HealthBits\n', 'import Quota\n', 1)
        (dest / (module + '.lean')).write_text(proof)
        log = dest / (module + '.log')
        rc, output = run([args.lean, '-o', module + '.olean', module + '.lean'], dest, env, log)
        if mutant == 'layout' and module == 'LayoutWrites':
            errors = [int(n) for n in re.findall(r'LayoutWrites.lean:(\d+):\d+: error:', output)]
            start = proof[:proof.index('theorem push_exact')].count('\n') + 1
            end = proof[:proof.index('#print axioms new_exact')].count('\n') + 1
            require(rc == 1 and errors and all(start <= n < end for n in errors),
                    f'Expected dropped resource to fail push_exact: {log}')
            return
        if mutant == 'search' and module == 'SearchProof':
            errors = [int(n) for n in re.findall(r'SearchProof.lean:(\d+):\d+: error:', output)]
            start = proof[:proof.index('theorem locate_complete')].count('\n') + 1
            end = proof[:proof.index('#print axioms locate_complete')].count('\n') + 1
            require(rc == 1 and errors and all(start <= n < end for n in errors),
                    f'Expected duplicate sites to fail locate_complete: {log}')
            return
        if mutant == 'players':
            errors = [int(n) for n in re.findall(r'TerritoryProof.lean:(\d+):\d+: error:', output)]
            start = proof[:proof.index('theorem claim_step')].count('\n') + 1
            end = proof[:proof.index('def At')].count('\n') + 1
            require(rc == 1 and errors and all(start <= n < end for n in errors),
                    f'Expected the wrong tile owner to fail claim_step: {log}')
            return
        require(rc == 0, f'{module} failed: {log}')
        audit(output, namespace, theorems)


def verify_v2(args, dest, env, mutant):
    duplicate = mutant == 'search'
    # Recompile the RNG proofs over the generator's own release translation.
    root = Path(__file__).parent
    for module, names in (
        ('RngState', ()),
        ('RngSampleProof', ('internal_sample_bounds',)),
        ('RngConstructorProof', ('new_valid', 'seed_zero_inputs', 'guarded_negation')),
    ):
        if duplicate:
            continue
        file = module + '.lean'
        proof = (root.parent / 'rng' / file).read_text()
        require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected RNG shortcut')
        if module == 'RngState':
            require(proof.startswith('import Rng\n'), 'Unexpected RNG state import')
            proof = proof.replace('import Rng\n', 'import Quota\n', 1)
        (dest / file).write_text(proof)
        compile_proof(args, dest, env, module, [f'PolyfishRandom.{t}' for t in names])
    if duplicate:
        compile_proof(args, dest, env, 'ReservedLattice', ('ReservedLattice.reserved_start_layout',))
    for module, names in V2.items():
        file = module + '.lean'
        proof = (root / file).read_text()
        require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected V2 shortcut')
        (dest / file).write_text(proof)
        log = dest / (module + '.log')
        rc, output = run([args.lean, '-o', module + '.olean', file], dest, env, log)
        if duplicate and module == 'V2Home':
            errors = [int(n) for n in re.findall(r'V2Home.lean:(\d+):\d+: error:', output)]
            start = proof[:proof.index('theorem make_home')].count('\n') + 1
            end = proof[:proof.index('end V2')].count('\n') + 1
            require(rc == 1 and errors and all(start <= n < end for n in errors)
                    and ('type mismatch' in output.lower() or 'unsolved goals' in output),
                    f'Expected duplicate starting sites to fail make_home: {log}')
            return
        if mutant == 'channel' and module == 'V2Bank':
            errors = [int(n) for n in re.findall(r'V2Bank.lean:(\d+):\d+: error:', output)]
            start = proof[:proof.index('theorem output_total')].count('\n') + 1
            end = proof[:proof.index('end V2')].count('\n') + 1
            require(rc == 1 and errors and all(start <= n < end for n in errors),
                    f'Expected a late land bridge to fail output_total: {log}')
            return
        require(rc == 0, f'{module} failed: {log}')
        audit(output, 'V2', names)
    require(mutant is None, 'V2 mutation escaped detection')


def verify(args, crate, dest, env, mutant=None):
    v2 = mutant in (None, 'search', 'channel')
    lean_env = capture(args, crate, dest, env, v2=v2)
    if mutant == 'layout':
        return verify_finish(args, dest, lean_env, mutant)
    if mutant not in ('players', 'search'):
        verify_plan(args, dest, lean_env, mutant == 'fruit')
    proof = Path(__file__).with_name('QuotaProof.lean').read_text()
    require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected proof shortcut')
    (dest / 'QuotaProof.lean').write_text(proof)
    log = dest / 'proof.log'
    rc, output = run([args.lean, '-o', 'QuotaProof.olean', 'QuotaProof.lean'], dest, lean_env, log)
    if mutant == 'fruit':
        line = proof[:proof.index('theorem seat_sound')].count('\n') + 1
        end = proof[:proof.index('def Quotas')].count('\n') + 1
        require(rc == 1 and quota_mismatch(output, 'QuotaProof', line, end),
                f'Expected one-fruit mutation to fail seat_sound: {log}')
        return
    require(rc == 0, f'Quota proof failed: {log}')
    audit(output, 'QuotaProof', THEOREMS)
    if mutant != 'search':
        verify_players(args, dest, lean_env, mutant == 'players')
    verify_finish(args, dest, lean_env, mutant)
    if v2:
        verify_v2(args, dest, lean_env, mutant)


def main():
    args = parse_gate_args('Verify per-player starting quotas on successful public mapgen returns')
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    env, versions = check_toolchain(args)
    env.setdefault('CARGO_TARGET_DIR', str(args.out / 'cargo-target'))
    crate = args.repo / 'polyfish-rs'
    verify(args, crate, args.out / 'production', env)
    print('All three public return proofs passed', flush=True)
    print('Internal V2 maps proved total with owned starting quotas and balanced Continents', flush=True)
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
    source = copy / 'src/mapgen/quota.rs'
    text = source.read_text()
    require(text.count('return (first, index);') == 1, 'Missing search mutation point')
    source.write_text(text.replace('return (first, index);', 'return (first, first);'))
    # Two independent proofs on one capture. Plan.choose never calls the V1 quota search.
    v2 = copy / 'src/mapgen/v2/mod.rs'
    old = 'start.second = mid + gap;'
    require(v2.read_text().count(old) == 1, 'Missing V2 quota mutation point')
    v2.write_text(v2.read_text().replace(old, 'start.second = mid - gap;'))
    verify(args, copy, args.out / 'search-mutation', env, mutant='search')
    shutil.copyfile(crate / 'src/mapgen/v2/mod.rs', v2)
    shutil.copyfile(crate / 'src/mapgen/quota.rs', source)
    geo = copy / 'src/mapgen/v2/geography.rs'
    old = 'plot.ground = bank(self.width, pos, plot.ground);'
    require(geo.read_text().count(old) == 1, 'Missing channel mutation point')
    geo.write_text(geo.read_text().replace(old, old + '\n            if pos.x == 5 { plot.ground = TerrainType::Field; }'))
    verify(args, copy, args.out / 'channel-mutation', env, mutant='channel')
    shutil.copyfile(crate / 'src/mapgen/v2/geography.rs', geo)
    board = copy / 'src/mapgen/board.rs'
    old = 'self.resources.push(Some(Some(item)));'
    require(board.read_text().count(old) == 1, 'Missing resource write mutation point')
    board.write_text(board.read_text().replace(old, 'self.resources.push(None);'))
    verify(args, copy, args.out / 'layout-mutation', env, mutant='layout')
    shutil.copyfile(crate / 'src/mapgen/board.rs', board)
    for path, old, new in (
        ('src/mapgen/players.rs', 'city.owner = id;', 'city.owner = 0;'),
        ('src/mapgen/players.rs', 'tile.owner = pid;', 'tile.owner = 0;'),
        ('src/states/board_tribes.rs', 'return Some(slot);', 'return None;'),
    ):
        source = copy / path
        text = source.read_text()
        require(text.count(old) == 1, f'Missing mutation point in {path}')
        source.write_text(text.replace(old, new))
    verify(args, copy, args.out / 'player-mutation', env, mutant='players')
    receipt = {'versions': versions, 'public_returns': sorted(THEOREMS), 'one_fruit': 'proof_failed',
               'players': sorted({'publish_players'} | FINISH), 'territory': ['claimed'],
               'search': ['locate_complete'], 'duplicate_site': 'proof_failed',
               'v2': sorted(set.union(*V2.values())), 'land_bridge': 'proof_failed',
               'duplicate_reservation': 'proof_failed',
               'reserved_board': sorted(READBACK), 'validation': sorted(VALIDATOR),
               'public_from_preparation': sorted(PREPARED),
               'layout': sorted(LAYOUT), 'seats': sorted(SEATS), 'board': sorted(BOARD),
               'dropped_resource': 'proof_failed',
               'raw_sha256': hashlib.sha256((args.out / 'production/Production.llbc').read_bytes()).hexdigest(),
               'wrong_tile_owner': 'proof_failed',
               'wrong_owner': 'proof_failed', 'missing_player': 'proof_failed',
               'start_plan': sorted(PLANS), 'one_fruit_reservation': 'proof_failed',
               'capture_sha256': hashlib.sha256((args.out / 'production/Quota.llbc').read_bytes()).hexdigest()}
    (args.out / 'quota.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Valid layout construction passed and a missing resource write failed push_exact')
    print('Duplicate site rejected by locate_complete')
    print('Late land bridge rejected by output_total')
    print('Duplicate V2 starting resource rejected by make_home')
    print('Player lookup, city owner and tile owner rejected by lookup_slot, roster_exact and claim_step')
    print('Imperius one-fruit mutations rejected by start_exact and seat_sound')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
