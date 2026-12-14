#!/usr/bin/env python3
"""Total public map generation with owned starting resources and balanced Continents."""
import hashlib
import json
import re
import shutil
from pathlib import Path

from verify_completion import record_completion
from verify_starting_unit import storage_bits
from verify import ALLOWED_AXIOMS, UNIVERSAL_THEOREMS, check_toolchain, compile_model, compile_proof, parse_gate_args, require, run


ROOTS = ('generate', 'generate_for_simulator', 'generate_with_profile')
OPAQUE = (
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
""".split())
FINISH = {'finish_players', 'no_extra_capitals'}
LAYOUT = {'new_exact', 'push_exact', 'structure_read', 'resource_read'}
SEATS = {'seat_total', 'seats_total', 'prepare_total'}
BOARD = {'distinct', 'assemble_total', 'from_cells'}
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
    'V2Public': {'generate_verified', 'simulator_verified', 'profile_verified'},
}
V2_BOARD = V2['V2Generation'] | V2['V2Contract'] | V2['V2Paths'] | V2['V2Public']


def capture(args, crate, dest, env):
    dest.mkdir()
    raw = dest / 'Production.llbc'
    llbc = dest / 'Quota.llbc'
    roots = [word for name in ROOTS for word in ('--start-from', f'crate::mapgen::{name}')]
    roots.extend(['--start-from', 'crate::states::TileState::is_water_terrain'])
    roots.extend(['--start-from', 'crate::states::board_tiles::indexed::empty',
                  '--start-from', 'crate::states::board_tiles::indexed::insert'])
    for target in ('mapgen::board::prepare', 'mapgen::board::Layout::new', 'mapgen::board::Layout::push',
                   'states::board_structures::BoardStructures::get', 'states::board_tiles::BoardTiles::get',
                   'states::board_tribes::BoardTribes::get', 'states::board_resources::BoardResources::get'):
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
    ]
    for module, names, path in [*v2_sources,
                                ('mapgen', (*ROOTS, 'accepted', 'tribe_to_climate', 'validate_player_count'), 'src/mapgen.rs'),
                                ('mapgen::board', ('prepare', 'seat', 'seats', 'push', 'new'), 'src/mapgen/board.rs'),
                                ('states::board_structures', ('get', 'from_rows'), 'src/states/board_structures.rs'),
                                ('states::board_resources', ('get', 'from_rows'), 'src/states/board_resources.rs'),
                                ('states::board_tiles', ('get', 'from_rows'), 'src/states/board_tiles.rs'),
                                ('mapgen::players', ('roster', 'publish', 'claim_territory', 'finish'), 'src/mapgen/players.rs'),
                                ('states::board_tribes', ('get', 'position', 'with_capacity', 'push_seat', 'len'),
                                 'src/states/board_tribes.rs'),
                                ('mapgen::quota::reserve', ('for_sites',), 'src/mapgen/quota/reserve.rs'),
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
                if name in V2['V2Public']:
                    allowed = allowed | {'Shared0T.Insts.CoreFmtDisplay.fmt', 'Str.Insts.CoreFmtDisplay.fmt'}
                require(dep in allowed, f'Unexpected construction dependency for {name}: {dep}')
                continue
            allowed = ALLOWED_AXIOMS | PLAYER_TYPES
            if name in FINISH or name == 'claimed':
                allowed = allowed | TILE_DEPS
            require(dep in allowed, f'Unexpected player dependency for {name}: {dep}')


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
        ('FinishProof', 'QuotaProof', FINISH),
        ('PublicQuota', 'QuotaProof', set()),
        ('StartingUnit', 'StartingUnit', {'starts_total'}),
        ('LayoutWrites', 'LayoutWrites', LAYOUT),
        ('BoardSeats', 'BoardSeats', SEATS),
        ('BoardConstruction', 'BoardConstruction', BOARD),
    ):
        if mutant in ('duplicate', 'fruit'):
            return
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
    bad_start = mutant in ('duplicate', 'fruit')
    # Recompile the RNG proofs over the generator's own release translation.
    root = Path(__file__).parent
    for module, names in (
        ('RngState', ()),
        ('RngSampleProof', ('internal_sample_bounds',)),
        ('RngConstructorProof', ('new_valid', 'seed_zero_inputs', 'guarded_negation')),
    ):
        if bad_start:
            continue
        file = module + '.lean'
        proof = (root.parent / 'rng' / file).read_text()
        require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected RNG shortcut')
        if module == 'RngState':
            require(proof.startswith('import Rng\n'), 'Unexpected RNG state import')
            proof = proof.replace('import Rng\n', 'import Quota\n', 1)
        (dest / file).write_text(proof)
        compile_proof(args, dest, env, module, [f'PolyfishRandom.{t}' for t in names])
    compile_proof(args, dest, env, 'ReservedLattice', ('ReservedLattice.reserved_start_layout',))
    for module, names in V2.items():
        file = module + '.lean'
        proof = (root / file).read_text()
        require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected V2 shortcut')
        (dest / file).write_text(proof)
        log = dest / (module + '.log')
        rc, output = run([args.lean, '-o', module + '.olean', file], dest, env, log)
        if bad_start and module == 'V2Home':
            errors = [int(n) for n in re.findall(r'V2Home.lean:(\d+):\d+: error:', output)]
            token, limit = (('theorem sites_exact', 'private theorem inside') if mutant == 'fruit'
                            else ('theorem make_home', 'end V2'))
            start = proof[:proof.index(token)].count('\n') + 1
            end = proof[:proof.index(limit)].count('\n') + 1
            require(rc == 1 and errors and all(start <= n < end for n in errors)
                    and ('type mismatch' in output.lower() or 'unsolved goals' in output),
                    f'Expected {mutant} mutation to fail {token}: {log}')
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
    lean_env = capture(args, crate, dest, env)
    if mutant == 'layout':
        return verify_finish(args, dest, lean_env, mutant)
    proof = Path(__file__).with_name('QuotaProof.lean').read_text()
    require(not re.search(r'\b(axiom|sorry|admit|native_decide|unsafe)\b', proof), 'Unexpected proof shortcut')
    (dest / 'QuotaProof.lean').write_text(proof)
    compile_proof(args, dest, lean_env, 'QuotaProof', ())
    if mutant not in ('duplicate', 'fruit'):
        verify_players(args, dest, lean_env, mutant == 'players')
    verify_finish(args, dest, lean_env, mutant)
    if mutant != 'players':
        verify_v2(args, dest, lean_env, mutant)


def main():
    args = parse_gate_args('Verify total public terrain generation and starting quotas')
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
    source = copy / 'src/mapgen/quota/reserve.rs'
    text = source.read_text()
    old = 'Imperius => (Fruit, Field, 2)'
    require(text.count(old) == 1, 'Missing reservation mutation point')
    source.write_text(text.replace(old, 'Imperius => (Fruit, Field, 1)'))
    verify(args, copy, args.out / 'mutation', env, mutant='fruit')
    shutil.copyfile(crate / 'src/mapgen/quota/reserve.rs', source)
    v2 = copy / 'src/mapgen/v2/mod.rs'
    old = 'start.second = mid + gap;'
    require(v2.read_text().count(old) == 1, 'Missing V2 quota mutation point')
    v2.write_text(v2.read_text().replace(old, 'start.second = mid - gap;'))
    verify(args, copy, args.out / 'search-mutation', env, mutant='duplicate')
    shutil.copyfile(crate / 'src/mapgen/v2/mod.rs', v2)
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
    receipt = {'versions': versions, 'public_returns': sorted(V2['V2Public']), 'one_fruit': 'proof_failed',
               'players': sorted({'publish_players'} | FINISH), 'territory': ['claimed'],
               'v2': sorted(set.union(*V2.values())), 'land_bridge': 'proof_failed',
               'duplicate_reservation': 'proof_failed',
               'layout': sorted(LAYOUT), 'seats': sorted(SEATS), 'board': sorted(BOARD),
               'dropped_resource': 'proof_failed',
               'raw_sha256': hashlib.sha256((args.out / 'production/Production.llbc').read_bytes()).hexdigest(),
               'wrong_tile_owner': 'proof_failed',
               'wrong_owner': 'proof_failed', 'missing_player': 'proof_failed',
               'capture_sha256': hashlib.sha256((args.out / 'production/Quota.llbc').read_bytes()).hexdigest()}
    (args.out / 'quota.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Valid layout construction passed and a missing resource write failed push_exact')
    print('Late land bridge rejected by output_total')
    print('Duplicate V2 starting resource rejected by make_home')
    print('Player lookup, city owner and tile owner rejected by lookup_slot, roster_exact and claim_step')
    print('Imperius one-fruit mutation rejected by sites_exact')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
