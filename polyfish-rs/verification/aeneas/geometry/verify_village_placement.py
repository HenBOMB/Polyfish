#!/usr/bin/env python3
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from development_capture import DEVELOPMENT_TARGET, audit_native_development_capture, check_native_capture_environment
from verify import SOURCE as SQUARE_SOURCE, TARGET as SQUARE_TARGET
from verify import UNIVERSAL_THEOREMS, capture, check_axioms, check_proof, check_toolchain, compile_model, mutate, require, run
from verify_completion import MARKER, completion_record, record_completion


PROOFS = Path(__file__).parent
RANGE_PIPELINE = PROOFS.parent / 'range_sampling'
sys.path.insert(0, str(RANGE_PIPELINE))
from audit_range_llbc import audit_capture, named, tag
from map_range_slice import main as render_range

SOURCE = Path('polyfish-rs/src/mapgen/village_writes.rs')
CORNERS = SOURCE.with_name('lighthouses.rs')
LATE_FEATURES = SOURCE.with_name('late_features.rs')
POST_SETTLEMENT = SOURCE.with_name('post_settlement.rs')
RUINS = SOURCE.with_name('ruins.rs')
COLLECTOR = SOURCE.with_name('village_placement.rs')
ELIGIBILITY = Path('polyfish-rs/src/mapgen/village_eligibility.rs')
GENERATOR = Path('polyfish-rs/src/mapgen.rs')
RESOURCES = SOURCE.with_name('resources.rs')
FAIRNESS = SOURCE.with_name('fairness.rs')
STARTING_RESOURCES = SOURCE.with_name('starting_resources.rs')
TRIM_RESOURCES = SOURCE.with_name('trim_resources.rs')
STARFISH = SOURCE.with_name('starfish.rs')
RNG_SOURCE = Path('polyfish-rs/src/dotnet_rng.rs')
DEPENDENCIES = (
    Path('polyfish-rs/src/types.rs'),
    SQUARE_SOURCE,
    SOURCE.with_name('placement.rs'),
    SOURCE.with_name('village_candidates.rs'),
    SOURCE.parent / 'placement/village_spacing.rs',
)
TARGET = 'crate::mapgen::village_writes::place_post_terrain'
CORNER_TARGET = 'crate::mapgen::lighthouses::corners'
LIGHTHOUSE_WRITE_TARGET = 'crate::mapgen::lighthouses::place'
LATE_FEATURE_TARGET = 'crate::mapgen::late_features::place'
RUIN_TARGET = 'crate::mapgen::ruins::place'
PRIMARY_RESOURCE_TARGET = 'crate::mapgen::primary_resource'
RESOURCE_VISIT_TARGET = 'crate::mapgen::resources::visit_unoccupied'
SETTLEMENT_RESOURCE_TARGET = 'crate::mapgen::resources::visit_settlement'
FAIRNESS_TARGET = 'crate::mapgen::fairness::inject'
STARTING_RESOURCE_TARGET = 'crate::mapgen::starting_resources::place_drylands_from_square'
TRIM_RESOURCE_TARGET = 'crate::mapgen::trim_resources::trim_primary'
STARFISH_TARGET = 'crate::mapgen::starfish::place'
MODEL = 'VillagePruning'
CAPTURE_SOURCES = (
    CORNERS, LATE_FEATURES, RUINS, GENERATOR, SQUARE_SOURCE, RESOURCES, FAIRNESS, STARTING_RESOURCES, TRIM_RESOURCES,
    STARFISH,
)
PRUNING_THEOREMS = tuple(f'PolyfishVillagePruning.{name}' for name in (
    'distance_spec', 'prune_exact', 'prune_shrinks', 'pruning_trace',
))
RULE_THEOREMS = tuple(f'VillageEligibility.{name}' for name in (
    'edge_exact', 'blocks_exact', 'clearance_exact', 'candidate_exact', 'candidate_matches_callback',
))
BOARD_THEOREMS = tuple(f'VillageEligibility.{name}' for name in (
    'collect_board_exact', 'collected_clearance', 'collected_capital_clearance',
))
COLLECT_THEOREMS = ('OuterVillage.collect_exact', 'OuterVillage.collect_bounds')
DRAW_THEOREMS = ('OuterVillage.nextIndex_valid',)
WRITE_THEOREMS = ('VillageWrites.mark_exact', 'VillageWrites.finish_exact')
PLACE_THEOREMS = ('BoardVillagePlacement.place_on_board_exact', 'BoardVillagePlacement.place_post_terrain_exact')
SEEDED_THEOREMS = ('BoardVillagePlacement.place_post_terrain_seeded',)
CORNER_THEOREMS = tuple(f'LighthouseCorners.{name}' for name in (
    'corners_exact', 'corners_exclude_village_edges', 'eligible_disjoint_from_corners',
    'placement_excludes_lighthouse_corners',
))
LIGHTHOUSE_WRITE_THEOREMS = ('LighthouseWrites.place_exact', 'LighthouseWrites.place_preserves_selected')
LATE_FEATURE_ORDER_THEOREMS = ('LateFeatures.place_exact',)
LATE_FEATURE_THEOREMS = ('LateFeatures.place_preserves_selected',)
RUIN_THEOREMS = tuple(f'RuinTarget.{name}' for name in (
    'target_excluded_exact', 'target_excluded_at_positive_status', 'try_place_preserves_excluded_tile',
    'try_place_preserves_other_tiles', 'try_place_preserves_all_positive_statuses',
    'try_place_preserves_non_tag_and_positive', 'selected_villages_reject_ruin_targets',
))
RUIN_PASS_THEOREMS = ('RuinPass.place_preserves_settled_tiles', 'RuinPass.place_preserves_non_tag_and_settled')
TILE_FIELD_THEOREMS = ('GenTileFrame.setting_tag', 'GenTileFrame.keys_and_terrain')
SEEDED_RUIN_PASS_THEOREMS = ('RuinPass.place_seeded_preserves_settled_tiles',)
PRIMARY_RESOURCE_THEOREMS = ('PrimaryResource.primary_resource_excludes_settlement_tags',)
RESOURCE_SQUARE_THEOREMS = ('CapitalResourceSquares.excludes_selected_villages',)
RESOURCE_VISIT_THEOREMS = tuple(f'ResourceVisit.{name}' for name in (
    'visit_preserves_frame', 'visit_preserves_frame_and_tags', 'tagsFrom_refl', 'tagsFrom_trans',
))
SETTLEMENT_RESOURCE_THEOREMS = tuple(f'SettlementResource.{name}' for name in (
    'visit_settlement_exact', 'visit_settlement_preserves', 'visit_settlement_preserves_and_tags',
))
EARLY_RESOURCE_THEOREMS = ('EarlyResourceCarry.phase_carry',)
FAIRNESS_THEOREMS = ('CapitalFairness.inject_preserves_outside', 'CapitalFairness.inject_preserves_non_tag')
FAIRNESS_PHASE_THEOREMS = ('CapitalFairness.preserves_selected_villages',)
FAIRNESS_RNG_THEOREMS = ('CapitalFairness.productionDraw_valid', 'CapitalFairness.inject_seeded')
STARTING_RESOURCE_ORDER_THEOREMS = ('StartingResources.remove_preserves_order',)
STARTING_RESOURCE_WRITE_THEOREMS = tuple(f'StartingResources.{name}' for name in (
    'place_preserves_keys_and_tagged', 'place_preserves_tagged',
))
STARTING_RESOURCE_SQUARE_THEOREMS = tuple(f'StartingResources.{name}' for name in (
    'collect_preserves_membership', 'square_preserves_keys_tagged_and_capital', 'square_preserves_tagged_and_capital',
))
STARTING_RESOURCE_RNG_THEOREMS = ('StartingResources.radius_one_seeded',)
TRIM_WRITE_THEOREMS = ('PrimaryTrim.clear_preserves', 'PrimaryTrim.clear_preserves_non_tag')
TRIM_SQUARE_THEOREMS = ('PrimaryTrim.collect_sound', 'PrimaryTrim.trim_preserves', 'PrimaryTrim.trim_preserves_non_tag')
TRIM_PHASE_THEOREMS = ('PrimaryTrim.trim_seeded_preserves_selected',)
STARFISH_THEOREMS = ('Starfish.try_place_preserves_tagged', 'Starfish.place_preserves_tagged')
STARFISH_RNG_THEOREMS = ('Starfish.place_seeded_preserves_tagged',)
TAIL_THEOREMS = tuple(f'AsymmetricTail.{name}' for name in (
    'late_writers_preserve_protected', 'phase_positions_are_protected', 'late_writers_preserve_selected',
))
VILLAGE_PRESERVATION_THEOREMS = ('VillagePreservation.preserves_selected',)


def render_index(raw, llbc, source, relative_to=None):
    module = json.loads(llbc.read_bytes())['translated']
    functions = module['fun_decls']
    method = named(functions, module['crate_name'], 'next_index')
    rng_range = named(functions, module['crate_name'], 'next_range')
    info = method['item_meta']['span']['Untagged']['data']
    file = next(item for item in module['files'] if item and item['id'] == info['file_id'])
    paths = {str(source)}
    if relative_to is not None:
        paths.add(str(source.relative_to(relative_to)))
    require(file['name'].get('Local') in paths and file['contents'].encode() == source.read_bytes(),
            'Captured next_index must come from the production Rust source')
    signature = method['signature']
    require(not signature['is_unsafe'] and signature['abi'] == 'Rust' and not signature['is_variadic'],
            'Expected a safe fixed-arity next_index method')
    statements = method['body']['Structured']['body']['statements']
    substantive = [item['kind'] for item in statements
                   if not (isinstance(item['kind'], dict) and tag(item['kind'])[0] in ('StorageLive', 'StorageDead'))]
    kinds = tuple(item if isinstance(item, str) else tag(item)[0] for item in substantive)
    require(kinds == ('Assign', 'Assign', 'Assign', 'Call', 'Assign', 'Return'),
            'Unexpected captured next_index control flow')
    call = substantive[3]['Call']['call']
    kind, func = tag(call['func'])
    require(kind == 'Regular' and call['safety'] == 'Inherit' and func['kind'] == {'Fun': rng_range['def_id']},
            'next_index must call the captured next_range method')
    expected = (
        r"(?:pub )?fn next_index<'_0>\(self: &'_0 mut DotNetRandom, len: usize\) -> usize\n"
        r'\{\n(?:    let [^\n]+\n)+\n'
        r'    _4 = &two-phase-mut \(\*self\)\n'
        r'    _6 = copy len\n'
        r'    _5 = cast<i32>\(move _6\)\n'
        r"    _3 = next_range<'\d+>\(move _4, const 0i32, move _5\)\n"
        r'    ↳⚡ unwind_continue\n'
        r'    _0 = cast<usize>\(move _3\)\n'
        r'    return\n\}'
    )
    require(len(re.findall(expected, raw)) == 1, 'Unsupported next_index LLBC body')
    return '''-- Checked against the captured next_index LLBC before rendering.
import CapturedFloatRange
open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng

namespace OuterVillage

def nextIndex (rng : DotNetRandom) (len : Usize) : Result (Usize × DotNetRandom) := do
  let (value, updated) ← CapturedFloatRange.nextRange rng 0#i32 (UScalar.hcast .I32 len)
  ok (IScalar.hcast .Usize value, updated)

end OuterVillage
'''


def capture_index(args, dest, env):
    dest.mkdir()
    source = args.repo / RNG_SOURCE
    llbc = dest / 'NextIndex.llbc'
    options = ['--lib', '--locked']
    if args.offline:
        options.append('--offline')
    with tempfile.TemporaryDirectory(prefix='index-capture-', dir=args.out) as temp:
        crate = Path(temp)
        shutil.copytree(RANGE_PIPELINE / 'probe', crate, dirs_exist_ok=True)
        (crate / 'src/lib.rs').write_text(f'#[path = {json.dumps(str(source), ensure_ascii=False)}]\npub mod dotnet_rng;\n')
        rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                      '--start-from', 'crate::dotnet_rng::DotNetRandom::next_index', '--dest-file', llbc,
                      '--', *options], crate, dict(env, CARGO_TARGET_DIR=str(crate / 'target')), dest / 'charon.log')
        require(rc == 0 and llbc.is_file(), f'Production next_index capture failed: {dest / "charon.log"}')
    audit_native_development_capture(llbc, crate_name='polyfish_range_spike')
    audit_capture(llbc, source)
    rc, raw = run([args.aeneas / 'charon', 'pretty-print', '--hide-storage-statements', llbc],
                  dest, log=dest / 'NextIndex.llbc.txt')
    require(rc == 0, 'Could not read the captured next_index instructions')
    float_proof = args.range / 'float-proof'
    re_rendered = io.StringIO()
    with contextlib.redirect_stdout(re_rendered):
        render_range(raw, (float_proof / 'rng.llbc.txt').read_text())
    require(re_rendered.getvalue() == (float_proof / 'CapturedFloatRange.lean').read_text(),
            'next_index range dependency differs from the checked binary64 model')
    (dest / 'NextIndexSlice.lean').write_text(render_index(raw, llbc, source))


def compile_proof(args, dest, env, module, audits):
    filename = f'{module}.lean'
    if not (dest / filename).exists():
        shutil.copyfile(PROOFS / filename, dest / filename)
    log = dest / f'{module}.log'
    rc, output = run([args.lean, '-o', f'{module}.olean', filename], dest, env, log)
    require(rc == 0, f'Lean theorem failed: {log}')
    check_axioms(output, audits)


def audit_development_capture(repo, llbc):
    model = audit_native_development_capture(llbc)
    crate = repo / 'polyfish-rs'
    files = model.get('files')
    require(isinstance(files, list), f'Expected captured source records: {llbc}')
    captured_sources = {}
    for item in files:
        if item and (local := item['name'].get('Local')) is not None:
            path = (crate / local).resolve()
            captured_sources.setdefault(path, []).append(item.get('contents'))
    for path in CAPTURE_SOURCES:
        source = (repo / path).resolve()
        require(captured_sources.get(source) == [source.read_bytes().decode('utf-8')],
                f'Expected the exact production source: {path}')


def prepare(args, repo, dest, env, extra):
    capture(repo / 'polyfish-rs', dest, env, args, model=MODEL, target=TARGET, source_path=SOURCE,
            additional_targets=(CORNER_TARGET, LIGHTHOUSE_WRITE_TARGET, LATE_FEATURE_TARGET, RUIN_TARGET, RESOURCE_VISIT_TARGET,
                                SETTLEMENT_RESOURCE_TARGET, FAIRNESS_TARGET,
                                STARTING_RESOURCE_TARGET, TRIM_RESOURCE_TARGET, STARFISH_TARGET,
                                PRIMARY_RESOURCE_TARGET, SQUARE_TARGET))
    audit_development_capture(repo, dest / f'{MODEL}.llbc')
    lean_env = compile_model(dest, args, MODEL)
    lean_env['LEAN_PATH'] += os.pathsep + os.pathsep.join(map(str, extra))
    return lean_env


def compile_board_rules(args, dest, env):
    (dest / 'VillagePlacement.lean').write_text('import VillagePruning\n')
    for module, audits in (
        ('VillagePlacement', ()), ('VillagePruningProof', PRUNING_THEOREMS),
        ('InitialCandidatesProof', COLLECT_THEOREMS), ('VillageEligibilityProof', RULE_THEOREMS),
        ('BoardEligibilityProof', BOARD_THEOREMS), ('VillageWritesProof', WRITE_THEOREMS),
    ):
        compile_proof(args, dest, env, module, audits)


def compile_square_alias(args, dest, env):
    (dest / 'Geometry.lean').write_text('import VillagePruning\n')
    compile_proof(args, dest, env, 'Geometry', ())


def main():
    sys.path.insert(0, str(PROOFS.parents[1]))
    from anneal.mapgen_late_features_source import check_late_feature_sources

    parser = argparse.ArgumentParser(description='Check the production village collection and placement loops')
    for name in ('repo', 'out', 'aeneas', 'lean', 'mathlib', 'pruning', 'rng', 'range'):
        parser.add_argument(f'--{name}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    check_native_capture_environment(os.environ)
    args.out.mkdir(parents=True, exist_ok=False)
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    for directory in (args.pruning, args.rng, args.range):
        require(json.loads((directory / MARKER).read_text()) == completion_record(commit),
                f'Expected current-run proof prerequisites at {directory}')
    source_bytes = {path: (args.repo / path).read_bytes()
                    for path in (SOURCE, CORNERS, LATE_FEATURES, POST_SETTLEMENT, RUINS, COLLECTOR, ELIGIBILITY, GENERATOR,
                                 RESOURCES, FAIRNESS, STARTING_RESOURCES, TRIM_RESOURCES, STARFISH, RNG_SOURCE, *DEPENDENCIES)}
    require(source_bytes[ELIGIBILITY].count(b'village_placement::collect(tile_count, |index| {') == 1,
            'Missing the production row-major collection call')
    call = (b'village_writes::place_post_terrain(\n            tile_count,\n            size,\n            profile,'
            b'\n            &mut map,\n            &is_land,\n            &mut village_map,'
            b'\n            &mut |len| rng.next_index(len),\n            &|| "village".to_string(),\n        );')
    require(source_bytes[GENERATOR].count(call) == 1, 'Missing the production village placement call')
    check_late_feature_sources(source_bytes[GENERATOR], source_bytes[LATE_FEATURES], source_bytes[POST_SETTLEMENT])
    rust_env, versions = check_toolchain(args)
    env = dict(rust_env, CARGO_PROFILE_DEV_DEBUG='0', CARGO_PROFILE_DEV_INCREMENTAL='false')
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {DEVELOPMENT_TARGET}\nBuild: pinned Cargo development configuration\n'
        + ''.join(f'Production source SHA-256: {path} {hashlib.sha256(data).hexdigest()}\n'
                  for path, data in source_bytes.items())
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    index = args.out / 'index'
    capture_index(args, index, env)
    with tempfile.TemporaryDirectory(prefix='cargo-target-', dir=args.out) as target:
        env['CARGO_TARGET_DIR'] = target
        baseline = args.out / 'baseline'
        dependencies = (args.rng / 'baseline', args.range, args.range / 'float-proof')
        baseline_env = prepare(args, args.repo, baseline, env, dependencies)
        shutil.copyfile(index / 'NextIndexSlice.lean', baseline / 'NextIndexSlice.lean')
        compile_board_rules(args, baseline, baseline_env)
        compile_proof(args, baseline, baseline_env, 'NextIndexSlice', ())
        compile_proof(args, baseline, baseline_env, 'BoardVillagePlacementProof', PLACE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'OuterVillageRng', DRAW_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'BoardVillagePlacementRng', SEEDED_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'LighthouseCornersProof', CORNER_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'LighthouseWritesProof', LIGHTHOUSE_WRITE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'GenTileFrame', TILE_FIELD_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'RuinTargetProof', RUIN_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'RuinPassProof', RUIN_PASS_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'RuinPassRng', SEEDED_RUIN_PASS_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'PrimaryResourceProof', PRIMARY_RESOURCE_THEOREMS)
        compile_square_alias(args, baseline, baseline_env)
        compile_proof(args, baseline, baseline_env, 'GeometryUniversal', UNIVERSAL_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'CapitalResourceSquaresProof', RESOURCE_SQUARE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'ResourceVisitProof', RESOURCE_VISIT_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'SettlementResourceProof', SETTLEMENT_RESOURCE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'CapitalFairnessProof', FAIRNESS_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'CapitalFairnessPhase', FAIRNESS_PHASE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'CapitalFairnessRng', FAIRNESS_RNG_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'StartingResourceOrder', STARTING_RESOURCE_ORDER_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'StartingResourceProof', STARTING_RESOURCE_WRITE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'StartingResourceSquareProof', STARTING_RESOURCE_SQUARE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'StartingResourceRng', STARTING_RESOURCE_RNG_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'PrimaryTrimProof', TRIM_WRITE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'PrimaryTrimSquare', TRIM_SQUARE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'PrimaryTrimPhase', TRIM_PHASE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'EarlyResourceCarry', EARLY_RESOURCE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'StarfishProof', STARFISH_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'StarfishRng', STARFISH_RNG_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'AsymmetricTailProof', TAIL_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'LateFeaturesOrder', LATE_FEATURE_ORDER_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'LateFeaturesProof', LATE_FEATURE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'VillagePreservationProof', VILLAGE_PRESERVATION_THEOREMS)

        resource_proof = (PROOFS / 'CapitalResourceSquaresProof.lean').read_text()
        radius_bound = 'radius.val ≤ 2)'
        require(resource_proof.count(radius_bound) == 1, 'Expected one radius bound in the capital resource proof')
        radius_mutation = args.out / 'resource-square-radius-mutation'
        radius_mutation.mkdir()
        check_proof(radius_mutation, 'CapitalResourceSquaresProof.lean',
                    resource_proof.replace(radius_bound, 'radius.val ≤ 3)'), baseline_env, args,
                    expected_errors=('omega could not prove the goal',))

        tail_proof = (PROOFS / 'AsymmetricTailProof.lean').read_text()
        edge = 'edgePolicy profile (edgeDistance (Int.ofNat pos) width.val) = true'
        require(tail_proof.count(edge) == 1, 'Expected one edge premise in the late-writer proof')
        edge_mutation = args.out / 'late-writer-edge-mutation'
        edge_mutation.mkdir()
        check_proof(edge_mutation, 'AsymmetricTailProof.lean', tail_proof.replace(edge, edge.replace('= true', '= false')),
                    baseline_env, args, expected_errors=('`contradiction` failed', 'false = false'))

        preservation_proof = (PROOFS / 'VillagePreservationProof.lean').read_text()
        status_call = 'afterResources phaseOutput.2.1 width'
        require(preservation_proof.count(status_call) == 1, 'Expected one placement settlement handoff')
        status_mutation = args.out / 'village-preservation-status-mutation'
        status_mutation.mkdir()
        check_proof(status_mutation, 'VillagePreservationProof.lean',
                    preservation_proof.replace(status_call, 'afterResources (Slice.from [] (by simp)) width'),
                    baseline_env, args, expected_errors=("'change' tactic failed", 'Slice.from []'))

        for name, source, boundary, replacement, module, errors in (
            ('draw-mutation', SOURCE, b'candidates[draw(candidates.len())]', b'candidates[draw(candidates.len()) + 1]',
             'BoardVillagePlacementProof', ("'change' tactic failed", '+ 1#usize')),
            ('mark-mutation', SOURCE, b'settlements[index as usize] = 1;', b'settlements[index as usize] = 2;',
             'VillageWritesProof', ('unsolved goals', 'settlements.update i 2#i32')),
            ('corner-mutation', CORNERS, b'size * size - 1', b'size + 1',
             'LighthouseCornersProof', ('unsolved goals', 'width + 1#i32')),
            ('lighthouse-write-mutation', CORNERS, b'map[sites[slot] as usize]',
             b'map[(sites[slot] + 1) as usize]', 'LighthouseWritesProof',
             ("'change' tactic failed", 'index + 1#i32')),
            ('ruin-target-mutation', RUINS, b'settlements[index as usize] > 0', b'settlements[index as usize] > 1',
             'RuinTargetProof', ('unsolved goals', '⊢ 1 <')),
            ('ruin-pass-mutation', RUINS, b'attempted += 1;', b'attempted += 0;',
             'RuinPassProof', ("'change' tactic failed", 'attempted + 0#i32')),
            ('resource-square-source-mutation', SQUARE_SOURCE, b'for y in (cy - radius)..=(cy + radius)',
             b'for y in (cy - radius)..=(cy + radius + 1)', 'GeometryUniversal', ('Type mismatch', 'i1 + 1#i32')),
            ('resource-visit-mutation', RESOURCES,
             b'if tile.above.is_none() {\n            if let Some(tag) = choose(inner, tile.terrain_type) {',
             b'if tile.above.is_some() {\n            if let Some(tag) = choose(inner, tile.terrain_type) {',
             'ResourceVisitProof', ("'change' tactic failed", 'is_some tile.above')),
            ('settlement-visit-order-mutation', RESOURCES, b'visit_unoccupied(map, center, 1, width, choose);',
             b'visit_unoccupied(map, center, 2, width, choose);', 'SettlementResourceProof',
             ('`rfl` failed', 'resources.visit_unoccupied chooseInst map center 2#i32 width choose')),
            ('fairness-write-mutation', FAIRNESS, b'map[candidates[slot] as usize]',
             b'map[(candidates[slot] + 1) as usize]', 'CapitalFairnessProof',
             ("'change' tactic failed", 'index + 1#i32')),
            ('starting-resource-write-mutation', STARTING_RESOURCES, b'let tile = &mut map[index as usize];',
             b'let tile = &mut map[(index + 1) as usize];', 'StartingResourceProof',
             ("'change' tactic failed", 'index + 1#i32')),
            ('trim-resource-write-mutation', TRIM_RESOURCES, b'let tile = &mut map[index as usize];',
             b'let tile = &mut map[(index + 1) as usize];', 'PrimaryTrimProof',
             ("'change' tactic failed", 'index + 1#i32')),
            ('starfish-occupied-mutation', STARFISH, b'&& tile.above.is_none()',
             b'&& tile.above.is_some()', 'StarfishProof', ("'change' tactic failed", 'is_some tile.above')),
        ):
            mutated = args.out / f'{name}-source'
            mutate(args.repo, commit, mutated, source_bytes[source], args.out, source_path=source,
                   boundary=boundary, replacement=replacement)
            for path, data in source_bytes.items():
                if path != source:
                    require((mutated / path).read_bytes() == data, f'Commit and production source differ: {path}')
            mutation = args.out / name
            mutation_env = prepare(args, mutated, mutation, env, dependencies)
            filename = f'{module}.lean'
            if name in ('draw-mutation', 'corner-mutation', 'lighthouse-write-mutation',
                        'ruin-target-mutation', 'ruin-pass-mutation'):
                compile_board_rules(args, mutation, mutation_env)
            if name in ('corner-mutation', 'lighthouse-write-mutation', 'ruin-target-mutation', 'ruin-pass-mutation'):
                compile_proof(args, mutation, mutation_env, 'BoardVillagePlacementProof', PLACE_THEOREMS)
            if name == 'lighthouse-write-mutation':
                compile_proof(args, mutation, mutation_env, 'LighthouseCornersProof', CORNER_THEOREMS)
            if name in ('ruin-target-mutation', 'ruin-pass-mutation', 'fairness-write-mutation',
                        'trim-resource-write-mutation'):
                compile_proof(args, mutation, mutation_env, 'GenTileFrame', TILE_FIELD_THEOREMS)
            if name == 'ruin-pass-mutation':
                compile_proof(args, mutation, mutation_env, 'RuinTargetProof', RUIN_THEOREMS)
            if name in ('resource-visit-mutation', 'settlement-visit-order-mutation', 'fairness-write-mutation',
                        'starting-resource-write-mutation', 'trim-resource-write-mutation', 'starfish-occupied-mutation'):
                compile_proof(args, mutation, mutation_env, 'VillagePruningProof', PRUNING_THEOREMS)
            if name == 'resource-square-source-mutation':
                compile_square_alias(args, mutation, mutation_env)
            if name == 'resource-visit-mutation':
                compile_square_alias(args, mutation, mutation_env)
                compile_proof(args, mutation, mutation_env, 'GeometryUniversal', UNIVERSAL_THEOREMS)
            if name == 'settlement-visit-order-mutation':
                compile_square_alias(args, mutation, mutation_env)
                compile_proof(args, mutation, mutation_env, 'GeometryUniversal', UNIVERSAL_THEOREMS)
                compile_proof(args, mutation, mutation_env, 'ResourceVisitProof', RESOURCE_VISIT_THEOREMS)
            if name == 'fairness-write-mutation':
                compile_square_alias(args, mutation, mutation_env)
                compile_proof(args, mutation, mutation_env, 'GeometryUniversal', UNIVERSAL_THEOREMS)
            if name == 'starting-resource-write-mutation':
                compile_proof(args, mutation, mutation_env, 'StartingResourceOrder', STARTING_RESOURCE_ORDER_THEOREMS)
            check_proof(mutation, filename, (PROOFS / filename).read_text(), mutation_env, args,
                        expected_errors=errors)
    for path, data in source_bytes.items():
        require((args.repo / path).read_bytes() == data, f'Production source changed during verification: {path}')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
