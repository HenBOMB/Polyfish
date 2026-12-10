#!/usr/bin/env python3
import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import re
import shutil
import sys
import tempfile
from pathlib import Path

from verify import check_proof, check_toolchain, compile_model, mutate, record_completion, require, run
from verify_capital_release import RELEASE_CHECKS, TARGET as RELEASE_TARGET, require_dependencies
from verify_village_placement import (
    COLLECTOR, COLLECT_THEOREMS, CORNERS, CORNER_THEOREMS, DEPENDENCIES, DRAW_THEOREMS, EARLY_RESOURCE_THEOREMS,
    ELIGIBILITY, FAIRNESS, FAIRNESS_PHASE_THEOREMS, FAIRNESS_RNG_THEOREMS, FAIRNESS_TARGET,
    FAIRNESS_THEOREMS, GENERATOR, LIGHTHOUSE_WRITE_TARGET, LIGHTHOUSE_WRITE_THEOREMS, MODEL,
    LATE_FEATURES, LATE_FEATURE_ORDER_THEOREMS, LATE_FEATURE_TARGET, LATE_FEATURE_THEOREMS,
    PLACE_THEOREMS, POST_SETTLEMENT, PROOFS, PRUNING_THEOREMS, RESOURCES, RESOURCE_SQUARE_THEOREMS, RESOURCE_VISIT_TARGET,
    RESOURCE_VISIT_THEOREMS, RNG_SOURCE, RUINS, RUIN_PASS_THEOREMS, RUIN_TARGET, RUIN_THEOREMS,
    SEEDED_THEOREMS, SETTLEMENT_RESOURCE_TARGET, SETTLEMENT_RESOURCE_THEOREMS, SOURCE, SQUARE_SOURCE,
    SQUARE_TARGET, STARFISH, STARFISH_TARGET, STARFISH_THEOREMS, STARTING_RESOURCES,
    STARTING_RESOURCE_ORDER_THEOREMS, STARTING_RESOURCE_RNG_THEOREMS, STARTING_RESOURCE_SQUARE_THEOREMS,
    STARTING_RESOURCE_TARGET, STARTING_RESOURCE_WRITE_THEOREMS, TAIL_THEOREMS, TARGET, TILE_FIELD_THEOREMS, TRIM_PHASE_THEOREMS,
    TRIM_RESOURCES, TRIM_RESOURCE_TARGET, TRIM_SQUARE_THEOREMS, TRIM_WRITE_THEOREMS, UNIVERSAL_THEOREMS,
    VILLAGE_PRESERVATION_THEOREMS,
    audit_capture, compile_board_rules, compile_proof, compile_square_alias, render_index, render_range,
)
from render_resource_rolls import (
    INSTRUCTION_ERROR, PROOF as ROLL_PROOF, SNAPSHOT_ERROR, THEOREMS as ROLL_THEOREMS, render_capture,
)
from render_resource_probability import CAP_CONSTANT_ERROR, PROBABILITY_ERROR, render_probability
from render_chooser_wiring import OPAQUE_ROOTS, PUBLIC_ENTRIES, audit_wiring_capture, render_wiring, stdlib_digests
from render_settlement_resource_loop import (
    ENTRIES as SETTLEMENT_LOOP_ENTRIES, OPAQUE_ROOTS as SETTLEMENT_LOOP_OPAQUES, audit_loop_capture, render_loop,
)
from render_settlement_resource_bridge import BRIDGE_OPAQUES, audit_bridge_capture, render_bridge
from render_post_settlement import (
    ENTRY as POST_SETTLEMENT_TARGET, OPAQUE_ROOTS as POST_SETTLEMENT_OPAQUES, audit_post_settlement_capture,
    render_post_settlement,
)
from verify_completion import completion_record

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anneal.mapgen_outer_village_binding import production_phase_is_bound  # noqa: E402
from anneal.mapgen_late_features_source import check_late_feature_sources  # noqa: E402
from anneal.mapgen_resource_chooser_source import (  # noqa: E402
    check_resource_chooser_source, check_settlement_resource_bridge_source,
)
from anneal.mapgen_settlement_handoff_source import check_settlement_handoff_source  # noqa: E402


BOARD_SOURCES = (SOURCE, COLLECTOR, ELIGIBILITY, GENERATOR, *DEPENDENCIES)
TAIL_TARGETS = {
    RUIN_TARGET: RUINS, STARFISH_TARGET: STARFISH, LIGHTHOUSE_WRITE_TARGET: CORNERS, LATE_FEATURE_TARGET: LATE_FEATURES,
}
PROBABILITY = SOURCE.with_name('resource_probability.rs')
CHOOSER = SOURCE.with_name('resource_chooser.rs')
SETTLEMENT_LOOP = SOURCE.with_name('settlement_resources.rs')
PROBABILITY_TYPES = GENERATOR.with_name('types.rs')
PROBABILITY_ROOT = 'crate::mapgen::resource_probability'
RESOURCE_TARGETS = {
    SQUARE_TARGET: SQUARE_SOURCE,
    RESOURCE_VISIT_TARGET: RESOURCES,
    SETTLEMENT_RESOURCE_TARGET: RESOURCES,
    FAIRNESS_TARGET: FAIRNESS,
    STARTING_RESOURCE_TARGET: STARTING_RESOURCES,
    TRIM_RESOURCE_TARGET: TRIM_RESOURCES,
    'crate::mapgen::resource_preparation::count_matching': SOURCE.with_name('resource_preparation.rs'),
    f'{PROBABILITY_ROOT}::factor_bits': PROBABILITY,
}
CENTERS = SOURCE.with_name('settlement_centers.rs')
CENTER_TARGET = 'crate::mapgen::settlement_centers::collect'
CENTER_THEOREMS = ('SettlementCenters.collect_exact',)
RESOURCE_ROLLS = SOURCE.with_name('resource_rolls.rs')
ROLL_TARGETS = ('crate::mapgen::resource_rolls::field', 'crate::mapgen::resource_rolls::single')
RANGE_PROOFS = ROLL_PROOF.parent
CHOOSER_PROOF = 'ResourceChooserWiringProof'
CHOOSER_THEOREMS = tuple(f'ResourceChooserWiring.{name}' for name in (
    'plan_exact', 'matches_primary_exact', 'prepare_exact', 'own_borrowed_resource', 'choose_wiring',
    'choose_carry', 'choose_skips', 'prepare_then_choose',
))
SETTLEMENT_LOOP_PROOF = 'SettlementResourceLoopProof'
SETTLEMENT_LOOP_THEOREMS = tuple(f'SettlementResourceLoop.{name}' for name in (
    'prepare_center_exact', 'visit_all_ordered', 'visit_all_no_centers', 'modeled_center_carry', 'visit_all_modeled_carry',
    'orderedVisits_earlyResource',
))
SETTLEMENT_BRIDGE_PROOF = 'SettlementResourceBridgeProof'
SETTLEMENT_BRIDGE_THEOREMS = tuple(f'SettlementResourceBridge.{name}' for name in (
    'visit_settlement_exact', 'visit_center_exact', 'visit_all_exact', 'visit_all_carry',
))
POST_SETTLEMENT_PROOF = 'PostSettlementProof'
POST_SETTLEMENT_THEOREMS = tuple(f'PostSettlementOrder.{name}' for name in (
    'draw_is_next_index', 'exact_order', 'exact_order_concrete_visit', 'fairness_snapshot_before_writes', 'threshold_does_not_draw',
    'snapshot_each_capital', 'maximum_of_scores',
))
POST_SETTLEMENT_FRAME_PROOFS = {
    'PostSettlementFrames': ('PostSettlementFrames.slot_increments', 'PostSettlementFrames.valid_draw',
                             'PostSettlementFrames.fairness_loop_carries'),
    'PostSettlementScores': ('PostSettlementScores.score_capital_bounds', 'PostSettlementScores.snapshot_scores_bounded'),
    'PostSettlementTrim': ('PostSettlementTrim.succeeds', 'PostSettlementTrim.trim_all_carries'),
    'PostSettlementCarry': tuple(f'PostSettlementCarry.{name}' for name in (
        'apply_fairness_carries', 'fairness_then_trim_carries', 'concrete_visits_fairness_and_trim',
        'captured_run_through_trim', 'newly_marked_villages_through_trim',
    )),
}
CHOICE_PROOFS = {
    'ResourceProbabilityProof': tuple(f'ResourceProbability.{name}' for name in (
        'fruit_threshold', 'capped_fruit_threshold', 'probability_nonnegative_finite',
    )),
    'ResourceSampleProof': ('ResourceSample.next_float_nonnegative_finite',),
    'ResourceChoiceProof': tuple(f'ResourceChoice.{name}' for name in (
        'field_carry', 'single_carry', 'draw_outcome_state', 'field_state', 'resource_tags_exclude_settlements',
    )),
}
HANDOFF = SOURCE.with_name('settlement_handoff.rs')
HANDOFF_TARGETS = {
    f'crate::mapgen::settlement_handoff::SettlementHandoff::{method}': HANDOFF
    for method in ('new', 'shapes_water', 'mark_before_placement', 'water_statuses', 'place_post_terrain')
}
HANDOFF_THEOREMS = tuple(f'DrylandsSettlementHandoff.{name}' for name in (
    'new_keeps_statuses', 'shape_water_disabled', 'marks_keep_statuses',
    'water_cannot_borrow', 'placement_receives_statuses', 'handoff_after_marks',
))
COVERAGE_THEOREMS = tuple(f'VillageCoverage.{name}' for name in (
    'trace_covers_or_survives', 'phase_covers_initial_eligible', 'place_post_terrain_covers_initial_eligible',
))
BOARD_KEY_THEOREMS = tuple(f'VillageBoardKeys.{name}' for name in (
    'place_post_terrain_keys', 'visit_settlement_keys', 'lighthouse_keys', 'starfish_keys',
))
TAIL_PROOFS = (
    ('GenTileFrame', TILE_FIELD_THEOREMS),
    ('LighthouseCornersProof', CORNER_THEOREMS),
    ('LighthouseWritesProof', LIGHTHOUSE_WRITE_THEOREMS),
    ('RuinTargetProof', RUIN_THEOREMS),
    ('RuinPassProof', RUIN_PASS_THEOREMS),
    ('StarfishProof', STARFISH_THEOREMS),
    ('AsymmetricTailProof', TAIL_THEOREMS),
    ('LateFeaturesOrder', LATE_FEATURE_ORDER_THEOREMS),
    ('LateFeaturesProof', LATE_FEATURE_THEOREMS),
)
RESOURCE_PROOFS = (
    ('GeometryUniversal', UNIVERSAL_THEOREMS),
    ('CapitalResourceSquaresProof', RESOURCE_SQUARE_THEOREMS),
    ('ResourceVisitProof', RESOURCE_VISIT_THEOREMS),
    ('SettlementResourceProof', SETTLEMENT_RESOURCE_THEOREMS),
    ('CapitalFairnessProof', FAIRNESS_THEOREMS),
    ('CapitalFairnessPhase', FAIRNESS_PHASE_THEOREMS),
    ('CapitalFairnessRng', FAIRNESS_RNG_THEOREMS),
    ('StartingResourceOrder', STARTING_RESOURCE_ORDER_THEOREMS),
    ('StartingResourceProof', STARTING_RESOURCE_WRITE_THEOREMS),
    ('StartingResourceSquareProof', STARTING_RESOURCE_SQUARE_THEOREMS),
    ('StartingResourceRng', STARTING_RESOURCE_RNG_THEOREMS),
    ('PrimaryTrimProof', TRIM_WRITE_THEOREMS),
    ('PrimaryTrimSquare', TRIM_SQUARE_THEOREMS),
    ('PrimaryTrimPhase', TRIM_PHASE_THEOREMS),
    ('EarlyResourceCarry', EARLY_RESOURCE_THEOREMS),
    ('SettlementCentersProof', CENTER_THEOREMS),
    ('EarlyResourceSchedule', ('EarlyResourceSchedule.phase_carry',)),
    ('ResourcePreparationProof', tuple(f'ResourcePreparation.{name}' for name in (
        'count_exact', 'count_exact_on_map', 'radius_one_count',
    ))),
)
PLACEMENT = SOURCE.with_name('placement.rs')


def capture(args, crate, dest, env, model, entry, *, additional_targets=(), opaque=()):
    dest.mkdir()
    llbc = dest / f'{model}.llbc'
    options = ['--lib', '--locked', '--release', '--target', RELEASE_TARGET]
    if args.offline:
        options.append('--offline')
    roots = [arg for target in (entry, *additional_targets) for arg in ('--start-from', target)]
    roots.extend(arg for target in opaque for arg in ('--opaque', target))
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *roots, '--dest-file', llbc, '--', *options], crate, env, log)
    require(rc == 0 and llbc.is_file(), f'Release village capture failed: {log}')
    return llbc


def captured_root(name, root):
    expected = [{'Ident': [part, 0]} for part in ('polyfish', *root.split('::')[1:])]
    if root not in HANDOFF_TARGETS:
        return name == expected
    return (len(name) == len(expected) and name[:-2] == expected[:-2] and name[-1] == expected[-1]
            and name[-2].get('Impl', {}).get('Ty', {}).get('kind') == 'InherentImplBlock')


def capture_board(args, repo, dest, env, source_bytes, dependencies,
                  *, tail=False, resources=False, centers=False, handoff=False):
    crate = repo / 'polyfish-rs'
    roots = {TARGET: SOURCE}
    if tail:
        roots.update(TAIL_TARGETS)
    if resources:
        roots.update(RESOURCE_TARGETS)
    if resources or centers:
        roots[CENTER_TARGET] = CENTERS
    if handoff or (tail and resources):
        roots.update(HANDOFF_TARGETS)
    llbc = capture(args, crate, dest, env, MODEL, TARGET, additional_targets=tuple(roots)[1:])
    data = json.loads(llbc.read_bytes())
    model = data['translated']
    targets = model['target_information']
    require(data['has_errors'] is False and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish',
            f'Expected complete Aeneas LLBC for the production library: {llbc}')
    require(len(targets) == 1 and targets[0]['key'] == RELEASE_TARGET
            and targets[0]['value']['target_pointer_size'] == 8,
            f'Expected a 64-bit {RELEASE_TARGET} capture: {llbc}')
    require(model['runtime_checks'] == RELEASE_CHECKS, f'Unexpected release runtime checks: {llbc}')
    files = {f['id']: f for f in model['files'] if f and 'Local' in f['name']}
    contents = {(crate / f['name']['Local']).resolve(): f.get('contents') for f in files.values()}
    sources = tuple(dict.fromkeys((*BOARD_SOURCES, *roots.values())))
    for path in sources:
        resolved = (repo / path).resolve()
        require(contents.get(resolved) == source_bytes[path].decode('utf-8'), f'Captured source mismatch: {path}')
    for root, path in roots.items():
        functions = [f for f in model['fun_decls'] if f and captured_root(f['item_meta']['name'], root)]
        require(len(functions) == 1, f'Expected one captured {root}: {llbc}')
        entry = files[functions[0]['item_meta']['span']['Untagged']['data']['file_id']]
        require((crate / entry['name']['Local']).resolve() == (repo / path).resolve(),
                f'Expected {root} in its production source: {llbc}')
    (dest / 'capture.json').write_text(json.dumps({
        'target': RELEASE_TARGET, 'runtime_checks': model['runtime_checks'],
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'source_sha256': {str(path): hashlib.sha256(source_bytes[path]).hexdigest() for path in sources},
    }, indent=2) + '\n')
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas release village translation failed: {log}')
    generated = (dest / f'{MODEL}.lean').read_text()
    require('polyfish::mapgen::village_writes::place_post_terrain' in generated,
            'Expected the captured production board phase')
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            f'Generated release village translation contains an assumption: {log}')
    lean_env = compile_model(dest, args, MODEL)
    lean_env['LEAN_PATH'] += os.pathsep + os.pathsep.join(map(str, dependencies))
    return lean_env


def capture_index(args, dest, env):
    crate = args.repo / 'polyfish-rs'
    source = args.repo / RNG_SOURCE
    llbc = capture(args, crate, dest, env, 'NextIndex', 'crate::dotnet_rng::DotNetRandom::next_index')
    audit_capture(llbc, source, relative_to=crate, profile='release', target=RELEASE_TARGET, crate_name='polyfish')
    log = dest / 'capture.llbc.txt'
    rc, raw = run([args.aeneas / 'charon', 'pretty-print', '--hide-storage-statements', llbc], dest, log=log)
    require(rc == 0, f'Could not read the captured release next_index instructions: {log}')
    float_proof = args.range / 'float-proof'
    re_rendered = io.StringIO()
    with contextlib.redirect_stdout(re_rendered):
        render_range(raw, (float_proof / 'rng.llbc.txt').read_text(), profile='release')
    require(re_rendered.getvalue() == (float_proof / 'CapturedFloatRange.lean').read_text(),
            'next_index range dependency differs from the verified release binary64 model')
    (dest / 'NextIndexSlice.lean').write_text(render_index(raw, llbc, source, relative_to=crate))


def check_mutations(args, commit, source_bytes, env, dependencies, scratch):
    for name, path, boundary, replacement, module, errors in (
        ('eligibility-mutation', PLACEMENT, b'width, status == 2)', b'width, status == 1)',
         'VillageEligibilityProof', ("'change' tactic failed", ' = 1#i32')),
        ('mark-mutation', SOURCE, b'settlements[index as usize] = 1;', b'settlements[index as usize] = 2;',
         'VillageWritesProof', ('unsolved goals', 'settlements.update i 2#i32')),
    ):
        mutated = scratch / f'{name}-source'
        mutate(args.repo, commit, mutated, source_bytes[path], args.out, source_path=path,
               boundary=boundary, replacement=replacement)
        changed = {p: (mutated / p).read_bytes() for p in BOARD_SOURCES}
        require(all(changed[p] == source_bytes[p] for p in BOARD_SOURCES if p != path),
                'Commit and working village source differ')
        dest = args.out / name
        lean_env = capture_board(args, mutated, dest, env, changed, dependencies)
        if name == 'eligibility-mutation':
            compile_proof(args, dest, lean_env, 'VillagePruningProof', PRUNING_THEOREMS)
        filename = f'{module}.lean'
        check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args, expected_errors=errors)


def check_tail_mutation(args, commit, source_bytes, env, dependencies, scratch):
    mutated = scratch / 'starfish-occupied-source'
    mutate(args.repo, commit, mutated, source_bytes[STARFISH], args.out, source_path=STARFISH,
           boundary=b'&& tile.above.is_none()', replacement=b'&& tile.above.is_some()')
    sources = (*BOARD_SOURCES, *TAIL_TARGETS.values())
    changed = {path: (mutated / path).read_bytes() for path in sources}
    require(all(changed[path] == source_bytes[path] for path in sources if path != STARFISH),
            'Commit and working tail sources differ')
    dest = args.out / 'starfish-occupied-mutation'
    lean_env = capture_board(args, mutated, dest, env, changed, dependencies, tail=True)
    compile_proof(args, dest, lean_env, 'VillagePruningProof', PRUNING_THEOREMS)
    filename = 'StarfishProof.lean'
    check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args,
                expected_errors=("'change' tactic failed", 'is_some tile.above'))


def check_square_mutation(args, commit, source_bytes, env, dependencies, scratch):
    mutated = scratch / 'resource-square-source'
    mutate(args.repo, commit, mutated, source_bytes[SQUARE_SOURCE], args.out, source_path=SQUARE_SOURCE,
           boundary=b'for y in (cy - radius)..=(cy + radius)',
           replacement=b'for y in (cy - radius)..=(cy + radius + 1)')
    sources = tuple(dict.fromkeys((*BOARD_SOURCES, *RESOURCE_TARGETS.values(), CENTERS)))
    changed = {path: (mutated / path).read_bytes() for path in sources}
    require(all(changed[path] == source_bytes[path] for path in sources if path != SQUARE_SOURCE),
            'Commit and working resource sources differ')
    dest = args.out / 'resource-square-mutation'
    lean_env = capture_board(args, mutated, dest, env, changed, dependencies, resources=True)
    compile_square_alias(args, dest, lean_env)
    filename = 'GeometryUniversal.lean'
    check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args,
                expected_errors=('Type mismatch', 'wrapping_add 1#i32'))


def check_late_feature_mutation(args, commit, source_bytes, env, dependencies, scratch):
    source = source_bytes[LATE_FEATURES]
    original = source.partition(b'#[cfg(test)]')[0]
    light = b'    lighthouses::place(map, settings.width, settings.version, lighthouse_tag);\n'
    ruins = b'    ruins::place(\n'
    require(original.count(light) == original.count(ruins) == 1, 'Expected one late-feature order mutation site')
    replacement = original.replace(light, b'').replace(ruins, light + ruins)
    mutated = scratch / 'late-feature-order-source'
    mutate(args.repo, commit, mutated, source, args.out, source_path=LATE_FEATURES,
           boundary=original, replacement=replacement)
    sources = dict.fromkeys((*BOARD_SOURCES, *TAIL_TARGETS.values()))
    expected = {path: source_bytes[path] for path in sources}
    expected[LATE_FEATURES] = source.replace(original, replacement)
    dest = args.out / 'late-feature-order-mutation'
    lean_env = capture_board(args, mutated, dest, env, expected, dependencies, tail=True)
    filename = 'LateFeaturesOrder.lean'
    check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args,
                expected_errors=('Tactic `rfl` failed', 'late_features.place'))


def check_tile_field_mutations(args, commit, source_bytes, env, dependencies, scratch):
    mutations = (
        (FAIRNESS, b'let tile = &mut map[candidates[slot] as usize];',
         b'let tile = &mut map[candidates[slot] as usize];\n        tile.idx = 0;',
         'CapitalFairnessProof', 'idx := 0#i32'),
        (TRIM_RESOURCES, b'tile.above = None;',
         b'tile.terrain_type = crate::types::TerrainType::Water;\n        tile.above = None;',
         'PrimaryTrimProof', 'TerrainType.Water, above := none'),
        (RUINS, b'tile.above = Some(tag);', b'tile.idx = 0;\n    tile.above = Some(tag);',
         'RuinTargetProof', 'idx := 0#i32'),
    )
    mutated = scratch / 'tile-fields-source'
    path, boundary, replacement, _, _ = mutations[0]
    mutate(args.repo, commit, mutated, source_bytes[path], args.out, source_path=path,
           boundary=boundary, replacement=replacement)
    for path, boundary, replacement, _, _ in mutations[1:]:
        require((mutated / path).read_bytes() == source_bytes[path] and source_bytes[path].count(boundary) == 1,
                f'Expected one reviewed tile field mutation site in {path}')
        (mutated / path).write_bytes(source_bytes[path].replace(boundary, replacement))
    sources = dict.fromkeys((*BOARD_SOURCES, *TAIL_TARGETS.values(), *RESOURCE_TARGETS.values(), CENTERS, HANDOFF))
    expected = {path: source_bytes[path] for path in sources}
    for path, boundary, replacement, _, _ in mutations:
        expected[path] = source_bytes[path].replace(boundary, replacement)
    require(all((mutated / path).read_bytes() == contents for path, contents in expected.items()),
            'Commit and working tile field mutation sources differ')
    dest = args.out / 'tile-fields-mutation'
    lean_env = capture_board(args, mutated, dest, env, expected, dependencies, tail=True, resources=True)
    compile_board_rules(args, dest, lean_env)
    compile_proof(args, dest, lean_env, 'BoardVillagePlacementProof', PLACE_THEOREMS)
    compile_square_alias(args, dest, lean_env)
    compile_proof(args, dest, lean_env, 'GeometryUniversal', UNIVERSAL_THEOREMS)
    compile_proof(args, dest, lean_env, 'GenTileFrame', TILE_FIELD_THEOREMS)
    for _, _, _, module, error in mutations:
        filename = f'{module}.lean'
        check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args,
                    expected_errors=("'change' tactic failed", error))


def check_center_mutation(args, commit, source_bytes, env, dependencies, scratch):
    mutated = scratch / 'settlement-center-source'
    mutate(args.repo, commit, mutated, source_bytes[CENTERS], args.out, source_path=CENTERS,
           boundary=b'settlements[index as usize] > 0', replacement=b'settlements[index as usize] > 1')
    sources = (*BOARD_SOURCES, CENTERS)
    changed = {path: (mutated / path).read_bytes() for path in sources}
    require(all(changed[path] == source_bytes[path] for path in sources if path != CENTERS),
            'Commit and working settlement center sources differ')
    dest = args.out / 'settlement-center-mutation'
    lean_env = capture_board(args, mutated, dest, env, changed, dependencies, centers=True)
    (dest / 'VillagePlacement.lean').write_text('import VillagePruning\n')
    compile_proof(args, dest, lean_env, 'VillagePlacement', ())
    compile_proof(args, dest, lean_env, 'VillagePruningProof', PRUNING_THEOREMS)
    compile_proof(args, dest, lean_env, 'InitialCandidatesProof', COLLECT_THEOREMS)
    filename = 'SettlementCentersProof.lean'
    check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args,
                expected_errors=("'change' tactic failed", '> 1#i32'))


def check_sequence_mutation(args, lean_env):
    filename = 'VillagePreservationProof.lean'
    source = (PROOFS / filename).read_text()
    handoff = 'afterResources phaseOutput.2.1 width version tileCount ruinCount starfishCount draw'
    require(source.count(handoff) == 1, 'Expected one resource RNG handoff')
    dest = args.out / 'village-preservation-rng-mutation'
    dest.mkdir()
    check_proof(dest, filename, source.replace(handoff, handoff.removesuffix('draw') + 'phaseOutput.2.2'),
                lean_env, args, expected_errors=("'change' tactic failed", 'phaseOutput.2.2'))


def check_coverage_mutation(args, lean_env):
    filename = 'VillageCoverageProof.lean'
    source = (PROOFS / filename).read_text()
    radius = 'distance candidate.val selected.val width.val < spacing profile :='
    require(source.count(radius) == 1, 'Expected one pruning trace coverage bound')
    dest = args.out / 'village-coverage-radius-mutation'
    dest.mkdir()
    check_proof(dest, filename, source.replace(radius, radius.replace(' :=', ' - 1 :=')),
                lean_env, args, expected_errors=('Application type mismatch', '¬spacing profile - 1'))


def capture_rolls(args, repo, dest, env):
    first, *rest = ROLL_TARGETS
    llbc = capture(args, repo / 'polyfish-rs', dest, env, 'ResourceRolls', first, additional_targets=rest)
    source = repo / RESOURCE_ROLLS
    render_capture(llbc, source, args.aeneas / 'charon', dest, RELEASE_TARGET)
    (dest / 'capture.json').write_text(json.dumps({
        'target': RELEASE_TARGET, 'runtime_checks': RELEASE_CHECKS,
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    }, indent=2) + '\n')


def check_rolls(args, commit, source_bytes, env, lean_env, scratch):
    dest = args.out / 'resource-rolls'
    capture_rolls(args, args.repo, dest, env)
    roll_env = dict(lean_env, LEAN_PATH=str(dest) + os.pathsep + lean_env['LEAN_PATH'])
    shutil.copyfile(ROLL_PROOF, dest / ROLL_PROOF.name)
    compile_proof(args, dest, roll_env, 'CapturedResourceRolls', ())
    compile_proof(args, dest, roll_env, ROLL_PROOF.stem, ROLL_THEOREMS)

    for name, boundary, replacement, expected_error in (
        ('resource-roll', b'\n    if sample < fruit {', b'\n    if sample <= fruit {', INSTRUCTION_ERROR),
        ('resource-roll-snapshot', b'if count_tag { count + 1 }', b'if count_tag { count + 2 }', SNAPSHOT_ERROR),
    ):
        mutant = scratch / f'{name}-source'
        mutate(args.repo, commit, mutant, source_bytes[RESOURCE_ROLLS], args.out, source_path=RESOURCE_ROLLS,
               boundary=boundary, replacement=replacement)
        dest = args.out / f'{name}-mutation'
        try:
            capture_rolls(args, mutant, dest, env)
        except ValueError as error:
            require(str(error) == expected_error, f'Wrong {name} mutation result: {error}')
            (dest / 'validator.log').write_text(f'Rejected {name} mutation: {error}\n')
        else:
            raise SystemExit(f'The resource roll validator accepted the {name} mutation')
    return roll_env


def capture_probability(args, repo, dest, env):
    return capture(args, repo / 'polyfish-rs', dest, env, 'ResourceProbability', f'{PROBABILITY_ROOT}::chance',
                   additional_targets=(f'{PROBABILITY_ROOT}::capped',))


def check_choice_models(args, baseline, env, roll_env):
    dest = args.out / 'resource-rolls'
    bits = baseline / f'{MODEL}.llbc'
    chance = capture_probability(args, args.repo, dest / 'probability', env)
    render_probability(bits, chance, args.repo / PROBABILITY, args.repo / PROBABILITY_TYPES,
                       args.repo / GENERATOR, args.aeneas / 'charon', dest, RELEASE_TARGET)
    (dest / 'probability-capture.json').write_text(json.dumps({
        'target': RELEASE_TARGET,
        'factor_llbc_sha256': hashlib.sha256(bits.read_bytes()).hexdigest(),
        'product_llbc_sha256': hashlib.sha256(chance.read_bytes()).hexdigest(),
    }, indent=2) + '\n')
    (dest / 'ResourceProbabilityBits.lean').write_text(f'import {MODEL}\n')
    compile_proof(args, dest, roll_env, 'ResourceProbabilityBits', ())
    compile_proof(args, dest, roll_env, 'CapturedResourceProbability', ())
    for module, theorems in CHOICE_PROOFS.items():
        shutil.copyfile(RANGE_PROOFS / f'{module}.lean', dest / f'{module}.lean')
        compile_proof(args, dest, roll_env, module, theorems)
    compile_proof(args, dest, roll_env, 'PreparedFieldProof', ('PreparedField.draw_carry',))


def capture_chooser_wiring(args, repo, dest, env, roll_env, stdlib):
    crate = repo / 'polyfish-rs'
    first, *rest = (f'crate::mapgen::resource_chooser::{name}' for name in PUBLIC_ENTRIES)
    raw_model = 'ChooserWiring'
    llbc = capture(args, crate, dest, env, raw_model, first, additional_targets=rest, opaque=OPAQUE_ROOTS)
    audit_wiring_capture(llbc, crate, RELEASE_TARGET)
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas resource chooser translation failed: {log}')
    generated = (dest / f'{raw_model}.lean').read_text()
    (dest / 'CapturedChooserWiring.lean').write_text(render_wiring(generated))
    (dest / 'capture.json').write_text(json.dumps({
        'target': RELEASE_TARGET,
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'opaque_roots': OPAQUE_ROOTS,
        'stdlib_source_sha256': stdlib,
    }, indent=2) + '\n')
    lean_env = dict(roll_env, LEAN_PATH=str(dest) + os.pathsep + roll_env['LEAN_PATH'])
    compile_proof(args, dest, lean_env, 'ResourceWiringPrimitives', ())
    compile_proof(args, dest, lean_env, 'CapturedChooserWiring', ())
    return lean_env


def check_chooser_wiring(args, commit, chooser_source, env, roll_env, scratch):
    dest = args.out / 'resource-chooser'
    sysroot = Path(run(['rustc', '--print', 'sysroot'], args.repo / 'polyfish-rs', env))
    stdlib = stdlib_digests(sysroot)
    baseline_env = capture_chooser_wiring(args, args.repo, dest, env, roll_env, stdlib)
    compile_proof(args, dest, baseline_env, CHOOSER_PROOF, CHOOSER_THEOREMS)

    dest = args.out / 'resource-chooser-flag-mutation'
    with tempfile.TemporaryDirectory(prefix='chooser-flag-', dir=scratch) as work:
        mutant = Path(work) / 'source'
        mutate(args.repo, commit, mutant, chooser_source, args.out, source_path=CHOOSER,
               boundary=b'counted(primary, "fruit", inner),', replacement=b'inner,')
        # Audit the fresh capture against the mutant bytes so the exact plan theorem checks the flag.
        lean_env = capture_chooser_wiring(args, mutant, dest, env, roll_env, stdlib)
        filename = f'{CHOOSER_PROOF}.lean'
        check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args,
                    expected_errors=('error: unsolved goals', '⊢ inner = countWhen primary (toStr "fruit"',
                                     "'ResourceChooserWiring.plan_exact' depends on axioms:"))
    return baseline_env


def capture_settlement_resource_loop(args, repo, dest, env, chooser_env):
    crate = repo / 'polyfish-rs'
    first, *rest = (f'crate::mapgen::settlement_resources::{name}' for name in SETTLEMENT_LOOP_ENTRIES)
    raw_model = 'SettlementResourceLoop'
    llbc = capture(args, crate, dest, env, raw_model, first, additional_targets=rest, opaque=SETTLEMENT_LOOP_OPAQUES)
    audit_loop_capture(llbc, crate, RELEASE_TARGET)
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas settlement resource loop translation failed: {log}')
    (dest / 'CapturedSettlementResourceLoop.lean').write_text(render_loop((dest / f'{raw_model}.lean').read_text()))
    (dest / 'capture.json').write_text(json.dumps({
        'target': RELEASE_TARGET,
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'opaque_roots': SETTLEMENT_LOOP_OPAQUES,
    }, indent=2) + '\n')
    lean_env = dict(chooser_env, LEAN_PATH=str(dest) + os.pathsep + chooser_env['LEAN_PATH'])
    compile_proof(args, dest, lean_env, 'CapturedSettlementResourceLoop', ())
    return lean_env


def check_settlement_resource_loop(args, commit, loop_source, env, chooser_env, scratch):
    dest = args.out / 'settlement-resource-loop'
    baseline_env = capture_settlement_resource_loop(args, args.repo, dest, env, chooser_env)
    compile_proof(args, dest, baseline_env, SETTLEMENT_LOOP_PROOF, SETTLEMENT_LOOP_THEOREMS)

    dest = args.out / 'settlement-resource-order-mutation'
    with tempfile.TemporaryDirectory(prefix='settlement-resource-order-', dir=scratch) as work:
        mutant = Path(work) / 'source'
        mutate(args.repo, commit, mutant, loop_source, args.out, source_path=SETTLEMENT_LOOP,
               boundary=b'visit_center(map, centers[slot], width, rng);',
               replacement=b'visit_center(map, centers[centers.len() - 1 - slot], width, rng);')
        lean_env = capture_settlement_resource_loop(args, mutant, dest, env, chooser_env)
        filename = f'{SETTLEMENT_LOOP_PROOF}.lean'
        check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args,
                    expected_errors=("'change' tactic failed", 'wrapping_sub slot',
                                     "'SettlementResourceLoop.visit_all_ordered' depends on axioms:"))
    return baseline_env


def capture_settlement_resource_bridge(args, repo, dest, env, loop_env):
    crate = repo / 'polyfish-rs'
    model = 'SettlementResourceBridge'
    llbc = capture(args, crate, dest, env, model, 'crate::mapgen::settlement_resources::visit_all', opaque=BRIDGE_OPAQUES)
    audit_bridge_capture(llbc, crate, RELEASE_TARGET)
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas settlement resource bridge translation failed: {log}')
    (dest / 'CapturedSettlementResourceBridge.lean').write_text(render_bridge((dest / f'{model}.lean').read_text()))
    (dest / 'capture.json').write_text(json.dumps({
        'target': RELEASE_TARGET,
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'opaque_roots': BRIDGE_OPAQUES,
    }, indent=2) + '\n')
    lean_env = dict(loop_env, LEAN_PATH=str(dest) + os.pathsep + loop_env['LEAN_PATH'])
    compile_proof(args, dest, lean_env, 'CapturedSettlementResourceBridge', ())
    return lean_env


def check_settlement_resource_bridge(args, commit, source_bytes, env, loop_env, scratch):
    dest = args.out / 'settlement-resource-bridge'
    baseline_env = capture_settlement_resource_bridge(args, args.repo, dest, env, loop_env)
    compile_proof(args, dest, baseline_env, SETTLEMENT_BRIDGE_PROOF, SETTLEMENT_BRIDGE_THEOREMS)

    dest = args.out / 'settlement-resource-count-mutation'
    with tempfile.TemporaryDirectory(prefix='settlement-resource-count-', dir=scratch) as work:
        mutant = Path(work) / 'source'
        boundary = b'visit_unoccupied_with_roll(map, center, 1, width, chooser, rng, count);'
        mutate(args.repo, commit, mutant, source_bytes[RESOURCES], args.out, source_path=RESOURCES,
               boundary=boundary, replacement=boundary + b'\n    *count = 0;')
        require(all((mutant / path).read_bytes() == content for path, content in source_bytes.items() if path != RESOURCES),
                'Commit and working settlement resource bridge sources differ')
        lean_env = capture_settlement_resource_bridge(args, mutant, dest, env, loop_env)
        filename = f'{SETTLEMENT_BRIDGE_PROOF}.lean'
        check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args,
                    expected_errors=('unsolved goals', '0#usize',
                                     "'SettlementResourceBridge.visit_settlement_exact' depends on axioms:"))
    return baseline_env


def check_choice_mutations(args, commit, source_bytes, env, scratch):
    for name, path, boundary, replacement, expected_error in (
        ('resource-probability-product', PROBABILITY, b'f32::from_bits(base) * f32::from_bits(multiplier)',
         b'f32::from_bits(base) + f32::from_bits(multiplier)', PROBABILITY_ERROR),
        ('resource-probability-cap', GENERATOR, b'const PRIMARY_RESOURCE_CAP: usize = 3;',
         b'const PRIMARY_RESOURCE_CAP: usize = 4;', CAP_CONSTANT_ERROR),
    ):
        dest = args.out / f'{name}-mutation'
        with tempfile.TemporaryDirectory(prefix=f'{name}-', dir=scratch) as work:
            mutant = Path(work) / 'source'
            mutate(args.repo, commit, mutant, source_bytes[path], args.out, source_path=path,
                   boundary=boundary, replacement=replacement)
            capture_path = capture_probability(args, mutant, dest, env)
            try:
                # The wrapper capture includes the mutated crate's transitive factor table.
                render_probability(capture_path, capture_path, mutant / PROBABILITY, mutant / PROBABILITY_TYPES,
                                   mutant / GENERATOR, args.aeneas / 'charon', dest, RELEASE_TARGET)
            except ValueError as error:
                require(str(error) == expected_error, f'Wrong {name} mutation result: {error}')
                (dest / 'validator.log').write_text(f'Rejected {name} mutation: {error}\n')
            else:
                raise SystemExit(f'The resource probability validator accepted the {name} mutation')


def capture_post_settlement(args, repo, dest, env, bridge_env, shared, stdlib):
    crate = repo / 'polyfish-rs'
    model = 'PostSettlement'
    llbc = capture(args, crate, dest, env, model, POST_SETTLEMENT_TARGET, opaque=POST_SETTLEMENT_OPAQUES)
    audit_post_settlement_capture(llbc, crate, RELEASE_TARGET)
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas post-settlement translation failed: {log}')
    raw = (dest / f'{model}.lean').read_text()
    shared_bytes = shared.read_bytes()
    (dest / 'CapturedPostSettlement.lean').write_text(render_post_settlement(raw, shared_bytes.decode()))
    compile_model(dest, args, model)
    (dest / 'capture.json').write_text(json.dumps({
        'target': RELEASE_TARGET,
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'continuation_sha256': hashlib.sha256((repo / POST_SETTLEMENT).read_bytes()).hexdigest(),
        'shared_model_sha256': hashlib.sha256(shared_bytes).hexdigest(),
        'opaque_roots': POST_SETTLEMENT_OPAQUES,
        'stdlib_source_sha256': stdlib,
    }, indent=2) + '\n')
    lean_env = dict(bridge_env, LEAN_PATH=str(dest) + os.pathsep + bridge_env['LEAN_PATH'])
    compile_proof(args, dest, lean_env, 'CapturedPostSettlement', ())
    return lean_env


def check_post_settlement(args, commit, source_bytes, env, bridge_env, baseline, scratch):
    shared = baseline / f'{MODEL}.lean'
    sysroot = Path(run(['rustc', '--print', 'sysroot'], args.repo / 'polyfish-rs', env))
    stdlib = stdlib_digests(sysroot)
    dest = args.out / 'post-settlement'
    lean_env = capture_post_settlement(args, args.repo, dest, env, bridge_env, shared, stdlib)
    compile_proof(args, dest, lean_env, POST_SETTLEMENT_PROOF, POST_SETTLEMENT_THEOREMS)
    for module, theorems in POST_SETTLEMENT_FRAME_PROOFS.items():
        compile_proof(args, dest, lean_env, module, theorems)

    first = b'    let rng = apply_fairness(map, capital_cells, size, rng, &draw);\n'
    second = b'    let mut rng = trim_all(map, capital_cells, size, rng, &draw);\n'
    swapped = first.replace(b'apply_fairness', b'trim_all') + second.replace(b'trim_all', b'apply_fairness')
    trim_advance = b'            draw,\n        );\n        slot += 1;\n'
    for name, boundary, replacement, errors in (
        ('order', first + second, swapped, ('Tactic `rfl` failed', 'post_settlement.run visit late')),
        ('threshold', b'score + 4 < max_score', b'score + 4 <= max_score', ('unsolved goals', 'fairness.inject draw')),
        ('snapshot', b'scores.push((center, score_capital(map, center, width)));',
         b'scores.push((capital_cells[0], score_capital(map, center, width)));',
         ("'change' tactic failed", 'capitals.index_usize 0#usize')),
        ('trim-frame', trim_advance, trim_advance.replace(b'        slot +=', b'        map[0].above = None;\n        slot +='),
         ("'change' tactic failed", 'index_mut_usize 0#usize')),
    ):
        with tempfile.TemporaryDirectory(prefix=f'post-settlement-{name}-', dir=scratch) as work:
            mutant = Path(work) / 'source'
            mutate(args.repo, commit, mutant, source_bytes[POST_SETTLEMENT], args.out,
                   source_path=POST_SETTLEMENT, boundary=boundary, replacement=replacement)
            require(all((mutant / path).read_bytes() == data for path, data in source_bytes.items() if path != POST_SETTLEMENT),
                    'Commit and working post-settlement dependency sources differ')
            dest = args.out / f'post-settlement-{name}-mutation'
            lean_env = capture_post_settlement(args, mutant, dest, env, bridge_env, shared, stdlib)
            if name == 'trim-frame':
                compile_proof(args, dest, lean_env, POST_SETTLEMENT_PROOF, POST_SETTLEMENT_THEOREMS)
                compile_proof(args, dest, lean_env, 'PostSettlementFrames', POST_SETTLEMENT_FRAME_PROOFS['PostSettlementFrames'])
                filename = 'PostSettlementTrim.lean'
                check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args, expected_errors=errors)
                continue
            filename = f'{POST_SETTLEMENT_PROOF}.lean'
            check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args, expected_errors=errors)
            if name == 'snapshot':
                filename = 'PostSettlementScores.lean'
                check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args, expected_errors=errors)


def compile_handoff_alias(args, dest, lean_env):
    (dest / 'SettlementHandoff.lean').write_text('import VillagePruning\n')
    compile_proof(args, dest, lean_env, 'SettlementHandoff', ())


def check_handoff_mutations(args, commit, source_bytes, env, dependencies, scratch):
    for name, boundary, replacement, errors in (
        ('handoff-write', b'if self.map_type != MapType::Drylands {', b'if self.map_type == MapType::Drylands {',
         ('unsolved goals', 'index_mut_usize')),
        ('handoff-route', b'MapType::Drylands | MapType::Lakes | MapType::Archipelago | MapType::WaterWorld',
         b'MapType::Lakes | MapType::Archipelago | MapType::WaterWorld', ('unsolved goals', 'inst.call_once place statuses')),
    ):
        mutated = scratch / f'{name}-source'
        mutate(args.repo, commit, mutated, source_bytes[HANDOFF], args.out, source_path=HANDOFF,
               boundary=boundary, replacement=replacement)
        changed = {path: (mutated / path).read_bytes() for path in (*BOARD_SOURCES, HANDOFF)}
        require(all(changed[path] == source_bytes[path] for path in BOARD_SOURCES),
                'Commit and working settlement handoff sources differ')
        dest = args.out / f'{name}-mutation'
        lean_env = capture_board(args, mutated, dest, env, changed, dependencies, handoff=True)
        compile_handoff_alias(args, dest, lean_env)
        filename = 'SettlementHandoffProof.lean'
        check_proof(dest, filename, (PROOFS / filename).read_text(), lean_env, args, expected_errors=errors)


def main():
    parser = argparse.ArgumentParser(description='Check the production post-terrain village phase in Cargo release')
    for name in ('repo', 'out', 'aeneas', 'lean', 'mathlib', 'rng', 'range', 'next-float'):
        parser.add_argument(f'--{name}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The release village gate requires a native {RELEASE_TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The release village gate requires default Cargo and compiler environment settings')
    args.out.mkdir(parents=True, exist_ok=False)
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    dependencies = require_dependencies(args, commit)
    require(json.loads((args.next_float / 'completion.json').read_text()) == completion_record(commit),
            'Expected the release next_float proof from this checkout and run')
    dependencies.append(args.next_float)
    source_paths = dict.fromkeys((*BOARD_SOURCES, *TAIL_TARGETS.values(), *RESOURCE_TARGETS.values(),
                                 CENTERS, RESOURCE_ROLLS, PROBABILITY_TYPES, CHOOSER, SETTLEMENT_LOOP, POST_SETTLEMENT,
                                 HANDOFF, RNG_SOURCE))
    source_bytes = {p: (args.repo / p).read_bytes() for p in source_paths}
    require(production_phase_is_bound(source_bytes[GENERATOR].decode(), source_bytes[SOURCE].decode()),
            'Missing the production village placement call or captured collection transition')
    check_settlement_handoff_source(source_bytes[GENERATOR], source_bytes[HANDOFF])
    check_late_feature_sources(source_bytes[GENERATOR], source_bytes[LATE_FEATURES], source_bytes[POST_SETTLEMENT])
    check_resource_chooser_source(args.repo / GENERATOR, args.repo / CHOOSER)
    check_settlement_resource_bridge_source(args.repo / GENERATOR, args.repo / SETTLEMENT_LOOP, args.repo / RESOURCES)
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {RELEASE_TARGET}\n'
        f'Cargo invocation: --lib --locked --release --target {RELEASE_TARGET}\n'
        + ''.join(f'Production source SHA-256: {path} {hashlib.sha256(data).hexdigest()}\n'
                  for path, data in source_bytes.items())
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    with tempfile.TemporaryDirectory(prefix='release-village-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        index = args.out / 'index'
        capture_index(args, index, env)
        baseline = args.out / 'baseline'
        lean_env = capture_board(args, args.repo, baseline, env, source_bytes, dependencies, tail=True, resources=True)
        compile_board_rules(args, baseline, lean_env)
        shutil.copyfile(index / 'NextIndexSlice.lean', baseline / 'NextIndexSlice.lean')
        compile_proof(args, baseline, lean_env, 'NextIndexSlice', ())
        compile_proof(args, baseline, lean_env, 'BoardVillagePlacementProof', PLACE_THEOREMS)
        compile_proof(args, baseline, lean_env, 'VillageCoverageProof', COVERAGE_THEOREMS)
        check_coverage_mutation(args, lean_env)
        compile_proof(args, baseline, lean_env, 'OuterVillageRng', DRAW_THEOREMS)
        compile_proof(args, baseline, lean_env, 'BoardVillagePlacementRng', SEEDED_THEOREMS)
        for module, theorems in TAIL_PROOFS:
            compile_proof(args, baseline, lean_env, module, theorems)
        compile_square_alias(args, baseline, lean_env)
        for module, theorems in RESOURCE_PROOFS:
            compile_proof(args, baseline, lean_env, module, theorems)
        compile_proof(args, baseline, lean_env, 'VillageBoardKeysProof', BOARD_KEY_THEOREMS)
        compile_proof(args, baseline, lean_env, 'VillagePreservationProof', VILLAGE_PRESERVATION_THEOREMS)
        roll_env = check_rolls(args, commit, source_bytes, env, lean_env, scratch)
        check_choice_models(args, baseline, env, roll_env)
        chooser_env = check_chooser_wiring(args, commit, source_bytes[CHOOSER], env, roll_env, scratch)
        loop_env = check_settlement_resource_loop(args, commit, source_bytes[SETTLEMENT_LOOP], env, chooser_env, scratch)
        bridge_env = check_settlement_resource_bridge(args, commit, source_bytes, env, loop_env, scratch)
        check_post_settlement(args, commit, source_bytes, env, bridge_env, baseline, scratch)
        check_choice_mutations(args, commit, source_bytes, env, scratch)
        check_sequence_mutation(args, lean_env)
        compile_handoff_alias(args, baseline, lean_env)
        compile_proof(args, baseline, lean_env, 'SettlementHandoffProof', HANDOFF_THEOREMS)
        check_mutations(args, commit, source_bytes, env, dependencies, scratch)
        check_tail_mutation(args, commit, source_bytes, env, dependencies, scratch)
        check_late_feature_mutation(args, commit, source_bytes, env, dependencies, scratch)
        check_square_mutation(args, commit, source_bytes, env, dependencies, scratch)
        check_tile_field_mutations(args, commit, source_bytes, env, dependencies, scratch)
        check_center_mutation(args, commit, source_bytes, env, dependencies, scratch)
        check_handoff_mutations(args, commit, source_bytes, env, dependencies, scratch)
    require(all((args.repo / path).read_bytes() == data for path, data in source_bytes.items()),
            'Production village source changed during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
