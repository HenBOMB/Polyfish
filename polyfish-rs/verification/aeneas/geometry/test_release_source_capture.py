import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import verify_board_init_release as board_init
import verify_board_tiles_dense_release as board_tiles
import verify_capital_writes_release as capital_writes
import verify_start_board_release as start_board
import verify_structure_materialization_release as materialization
import verify_structure_tag_release as structure_tag
import verify_village_release as village
from render_post_settlement import EXPECTED_EXTERNALS, render_post_settlement
from verify_capital_release import RELEASE_CHECKS, TARGET
from verify_quota import quota_mismatch


CAPTURES = (
    (board_init, board_init.ROOTS),
    (board_tiles, board_tiles.ROOTS),
    (capital_writes, tuple(f'{capital_writes.ROOT}::{entry}' for entry in ('stamp_capitals', 'mark_capitals'))),
    (structure_tag, (structure_tag.ROOT,)),
    (materialization, tuple(materialization.ROOT_SOURCES)),
    (start_board, tuple(f'crate::{entry}' for entry in start_board.FUNCTIONS)),
)


class QuotaMutationTest(unittest.TestCase):
    def test_only_accepts_the_intended_one_fruit_obligation(self):
        for module, goal in (
            ('StartPlan', '{ resource := ResourceType.Fruit, count := 1#i32 } = quota TribeType.Imperius'),
            ('QuotaProof', 'TribeType.Imperius = TribeType.Zebasi'),
        ):
            with self.subTest(module=module):
                prefix = f'{module}.lean:80:15: error: '
                mismatch = (prefix + 'Application type mismatch: The argument\n  rfl\nhas type\n  ?a = ?a\n'
                            + f'but is expected to have type\n  {goal}\nin the application\n  ne rfl\n')
                self.assertTrue(quota_mismatch(mismatch, module, 78, 90))
                self.assertFalse(quota_mismatch(mismatch, module, 81, 90))
                for error in (prefix + 'maximum number of heartbeats reached',
                              mismatch.replace(goal, 'True = False'), mismatch + 'error: timeout'):
                    self.assertFalse(quota_mismatch(error, module, 78, 90))


class ReleaseSourceCaptureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.crate = Path(temp.name).resolve() / 'polyfish-rs'
        self.crate.mkdir()

    def fixture(self, gate, roots):
        def source(entry):
            if gate is start_board:
                return start_board.FUNCTIONS[entry.removeprefix('crate::')]
            if gate is materialization:
                return materialization.ROOT_SOURCES[entry]
            return gate.SOURCE

        sources = {p: str(p).encode('utf-8') for p in gate.SOURCES}
        files = [
            {
                'id': number,
                'name': {'Local': str(path.relative_to('polyfish-rs'))},
                'contents': data.decode('utf-8'),
            }
            for number, (path, data) in enumerate(sources.items())
        ]
        files.append({'id': len(files), 'name': {'Local': '/rustc/library/core/src/lib.rs'}, 'contents': None})
        files.append({'id': len(files), 'name': {'Local': '/rustc/library/core/src/hint.rs'}})
        model = {
            'preset': 'Aeneas', 'crate_name': 'polyfish',
            'target_information': [{'key': TARGET, 'value': {'target_pointer_size': 8}}],
            'runtime_checks': RELEASE_CHECKS, 'files': files,
            'fun_decls': [
                {'body': {'Structured': {}},
                 'item_meta': {'name': [{'Ident': [part, 0]} for part in ('polyfish', *entry.split('::')[1:])],
                               'span': {'Untagged': {'data': {'file_id': gate.SOURCES.index(source(entry))}}}}}
                for entry in roots
            ],
        }
        return model, sources

    def audit(self, gate, model, sources):
        output = self.crate / gate.MODEL
        output.mkdir(exist_ok=True)
        llbc = output / f'{gate.MODEL}.llbc'
        llbc.write_text(json.dumps({'has_errors': False, 'translated': model}))
        gate.audit_capture(self.crate, llbc, sources)
        return output / 'capture.json'

    def test_accepts_missing_or_null_contents_for_optional_standard_library_sources(self):
        for gate, roots in CAPTURES:
            with self.subTest(gate=gate.MODEL):
                model, sources = self.fixture(gate, roots)
                self.assertTrue(self.audit(gate, model, sources).is_file())

    def test_requires_the_captured_structure_insert(self):
        model, sources = self.fixture(materialization, (materialization.ROOT,))
        with self.assertRaisesRegex(SystemExit, 'Expected one captured .*::insert_structure'):
            self.audit(materialization, model, sources)

    def test_requires_the_captured_final_structure_frame_body(self):
        roots = (materialization.ROOT, materialization.INSERT_ROOT)
        model, sources = self.fixture(materialization, roots)
        with self.assertRaisesRegex(SystemExit, 'Expected one captured .*::preserve'):
            self.audit(materialization, model, sources)
        model, sources = self.fixture(materialization, (*roots, materialization.FRAME_ROOT))
        model['fun_decls'][-1]['body'] = None
        with self.assertRaisesRegex(SystemExit, 'Expected an executable captured .*::preserve'):
            self.audit(materialization, model, sources)

    def test_requires_the_dense_insert_body(self):
        model, sources = self.fixture(board_tiles, board_tiles.ROOTS)
        model['fun_decls'][-1]['body'] = None
        with self.assertRaisesRegex(SystemExit, 'Expected one executable production .*::insert'):
            self.audit(board_tiles, model, sources)

    def test_requires_dense_capture_target_and_release_checks(self):
        model, sources = self.fixture(board_tiles, board_tiles.ROOTS)
        target = model['target_information'][0]
        with self.assertRaisesRegex(SystemExit, 'Expected a 64-bit x86_64-unknown-linux-gnu capture'):
            self.audit(board_tiles, dict(model, target_information=[dict(target, key='aarch64-apple-darwin')]), sources)
        with self.assertRaisesRegex(SystemExit, 'Unexpected release runtime checks'):
            self.audit(board_tiles, dict(model, runtime_checks=dict(RELEASE_CHECKS, overflow_checks=True)), sources)

    def test_rejects_missing_null_and_different_contents_for_each_required_source(self):
        for gate, roots in CAPTURES:
            model, sources = self.fixture(gate, roots)
            for i, path in enumerate(gate.SOURCES):
                entry = model['files'][i]
                missing_contents = {key: value for key, value in entry.items() if key != 'contents'}
                for case, changed in (
                    ('missing entry', None), ('missing contents', missing_contents),
                    ('null contents', dict(entry, contents=None)), ('altered contents', dict(entry, contents='different source')),
                ):
                    with self.subTest(gate=gate.MODEL, path=path, case=case):
                        model['files'][i] = changed
                        with self.assertRaises(SystemExit) as failure:
                            self.audit(gate, model, sources)
                        self.assertEqual(str(failure.exception), f'Captured source mismatch: {path}')
                model['files'][i] = entry


class DenseBoardWrapperBindingTest(unittest.TestCase):
    def test_requires_the_reviewed_default_and_dense_forwarding(self):
        wrapper = Path(__file__).resolve().parents[4] / board_tiles.WRAPPER
        original = wrapper.read_bytes()
        board_tiles.audit_wrapper(original)
        for before, after in (
            (b'Storage::Indexed(indexed::empty())', b'Storage::Ordered(IndexMap::new())'),
            (b'indexed::get(tiles, *key)', b'indexed::get(tiles, 0)'),
            (b'indexed::get_mut(tiles, *key)', b'indexed::get_mut(tiles, 0)'),
            (b'indexed::insert(tiles, key, tile)', b'indexed::insert(tiles, 0, tile)'),
        ):
            with self.subTest(before=before):
                self.assertEqual(original.count(before), 1)
                with self.assertRaisesRegex(SystemExit, 'Reviewed BoardTiles dense forwarding changed'):
                    board_tiles.audit_wrapper(original.replace(before, after))
        with self.assertRaisesRegex(SystemExit, 'Reviewed BoardTiles dense forwarding changed'):
            board_tiles.audit_wrapper(original + b'\nconst OUTSIDE_TEST_SCOPE: bool = true;\n')


class StartBoardGeneratorBindingTest(unittest.TestCase):
    def test_requires_the_production_seed_map_inputs_draw_and_tag(self):
        source = Path(__file__).resolve().parents[4] / start_board.MAPGEN_SOURCE
        start_board.check_generator_call(source)
        original = source.read_text()
        with tempfile.TemporaryDirectory() as temp:
            fixture = Path(temp) / source.name
            for before, after in (
                ('mod start_board;', 'mod other_start_board;'),
                ('start_board::rng_seed(settings.seed)', 'start_board::rng_seed(0)'),
                ('settings.map_type,\n        &settings.tribes,', 'MapType::Drylands,\n        &settings.tribes,'),
                ('&mut |low, high| rng.next_range(low, high)', '&mut |low, _| low'),
                ('&|| "capital".to_string(),', '&|| "village".to_string(),'),
            ):
                with self.subTest(before=before):
                    self.assertIn(before, original)
                    fixture.write_text(original.replace(before, after, 1))
                    with self.assertRaises(SystemExit):
                        start_board.check_generator_call(fixture)


class FinalStructureFrameBindingTest(unittest.TestCase):
    def test_requires_the_reviewed_return_and_starting_board_continuation(self):
        repo = Path(__file__).resolve().parents[4]
        generator = (repo / materialization.GENERATOR).read_bytes()
        frame = (repo / materialization.FRAME_SOURCE).read_bytes()
        for original, before, after, audit, diagnostic in (
            (generator, b'board::prepare(settings, profile, layout, &capitals, symmetric)',
             b'board::prepare(settings, profile, board::Layout::new(0), &capitals, symmetric)',
             materialization.audit_generator_source, 'Reviewed generator materialization source changed'),
            (generator, b'capitals.push(Coords::from_index(index, size));',
             b'capitals.push(Coords::from_index(0, size));',
             materialization.audit_generator_source, 'Reviewed generator materialization source changed'),
            (frame, b'    finish();\n    structures', b'    structures',
             materialization.audit_frame_source, 'Reviewed final structure-field frame source changed'),
        ):
            with self.subTest(before=before):
                audit(original)
                self.assertEqual(original.count(before), 1)
                with self.assertRaisesRegex(SystemExit, diagnostic):
                    audit(original.replace(before, after))


class PostSettlementRenderingTest(unittest.TestCase):
    def test_requires_matching_shared_semantics_and_exact_external_set(self):
        header = 'module\npublic import Aeneas\n@[expose] public section\nnamespace polyfish\n'
        shared_definition = '/-- [polyfish::mapgen::GenTile] -/\ndef mapgen.GenTile := Unit\n\n'
        externals = ''.join(f'/-- [external {index}] -/\naxiom {signature}\n\n'
                            for index, signature in enumerate(sorted(EXPECTED_EXTERNALS)))
        root = (
            '/-- [polyfish::mapgen::post_settlement::run]:\n    Source: fixture -/\n'
            'def mapgen.post_settlement.run := do\n'
            '  let board ← mapgen.settlement_resources.visit_all\n'
            '  mapgen.post_settlement.place_features board\n\n'
        )
        generated = header + shared_definition + externals + root + 'end polyfish\n'
        shared = header + shared_definition + 'end polyfish\n'
        linked = render_post_settlement(generated, shared)
        self.assertIn('  let board ← visitAll\n  placeFeatures board', linked)
        self.assertNotIn('axiom ', linked)
        with self.assertRaisesRegex(ValueError, 'Previously captured definition changed'):
            render_post_settlement(generated, shared.replace(':= Unit', ':= Bool'))
        with self.assertRaisesRegex(ValueError, 'seven external declarations'):
            render_post_settlement(generated.replace('axiom dotnet_rng.DotNetRandom : Type',
                                                     'axiom unreviewed : Type'), shared)


class ResourceChooserCallerScopeTest(unittest.TestCase):
    def test_chooser_source_shape_does_not_establish_reachability(self):
        repo = Path(__file__).resolve().parents[4]
        generator = (repo / village.GENERATOR).read_bytes()
        beginning = b'    rng = post_settlement::run(\n'
        following = b'    // --- Symmetric Map Preset'
        self.assertEqual(generator.count(beginning), 1)
        self.assertEqual(generator.count(following), 1)
        disabled = generator.replace(beginning, b'    if false {\n' + beginning, 1)
        disabled = disabled.replace(following, b'    }\n\n' + following, 1)
        with tempfile.TemporaryDirectory() as temp:
            fixture = Path(temp) / 'mapgen.rs'
            fixture.write_bytes(disabled)
            village.check_resource_chooser_source(fixture, repo / village.CHOOSER)
            village.check_settlement_resource_bridge_source(fixture, repo / village.SETTLEMENT_LOOP, repo / village.RESOURCES)
        with self.assertRaisesRegex(SystemExit, 'Reviewed generator materialization source changed'):
            materialization.audit_generator_source(disabled)

    def test_release_source_checks_bind_chooser_radius_flags_and_output(self):
        repo = Path(__file__).resolve().parents[4]
        with tempfile.TemporaryDirectory() as temp:
            fixture = Path(temp)
            generator = fixture / 'mapgen.rs'
            chooser = fixture / 'resource_chooser.rs'
            loop = fixture / 'settlement_resources.rs'
            continuation = fixture / 'post_settlement.rs'
            sources = {
                generator: (repo / village.GENERATOR).read_text(),
                chooser: (repo / village.CHOOSER).read_text(),
                loop: (repo / village.SETTLEMENT_LOOP).read_text(),
                continuation: (repo / village.POST_SETTLEMENT).read_text(),
            }
            for path, source in sources.items():
                path.write_text(source)
            village.check_resource_chooser_source(generator, chooser)
            cases = (
                (chooser, 'get_square_indices(center, 1, width)', 'get_square_indices(center, 2, width)'),
                (chooser, 'counted(primary, "fruit", inner)', 'inner'),
                (chooser, '_ => "crop",', '_ => "village",'),
                (chooser, 'value.as_str() == primary', 'value.as_str() != primary'),
                (chooser, 'Some(String::from(value))', 'Some(String::from("capital"))'),
                (chooser, 'resource_probability::capped(fruit, *count, count_fruit)', 'fruit'),
                (loop, 'resource_chooser::prepare(map, center, width, primary)',
                 'resource_chooser::prepare(map, center + 1, width, primary)'),
                (loop, 'resource_chooser::choose(rng,', 'resource_chooser::choose(other_rng,'),
                (generator, 'shape_water,\n        rng,\n    );', 'shape_water,\n        other_rng,\n    );'),
                (continuation, 'settlement_resources::visit_all(map, village_map, tile_count, size, &mut rng);',
                 'settlement_resources::visit_all(map, village_map, tile_count, size, &mut other_rng);'),
            )
            for path, before, after in cases:
                with self.subTest(before=before):
                    original = sources[path]
                    self.assertEqual(original.count(before), 1)
                    path.write_text(original.replace(before, after, 1))
                    with self.assertRaisesRegex(ValueError, 'resource (preparation and chooser|chooser wiring)|visit-loop call site|settlement visit call'):
                        village.check_resource_chooser_source(generator, chooser)
                    path.write_text(original)

    def test_release_source_checks_bind_explicit_borrows_and_reference_dispatch(self):
        repo = Path(__file__).resolve().parents[4]
        with tempfile.TemporaryDirectory() as temp:
            loop = Path(temp) / 'settlement_resources.rs'
            writer = Path(temp) / 'resources.rs'
            continuation = Path(temp) / 'post_settlement.rs'
            generator = repo / village.GENERATOR
            loop.write_bytes((repo / village.SETTLEMENT_LOOP).read_bytes())
            writer.write_bytes((repo / village.RESOURCES).read_bytes())
            continuation.write_bytes((repo / village.POST_SETTLEMENT).read_bytes())
            village.check_settlement_resource_bridge_source(generator, loop, writer)
            for path, before, after, diagnostic in (
                (loop, 'resources::visit_settlement_with_roll(', 'resources::visit_settlement(', 'visit-loop call site'),
                (writer, 'chooser.roll(rng, count, inner, tile.terrain_type)',
                 'chooser.roll(rng, &mut 0, inner, tile.terrain_type)', 'explicit borrow dispatch changed'),
            ):
                with self.subTest(path=path.name):
                    original = path.read_text()
                    self.assertEqual(original.count(before), 1)
                    path.write_text(original.replace(before, after, 1))
                    with self.assertRaisesRegex(ValueError, diagnostic):
                        village.check_settlement_resource_bridge_source(generator, loop, writer)
                    path.write_text(original)


class MaterializationCallbackBindingTest(unittest.TestCase):
    def test_requires_reviewed_generator_source_around_insert_callback(self):
        source = Path(__file__).resolve().parents[4] / materialization.GENERATOR
        original = source.read_bytes()
        materialization.audit_generator_source(original)
        materialization.audit_generator_source(original + b'\n// Additional test notes.\n')
        call = b'    materialize::visit_materialization(\n'
        write = b'materialize::insert_structure(tile.idx, structure,'
        suffix = b'    let layout = final_structure_frame::preserve('
        for before, after in (
            (write, b'materialize::insert_structure(0, structure,'),
            (b'layout.push(state, building, resource);', b'layout.push(state, None, resource);'),
            (call, b'    #[cfg(any())]\n' + call),
            (call, b'    layout.push(TileState::default(), None, None);\n' + call),
            (suffix, b'    let layout = board::Layout::new(0);\n' + suffix),
        ):
            with self.subTest(after=after):
                self.assertEqual(original.count(before), 1)
                with self.assertRaisesRegex(SystemExit, 'Reviewed generator materialization source changed'):
                    materialization.audit_generator_source(original.replace(before, after, 1))

    def test_requires_reviewed_structure_slot_and_order_writes(self):
        original = (Path(__file__).resolve().parents[4] / materialization.LAYOUT_SOURCE).read_bytes()
        materialization.audit_layout_source(original)
        for before, after in (
            (b'self.structures.push(Some(Some(item)));', b'self.structures.push(None);'),
            (b'self.structure_order.push(key);', b'self.structure_order.push(0);'),
        ):
            with self.subTest(after=after):
                self.assertEqual(original.count(before), 1)
                with self.assertRaisesRegex(SystemExit, 'Reviewed board layout materialization source changed'):
                    materialization.audit_layout_source(original.replace(before, after, 1))


class StringEqualityModelTest(unittest.TestCase):
    def test_replaces_only_the_pinned_equality_declaration(self):
        source = f'{structure_tag.STR_EQ}\n\ndef other := true\n'
        self.assertEqual(structure_tag.model_byte_equality(source),
                         source.replace('\naxiom ', '\ndef ').replace(
                             'Result Bool\n', 'Result Bool := fun a b => ok (decide (a = b))\n'))

    def test_rejects_missing_duplicate_or_unmodeled_operations(self):
        equality = structure_tag.STR_EQ
        for source in ('', f'{equality}\n{equality}', equality.replace('Result Bool', 'Result U8'),
                       f'{equality}\naxiom other : Bool', f'{equality}\nopaque other : Bool',
                       f'{equality}\ndef other : Bool := sorry'):
            with self.subTest(source=source), self.assertRaises(SystemExit):
                structure_tag.model_byte_equality(source)

    def test_string_view_requires_exact_declaration_and_allows_only_two_models(self):
        header = 'public import Aeneas\n'
        both = f'{header}{materialization.STRING_VIEW}\n\n{structure_tag.STR_EQ}\n'
        modeled = materialization.model_string_view(both)
        self.assertIn('public import StringByteView\n', modeled)
        self.assertIn('def alloc.string.String.as_str : String → Result Str := PolyfishStringView.view', modeled)
        self.assertIn('ok (decide (a = b))', modeled)
        for invalid in (both + materialization.STRING_VIEW, both + '\naxiom other : Bool',
                        both.replace(materialization.STRING_VIEW, ''), both.replace(header, '')):
            with self.subTest(source=invalid), self.assertRaises(SystemExit):
                materialization.model_string_view(invalid)


if __name__ == '__main__':
    unittest.main()
