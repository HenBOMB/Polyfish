import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import verify_board_init_release as board_init
import verify_capital_writes_release as capital_writes
import verify_start_board_release as start_board
import verify_structure_materialization_release as materialization
import verify_structure_tag_release as structure_tag
import verify_village_release as village
from verify_capital_release import RELEASE_CHECKS, TARGET


CAPTURES = (
    (board_init, board_init.ROOTS),
    (capital_writes, tuple(f'{capital_writes.ROOT}::{entry}' for entry in ('stamp_capitals', 'mark_capitals'))),
    (structure_tag, (structure_tag.ROOT,)),
    (materialization, (materialization.ROOT, materialization.INSERT_ROOT)),
    (start_board, tuple(f'crate::{entry}' for entry in start_board.FUNCTIONS)),
)


class ReleaseSourceCaptureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.crate = Path(temp.name).resolve() / 'polyfish-rs'
        self.crate.mkdir()

    def fixture(self, gate, roots):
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
                {'item_meta': {'name': [{'Ident': [part, 0]} for part in ('polyfish', *entry.split('::')[1:])],
                               'span': {'Untagged': {'data': {'file_id': gate.SOURCES.index(
                                   start_board.FUNCTIONS[entry.removeprefix('crate::')]
                                   if gate is start_board else gate.SOURCE)}}}}}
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


class ResourceChooserCallerScopeTest(unittest.TestCase):
    def test_release_source_checks_do_not_bind_chooser_radius_flags_or_output_tag(self):
        class CaptureRequired(Exception):
            pass

        repo = Path(__file__).resolve().parents[4]
        with tempfile.TemporaryDirectory() as temp, patch.dict(village.os.environ, clear=True):
            fixture = Path(temp)
            shutil.copytree(repo / 'polyfish-rs/src', fixture / 'polyfish-rs/src')
            generator = fixture / village.GENERATOR
            original = generator.read_text()
            (fixture / 'completion.json').write_text(json.dumps(village.completion_record('test-commit')))
            cases = (
                ('unchanged', '', ''),
                ('preparation radius', 'let r1 = get_square(v, 1, size)', 'let r1 = get_square(v, 2, size)'),
                ('primary fruit count flag', 'let count_fruit = primary_res == "fruit" && inner',
                 'let count_fruit = inner'),
                ('farm output tag', 'ResourceType::Crop, tribe, inner), "crop"',
                 'ResourceType::Crop, tribe, inner), "village"'),
                ('missing cap call', 'resource_probability::capped(fp, current_res_count, count_fruit)', 'fp'),
            )
            for index, (case, before, after) in enumerate(cases):
                with self.subTest(case=case):
                    if before:
                        self.assertEqual(original.count(before), 1)
                    generator.write_text(original.replace(before, after, 1) if before else original)
                    args = SimpleNamespace(repo=fixture, out=fixture / f'case-{index}', next_float=fixture)
                    with (
                        patch.object(village.argparse.ArgumentParser, 'parse_args', return_value=args),
                        patch.object(village.platform, 'system', return_value='Linux'),
                        patch.object(village.platform, 'machine', return_value='x86_64'),
                        patch.object(village, 'run', return_value='test-commit'),
                        patch.object(village, 'require_dependencies', return_value=[]),
                        patch.object(village, 'check_toolchain', side_effect=CaptureRequired),
                    ):
                        if case == 'missing cap call':
                            with self.assertRaisesRegex(
                                SystemExit, 'Missing the production probability or preparation call sites',
                            ):
                                village.main()
                        else:
                            with self.assertRaises(CaptureRequired):
                                village.main()


class MaterializationCallbackBindingTest(unittest.TestCase):
    def test_requires_reviewed_generator_source_around_insert_callback(self):
        source = Path(__file__).resolve().parents[4] / materialization.GENERATOR
        original = source.read_bytes()
        materialization.audit_generator_source(original)
        materialization.audit_generator_source(original + b'\n// Additional test notes.\n')
        call = b'    materialize::visit_materialization(\n'
        write = b'game_state.structures.insert(key, value);'
        suffix = b'    // Assign capital_of to tiles\n'
        for before, after in (
            (write, b'game_state.structures.insert(0, value);'),
            (call, b'    #[cfg(any())]\n' + call),
            (call, b'    game_state.structures.insert(0, None);\n' + call),
            (suffix, suffix + b'    game_state.structures.clear();\n'),
        ):
            with self.subTest(after=after):
                self.assertEqual(original.count(before), 1)
                with self.assertRaisesRegex(SystemExit, 'Reviewed generator materialization source changed'):
                    materialization.audit_generator_source(original.replace(before, after, 1))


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
