import json
import tempfile
import unittest
from pathlib import Path

import verify_board_init_release as board_init
import verify_capital_writes_release as capital_writes
import verify_start_board_release as start_board
import verify_structure_materialization_release as materialization
import verify_structure_tag_release as structure_tag
from verify_capital_release import RELEASE_CHECKS, TARGET


CAPTURES = (
    (board_init, board_init.ROOTS),
    (capital_writes, tuple(f'{capital_writes.ROOT}::{entry}' for entry in ('stamp_capitals', 'mark_capitals'))),
    (structure_tag, (structure_tag.ROOT,)),
    (materialization, (materialization.ROOT,)),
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
