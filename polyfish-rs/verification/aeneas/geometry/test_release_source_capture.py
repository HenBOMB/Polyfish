import json
import tempfile
import unittest
from pathlib import Path

import verify_board_tiles_dense_release as board_tiles
from release_capture import RELEASE_CHECKS, TARGET


class ReleaseSourceCaptureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.crate = Path(temp.name).resolve() / 'polyfish-rs'
        self.crate.mkdir()

    def fixture(self):
        sources = {p: str(p).encode('utf-8') for p in board_tiles.SOURCES}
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
                {
                    'body': {'Structured': {}},
                    'item_meta': {
                        'name': [{'Ident': [part, 0]} for part in ('polyfish', *entry.split('::')[1:])],
                        'span': {'Untagged': {'data': {'file_id': 0}}},
                    },
                }
                for entry in board_tiles.ROOTS
            ],
        }
        return model, sources

    def audit(self, model, sources):
        output = self.crate / board_tiles.MODEL
        output.mkdir(exist_ok=True)
        llbc = output / f'{board_tiles.MODEL}.llbc'
        llbc.write_text(json.dumps({'has_errors': False, 'translated': model}))
        board_tiles.audit_capture(self.crate, llbc, sources)
        return output / 'capture.json'

    def test_accepts_missing_or_null_contents_for_optional_standard_library_sources(self):
        model, sources = self.fixture()
        self.assertTrue(self.audit(model, sources).is_file())

    def test_requires_the_dense_insert_body(self):
        model, sources = self.fixture()
        model['fun_decls'][-1]['body'] = None
        with self.assertRaisesRegex(SystemExit, 'Expected one executable production .*::insert'):
            self.audit(model, sources)

    def test_requires_dense_capture_target_and_release_checks(self):
        model, sources = self.fixture()
        target = model['target_information'][0]
        with self.assertRaisesRegex(SystemExit, 'Expected a 64-bit x86_64-unknown-linux-gnu capture'):
            self.audit(dict(model, target_information=[dict(target, key='aarch64-apple-darwin')]), sources)
        with self.assertRaisesRegex(SystemExit, 'Unexpected release runtime checks'):
            self.audit(dict(model, runtime_checks=dict(RELEASE_CHECKS, overflow_checks=True)), sources)

    def test_rejects_missing_null_and_different_contents_for_each_required_source(self):
        model, sources = self.fixture()
        for i, path in enumerate(board_tiles.SOURCES):
            entry = model['files'][i]
            missing_contents = {key: value for key, value in entry.items() if key != 'contents'}
            for case, changed in (
                ('missing entry', None), ('missing contents', missing_contents),
                ('null contents', dict(entry, contents=None)), ('altered contents', dict(entry, contents='different source')),
            ):
                with self.subTest(path=path, case=case):
                    model['files'][i] = changed
                    with self.assertRaises(SystemExit) as failure:
                        self.audit(model, sources)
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


if __name__ == '__main__':
    unittest.main()
