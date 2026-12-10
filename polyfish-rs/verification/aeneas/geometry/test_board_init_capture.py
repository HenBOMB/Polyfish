import json
import tempfile
import unittest
from pathlib import Path

from verify_board_init_release import ROOTS, SOURCE, SOURCES, audit_capture
from verify_capital_release import RELEASE_CHECKS, TARGET


class BoardInitCaptureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.crate = Path(temp.name).resolve() / 'polyfish-rs'
        self.crate.mkdir()
        self.llbc = self.crate / 'InitialBoard.llbc'
        self.sources = {p: str(p).encode('utf-8') for p in SOURCES}
        self.files = [
            {
                'id': number,
                'name': {'Local': str(path.relative_to('polyfish-rs'))},
                'contents': data.decode('utf-8'),
            }
            for number, (path, data) in enumerate(self.sources.items())
        ]
        self.files.append({'id': len(self.files), 'name': {'Local': '/rustc/library/core/src/lib.rs'}, 'contents': None})
        self.files.append({'id': len(self.files), 'name': {'Local': '/rustc/library/core/src/hint.rs'}})
        self.model = {
            'preset': 'Aeneas', 'crate_name': 'polyfish',
            'target_information': [{'key': TARGET, 'value': {'target_pointer_size': 8}}],
            'runtime_checks': RELEASE_CHECKS, 'files': self.files,
            'fun_decls': [
                {'item_meta': {'name': [{'Ident': [part, 0]} for part in ('polyfish', *entry.split('::')[1:])],
                               'span': {'Untagged': {'data': {'file_id': SOURCES.index(SOURCE)}}}}}
                for entry in ROOTS
            ],
        }

    def audit(self):
        self.llbc.write_text(json.dumps({'has_errors': False, 'translated': self.model}))
        audit_capture(self.crate, self.llbc, self.sources)

    def test_accepts_null_contents_for_an_optional_standard_library_source(self):
        self.audit()
        self.assertTrue((self.crate / 'capture.json').is_file())

    def test_rejects_missing_null_and_different_contents_for_each_required_source(self):
        for i, path in enumerate(SOURCES):
            entry = self.files[i]
            missing_contents = {key: value for key, value in entry.items() if key != 'contents'}
            for changed in (None, missing_contents, dict(entry, contents=None), dict(entry, contents='different source')):
                with self.subTest(path=path, changed=changed):
                    self.files[i] = changed
                    with self.assertRaisesRegex(SystemExit, 'Captured source mismatch'):
                        self.audit()
            self.files[i] = entry


if __name__ == '__main__':
    unittest.main()
