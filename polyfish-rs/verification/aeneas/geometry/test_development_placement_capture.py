import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import development_capture as development
import verify_village_placement as placement


class DevelopmentPlacementCaptureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name).resolve()
        self.llbc = self.repo / 'capture.llbc'
        files = []
        for path in placement.CAPTURE_SOURCES:
            file = self.repo / path
            file.parent.mkdir(parents=True, exist_ok=True)
            source = f'{path}\r\n'
            file.write_bytes(source.encode('utf-8'))
            files.append({'name': {'Local': str(path.relative_to('polyfish-rs'))}, 'contents': source})
        files.extend((
            {'name': {'Local': '/rustc/library/core/src/hint.rs'}},
            {'name': {'Local': '/rustc/library/core/src/lib.rs'}, 'contents': None},
        ))
        self.model = {
            'preset': 'Aeneas', 'crate_name': 'polyfish',
            'target_information': [{'key': 'x86_64-unknown-linux-gnu',
                                    'value': {'target_pointer_size': 8, 'is_little_endian': True}}],
            'runtime_checks': {'ub_checks': True, 'overflow_checks': True, 'contract_checks': False},
            'files': files,
        }

    def audit(self, model=None, *, has_errors=False):
        translated = self.model if model is None else model
        self.llbc.write_text(json.dumps({'has_errors': has_errors, 'translated': translated}))
        placement.audit_development_capture(self.repo, self.llbc)

    def test_requires_exact_native_target(self):
        self.audit()
        native = self.model['target_information'][0]
        for targets in (
            None, [], [None], [native, native], [{}], [{'key': None, 'value': native['value']}],
            [dict(native, key='x86_64-unknown-linux-musl')],
            [dict(native, key='aarch64-unknown-linux-gnu')],
            [dict(native, value=None)], [dict(native, value={})],
            [dict(native, value={'target_pointer_size': 4, 'is_little_endian': True})],
            [dict(native, value={'target_pointer_size': 8, 'is_little_endian': False})],
        ):
            with self.subTest(targets=targets), self.assertRaisesRegex(SystemExit, 'one native 64-bit'):
                self.audit(dict(self.model, target_information=targets))
        missing = {key: value for key, value in self.model.items() if key != 'target_information'}
        with self.assertRaisesRegex(SystemExit, 'one native 64-bit'):
            self.audit(missing)
        with self.assertRaisesRegex(SystemExit, 'Expected complete Aeneas LLBC'):
            self.audit(has_errors=True)
        with self.assertRaisesRegex(SystemExit, 'Expected the checked Cargo development capture'):
            self.audit(dict(self.model, runtime_checks=None))

    def test_requires_exact_contents_for_every_source(self):
        self.audit()
        for index, path in enumerate(placement.CAPTURE_SOURCES):
            entry = self.model['files'][index]
            for record in (
                None, {'name': entry['name']}, dict(entry, contents=None),
                dict(entry, contents=entry['contents'].replace('\r\n', '\n')),
            ):
                with self.subTest(path=path, record=record), self.assertRaisesRegex(
                        SystemExit, f'Expected the exact production source: {path}'):
                    model = copy.deepcopy(self.model)
                    model['files'][index] = record
                    self.audit(model)

    def test_rejects_non_native_host_and_target_override(self):
        with patch.object(development.sys, 'platform', 'linux'):
            with patch.object(development.os, 'uname', return_value=SimpleNamespace(machine='x86_64')):
                development.check_native_capture_environment({'CARGO_TARGET_DIR': 'build'})
                for override in (
                    'CARGO_BUILD_TARGET', 'CARGO_BUILD_RUSTFLAGS', 'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS',
                    'CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS', 'CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER',
                    'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER', 'CARGO_BUILD_RUSTC',
                    'CARGO_BUILD_RUSTC_WRAPPER', 'CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER',
                    'CARGO_PROFILE_DEV_OVERFLOW_CHECKS',
                ):
                    with self.subTest(override=override), self.assertRaisesRegex(
                            SystemExit, f'rejects Cargo target, profile or compiler overrides: .*{override}'):
                        development.check_native_capture_environment({override: ''})
            with patch.object(development.os, 'uname', return_value=SimpleNamespace(machine='aarch64')):
                with self.assertRaisesRegex(SystemExit, 'requires a native x86_64'):
                    development.check_native_capture_environment({})


if __name__ == '__main__':
    unittest.main()
