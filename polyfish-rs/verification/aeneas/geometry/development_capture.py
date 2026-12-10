import json
import os
import sys

from verify import require


DEVELOPMENT_TARGET = 'x86_64-unknown-linux-gnu'
DEVELOPMENT_CHECKS = {'ub_checks': True, 'overflow_checks': True, 'contract_checks': False}
COMPILER_OVERRIDES = {
    'CARGO_BUILD_TARGET', 'CARGO_BUILD_RUSTFLAGS', 'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS',
    'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER',
    'CARGO_BUILD_RUSTC', 'CARGO_BUILD_RUSTC_WRAPPER', 'CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER',
}
DEV_OUTPUT_OVERRIDES = {'CARGO_PROFILE_DEV_DEBUG', 'CARGO_PROFILE_DEV_INCREMENTAL', 'CARGO_TARGET_DIR'}


def check_native_capture_environment(env):
    require(sys.platform == 'linux' and os.uname().machine == 'x86_64',
            f'The development proof gate requires a native {DEVELOPMENT_TARGET} host')
    overrides = sorted(name for name in env if name in COMPILER_OVERRIDES
                       or (name.startswith(('CARGO_TARGET_', 'CARGO_PROFILE_')) and name not in DEV_OUTPUT_OVERRIDES))
    require(not overrides, f'The development proof gate rejects Cargo target, profile or compiler overrides: {overrides}')


def audit_native_development_capture(llbc, *, crate_name='polyfish'):
    data = json.loads(llbc.read_bytes())
    model = data.get('translated')
    require(data.get('has_errors') is False and isinstance(model, dict)
            and model.get('preset') == 'Aeneas' and model.get('crate_name') == crate_name,
            f'Expected complete Aeneas LLBC for {crate_name}: {llbc}')
    targets = model.get('target_information')
    check = f'Expected one native 64-bit {DEVELOPMENT_TARGET} capture: {llbc}'
    require(isinstance(targets, list) and len(targets) == 1 and isinstance(targets[0], dict), check)
    target = targets[0]
    details = target.get('value')
    require(target.get('key') == DEVELOPMENT_TARGET and isinstance(details, dict)
            and details.get('target_pointer_size') == 8 and details.get('is_little_endian') is True, check)
    require(model.get('runtime_checks') == DEVELOPMENT_CHECKS, 'Expected the checked Cargo development capture')
    return model
