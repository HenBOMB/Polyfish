import sys
from pathlib import Path

from verify import require, run


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rng.verify_release import RELEASE_CHECKS, TARGET  # noqa: E402


def capture_release(args, crate, dest, env, model, entry, *, additional_targets=(), opaque=()):
    dest.mkdir()
    llbc = dest / f'{model}.llbc'
    options = ['--lib', '--locked', '--release', '--target', TARGET]
    if args.offline:
        options.append('--offline')
    roots = [arg for target in (entry, *additional_targets) for arg in ('--start-from', target)]
    roots.extend(arg for target in opaque for arg in ('--opaque', target))
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *roots, '--dest-file', llbc, '--', *options], crate, env, log)
    require(rc == 0 and llbc.is_file(), f'Production release capture failed: {log}')
    return llbc
