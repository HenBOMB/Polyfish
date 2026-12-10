#!/usr/bin/env python3
import argparse
import contextlib
import io
import json
import os
import platform
import shutil
import tempfile
from pathlib import Path

from audit_range_llbc import audit_call, audit_capture, local, must, named, tag
from map_range_slice import main as render_range
from verify_release import SOURCE, TARGET, digest

from verify import check_toolchain, mutate, record_completion, require, run
from verify_capital_release import require_dependencies
from verify_float import compile_module


DIRECTORY = Path(__file__).resolve().parent
ROOTS = ('crate::dotnet_rng::DotNetRandom::next_float', 'crate::dotnet_rng::DotNetRandom::next_range')
THEOREMS = {f'PolyfishNextFloat.{name}' for name in (
    'nextFloat_valid', 'exact_state_projection', 'maximum_integer_sample_rounds_to_one',
)}
CONTROL = 'Unexpected next_float control flow or storage lifetime sequence'


def audit_next_float(capture):
    module = json.loads(capture.read_bytes())['translated']
    functions = module['fun_decls']
    wrapper = named(functions, module['crate_name'], 'next_float')
    sample = named(functions, module['crate_name'], 'sample')
    must(wrapper['item_meta']['span']['Untagged']['data']['file_id']
         == sample['item_meta']['span']['Untagged']['data']['file_id'],
         'Expected next_float and verified sample in the same captured production file')
    signature = wrapper['signature']
    (receiver,), (sample_receiver,) = signature['inputs'], sample['signature']['inputs']
    receiver_kind, receiver_schema = tag(receiver)
    ret_kind, ret_schema = tag(signature['output'])
    must(not signature['is_unsafe'] and signature['abi'] == 'Rust' and not signature['is_variadic']
         and receiver_kind == 'Value' and tag(receiver_schema[1])[0] == 'Ref'
         and receiver_schema[1]['Ref'][2] == 'Mut' and sample_receiver == {'Deduplicated': receiver_schema[0]}
         and ret_kind == 'Value' and ret_schema[1] == {'Scalar': {'Float': 'F32'}},
         'Expected safe Rust next_float with a mutable RNG receiver and a binary32 result')
    body = wrapper['body']['Structured']
    kinds = [s['kind'] for s in body['body']['statements']]
    must(len(kinds) == 10 and kinds[:3] == [{'StorageLive': i} for i in (0, 2, 3)]
         and kinds[5] == {'StorageDead': 3}
         and kinds[7:] == [{'StorageDead': 2}, {'StorageDead': 1}, 'Return'], CONTROL)
    dest_ref, borrow = kinds[3]['Assign']
    deref_of, projection = borrow['Ref']['place']['kind']['Projection']
    must(local(dest_ref) == 3 and borrow['Ref']['kind'] == 'TwoPhaseMut'
         and local(deref_of) == 1 and projection == 'Deref', 'Unexpected RNG receiver borrow')
    call = kinds[4]['Call']
    audit_call(call, sample['def_id'])
    must(local(call['dest']) == 2 and local(call['call']['args'][0]['Move']) == 3,
         'Expected exactly one sample call on the borrowed RNG')
    dest, rhs = kinds[6]['Assign']
    op, operand = rhs['UnaryOp']
    must(local(dest) == 0 and op == {'Cast': {'Scalar': {'Float': 'F32'}}}
         and tag(operand)[0] == 'Move' and local(operand['Move']) == 2, 'Unexpected binary32 return cast')


def capture(args, crate, dest, env):
    dest.mkdir()
    llbc = dest / 'NextFloat.llbc'
    options = ['--lib', '--locked', '--release', '--target', TARGET]
    if args.offline:
        options.append('--offline')
    roots = [arg for path in ROOTS for arg in ('--start-from', path)]
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 *roots, '--dest-file', llbc, '--', *options], crate, env, log)
    require(rc == 0 and llbc.is_file(), f'Release production next_float capture failed: {log}')
    return llbc


def bind_sample(args, crate, llbc):
    source = crate / SOURCE.relative_to('polyfish-rs')
    audit_capture(llbc, source, relative_to=crate, profile='release', target=TARGET, crate_name='polyfish')
    log = llbc.parent / 'capture.llbc.txt'
    rc, raw = run([args.aeneas / 'charon', 'pretty-print', '--hide-storage-statements', llbc], crate, log=log)
    require(rc == 0, f'Could not read the captured release sample instructions: {log}')
    proof = args.range / 'float-proof'
    rendered = io.StringIO()
    with contextlib.redirect_stdout(rendered):
        render_range(raw, (proof / 'rng.llbc.txt').read_text(), profile='release')
    require(rendered.getvalue() == (proof / 'CapturedFloatRange.lean').read_text(),
            'The captured sample differs from the checked release binary64 model')
    (llbc.parent / 'capture.json').write_text(json.dumps({
        'target': TARGET, 'profile': 'release', 'source_sha256': digest(source), 'llbc_sha256': digest(llbc),
    }, indent=2) + '\n')


def check_mutation(args, commit, source_bytes, env, scratch):
    mutated = scratch / 'mutant'
    original = b'        self.sample() as f32\n'
    mutate(args.repo, commit, mutated, source_bytes, args.out, source_path=SOURCE,
           boundary=original, replacement=b'        self.internal_sample();\n' + original)
    crate = mutated / 'polyfish-rs'
    llbc = capture(args, crate, args.out / 'mutation', env)
    bind_sample(args, crate, llbc)
    try:
        audit_next_float(llbc)
    except ValueError as error:
        require(str(error) == CONTROL, f'Wrong extra-draw mutation result: {error}')
        (llbc.parent / 'validator.log').write_text(f'Rejected extra next_float draw: {error}\n')
        print(f'Rejected extra next_float draw: {error}', flush=True)
    else:
        raise SystemExit('The next_float validator accepted the extra RNG draw')


def main():
    parser = argparse.ArgumentParser(description='Check the production next_float draw in Cargo release on x86-64 Linux')
    for name in ('repo', 'out', 'aeneas', 'lean', 'mathlib', 'rng', 'range'):
        parser.add_argument(f'--{name}', required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The next_float gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The next_float gate requires default Cargo and compiler environment settings')
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.repo / SOURCE
    source_bytes = source.read_bytes()
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    dependencies = require_dependencies(args, commit)
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n'
        f'Production source SHA-256: {digest(source)}\n'
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    mathlib = args.mathlib / '.lake'
    lean_paths = [args.out, *dependencies, args.aeneas / 'backends/lean/.lake/build/lib/lean',
                  mathlib / 'build/lib/lean', *sorted((mathlib / 'packages').glob('*/.lake/build/lib/lean'))]
    lean_env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, lean_paths)))
    with tempfile.TemporaryDirectory(prefix='release-next-float-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        crate = args.repo / 'polyfish-rs'
        baseline = capture(args, crate, args.out / 'baseline', env)
        bind_sample(args, crate, baseline)
        audit_next_float(baseline)
        shutil.copyfile(DIRECTORY / 'NextFloatProof.lean', args.out / 'NextFloatProof.lean')
        compile_module(args, lean_env, args.out, 'NextFloatProof', THEOREMS)
        check_mutation(args, commit, source_bytes, env, scratch)
    require(source.read_bytes() == source_bytes, 'Production next_float source changed during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
