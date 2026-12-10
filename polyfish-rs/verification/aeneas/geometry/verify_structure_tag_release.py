#!/usr/bin/env python3
import hashlib
import json
import os
import platform
import re
import tempfile
from pathlib import Path

from verify import check_proof, check_toolchain, compile_model, mutate, parse_gate_args, record_completion, require, run
from verify_capital_release import RELEASE_CHECKS, TARGET
from verify_village_placement import compile_proof
from verify_village_release import capture


MODEL = 'StructureTag'
PROOF = 'StructureTagProof'
ROOT = 'crate::mapgen::structure_tag::from_tag'
SOURCE = Path('polyfish-rs/src/mapgen/structure_tag.rs')
SOURCES = (SOURCE, Path('polyfish-rs/src/states.rs'), Path('polyfish-rs/src/types.rs'))
THEOREMS = tuple(f'{PROOF}.{name}' for name in ('from_tag_exact', 'village_constructor'))
STR_EQ = (
    '@[rust_fun "core::str::traits::{core::cmp::PartialEq<str, str>}::eq"]\n'
    'axiom Str.Insts.CoreCmpPartialEqStr.eq : Str → Str → Result Bool'
)
STR_IMPLEMENTATIONS = {
    'traits.rs': '9e4f51a60ae74ad2b6e5ab4718b80cd5d475f0b7b6a050cbf0895c45ed25c998',
    'mod.rs': '1a0eac7b12af204c61537bc46a7a91a1a29b1a62127199fd4ca46f02e113f571',
}


def check_stdlib(args, env):
    sysroot = Path(run(['rustc', '--print', 'sysroot'], args.repo, env))
    directory = sysroot / 'lib/rustlib/src/rust/library/core/src/str'
    for name, expected in STR_IMPLEMENTATIONS.items():
        file = directory / name
        require(file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == expected,
                f'Expected pinned Rust string source for byte equality: {file}')


def audit_capture(crate, llbc, sources):
    data = json.loads(llbc.read_bytes())
    model = data['translated']
    targets = model['target_information']
    require(data['has_errors'] is False and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish',
            f'Expected complete Aeneas LLBC for the production library: {llbc}')
    require(len(targets) == 1 and targets[0]['key'] == TARGET and targets[0]['value']['target_pointer_size'] == 8,
            f'Expected a 64-bit {TARGET} capture: {llbc}')
    require(model['runtime_checks'] == RELEASE_CHECKS, f'Unexpected release runtime checks: {llbc}')
    files = {f['id']: f for f in model['files'] if f and 'Local' in f['name']}
    contents = {(crate / f['name']['Local']).resolve(): f.get('contents') for f in files.values()}
    for path, source in sources.items():
        require(contents.get(crate / path.relative_to('polyfish-rs')) == source.decode('utf-8'),
                f'Captured source mismatch: {path}')
    name = [{'Ident': [part, 0]} for part in ('polyfish', *ROOT.split('::')[1:])]
    functions = [f for f in model['fun_decls'] if f and f['item_meta']['name'] == name]
    require(len(functions) == 1, f'Expected one captured structure tag classifier implementation: {llbc}')
    span = functions[0]['item_meta']['span']['Untagged']['data']
    file = files[span['file_id']]
    require((crate / file['name']['Local']).resolve() == crate / SOURCE.relative_to('polyfish-rs')
            and file.get('contents') == sources[SOURCE].decode('utf-8'),
            f'Expected the classifier in its production source: {llbc}')
    (llbc.parent / 'capture.json').write_text(json.dumps({
        'target': TARGET, 'runtime_checks': model['runtime_checks'],
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'source_sha256': {str(p): hashlib.sha256(data).hexdigest() for p, data in sources.items()},
    }, indent=2) + '\n')


def model_byte_equality(generated):
    require(generated.count(STR_EQ) == 1, 'Expected exactly the reviewed opaque Rust str equality declaration')
    implemented = STR_EQ.replace('axiom ', 'def ') + ' := fun a b => ok (decide (a = b))'
    model = generated.replace(STR_EQ, implemented)
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', model, re.M),
            'Generated structure tag model contains an unmodeled operation')
    return model


def check_capture(args, crate, dest, env, sources):
    llbc = capture(args, crate, dest, env, MODEL, ROOT)
    audit_capture(crate, llbc, sources)
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas release structure tag translation failed: {log}')
    model = dest / f'{MODEL}.lean'
    generated = model.read_text()
    (dest / f'{MODEL}.raw.lean').write_text(generated)
    model.write_text(model_byte_equality(generated))
    return compile_model(dest, args, MODEL)


def main():
    args = parse_gate_args('Check the production structure tag classifier in Cargo release')
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The structure tag gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The structure tag gate requires default Cargo and compiler environment settings')
    sources = {p: (args.repo / p).read_bytes() for p in SOURCES}
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    rust_env, versions = check_toolchain(args)
    check_stdlib(args, rust_env)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n'
        + ''.join(f'Production source SHA-256: {path} {hashlib.sha256(data).hexdigest()}\n'
                  for path, data in sources.items())
        + ''.join(f'Rust core/str/{path} SHA-256: {digest}\n' for path, digest in STR_IMPLEMENTATIONS.items())
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    with tempfile.TemporaryDirectory(prefix='release-structure-tag-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        baseline = args.out / 'baseline'
        lean_env = check_capture(args, args.repo / 'polyfish-rs', baseline, env, sources)
        compile_proof(args, baseline, lean_env, PROOF, THEOREMS)
        mutant = scratch / 'mutant'
        mutate(args.repo, commit, mutant, sources[SOURCE], args.out, source_path=SOURCE,
               boundary=b'"village" | "capital" => StructureType::Village,',
               replacement=b'"village" | "capital" => StructureType::Ruin,')
        changed = {p: (mutant / p).read_bytes() for p in SOURCES}
        require(all(changed[p] == sources[p] for p in SOURCES if p != SOURCE),
                'Commit and working classifier sources differ')
        dest = args.out / 'mutation'
        lean_env = check_capture(args, mutant / 'polyfish-rs', dest, env, changed)
        filename = f'{PROOF}.lean'
        check_proof(dest, filename, (Path(__file__).parent / filename).read_text(), lean_env, args,
                    expected_errors=('unsolved goals', 'StructureType.Ruin'))
    require(all((args.repo / p).read_bytes() == data for p, data in sources.items()),
            'Production structure tag sources changed during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
