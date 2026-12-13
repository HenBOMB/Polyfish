#!/usr/bin/env python3
import hashlib
import json
import os
import platform
import shutil
import tempfile
from pathlib import Path

from verify import check_proof, check_toolchain, compile_model, mutate, parse_gate_args, record_completion, require, run
from verify_capital_release import RELEASE_CHECKS, TARGET
from verify_structure_tag_release import SOURCES as TAG_SOURCES
from verify_structure_tag_release import THEOREMS as TAG_THEOREMS
from verify_structure_tag_release import check_stdlib, model_byte_equality
from verify_village_placement import compile_proof
from verify_village_release import capture


MODEL = 'StructureTag'
PROOF = 'StructureMaterializationProof'
ROOT = 'crate::mapgen::materialize::visit_materialization'
INSERT_ROOT = 'crate::mapgen::materialize::insert_structure'
FRAME_ROOT = 'crate::mapgen::final_structure_frame::preserve'
SOURCE = Path('polyfish-rs/src/mapgen/materialize.rs')
FRAME_SOURCE = SOURCE.with_name('final_structure_frame.rs')
LAYOUT_SOURCE = SOURCE.with_name('board.rs')
GENERATOR = Path('polyfish-rs/src/mapgen.rs')
SOURCES = (SOURCE, FRAME_SOURCE, GENERATOR, *TAG_SOURCES)
ROOT_SOURCES = {ROOT: SOURCE, INSERT_ROOT: SOURCE, FRAME_ROOT: FRAME_SOURCE}
THEOREMS = ('StructureMaterializationProof.visit_exact', 'StructureMaterializationProof.visit_exact_with_invariant')
LOOKUP_THEOREMS = tuple(f'StructureLookupModel.{name}' for name in (
    'lookup_from_empty_unique', 'findStructure_of_event', 'lookup_after_materialization', 'emitted_keys',
))
INSERTION_PROOF = 'StructureInsertionProof'
INSERTION_THEOREMS = tuple(f'{INSERTION_PROOF}.{name}' for name in (
    'insert_some_exact', 'insert_none_exact', 'row_major_keys_unique',
    'row_major_key_at', 'lookup_after_visit', 'lookup_at_classified_row',
))
FRAME_PROOF = 'FinalStructureFrameProof'
FRAME_THEOREMS = tuple(f'{FRAME_PROOF}.{name}' for name in ('preserve_exact', 'preserve_success'))
GENERATOR_TESTS = b'\n#[cfg(test)]\nmod tests {\n'
REVIEWED_GENERATOR = "a4429b51968f63405d095d9bfd753e615cbbd86dd06ba88fc30f078f26667c46"
REVIEWED_FRAME_SOURCE = "035124473d9dfc9c2d241d0c4fbbcb43ee52cba46c465c92a87e5fe1bef5c1fa"
LAYOUT_START = b'\nimpl Layout {\n'
LAYOUT_END = b'\npub(super) fn resource('
REVIEWED_LAYOUT = '1b3c827a6f5fa281c1a5521afbfdd1d81bd78a8c3ba69e2177a086cf7cd0e624'
STRING_VIEW = (
    '@[rust_fun "alloc::string::{alloc::string::String}::as_str"]\n'
    'axiom alloc.string.String.as_str : String → Result Str'
)
STRING_SOURCES = {
    'alloc/src/string.rs': '3c1c4d64fa190307552f809f68841c073777515c224e27a49a521f3d2beab75a',
    'core/src/str/converts.rs': 'ecdc39a4890aff56a75f271e9f11730b905160f6b7e614a822afd43b661cdb74',
}


def model_string_view(generated):
    header = 'public import Aeneas\n'
    require(generated.count(STRING_VIEW) == 1 and generated.count(header) == 1,
            'Expected the reviewed Rust String::as_str declaration and Aeneas import')
    implemented = STRING_VIEW.replace('axiom ', 'def ') + ' := PolyfishStringView.view'
    with_view = generated.replace(STRING_VIEW, implemented).replace(header, header + 'public import StringByteView\n')
    return model_byte_equality(with_view)


def audit_generator_source(generator):
    production, _, _ = generator.partition(GENERATOR_TESTS)
    require(generator.count(GENERATOR_TESTS) == 1 and hashlib.sha256(production).hexdigest() == REVIEWED_GENERATOR,
            'Reviewed generator materialization source changed')


def audit_frame_source(source):
    require(hashlib.sha256(source).hexdigest() == REVIEWED_FRAME_SOURCE,
            'Reviewed final structure-field frame source changed')


def audit_layout_source(source):
    _, start, tail = source.partition(LAYOUT_START)
    body, end, _ = tail.partition(LAYOUT_END)
    require(start and end and source.count(LAYOUT_START) == source.count(LAYOUT_END) == 1
            and hashlib.sha256(body).hexdigest() == REVIEWED_LAYOUT,
            'Reviewed board layout materialization source changed')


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
    for root, source in ROOT_SOURCES.items():
        name = [{'Ident': [part, 0]} for part in ('polyfish', *root.split('::')[1:])]
        functions = [f for f in model['fun_decls'] if f and f['item_meta']['name'] == name]
        require(len(functions) == 1, f'Expected one captured {root}: {llbc}')
        require('Structured' in (functions[0].get('body') or {}),
                f'Expected an executable captured {root}: {llbc}')
        span = functions[0]['item_meta']['span']['Untagged']['data']
        file = files[span['file_id']]
        require((crate / file['name']['Local']).resolve() == crate / source.relative_to('polyfish-rs')
                and file.get('contents') == sources[source].decode('utf-8'),
                f'Expected {root} in its production source: {llbc}')
    (llbc.parent / 'capture.json').write_text(json.dumps({
        'target': TARGET, 'runtime_checks': model['runtime_checks'],
        'llbc_sha256': hashlib.sha256(llbc.read_bytes()).hexdigest(),
        'source_sha256': {str(p): hashlib.sha256(data).hexdigest() for p, data in sources.items()},
    }, indent=2) + '\n')


def check_capture(args, crate, dest, env, sources):
    llbc = capture(args, crate, dest, env, MODEL, ROOT, additional_targets=(INSERT_ROOT, FRAME_ROOT))
    audit_capture(crate, llbc, sources)
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, log)
    require(rc == 0, f'Aeneas materialization translation failed: {log}')
    model = dest / f'{MODEL}.lean'
    generated = model.read_text()
    (dest / f'{MODEL}.raw.lean').write_text(generated)
    model.write_text(model_string_view(generated))
    shutil.copyfile(Path(__file__).with_name('StringByteView.lean'), dest / 'StringByteView.lean')
    compile_model(dest, args, 'StringByteView')
    lean_env = compile_model(dest, args, MODEL)
    compile_proof(args, dest, lean_env, 'StructureTagProof', TAG_THEOREMS)
    return lean_env


def main():
    args = parse_gate_args('Check production structure materialization in Cargo release')
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            f'The structure materialization gate requires a native {TARGET} host')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ),
            'The structure materialization gate requires default Cargo and compiler environment settings')
    sources = {p: (args.repo / p).read_bytes() for p in SOURCES}
    audit_generator_source(sources[GENERATOR])
    audit_frame_source(sources[FRAME_SOURCE])
    layout_source = (args.repo / LAYOUT_SOURCE).read_bytes()
    audit_layout_source(layout_source)
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    rust_env, versions = check_toolchain(args)
    check_stdlib(args, rust_env)
    sysroot = Path(run(['rustc', '--print', 'sysroot'], args.repo, rust_env))
    for name, digest in STRING_SOURCES.items():
        path = sysroot / 'lib/rustlib/src/rust/library' / name
        require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                f'Expected pinned Rust string view source: {path}')
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {TARGET}\nCargo invocation: --lib --locked --release --target {TARGET}\n'
        + ''.join(f'Production source SHA-256: {path} {hashlib.sha256(data).hexdigest()}\n'
                  for path, data in sources.items())
        + f'Reviewed source SHA-256: {LAYOUT_SOURCE} {hashlib.sha256(layout_source).hexdigest()}\n'
        + ''.join(f'Rust {path} SHA-256: {digest}\n' for path, digest in STRING_SOURCES.items())
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    with tempfile.TemporaryDirectory(prefix='release-materialization-', dir=args.out) as temp:
        scratch = Path(temp)
        env = dict(rust_env, CARGO_TARGET_DIR=str(scratch / 'cargo-target'))
        baseline = args.out / 'baseline'
        lean_env = check_capture(args, args.repo / 'polyfish-rs', baseline, env, sources)
        compile_proof(args, baseline, lean_env, PROOF, THEOREMS)
        compile_proof(args, baseline, lean_env, 'MaterializationKeysProof',
                      ('MaterializationKeys.visit_emits_stored_keys',))
        compile_proof(args, baseline, lean_env, 'StructureLookupModel', LOOKUP_THEOREMS)
        compile_proof(args, baseline, lean_env, INSERTION_PROOF, INSERTION_THEOREMS)
        compile_proof(args, baseline, lean_env, FRAME_PROOF, FRAME_THEOREMS)
        for name, source, old, new, proof, dependencies, errors in (
            ('mutation', SOURCE, b'emit(tile, prepared, structure);',
             b'emit(GenTile { idx: tile.idx.wrapping_add(1), ..tile }, prepared, structure);', PROOF, (),
             ("'change' tactic failed", 'core.num.I32.wrapping_add tile.idx 1#i32')),
            ('insert-key-mutation', SOURCE, b'insert(index, Some(value));',
             b'insert(index.wrapping_add(1), Some(value));', INSERTION_PROOF,
             ((PROOF, THEOREMS), ('StructureLookupModel', LOOKUP_THEOREMS)),
             ('Tactic `rfl` failed', 'wrapping_add index 1#i32')),
            ('frame-skip-finish-mutation', FRAME_SOURCE, b'    finish();\n    structures',
             b'    structures', FRAME_PROOF, (), ('Tactic `rfl` failed', 'finish.call_mut')),
        ):
            mutant = scratch / f'{name}-source'
            mutate(args.repo, commit, mutant, sources[source], args.out, source_path=source,
                   boundary=old, replacement=new)
            changed = {p: (mutant / p).read_bytes() for p in SOURCES}
            require(all(changed[p] == sources[p] for p in SOURCES if p != source)
                    and (mutant / LAYOUT_SOURCE).read_bytes() == layout_source,
                    'Commit and working materialization sources differ')
            dest = args.out / name
            lean_env = check_capture(args, mutant / 'polyfish-rs', dest, env, changed)
            for module, theorems in dependencies:
                compile_proof(args, dest, lean_env, module, theorems)
            filename = f'{proof}.lean'
            check_proof(dest, filename, (Path(__file__).parent / filename).read_text(), lean_env, args,
                        expected_errors=errors)
    require(all((args.repo / p).read_bytes() == data for p, data in sources.items())
            and (args.repo / LAYOUT_SOURCE).read_bytes() == layout_source,
            'Production materialization sources changed during verification')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
