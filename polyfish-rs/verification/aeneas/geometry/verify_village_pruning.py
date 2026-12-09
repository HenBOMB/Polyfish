#!/usr/bin/env python3
import hashlib
import tempfile
from pathlib import Path

from verify import capture, check_proof, check_toolchain, compile_model, mutate, parse_gate_args, require, run
from verify_completion import record_completion


TARGET = 'crate::mapgen::placement::MapgenProfile::prune_village_candidates'
GENERATED_TARGET = 'polyfish::mapgen::placement::{polyfish::mapgen::placement::MapgenProfile}::prune_village_candidates'
SOURCE = Path('polyfish-rs/src/mapgen/placement.rs')
CANDIDATES = Path('polyfish-rs/src/mapgen/village_candidates.rs')
GENERATOR = Path('polyfish-rs/src/mapgen.rs')
WRITES = SOURCE.with_name('village_writes.rs')
DISTANCE = Path('polyfish-rs/src/functions.rs')
SPACING = Path('polyfish-rs/src/mapgen/placement/village_spacing.rs')
CALL = b'profile.prune_village_candidates(&mut candidates, selected, width);'
MODEL = 'VillagePruning'
PROOF = 'VillagePruningProof.lean'
THEOREMS = {
    'PolyfishVillagePruning.distance_spec',
    'PolyfishVillagePruning.prune_exact',
    'PolyfishVillagePruning.prune_shrinks',
    'PolyfishVillagePruning.pruning_trace',
}


def prepare(repo, dest, env, args):
    capture(repo / 'polyfish-rs', dest, env, args, model=MODEL, target=TARGET,
            source_path=SOURCE, generated_target=GENERATED_TARGET)
    return compile_model(dest, args, MODEL)


def main():
    args = parse_gate_args('Check production village candidate pruning in Lean')
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    sources = {path: (args.repo / path).read_bytes() for path in (SOURCE, CANDIDATES, GENERATOR, WRITES, DISTANCE, SPACING)}
    require(sources[WRITES].count(CALL) == 1 and sources[GENERATOR].count(b'village_writes::place_post_terrain(') == 1,
            'Expected one production pruning call')
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\n'
        + ''.join(f'Production source SHA-256: {path} {hashlib.sha256(data).hexdigest()}\n'
                  for path, data in sources.items())
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    proof = Path(__file__).with_name(PROOF).read_text()

    with tempfile.TemporaryDirectory(prefix='cargo-target-', dir=args.out) as target_dir:
        env = dict(rust_env, CARGO_TARGET_DIR=target_dir, CARGO_PROFILE_DEV_DEBUG='0',
                   CARGO_PROFILE_DEV_INCREMENTAL='false')
        baseline = args.out / 'baseline'
        baseline_env = prepare(args.repo, baseline, env, args)
        check_proof(baseline, PROOF, proof, baseline_env, args, THEOREMS)

        mutated = args.out / 'mutation-source'
        mutate(args.repo, commit, mutated, sources[CANDIDATES], args.out,
               source_path=CANDIDATES, boundary=b'candidates[write] = candidate;',
               replacement=b'candidates[write] = 0;')
        for path, data in sources.items():
            if path != CANDIDATES:
                require((mutated / path).read_bytes() == data, f'Commit and production source differ: {path}')
        mutation = args.out / 'mutation'
        mutation_env = prepare(mutated, mutation, env, args)
        check_proof(mutation, PROOF, proof, mutation_env, args,
                    expected_errors=('unsolved goals', 'index_mut_back 0#i32'))

    for path, data in sources.items():
        require((args.repo / path).read_bytes() == data, f'Production source changed during verification: {path}')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
