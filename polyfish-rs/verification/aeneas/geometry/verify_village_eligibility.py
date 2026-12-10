#!/usr/bin/env python3
import hashlib
import json
import tempfile
from pathlib import Path

from verify import capture, check_proof, check_toolchain, compile_model, mutate, parse_gate_args, require, run
from verify_completion import record_completion
from verify_village_placement import COLLECT_THEOREMS, PRUNING_THEOREMS, compile_proof


PROOFS = Path(__file__).parent
SOURCE = Path('polyfish-rs/src/mapgen/village_eligibility.rs')
PLACEMENT = Path('polyfish-rs/src/mapgen/placement.rs')
GENERATOR = Path('polyfish-rs/src/mapgen.rs')
DEPENDENCIES = (
    Path('polyfish-rs/src/types.rs'),
    Path('polyfish-rs/src/functions.rs'),
    Path('polyfish-rs/src/mapgen/village_placement.rs'),
    Path('polyfish-rs/src/mapgen/village_candidates.rs'),
    Path('polyfish-rs/src/mapgen/placement/village_spacing.rs'),
)
TARGET = 'crate::mapgen::village_eligibility::collect'
PRUNE = 'crate::mapgen::placement::MapgenProfile::prune_village_candidates'
MODEL = 'VillagePruning'
RULE_THEOREMS = tuple(f'VillageEligibility.{name}' for name in (
    'edge_exact', 'blocks_exact', 'clearance_exact', 'candidate_exact', 'candidate_matches_callback',
))
BOARD_THEOREMS = tuple(f'VillageEligibility.{name}' for name in (
    'collect_board_exact', 'collected_clearance', 'collected_capital_clearance',
))


def prepare(args, repo, dest, rust_env):
    capture(repo / 'polyfish-rs', dest, rust_env, args, model=MODEL, target=TARGET,
            source_path=SOURCE, additional_targets=(PRUNE,))
    metadata = json.loads((dest / f'{MODEL}.llbc').read_bytes())['translated']
    require(metadata['runtime_checks'] == {'ub_checks': True, 'overflow_checks': True, 'contract_checks': False},
            'Expected the checked Cargo development capture')
    lean_env = compile_model(dest, args, MODEL)
    compile_proof(args, dest, lean_env, 'VillagePruningProof', PRUNING_THEOREMS)
    return lean_env


def main():
    args = parse_gate_args('Check the production village eligibility rules and candidate list')
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    sources = {path: (args.repo / path).read_bytes() for path in (SOURCE, PLACEMENT, GENERATOR, *DEPENDENCIES)}
    call = b'village_eligibility::collect(tile_count, size, profile, &map, &is_land, &village_map);'
    require(sources[GENERATOR].count(call) == 1, 'Expected one production eligibility call')
    rust_env, versions = check_toolchain(args)
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nBuild: pinned Cargo development configuration\n'
        + ''.join(f'Production source SHA-256: {path} {hashlib.sha256(data).hexdigest()}\n'
                  for path, data in sources.items())
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))

    with tempfile.TemporaryDirectory(prefix='cargo-target-', dir=args.out) as target:
        env = dict(rust_env, CARGO_TARGET_DIR=target, CARGO_PROFILE_DEV_DEBUG='0', CARGO_PROFILE_DEV_INCREMENTAL='false')
        baseline = args.out / 'baseline'
        baseline_env = prepare(args, args.repo, baseline, env)
        # Both reused proofs import the same captured production definitions.
        (baseline / 'VillagePlacement.lean').write_text('import VillagePruning\n')
        compile_proof(args, baseline, baseline_env, 'VillagePlacement', ())
        compile_proof(args, baseline, baseline_env, 'InitialCandidatesProof', COLLECT_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'VillageEligibilityProof', RULE_THEOREMS)
        compile_proof(args, baseline, baseline_env, 'BoardEligibilityProof', BOARD_THEOREMS)

        mutated = args.out / 'mutation-source'
        mutate(args.repo, commit, mutated, sources[PLACEMENT], args.out, source_path=PLACEMENT,
               boundary=b'width, status == 2)', replacement=b'width, status == 1)')
        for path, data in sources.items():
            if path != PLACEMENT:
                require((mutated / path).read_bytes() == data, f'Commit and production source differ: {path}')
        mutation = args.out / 'mutation'
        mutation_env = prepare(args, mutated, mutation, env)
        check_proof(mutation, 'VillageEligibilityProof.lean', (PROOFS / 'VillageEligibilityProof.lean').read_text(),
                    mutation_env, args, expected_errors=("'change' tactic failed", ' = 1#i32'))
    for path, data in sources.items():
        require((args.repo / path).read_bytes() == data, f'Production source changed during verification: {path}')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
