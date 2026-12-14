#!/usr/bin/env python3
"""Check the production resource probabilities in a pinned Cargo release capture."""

import hashlib
import json
import os
import platform
import re
import sys
import tempfile
from pathlib import Path

from render_resource_probability import CHANCE, FACTOR, PROBABILITY_ERROR, render_probability


DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent / 'geometry'))
from verify import check_proof, check_toolchain, compile_model, mutate, parse_gate_args, require, run  # noqa: E402
from verify_completion import record_completion  # noqa: E402


SOURCE = Path('polyfish-rs/src/mapgen/resource_probability.rs')
TYPES = Path('polyfish-rs/src/types.rs')
THEOREMS = {'ResourceProbability.fruit_threshold', 'ResourceProbability.probability_nonnegative_finite'}
TARGETS = {
    ('Linux', 'x86_64'): 'x86_64-unknown-linux-gnu',
    ('Darwin', 'arm64'): 'aarch64-apple-darwin',
}


def capture(args, repo, dest, env, target, model, entry):
    dest.mkdir()
    llbc = dest / f'{model}.llbc'
    options = ['--lib', '--locked', '--release', '--target', target]
    if args.offline:
        options.append('--offline')
    log = dest / 'charon.log'
    rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
                 '--start-from', entry.replace('polyfish::', 'crate::', 1), '--dest-file', llbc, '--', *options],
                repo / 'polyfish-rs', env, log)
    require(rc == 0 and llbc.is_file(), f'Production probability capture failed: {log}')
    return llbc


def capture_model(args, env, target):
    dest = args.out / 'baseline'
    bits = capture(args, args.repo, dest, env, target, 'ResourceProbabilityBits', FACTOR)
    chance = capture(args, args.repo, args.out / 'product', env, target, 'ResourceProbability', CHANCE)
    render_probability(bits, chance, args.repo / SOURCE, args.repo / TYPES, args.aeneas / 'charon', dest, target)
    log = dest / 'aeneas.log'
    rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
                 '-print-error-emitters', '-filter-trait-methods', bits], dest, env, log)
    require(rc == 0, f'Resource factor translation failed: {log}')
    generated = (dest / 'ResourceProbabilityBits.lean').read_text()
    require(not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M),
            'Resource factor translation contains an assumption')
    lean_env = compile_model(dest, args, 'ResourceProbabilityBits')
    compile_model(dest, args, 'CapturedResourceProbability')
    filename = 'ResourceProbabilityProof.lean'
    check_proof(dest, filename, (DIRECTORY / filename).read_text(), lean_env, args, THEOREMS)
    return {
        'factor_llbc_sha256': hashlib.sha256(bits.read_bytes()).hexdigest(),
        'product_llbc_sha256': hashlib.sha256(chance.read_bytes()).hexdigest(),
    }


def check_mutation(args, commit, sources, env, target):
    dest = args.out / 'mutation'
    with tempfile.TemporaryDirectory(prefix='resource-probability-', dir=args.out) as work:
        mutant = Path(work) / 'source'
        mutate(args.repo, commit, mutant, sources[SOURCE], args.out, source_path=SOURCE,
               boundary=b'f32::from_bits(base) * f32::from_bits(multiplier)',
               replacement=b'f32::from_bits(base) + f32::from_bits(multiplier)')
        require((mutant / TYPES).read_bytes() == sources[TYPES], 'Commit and working probability types differ')
        chance = capture(args, mutant, dest, env, target, 'ResourceProbability', CHANCE)
        try:
            # This capture has the mutation's transitive factor table and type definitions.
            render_probability(chance, chance, mutant / SOURCE, mutant / TYPES, args.aeneas / 'charon', dest, target)
        except ValueError as error:
            require(str(error) == PROBABILITY_ERROR, f'Wrong probability mutation result: {error}')
            (dest / 'validator.log').write_text(f'Rejected multiply-to-add mutation: {error}\n')
        else:
            raise SystemExit('The probability validator accepted the multiply-to-add mutation')
    return hashlib.sha256(chance.read_bytes()).hexdigest()


def main():
    args = parse_gate_args('Prove properties of the production release resource chance table')
    target = TARGETS.get((platform.system(), platform.machine()))
    require(target, 'The release probability gate requires native Linux x86-64 or Apple Silicon')
    overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
    prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
    require(not any(k in overrides or k.startswith(prefixes) for k in os.environ if k != 'CARGO_TARGET_DIR'),
            'The release probability gate requires default Cargo and compiler environment settings')
    commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
    env, versions = check_toolchain(args)
    sources = {p: (args.repo / p).read_bytes() for p in (SOURCE, TYPES)}
    (args.out / 'provenance.txt').write_text(
        f'Git commit: {commit}\nTarget: {target}\nCargo invocation: --lib --locked --release --target {target}\n'
        + ''.join(f'Production source SHA-256: {p} {hashlib.sha256(data).hexdigest()}\n' for p, data in sources.items())
        + ''.join(f'{name}: {version}\n' for name, version in versions.items()))
    env.setdefault('CARGO_TARGET_DIR', str(args.out / 'cargo-target'))
    receipt = capture_model(args, env, target)
    receipt['mutant_llbc_sha256'] = check_mutation(args, commit, sources, env, target)
    require(all((args.repo / p).read_bytes() == data for p, data in sources.items()),
            'Production probability sources changed during verification')
    (args.out / 'capture.json').write_text(json.dumps({
        'target': target, 'theorems': sorted(THEOREMS), 'multiply_to_add': 'validator_rejected', **receipt,
    }, indent=2) + '\n')
    record_completion(args.out, commit)


if __name__ == '__main__':
    main()
