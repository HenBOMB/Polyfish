import contextlib
import hashlib
import os
from io import StringIO
from pathlib import Path

from audit_range_llbc import audit_capture
from map_range_slice import main as render
from verify import check_axioms, require, run


DIRECTORY = Path(__file__).resolve().parent
THEOREMS = {
    'FloatRangePrimitives': (),
    'CapturedFloatRange': (),
    'CapturedFloatProof': tuple(f'CapturedFloatRange.{name}' for name in (
        'degenerate_range', 'reciprocal_bits', 'wide_exact_binary64_witness',
        'sample_generated_normal_form', 'seeded_wide_next_range',
    )),
    'FloatRoundBounds': tuple(f'PolyfishBinary64.{name}' for name in (
        'unpack_pack_positive_normal', 'shifted_mantissa', 'rounded_mantissa_bounds',
        'first_rounded_bounds', 'normal_round_result', 'unpack_ofNat_positive_exact',
    )),
    'FloatPositiveRange': ('PolyfishBinary64.offset_bounds', 'PolyfishBinary64.sample_product_unpack'),
    'CertifiedRange': tuple(f'PolyfishBinary64.{name}' for name in (
        'captured_offset', 'nextRange_positive', 'seeded_nextRange_positive',
    )),
    'CertifiedCapital': (
        'CapturedFloatRange.drawClassify_recovers_quadrant', 'CapturedFloatRange.from_seed_recovers_quadrant',
    ),
}


def pretty(args, llbc, dest):
    log = dest / 'capture.llbc.txt'
    rc, output = run([args.aeneas / 'charon', 'pretty-print', '--hide-storage-statements', llbc],
                     dest, log=log)
    require(rc == 0, f'Cannot read captured LLBC: {log}')
    return output


def generate(args, dest, llbc, source, rng_llbc, relative_to=None, *,
             profile='development', target=None, crate_name=None):
    audit_capture(llbc, source, relative_to=relative_to, profile=profile, target=target, crate_name=crate_name)
    output = StringIO()
    with contextlib.redirect_stdout(output):
        render(pretty(args, llbc, dest), rng_llbc, profile=profile)
    (dest / 'CapturedFloatRange.lean').write_text(output.getvalue())


def compile_module(args, env, dest, name, theorems, *, reject=False):
    filename = f'{name}.lean'
    log = dest / f'{name}.log'
    rc, output = run([args.lean, '-o', f'{name}.olean', filename], dest, env, log)
    if reject:
        require(rc == 1 and "'change' tactic failed" in output and 'vsample * vsample' in output,
                f'Expected the captured wrong second product to invalidate the baseline proof: {log}')
    else:
        require(rc == 0, f'Lean float proof failed: {log}')
        check_axioms(output, theorems)
    print(f'{dest.name} {name}: Lean exit {rc}', flush=True)


def mutation_witness(source):
    prefix, witness = source.split('theorem seeded_wide_next_range', 1)
    replacements = (
        ('412933159#i32', '0#i32', 2),
        ('((signedToF64 raw * reciprocal) * signedToF64 (568587932#i64))',
         '((signedToF64 raw * reciprocal) * (signedToF64 raw * reciprocal))', 1),
        ('pair.1 * signedToF64 (568587932#i64)', 'pair.1 * pair.1', 1),
        ('axioms seeded_wide_next_range', 'axioms seeded_mutated_next_range', 1),
    )
    for before, after, count in replacements:
        require(witness.count(before) == count, 'Expected one known seeded arithmetic witness')
        witness = witness.replace(before, after)
    return prefix + 'theorem seeded_mutated_next_range' + witness


def check_float_proof(args, lean_env, source, llbc, mutated_source, mutant_llbc, *,
                      profile='development', target=None, crate_name=None):
    if profile == 'release':
        require(target is not None and crate_name is not None, 'Release range proof requires an explicit target and crate')
    base = args.out / 'float-proof'
    mutation = args.out / 'float-mutation'
    base.mkdir()
    mutation.mkdir()
    rng_llbc = pretty(args, args.rng / 'Rng.llbc', base)
    # Keep the separately captured and compared RNG body as evidence.
    (base / 'capture.llbc.txt').rename(base / 'rng.llbc.txt')
    (mutation / 'source-sha256.txt').write_text(hashlib.sha256(mutated_source.read_bytes()).hexdigest() + '\n')
    config = dict(profile=profile, target=target, crate_name=crate_name)
    generate(args, base, llbc, source, rng_llbc, relative_to=source.parent.parent, **config)
    generate(args, mutation, mutant_llbc, mutated_source, rng_llbc, relative_to=mutated_source.parent.parent, **config)

    baseline_env = dict(lean_env, LEAN_PATH=f'{base}{os.pathsep}{lean_env["LEAN_PATH"]}')
    for name, theorems in THEOREMS.items():
        if profile == 'release' and name == 'CertifiedCapital':
            continue
        if name != 'CapturedFloatRange':
            (base / f'{name}.lean').write_bytes((DIRECTORY / f'{name}.lean').read_bytes())
        compile_module(args, baseline_env, base, name, theorems)

    mutant_env = dict(baseline_env, LEAN_PATH=f'{mutation}{os.pathsep}{baseline_env["LEAN_PATH"]}')
    compile_module(args, mutant_env, mutation, 'CapturedFloatRange', ())
    checks = (DIRECTORY / 'CapturedFloatProof.lean').read_text()
    (mutation / 'CapturedFloatProof.lean').write_text(checks)
    compile_module(args, mutant_env, mutation, 'CapturedFloatProof', (), reject=True)
    (mutation / 'MutantResult.lean').write_text(mutation_witness(checks))
    expected = (*THEOREMS['CapturedFloatProof'][:-1], 'CapturedFloatRange.seeded_mutated_next_range')
    compile_module(args, mutant_env, mutation, 'MutantResult', expected)
