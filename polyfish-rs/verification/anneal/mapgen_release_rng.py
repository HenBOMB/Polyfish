import ast
from pathlib import Path


RELEASE_CLAIM = (
    "In the pinned Cargo release capture of the production library for `x86_64-unknown-linux-gnu` "
    "with default features, starting from `DotNetRandom::new(seed)` for any signed 32-bit seed, "
    "every finite sequence of calls to `internal_sample` completes, yielding one integer in "
    "`[0, 2147483647)` per call. Applying this result to Rust relies on the pinned compiler, Charon, "
    "Aeneas, and their models of Rust arithmetic and array operations."
)
RELEASE_INVOCATION = (
    'python3 "$gate/verify_release.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-rng-release-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
)


def ordered_statements(body: list[ast.stmt], expected: str) -> bool:
    statements = iter(ast.dump(node) for node in body)
    return all(ast.dump(node) in statements for node in ast.parse(expected).body)


def required_conditions(body: list[ast.stmt]) -> set[str]:
    return {
        ast.dump(node.value.args[0])
        for node in body
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name) and node.value.func.id == "require" and node.value.args
    }


def condition_signatures(*conditions: str) -> set[str]:
    return {ast.dump(ast.parse(condition, mode="eval").body) for condition in conditions}


def check_release_rng_gate(gate: Path, development_gate: Path) -> None:
    try:
        script = ast.parse(gate.read_text(encoding="utf-8"))
        dev_script = ast.parse(development_gate.read_text(encoding="utf-8"))
        functions = {item.name: item for item in script.body if isinstance(item, ast.FunctionDef)}
        main = functions["main"].body
        capture = functions["capture"].body
        audit = functions["audit_capture"].body
        proofs = functions["check_proofs"].body
        mutation = functions["run_mutation"].body
        compile_module = next(
            item for item in dev_script.body if isinstance(item, ast.FunctionDef) and item.name == "compile_module"
        ).body
    except (KeyError, StopIteration, SyntaxError) as exc:
        raise ValueError("Could not inspect the release RNG capture, proofs and axiom audits") from exc

    if not ordered_statements(script.body, """
from rng.verify import (
    CORRECTION, GATE_DIR, METHODS, MODULES, RUST_NIGHTLY, SOURCE,
    compile_module, record_completion, require, require_versions, run,
)
TARGET = 'x86_64-unknown-linux-gnu'
RELATIVE_SOURCE = SOURCE.relative_to('polyfish-rs')
RELEASE_CHECKS = {'ub_checks': False, 'overflow_checks': False, 'contract_checks': False}
""") or not ordered_statements(capture, """
llbc = dest / 'Rng.llbc'
targets = [part for m in METHODS for part in ('--start-from', f'crate::dotnet_rng::DotNetRandom::{m}')]
options = ['--lib', '--locked', '--release', '--target', TARGET]
if args.offline:
    options.append('--offline')
rc, _ = run([args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default',
             *targets, '--dest-file', llbc, '--', *options], crate, env, dest / 'charon.log')
""") or sum(isinstance(node, ast.Name) and node.id == "options" for stmt in capture for node in ast.walk(stmt)) != 3:
        raise ValueError("The release RNG gate must capture both methods from the locked x86-64 Cargo release library")

    if not condition_signatures(
        "data['has_errors'] is False and model['preset'] == 'Aeneas' and model['crate_name'] == 'polyfish'",
        "len(targets) == 1 and targets[0]['key'] == TARGET and targets[0]['value']['target_pointer_size'] == 8",
        "model['runtime_checks'] == RELEASE_CHECKS",
        "sources == [source.decode('utf-8')]",
    ).issubset(required_conditions(audit)) or not ordered_statements(audit, """
data = json.loads(llbc.read_text())
model = data['translated']
targets = model['target_information']
sources = []
for file in model['files']:
    if file and 'Local' in file['name'] and (crate / file['name']['Local']).resolve() == crate / RELATIVE_SOURCE:
        sources.append(file['contents'])
"""):
        raise ValueError("The release RNG gate must audit the complete capture, target, runtime checks and source bytes")

    if not ordered_statements(capture, r"""
audit_capture(llbc, crate, source)
rc, _ = run([args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar',
             '-print-error-emitters', '-filter-trait-methods', llbc], dest, env, dest / 'aeneas.log')
generated = (dest / 'Rng.lean').read_text()
backend = args.aeneas / 'backends/lean/.lake/build/lib/lean'
mathlib = args.mathlib / '.lake/build/lib/lean'
deps = sorted((args.mathlib / '.lake/packages').glob('*/.lake/build/lib/lean'))
lean_env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, [dest, backend, mathlib, *deps])))
compile_module('Rng', dest, args, lean_env, set())
return lean_env
"""):
        raise ValueError("The release RNG gate must translate and compile the complete capture as Rng.lean")
    runs = [i for i, stmt in enumerate(capture) if isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Call) and ast.unparse(stmt.value.func) == "run"]
    if (
        len(runs) != 2 or not all(i + 1 < len(capture) for i in runs)
        or [
            required_conditions(capture[i + 1:i + 2]) for i in runs
        ] != [condition_signatures("rc == 0 and llbc.is_file()"), condition_signatures("rc == 0")]
        or not condition_signatures(
            r"not re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', generated, re.M)"
        ).issubset(required_conditions(capture))
    ):
        raise ValueError("The release RNG gate must reject failed or incomplete translation before checking proofs")

    if (
        len(proofs) != 1
        or not ordered_statements(proofs, """
for name, theorems in MODULES.items():
    if mutant and name == 'RngSequenceProof':
        continue
    path = dest / f'{name}.lean'
    shutil.copy2(GATE_DIR / path.name, path)
    if mutant and name == 'RngSeedZero':
        proof = path.read_text()
        require(proof.count('1559595546') == 3, 'Expected one fixed positive seed-zero sample')
        path.write_text(proof.replace('1559595546', '(-587888101)'))
    compile_module(name, dest, args, env, theorems, failing=mutant and name == 'RngSampleProof')
""")
        or not ordered_statements(compile_module, """
log = dest / f'{name}.log'
rc, output = run([args.lean, '-o', f'{name}.olean', f'{name}.lean'], dest, env, log)
if failing:
    require(rc == 1 and 'unsolved goals' in output, f'Mutation must fail the original sampler proof: {log}')
else:
    require(rc == 0, f'Lean proof failed: {log}')
    check_axioms(output, expected_axioms)
""")
    ):
        raise ValueError("The release RNG gate must compile and audit every linked proof module")

    workspaces = [node for node in main if isinstance(node, ast.With)]
    if any(isinstance(node, ast.Return) for stmt in main for node in ast.walk(stmt)) or not condition_signatures(
        "platform.system() == 'Linux' and platform.machine() == 'x86_64'",
        "not any(k in overrides or k.startswith(prefixes) for k in os.environ)",
        "(args.repo / SOURCE).read_bytes() == source",
    ).issubset(required_conditions(main)) or not ordered_statements(main, """
overrides = {'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER'}
prefixes = ('CARGO_PROFILE_', 'CARGO_TARGET_', 'CARGO_BUILD_')
source = (args.repo / SOURCE).read_bytes()
commit = run(['git', 'rev-parse', 'HEAD'], args.repo)
rust_env = dict(os.environ, RUSTUP_TOOLCHAIN=RUST_NIGHTLY)
versions = require_versions(args, rust_env)
crate = args.repo / 'polyfish-rs'
""") or len(workspaces) != 1 or not ordered_statements(workspaces[0].body, """
dest = args.out / 'baseline'
lean_env = capture(crate, dest, env, args, source)
check_proofs(dest, args, lean_env)
run_mutation(crate, scratch, source, args, env)
"""):
        raise ValueError("The release RNG gate must verify the live production capture before its completion receipt")
    if not ordered_statements(mutation, r"""
changed = source.replace(CORRECTION, b'        #[cfg(debug_assertions)]\n' + CORRECTION)
(mutant / RELATIVE_SOURCE).write_bytes(changed)
dest = args.out / 'mutation'
lean_env = capture(mutant, dest, env, args, changed)
check_proofs(dest, args, lean_env, mutant=True)
"""):
        raise ValueError("The release RNG gate must check its release-only mutation against the linked proofs")
