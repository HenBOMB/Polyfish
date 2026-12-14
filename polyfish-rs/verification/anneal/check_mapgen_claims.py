"""Check the mapgen claim links and emit the Anneal CI matrix as JSON."""

import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from mapgen_aeneas_completion import LANES, check_parallel_completion
from mapgen_board_tiles_dense_binding import BOARD_TILES_DENSE_CLAIM, check_board_tiles_dense_binding
from mapgen_release_rng import RELEASE_CLAIM, check_release_rng_gate
from mapgen_specification import check_public_specification
from mapgen_verification_scope import check_aeneas_development_profile, check_anneal_compilation, check_scope_text


ANNEAL = Path(__file__).resolve().parent
REPO = ANNEAL.parents[2]
PROOF_LEDGER = Path("Specifications/mapgen-proof-ledger.md")
SHEET = REPO / PROOF_LEDGER
MAPGEN = REPO / "polyfish-rs/src/mapgen"
GEOMETRY = ANNEAL.parent / "aeneas/geometry"
GEOMETRY_WORKFLOW = REPO / ".github/workflows/aeneas-geometry.yml"
GEOMETRY_GATE = GEOMETRY / "verify.py"
BOARD_TILES_DENSE_GATE = GEOMETRY / "verify_board_tiles_dense_release.py"
GEOMETRY_NAMESPACE = "PolyfishGeometry"
GEOMETRY_THEOREM = f"{GEOMETRY_NAMESPACE}.square_indices_correct"
CAPITAL_GATE = GEOMETRY / "verify_capital.py"
CAPITAL_BINDING = GEOMETRY / "CapitalBinding.lean"
CAPITAL_NAMESPACE = "CapitalBinding"
CAPITAL_THEOREM = f"{CAPITAL_NAMESPACE}.classifier_returns"
PLACEMENT_GATE = GEOMETRY / "verify_placement.py"
PLACEMENT_PROOF = GEOMETRY / "PlacementProof.lean"
PLACEMENT_NAMESPACE = "PolyfishPlacement"
PLACEMENT_RULES = (
    ("MapgenProfile::supports", f"{PLACEMENT_NAMESPACE}.profile_supports"),
    ("village_terrain_allows", f"{PLACEMENT_NAMESPACE}.village_terrain_eligible"),
)
RNG = ANNEAL.parent / "aeneas/rng"
RNG_GATE = RNG / "verify.py"
RNG_RELEASE_GATE = RNG / "verify_release.py"
QUOTA_GATE = GEOMETRY / "verify_quota.py"
PROBABILITY_GATE = GEOMETRY.parent / "range_sampling/verify_resource_probability_release.py"
V2_PUBLIC_PROOF = GEOMETRY / "V2Public.lean"
V2_THEOREMS = ("generate_verified", "simulator_verified", "profile_verified")
V2_ENTRIES = ("generate", "generate_for_simulator", "generate_with_profile")

ANNEAL_TARGETS = {
    "request.json": ("functions/map_bounds.rs", "is_in_bounds"),
    "capital-axis-start/request.json": ("mapgen/capital_geometry.rs", "capital_axis_start"),
    "capital-axis-end/request.json": ("mapgen/capital_geometry.rs", "capital_axis_end"),
    "capital-quadrants/request.json": ("mapgen/quadrants.rs", "quadrants_per_side"),
    "village-spacing/request.json": ("mapgen/placement/village_spacing.rs", "blocks_village_at_distance"),
}

ACTIVE_GATES = {
    GEOMETRY_GATE: ("development", "aeneas-geometry-evidence"),
    CAPITAL_GATE: ("development", "aeneas-capital-evidence"),
    PLACEMENT_GATE: ("development", "aeneas-placement-evidence"),
    RNG_GATE: ("development", "aeneas-rng-evidence"),
    RNG_RELEASE_GATE: ("release-rng", "aeneas-rng-release-evidence"),
    BOARD_TILES_DENSE_GATE: ("release-independent", "aeneas-board-tiles-dense-release-evidence"),
    GEOMETRY / "verify_board_resources_dense.py": ("release-independent", "aeneas-board-resources-dense-evidence"),
    QUOTA_GATE: ("release-independent", "aeneas-quota-evidence"),
    PROBABILITY_GATE: ("release-independent", "aeneas-resource-probability-release-evidence"),
    GEOMETRY / "verify_starting_unit.py": ("release-independent", "aeneas-starting-unit-evidence"),
}

RNG_METHODS = ("new", "internal_sample")
RNG_PROOFS = (
    ("RngConstructorProof", "PolyfishRandom.new_valid"),
    ("RngSampleProof", "PolyfishRandom.internal_sample_bounds"),
    ("RngSequenceProof", "PolyfishRandom.seeded_samples_bounds"),
)
RNG_MODULES = {module: {theorem} for module, theorem in RNG_PROOFS}
RNG_MODULES["RngConstructorProof"].add("PolyfishRandom.seed_zero_inputs")
RNG_MODULES["RngConstructorProof"].add("PolyfishRandom.guarded_negation")
RNG_MODULES["RngState"] = set()
RNG_MODULES["RngSeedZero"] = {"PolyfishRandom.seed_zero_sample"}
RNG_IMPORTS = {
    "RngState": ["Rng"],
    "RngSampleProof": ["RngState"],
    "RngConstructorProof": ["RngState"],
    "RngSequenceProof": ["RngConstructorProof", "RngSampleProof"],
    "RngSeedZero": ["RngConstructorProof"],
}
LEAN_STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
LINK = r"\[([^\[\]\n]+)\]\(([^()\s]+)\)"
BULLET = r"^(?:[-+*]|\d+[.)]) +"

# Reviewed wording for the formal claims linked from the sheet.
CLAIM_TEXT = {
    ANNEAL / "capital-quadrants/request.json": (
        "For every unsigned 64-bit player count, the capital spawn grid has 2 regions per axis for "
        "0–4 players, 3 for 5–9, and 4 for 10 or more. The function terminates."
    ),
    ANNEAL / "capital-axis-start/request.json": (
        "For board widths 11, 14, 16, 18, 20, and 30 and grid sides 2, 3, and 4, each capital spawn "
        "interval for `0 ≤ region < side` starts at `region * floor(width / side) + 2`, capped at `width - 3`. The starting "
        "coordinate is at least 2 and the function terminates."
    ),
    ANNEAL / "capital-axis-end/request.json": (
        "For those widths and sides, given that starting coordinate, the exclusive end is the greater "
        "of `(region + 1) * floor(width / side) - 2` and `start + 1`, capped at `width - 2`. The "
        "interval is nonempty and ends at or before the next start when there is a neighboring "
        "interval. The function terminates."
    ),
    CAPITAL_GATE: (
        "For widths 11, 14, 16, 18, 20, and 30, every valid tile index, and every `usize` player "
        "count, the capital classifier terminates and returns the quadrant determined by its "
        "half-open axis windows, or `None` when either coordinate belongs to no window. Given "
        "coordinates inside a selected pair of windows, checked index arithmetic succeeds and the "
        "classifier recovers that quadrant."
    ),
    ANNEAL / "village-spacing/request.json": (
        "For every signed 32-bit Chebyshev distance and both spacing and capital flags, a capital "
        "blocks a village below distance 3. An ordinary village blocks below 2 with relaxed spacing "
        "and below 3 otherwise. A candidate at the threshold is allowed. The function terminates."
    ),
    PLACEMENT_GATE: (
        "The profile compatibility check accepts every input for Legacy. Each other profile "
        "requires asymmetric Drylands with exactly two players and width 11, 14, 16, 18, 20, or "
        "30. The village terrain check accepts only Field and Forest. Both functions return a "
        "Boolean for every input in their Rust types."
    ),
    GEOMETRY_GATE: (
        "For every signed 32-bit board size from 1 to 30, radius from 0 to 30, and center index from "
        "0 to `size² − 1`, the square-neighborhood helper returns exactly the in-bounds cells whose "
        "coordinates differ from the center by at most the radius on each axis. The result includes "
        "the center. Its flat indices are strictly increasing in row-major order and contain no "
        "duplicates."
    ),
    RNG_GATE: (
        "Starting from `DotNetRandom::new(seed)` for any signed 32-bit seed, every finite sequence of "
        "calls to `internal_sample` completes, yielding one integer in `[0, 2147483647)` per call."
    ),
    RNG_RELEASE_GATE: RELEASE_CLAIM,
    BOARD_TILES_DENSE_GATE: BOARD_TILES_DENSE_CLAIM,
    QUOTA_GATE: (
        "In the pinned Cargo release capture of the production library for "
        "`x86_64-unknown-linux-gnu` with default features, public map generation terminates and returns a "
        "board satisfying the V2 starting-capital and resource guarantees. The guarantees cover the "
        "audited public production, simulator, and explicit-profile entry points under the input "
        "conditions of the corresponding theorems."
    ),
}


@dataclass(frozen=True)
class Request:
    source: Path
    entry: str
    spec: Path
    proof: Path
    auxiliary: frozenset[Path]


def repo_file(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(REPO) or not resolved.is_file():
        raise ValueError(f"Expected a repository file at {path}")
    return resolved


def read_request(path: Path) -> Request:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        compilation = data["compilation"]
        if compilation["target"] != "x86_64-unknown-linux-gnu":
            raise ValueError("Expected the documented x86-64 Anneal compilation target")
        check_anneal_compilation(data)
        source_root = (path.parent / compilation["source_root"]).resolve()
        source = repo_file(source_root / compilation["crate_root"])
        if not source_root.is_relative_to(REPO) or not source.is_relative_to(source_root) or source.suffix != ".rs":
            raise ValueError("The Rust crate root must be a source file within its source root")

        scope = data["scope"]
        roots = scope["roots"]
        if scope["kind"] != "selected_unit" or not isinstance(roots, list) or len(roots) != 1:
            raise ValueError("Expected a selected_unit scope with one Rust entry point")
        (entry,) = roots
        if not re.fullmatch(r"[A-Za-z_]\w*", entry):
            raise ValueError("Expected a Rust function name as the selected root")

        proof_root = (path.parent / data["proof"]["source_root"]).resolve()
        if not proof_root.is_relative_to(ANNEAL):
            raise ValueError("The Lean proof root must be within verification/anneal")
        proof_files = {}
        for item in data["proof"]["sources"]:
            module = item["module"]
            expected_role = "specification" if module == "Spec" else "proof"
            if (not re.fullmatch(r"[A-Za-z_]\w*", module)
                    or module in proof_files or item["role"] != expected_role):
                raise ValueError(f"Expected one {module} module with role {expected_role}")
            file = repo_file(proof_root / item["path"])
            if not file.is_relative_to(proof_root) or file.name != f"{module}.lean":
                raise ValueError(f"Expected {module}.lean within the Lean proof root")
            proof_files[module] = file
        if not {"Spec", "Proof"} <= proof_files.keys():
            raise ValueError("Expected Spec and Proof modules")
        spec, proof = proof_files.pop("Spec"), proof_files.pop("Proof")
        return Request(source, entry, spec, proof, frozenset(proof_files.values()))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"{path.relative_to(REPO)}: {exc}") from exc


def claim_bullets() -> list[str]:
    sheet = SHEET.read_text(encoding="utf-8")
    sections = re.split(r"^## Verified claims[ \t]*$", sheet, flags=re.MULTILINE)
    if len(sections) != 2:
        raise ValueError("Expected one '## Verified claims' section")
    section = re.split(r"^#{1,2} +", sections[1], maxsplit=1, flags=re.MULTILINE)[0]
    section = section.strip()
    preamble, *bullets = re.split(BULLET, section, flags=re.MULTILINE)
    if preamble or not bullets:
        raise ValueError("The 'Verified claims' section must contain a bullet list")
    return bullets


def lean_source(path: Path) -> str:
    source = path.read_text(encoding="utf-8")
    return re.sub(r"/-.*?-/|--[^\n]*", "", source, flags=re.DOTALL)


def check_rust_entry(source: Path, entry: str) -> None:
    entry_pattern = rf"^\s*(?:pub(?:\([^)]*\))?\s+)?fn\s+{re.escape(entry)}\s*\("
    if not re.search(entry_pattern, source.read_text(encoding="utf-8"), re.MULTILINE):
        raise ValueError(f"{source.relative_to(REPO)} does not declare {entry}")


def check_anneal_claim(links: list[tuple[str, Path]], requests: dict[Path, Request]) -> Path:
    if len(links) != 4:
        raise ValueError("Expected links to the Rust entry, Lean property, proof and request")
    labels = [label for label, _ in links]
    source, spec, proof, request_path = (path for _, path in links)
    if request_path not in requests:
        raise ValueError("Request must be a mapgen request under verification/anneal")
    request = requests[request_path]
    if (source, spec, proof) != (request.source, request.spec, request.proof):
        raise ValueError(f"Rust and Lean links must match {request_path.relative_to(REPO)}")
    property_label = re.fullmatch(r"`Spec\.([A-Za-z_]\w*)`", labels[1])
    if (
        labels[0] != f"`{request.entry}`"
        or not property_label
        or labels[2:] != ["`Proof.verify`", "Request"]
    ):
        raise ValueError(
            "Use the Rust function name, Spec property, Proof.verify and Request as link labels"
        )

    check_rust_entry(source, request.entry)

    prop = property_label.group(1)
    spec_text = lean_source(spec)
    definition = r"^\s*(?:noncomputable\s+)?def\s+"
    declaration = rf"{definition}{prop}\s+\("
    binding = (
        rf"{definition}specs\s*:\s*Specs\s*:=\s*\{{[^{{}}]*"
        rf"\bproperty\s*:=\s*{prop}\s*\}}"
    )
    if not all(re.search(pattern, spec_text, re.MULTILINE) for pattern in (declaration, binding)):
        raise ValueError(f"Spec.{prop} must be declared and used as Spec.specs.property")

    proof_pattern = r"^public theorem verify\s*:\s*Expected\.claim\s*:="
    if not re.search(proof_pattern, lean_source(proof), re.MULTILINE):
        raise ValueError("Proof.verify must prove Anneal's Expected.claim")
    return request_path


def python_assignments(statements: list[ast.stmt]) -> dict[str, ast.expr]:
    return {
        statement.targets[0].id: statement.value
        for statement in statements
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
    }


def python_calls(node: ast.AST, name: str) -> list[ast.Call]:
    return [
        call for call in ast.walk(node)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == name
    ]


def geometry_contract(gate: Path, proof: Path) -> tuple[Path, str, set[str]]:
    try:
        script = ast.parse(gate.read_text(encoding="utf-8"))
        settings = python_assignments(script.body)
        source_setting = settings["SOURCE"]
        if ast.unparse(source_setting.func) != "Path":
            raise ValueError("Expected SOURCE to be a literal Path in the Aeneas gate")
        source = repo_file(REPO / ast.literal_eval(source_setting.args[0]))
        target = ast.literal_eval(settings["TARGET"])
        theorems = ast.literal_eval(settings["UNIVERSAL_THEOREMS"])
        axioms = ast.literal_eval(settings["ALLOWED_AXIOMS"])
        functions = {item.name: item for item in script.body if isinstance(item, ast.FunctionDef)}
        main = functions["main"]
        check_proof = functions["check_proof"]
    except (AttributeError, IndexError, KeyError, SyntaxError, TypeError) as exc:
        raise ValueError("Could not read the Aeneas gate's Rust target and axiom audit") from exc

    if source != REPO / "polyfish-rs/src/functions.rs" or target != "crate::functions::get_square_indices":
        raise ValueError("The Aeneas gate must capture get_square_indices from src/functions.rs")
    if not isinstance(axioms, set) or not axioms <= LEAN_STANDARD_AXIOMS:
        raise ValueError("The Aeneas gate may only allow Lean's standard axioms")
    if not isinstance(theorems, set) or GEOMETRY_THEOREM not in theorems:
        raise ValueError(f"The Aeneas gate must audit {GEOMETRY_THEOREM}")

    entry = target.rsplit("::", 1)[1]
    proof_input = f"Path(__file__).with_name({proof.name!r}).read_text()"
    baseline_checks = [
        call for call in python_calls(main, "check_proof")
        if len(call.args) == 6 and not call.keywords
        and ast.unparse(call.args[0]) == "baseline"
        and ast.unparse(call.args[1]) == repr(proof.name)
        and ast.unparse(call.args[5]) == "UNIVERSAL_THEOREMS"
    ]
    if len(baseline_checks) != 1:
        raise ValueError("The Aeneas gate must check and audit the universal proof on the baseline")
    proof_arg = ast.unparse(baseline_checks[0].args[2])
    proof_assignment = python_assignments(main.body).get(proof_arg)
    if proof_assignment is None or ast.unparse(proof_assignment) != proof_input:
        raise ValueError("The Aeneas gate must load the linked universal proof")
    if not any(
        [ast.unparse(arg) for arg in call.args] == ["output", "expected_theorems"]
        for call in python_calls(check_proof, "check_axioms")
    ):
        raise ValueError("The Aeneas gate must audit the axioms reported by Lean")
    return source, entry, theorems


def check_lean_audits(proof: Path, namespace_name: str, theorems: set[str], kind: str) -> None:
    proof_text = lean_source(proof)
    namespace = re.search(
        rf"^namespace {re.escape(namespace_name)}\n(.*?)^end {re.escape(namespace_name)}$",
        proof_text, re.MULTILINE | re.DOTALL,
    )
    declarations = (
        re.findall(r"^theorem (\w+)\b", namespace.group(1), re.MULTILINE) if namespace else []
    )
    if sorted(f"{namespace_name}.{name}" for name in declarations) != sorted(theorems):
        raise ValueError(f"Audited {kind} theorems must match the public Lean declarations")
    audits = [
        f"{namespace_name}.{audit[1]}"
        if namespace and namespace.start(1) <= audit.start() < namespace.end(1) and "." not in audit[1]
        else audit[1]
        for audit in re.finditer(r"^#print axioms ([\w.]+)[ \t]*$", proof_text, re.MULTILINE)
    ]
    if sorted(audits) != sorted(theorems):
        raise ValueError(f"Every {kind} theorem must have exactly one Lean axiom audit")


def workflow_script(step: str) -> str:
    if not re.search(r"^        shell: bash[ \t]*$", step, re.MULTILINE):
        return ""
    run = re.search(r"^(?:        )?run: \|[ \t]*\n((?:          .*\n|\n)*)", step, re.MULTILINE)
    return re.sub(r"\\\n[ \t]+", " ", run.group(1)) if run else ""


def required_completion_outputs(step: str) -> set[str]:
    if not re.search(r"^        if: always\(\)[ \t]*$", step, re.MULTILINE):
        return set()
    if re.search(r"^        ['\"]?continue-on-error['\"]?:", step, re.MULTILINE):
        return set()
    command = (
        r'python3 "\$GITHUB_WORKSPACE/polyfish-rs/verification/aeneas/geometry/verify_completion\.py" '
        r'--run-dir "\$RUNNER_TEMP" --commit "\$GITHUB_SHA" ([\w-]+(?: [\w-]+)*)'
    )
    script = re.sub(r"[ \t]+", " ", workflow_script(step).strip())
    matched = re.fullmatch(command, script)
    return set(matched[1].split()) if matched else set()


def check_workflow_gate(gate: Path) -> None:
    lane, marker = ACTIVE_GATES[gate]
    job_name = f"geometry-{lane}"
    workflow = GEOMETRY_WORKFLOW.read_text(encoding="utf-8")
    gate_dir = gate.parent.relative_to(REPO).as_posix()
    trigger = re.search(r"^on:[ \t]*\n((?:  .+\n)*)", workflow, re.MULTILINE)
    pull_request = re.search(r"^  pull_request:[ \t]*\n((?:    .+\n)*)",
                             trigger.group(1), re.MULTILINE) if trigger else None
    if not pull_request or re.search(r"^    ['\"]?(?:branches(?:-ignore)?|paths(?:-ignore)?|types)['\"]?:",
                                     pull_request[1], re.MULTILINE):
        raise ValueError("The Aeneas workflow must run on unfiltered pull requests")

    main = next((node for node in ast.parse(gate.read_text(encoding="utf-8")).body
                 if isinstance(node, ast.FunctionDef) and node.name == "main"), None)
    if main is None or ast.unparse(main.body[-1]) != "record_completion(args.out, commit)":
        raise ValueError(f"{gate.relative_to(REPO)} must record completion after its proof checks")

    jobs = re.search(r"^jobs:[ \t]*\n((?:  .+\n|\n)*)", workflow, re.MULTILINE)
    job_blocks = re.split(r"^  ([\w-]+):[ \t]*$", jobs.group(1), flags=re.MULTILINE)[1:] if jobs else []
    invocation = rf'^          python3 "\$gate/{re.escape(gate.name)}" --repo "\$GITHUB_WORKSPACE"[ \t]'
    expected_gate = f'"$GITHUB_WORKSPACE/{gate_dir}"'
    expected_invocation = (
        f'python3 "$gate/{gate.name}" --repo "$GITHUB_WORKSPACE" '
        f'--out "$RUNNER_TEMP/{marker}" --aeneas "$tools/aeneas" '
        '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
    )
    conditional = r"['\"]?(?:if|continue-on-error)['\"]?:"
    for name, job in zip(job_blocks[::2], job_blocks[1::2]):
        if name != job_name or re.search(rf"^    {conditional}", job, re.MULTILINE):
            continue
        steps = re.split(r"^      - ", job, flags=re.MULTILINE)[1:]
        for number, step in enumerate(steps):
            if re.search(rf"^(?:        )?{conditional}", step, re.MULTILINE):
                continue
            script = workflow_script(step)
            for call in re.finditer(invocation + r"[^\n]*$", script, re.MULTILINE):
                prefix = script[:call.start()]
                assignments = re.findall(r"^          gate=(.+)$", prefix, re.MULTILINE)
                if not assignments or assignments[-1].strip() != expected_gate:
                    continue
                if re.search(r"[|;&]", call[0]) or re.search(r"^[ \t]*(?:exit|return)(?:[ \t]|$)", prefix, re.MULTILINE):
                    continue
                if " ".join(call[0].split()) != expected_invocation:
                    continue
                if any(marker in required_completion_outputs(later) for later in steps[number + 1:]):
                    return
    raise ValueError(f"The Aeneas workflow must run {gate.relative_to(REPO)} in an unconditional bash step "
                     "with a later completion check")


def check_geometry_claim(links: list[tuple[str, Path]]) -> Path:
    if len(links) < 4:
        raise ValueError("Expected links to the Rust entry, Lean theorems, Aeneas gate and CI workflow")
    (entry_label, source), *theorem_links, gate_link, workflow_link = links
    gate = GEOMETRY_GATE
    proof = GEOMETRY / "GeometryUniversal.lean"
    if gate_link != ("Aeneas gate", gate) or workflow_link != ("CI workflow", GEOMETRY_WORKFLOW):
        raise ValueError("Geometry claim must link to the Aeneas gate and CI workflow")
    gate_source, entry, theorems = geometry_contract(gate, proof)
    if (source, entry_label) != (gate_source, f"`{entry}`"):
        raise ValueError("Geometry claim must link to the Rust entry named in the Aeneas gate")
    check_rust_entry(source, entry)
    linked_theorems = [label for label, path in theorem_links if path == proof]
    if (
        len(linked_theorems) != len(theorem_links)
        or linked_theorems[0] != f"`{GEOMETRY_THEOREM}`"
        or sorted(linked_theorems) != sorted(f"`{name}`" for name in theorems)
    ):
        raise ValueError("Geometry claim must link the primary theorem and every audited corollary")

    check_lean_audits(proof, GEOMETRY_NAMESPACE, theorems, "geometry")
    return GEOMETRY_GATE


def capital_contract() -> tuple[Path, set[str]]:
    try:
        script = ast.parse(CAPITAL_GATE.read_text(encoding="utf-8"))
        settings = python_assignments(script.body)
        source_setting = settings["MAPGEN_SOURCE"]
        if ast.unparse(source_setting.func) != "Path":
            raise ValueError("Expected MAPGEN_SOURCE to be a literal Path in the capital gate")
        source = repo_file(REPO / ast.literal_eval(source_setting.args[0]))
        theorems = ast.literal_eval(settings["BINDING_THEOREMS"])
        functions = {item.name: item for item in script.body if isinstance(item, ast.FunctionDef)}
        main, prepare = functions["main"], functions["prepare"]
        imports = {
            alias.name for item in script.body if isinstance(item, ast.ImportFrom) and item.module == "verify"
            for alias in item.names if alias.asname is None
        }
        if not {"capture", "check_proof", "compile_model"} <= imports:
            raise ValueError("Capital gate must use the audited geometry capture and proof helpers")
    except (AttributeError, IndexError, KeyError, SyntaxError, TypeError) as exc:
        raise ValueError("Could not read the capital gate's Rust target and axiom audit") from exc

    if source != MAPGEN.with_suffix(".rs") or not isinstance(theorems, set) or CAPITAL_THEOREM not in theorems:
        raise ValueError("Capital gate must audit the classifier in src/mapgen.rs")
    captures = python_calls(prepare, "capture")
    capture_args = {arg.arg: ast.unparse(arg.value) for arg in captures[0].keywords} if len(captures) == 1 else {}
    expected_capture = {
        "target": "'crate::mapgen::capital_spawn_quadrant'",
        "source_path": "MAPGEN_SOURCE",
        "model": "'CapitalModel'",
    }
    if any(capture_args.get(key) != value for key, value in expected_capture.items()):
        raise ValueError("Capital gate must capture capital_spawn_quadrant into CapitalModel")
    compilations = python_calls(prepare, "compile_model")
    if len(compilations) != 1 or [ast.unparse(arg) for arg in compilations[0].args] != ["dest", "args", "'CapitalModel'"]:
        raise ValueError("Capital gate must compile the generated CapitalModel")
    if not any([ast.unparse(arg) for arg in call.args] == ["repo / 'polyfish-rs'", "baseline", "env", "args"]
               for call in python_calls(main, "prepare")):
        raise ValueError("Capital gate must capture the working production crate for the baseline")
    baseline_checks = [call for call in python_calls(main, "check_proof")
                       if not call.keywords and [ast.unparse(arg) for arg in call.args] == [
                           "baseline", "'CapitalBinding.lean'", "binding", "baseline_env", "args", "BINDING_THEOREMS",
                       ]]
    proof_input = python_assignments(main.body).get("binding")
    if (len(baseline_checks) != 1 or proof_input is None
            or ast.unparse(proof_input) != "(PROOFS / 'CapitalBinding.lean').read_text()"
            or ast.unparse(settings.get("PROOFS", ast.Constant(None))) != "Path(__file__).parent"):
        raise ValueError("Capital gate must check and audit the linked binding proof on the baseline")
    return source, theorems


def check_capital_claim(links: list[tuple[str, Path]]) -> Path:
    (entry_label, source), *theorem_links = links[:-2]
    gate_source, theorems = capital_contract()
    if (source, entry_label) != (gate_source, "`capital_spawn_quadrant`"):
        raise ValueError("Capital claim must link to the Rust entry named in its gate")
    check_rust_entry(source, "capital_spawn_quadrant")
    expected_links = [(f"`{name}`", CAPITAL_BINDING) for name in sorted(theorems)]
    if sorted(theorem_links) != expected_links or theorem_links[0][0] != f"`{CAPITAL_THEOREM}`":
        raise ValueError("Capital claim must link the primary theorem and every audited corollary")
    if not re.search(r"^import CapitalModel$", lean_source(CAPITAL_BINDING), re.MULTILINE):
        raise ValueError("Capital binding must import the generated model")
    check_lean_audits(CAPITAL_BINDING, CAPITAL_NAMESPACE, theorems, "capital")
    return CAPITAL_GATE


def same_ast(node: Optional[ast.AST], expected: ast.AST) -> bool:
    return node is not None and ast.dump(node) == ast.dump(expected)


def rng_gate_contract() -> None:
    try:
        script = ast.parse(RNG_GATE.read_text(encoding="utf-8"))
        settings = python_assignments(script.body)
        functions = {item.name: item for item in script.body if isinstance(item, ast.FunctionDef)}
        methods = ast.literal_eval(settings["METHODS"])
        modules = ast.literal_eval(settings["MODULES"])
        capture = functions["capture"]
        main = functions["main"]
        check_module = functions["compile_module"]
    except (KeyError, SyntaxError, TypeError, ValueError) as exc:
        raise ValueError("Could not read the Aeneas RNG gate's methods and axiom audits") from exc

    if not same_ast(settings.get("SOURCE"), ast.parse("Path('polyfish-rs/src/dotnet_rng.rs')", mode="eval").body):
        raise ValueError("The RNG gate must name the production dotnet_rng.rs source")
    if not same_ast(settings.get("GATE_DIR"), ast.parse("Path(__file__).resolve().parent", mode="eval").body):
        raise ValueError("The RNG gate must load the linked proof files from its own directory")
    if methods != RNG_METHODS or modules != RNG_MODULES:
        raise ValueError("The RNG gate must capture both methods and audit the linked theorems")

    capture_settings = python_assignments(capture.body)
    expected_targets = ast.parse(
        "[part for m in METHODS for part in ('--start-from', f'crate::dotnet_rng::DotNetRandom::{m}')]",
        mode="eval",
    ).body
    charon_command = ast.parse(
        "[args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default', "
        "*targets, '--dest-file', llbc, '--', *options]",
        mode="eval",
    ).body
    if not (
        same_ast(capture_settings.get("targets"), expected_targets)
        and same_ast(capture_settings.get("options"), ast.parse("['--lib', '--locked']", mode="eval").body)
        and any(call.args and same_ast(call.args[0], charon_command) for call in python_calls(capture, "run"))
    ):
        raise ValueError("Charon must capture both DotNetRandom methods from the production Cargo library")

    translations = [
        call.args[0] for call in python_calls(capture, "run") if call.args and isinstance(call.args[0], ast.List)
    ]
    if not (
        same_ast(capture_settings.get("llbc"), ast.parse("dest / 'Rng.llbc'", mode="eval").body)
        and any(ast.unparse(args.elts[0]) == "args.aeneas / 'aeneas'" and ast.unparse(args.elts[-1]) == "llbc"
                for args in translations if len(args.elts) >= 2)
        and any([ast.unparse(arg) for arg in call.args] == ["'Rng'", "dest", "args", "lean_env", "set()"]
                for call in python_calls(capture, "compile_module"))
    ):
        raise ValueError("The RNG gate must translate and compile the captured Rust as Rng.lean")

    baseline = ast.parse(
        "for name, expected_axioms in MODULES.items():\n"
        "    shutil.copy2(GATE_DIR / f'{name}.lean', dest / f'{name}.lean')\n"
        "    compile_module(name, dest, args, lean_env, expected_axioms)\n"
    ).body[0]
    workspaces = [node for node in main.body if isinstance(node, ast.With)]
    body = workspaces[0].body if len(workspaces) == 1 else []
    main_settings = python_assignments(main.body)
    workspace_settings = python_assignments(body)
    if not (
        same_ast(main_settings.get("crate"), ast.parse("args.repo / 'polyfish-rs'", mode="eval").body)
        and same_ast(workspace_settings.get("dest"), ast.parse("args.out / 'baseline'", mode="eval").body)
        and same_ast(workspace_settings.get("lean_env"), ast.parse("capture(crate, dest, env, args)", mode="eval").body)
        and any(same_ast(node, baseline) for node in body if isinstance(node, ast.For))
    ):
        raise ValueError("The RNG gate must check the linked Lean modules against the baseline capture")
    if not any(
        [ast.unparse(arg) for arg in call.args] == ["output", "expected_axioms"]
        for call in python_calls(check_module, "check_axioms")
    ):
        raise ValueError("The RNG gate must audit the axioms reported by Lean")


def check_rng_claim(links: list[tuple[str, Path]], gate: Path) -> Path:
    source = REPO / "polyfish-rs/src/dotnet_rng.rs"
    expected = [(f"`DotNetRandom::{name}`", source) for name in RNG_METHODS]
    expected += [(f"`{theorem}`", RNG / f"{module}.lean") for module, theorem in RNG_PROOFS]
    expected += [("Aeneas gate", gate), ("CI workflow", GEOMETRY_WORKFLOW)]
    if links != expected:
        raise ValueError("The RNG claim must link both production methods, the three bound theorems, the gate and CI")

    rust = source.read_text(encoding="utf-8")
    implementation = re.search(r"^impl DotNetRandom\s*\{(.*?)^\}", rust, re.MULTILINE | re.DOTALL)
    if not implementation or not all(
        re.search(rf"^\s*pub fn {name}\s*\(", implementation.group(1), re.MULTILINE) for name in RNG_METHODS
    ):
        raise ValueError("Expected both production methods in the DotNetRandom implementation")
    rng_gate_contract()

    for module, theorems in RNG_MODULES.items():
        proof = repo_file(RNG / f"{module}.lean")
        check_lean_audits(proof, "PolyfishRandom", theorems, "RNG")
        imports = re.findall(r"^import (\w+)$", lean_source(proof), re.MULTILINE)
        if sorted(imports) != RNG_IMPORTS[module]:
            raise ValueError(f"{module}.lean must import its linked RNG model or proofs")

    sequence = lean_source(RNG / "RngSequenceProof.lean")
    claim = (
        "theorem seeded_samples_bounds (seed : I32) (n : Nat) : "
        "(do let rng ← DotNetRandom.new seed; samples n rng) ⦃ xs => "
        "xs.length = n ∧ ∀ x ∈ xs, 0 ≤ x.val ∧ x.val < 2147483647 ⦄ := by"
    )
    draws = (
        "def samples : Nat → DotNetRandom → Result (List I32) "
        "| 0, _ => ok [] | n + 1, rng => do "
        "let (x, next) ← rng.internal_sample let rest ← samples n next ok (x :: rest)"
    )
    normalized = " ".join(sequence.split())
    if claim not in normalized or draws not in normalized:
        raise ValueError("The RNG sequence theorem must cover every i32 seed and finite draw count from the translated methods")

    if gate == RNG_RELEASE_GATE:
        check_release_rng_gate(gate, RNG_GATE)
    return gate


def check_placement_claim(links: list[tuple[str, Path]]) -> Path:
    source = MAPGEN / "placement.rs"
    expected_links = [
        link for entry, theorem in PLACEMENT_RULES
        for link in ((f"`{entry}`", source), (f"`{theorem}`", PLACEMENT_PROOF))
    ] + [("Aeneas gate", PLACEMENT_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]
    if links != expected_links:
        raise ValueError("The placement claim must link each production function to its theorem and CI gate")
    theorems = {theorem for _, theorem in PLACEMENT_RULES}
    for entry, _ in PLACEMENT_RULES:
        check_rust_entry(source, entry.rsplit("::", 1)[-1])
    check_lean_audits(PLACEMENT_PROOF, PLACEMENT_NAMESPACE, theorems, "placement")
    proof_text = lean_source(PLACEMENT_PROOF)
    if re.findall(r"^import (\w+)$", proof_text, re.MULTILINE) != ["PlacementModel"]:
        raise ValueError("The placement proof must import the generated model")
    contracts = (
        "def widths : List I32 := [11#iscalar, 14#iscalar, 16#iscalar, 18#iscalar, 20#iscalar, 30#iscalar]",
        "def allowedProfile (profile : MapgenProfile) (width : I32) (mapType : MapType) "
        "(players : Usize) (symmetric : Bool) : Prop := profile = .Legacy ∨ "
        "(width ∈ widths ∧ mapType = .Drylands ∧ players = 2#usize ∧ symmetric = false)",
        "theorem profile_supports (profile : MapgenProfile) (width : I32) (mapType : MapType) "
        "(players : Usize) (symmetric : Bool) : ∃ allowed : Bool, "
        "_root_.polyfish.mapgen.placement.MapgenProfile.supports profile width mapType players symmetric "
        "= .ok allowed ∧ (allowed = true ↔ allowedProfile profile width mapType players symmetric) := by",
        "theorem village_terrain_eligible (terrain : TerrainType) : ∃ allowed : Bool, "
        "_root_.polyfish.mapgen.placement.village_terrain_allows terrain = .ok allowed ∧ "
        "(allowed = true ↔ terrain = .Field ∨ terrain = .Forest) := by",
    )
    if not all(contract in " ".join(proof_text.split()) for contract in contracts):
        raise ValueError("The placement proof must retain the configuration and terrain contracts")

    try:
        script = ast.parse(PLACEMENT_GATE.read_text(encoding="utf-8"))
        settings = python_assignments(script.body)
        targets = ast.literal_eval(settings["TARGETS"])
        audited = ast.literal_eval(settings["THEOREMS"])
        functions = {item.name: item for item in script.body if isinstance(item, ast.FunctionDef)}
        prepare, main = functions["prepare"], functions["main"]
        imports = {
            alias.name for item in script.body if isinstance(item, ast.ImportFrom) and item.module == "verify"
            for alias in item.names if alias.asname is None
        }
    except (KeyError, SyntaxError, TypeError, ValueError) as exc:
        raise ValueError("Could not read the Aeneas placement gate's capture and axiom checks") from exc

    capture_settings = python_assignments(prepare.body)
    main_settings = python_assignments(main.body)
    assignments = (
        (settings.get("SOURCE"), "Path('polyfish-rs/src/mapgen/placement.rs')"),
        (settings.get("PROOFS"), "Path(__file__).parent"),
        (capture_settings.get("targets"), "[part for target in TARGETS for part in ('--start-from', target)]"),
        (capture_settings.get("llbc"), "dest / 'PlacementModel.llbc'"),
        (capture_settings.get("options"), "['--lib', '--locked']"),
        (main_settings.get("proof"), "(PROOFS / 'PlacementProof.lean').read_text()"),
    )
    layout_ok = all(same_ast(node, ast.parse(expr, mode="eval").body) for node, expr in assignments)
    expected_targets = tuple(f"crate::mapgen::placement::{entry}" for entry, _ in PLACEMENT_RULES)
    if not layout_ok or targets != expected_targets or audited != theorems:
        raise ValueError("The placement gate must capture both entries and audit the linked theorems")
    if not {"run", "compile_model", "check_proof"} <= imports:
        raise ValueError("The placement gate must use the audited geometry proof helpers")

    captures = {ast.unparse(call.args[0]) for call in python_calls(prepare, "run") if call.args}
    commands = {
        "[args.aeneas / 'charon', 'cargo', '--preset=aeneas', '--sysroot', 'default', *targets, '--dest-file', llbc, '--', *options]",
        "[args.aeneas / 'aeneas', '-backend', 'lean', '-dest', dest, '-no-progress-bar', '-print-error-emitters', '-filter-trait-methods', llbc]",
    }
    compile_calls = [call for call in python_calls(prepare, "compile_model")
                     if [ast.unparse(arg) for arg in call.args] == ["dest", "args", "'PlacementModel'"]]
    if not commands <= captures or len(compile_calls) != 1:
        raise ValueError("The placement gate must capture and compile the production model")

    baseline = [
        call for call in python_calls(main, "check_proof")
        if not call.keywords and [ast.unparse(arg) for arg in call.args] == [
            "baseline", "'PlacementProof.lean'", "proof", "baseline_env", "args", "THEOREMS",
        ]
    ]
    if len(baseline) != 1 or not any(
        [ast.unparse(arg) for arg in call.args] == ["repo / 'polyfish-rs'", "baseline", "env", "args"]
        for call in python_calls(main, "prepare")
    ):
        raise ValueError("The placement gate must check the linked proof against the production crate")
    return PLACEMENT_GATE


def check_proof_domains(requests: dict[Path, Request]) -> None:
    widths = "def boardWidths : List Nat := [11, 14, 16, 18, 20, 30]"
    sides = "def gridSides : List Nat := [2, 3, 4]"
    axis_domain = (
        "∀ width, width ∈ boardWidths → ∀ side, side ∈ gridSides → ∀ region, region < side → "
        "let entry := entryProgForBody program program.entryDefId"
    )
    scopes = {
        requests[ANNEAL / "request.json"].spec: (
            "∀ x y size : BitVec 128, truncateBits .i32 x = x → truncateBits .i32 y = y → "
            "truncateBits .i32 size = size → ∃ accepted : Bool,",
        ),
        requests[ANNEAL / "capital-quadrants/request.json"].spec: (
            "def playerCount (bits : BitVec 128) : ScalarVal := ⟨.isize, false, bits⟩",
            "∀ bits : BitVec 128, truncateBits .isize bits = bits → ∃ side : Int,",
        ),
        requests[ANNEAL / "capital-axis-start/request.json"].spec: (widths, sides, axis_domain),
        requests[ANNEAL / "capital-axis-end/request.json"].spec: (widths, sides, axis_domain),
        requests[ANNEAL / "village-spacing/request.json"].spec: (
            "∀ distance : BitVec 128, ∀ relaxed capital : Bool, "
            "truncateBits .i32 distance = distance → ∃ answer : Bool,",
        ),
        GEOMETRY / "CapitalContract.lean": (
            "private def widths : Vector Nat 6 := ⟨#[11, 14, 16, 18, 20, 30], rfl⟩",
            "def width (kind : Fin 6) : Nat := widths[kind.val]",
        ),
        CAPITAL_BINDING: (
            "theorem classifier_returns (kind : Fin 6) (players : Std.Usize) (idx : Std.I32) "
            "(hNonNeg : 0 ≤ idx.val) (hBoard : idx.val.toNat < width kind * width kind) : "
            "mapgen.capital_spawn_quadrant idx (i32 (width kind)) players = "
            "Result.ok ((CapitalContract.decode (width kind) (side (playerBucket players)) idx.val.toNat).map i32)",
            "theorem sampled_checked_construction (kind : Fin 6) (players : Std.Usize) "
            "(qx qy : Fin (side (playerBucket players))) (x y : Nat) "
            "(hx : fits (width kind) (side (playerBucket players)) qx.val x) "
            "(hy : fits (width kind) (side (playerBucket players)) qy.val y) :",
        ),
        GEOMETRY / "GeometryUniversal.lean": (
            "theorem square_indices_correct (idx radius size : I32) "
            "(hs : 0 < size.val ∧ size.val ≤ 30) (hr : 0 ≤ radius.val ∧ radius.val ≤ 30) "
            "(hi : 0 ≤ idx.val ∧ idx.val < size.val * size.val) : "
            "polyfish.functions.get_square_indices idx radius size ⦃ sites => "
            "sites.val.map IScalar.val = squareSites idx.val radius.val size.val ⦄",
        ),
    }
    for path, fragments in scopes.items():
        statement = " ".join(lean_source(path).split())
        if any(fragment not in statement for fragment in fragments):
            raise ValueError(f"Formal input domain changed in {path.relative_to(REPO)}")


def check_v2_public_claim(links: list[tuple[str, Path]]) -> Path:
    source = MAPGEN.with_suffix(".rs")
    theorems = {f"V2.{name}" for name in V2_THEOREMS}
    expected = [
        *((f"`{entry}`", source) for entry in V2_ENTRIES),
        *((f"`V2.{name}`", V2_PUBLIC_PROOF) for name in V2_THEOREMS),
        ("Aeneas gate", QUOTA_GATE),
        ("CI workflow", GEOMETRY_WORKFLOW),
    ]
    if links != expected:
        raise ValueError("The V2 claim must link each public entry, its theorem, and the release gate")
    for entry in V2_ENTRIES:
        check_rust_entry(source, entry)
    if re.search(r"\b(?:axiom|sorry|admit|native_decide|unsafe)\b", lean_source(V2_PUBLIC_PROOF)):
        raise ValueError("The public V2 proof must use audited Lean theorems without proof shortcuts")
    check_lean_audits(V2_PUBLIC_PROOF, "V2", theorems, "public V2")
    gate = ast.parse(QUOTA_GATE.read_text(encoding="utf-8"))
    modules = ast.literal_eval(python_assignments(gate.body)["V2"])
    if modules.get("V2Public") != set(V2_THEOREMS):
        raise ValueError("The release quota gate must check the three public V2 theorems")
    verification = next((node for node in gate.body
                         if isinstance(node, ast.FunctionDef) and node.name == "verify_v2"), None)
    loop = next((node for node in verification.body
                 if isinstance(node, ast.For) and ast.unparse(node.iter) == "V2.items()"), None) if verification else None
    statements = {ast.unparse(node) for node in loop.body} if loop else set()
    if not {
        "proof = (root / file).read_text()",
        "(dest / file).write_text(proof)",
        "rc, output = run([args.lean, '-o', module + '.olean', file], dest, env, log)",
        "require(rc == 0, f'{module} failed: {log}')",
        "audit(output, 'V2', names)",
    } <= statements:
        raise ValueError("The release quota gate must compile and audit its linked V2 proof modules")
    return QUOTA_GATE


def check_claims(requests: dict[Path, Request]) -> None:
    check_public_specification(REPO)
    check_scope_text(SHEET.read_text(encoding="utf-8"))
    check_parallel_completion(GEOMETRY_WORKFLOW.read_text(encoding="utf-8"))
    check_aeneas_development_profile(
        GEOMETRY_WORKFLOW,
        REPO / ".github/actions/setup-aeneas/action.yml",
        (GEOMETRY_GATE, CAPITAL_GATE, PLACEMENT_GATE, RNG_GATE),
    )
    for gate in ACTIVE_GATES:
        check_workflow_gate(gate)
    for lane in ("development", "release-rng", "release-independent"):
        markers = [name for job, name in ACTIVE_GATES.values() if job == lane]
        if sorted(LANES[lane]) != sorted(markers):
            raise ValueError(f"The {lane} lane must require current-attempt completion evidence for every retained gate")
    if sorted(LANES["release"]) != sorted(name for lane, name in ACTIVE_GATES.values() if lane.startswith("release-")):
        raise ValueError("The release aggregate must require completion evidence from both release lanes")

    mapgen_requests = {path: request for path, request in requests.items()
                       if request.source == MAPGEN.with_suffix(".rs") or request.source.is_relative_to(MAPGEN)}
    documented = set()
    for number, bullet in enumerate(claim_bullets(), start=1):
        try:
            matches = list(re.finditer(LINK, bullet))
            links = [(match[1], repo_file(SHEET.parent / match[2])) for match in matches]
            if (len(links) >= 2 and links[-2][0] == "Aeneas gate"
                    and links[-1] == ("CI workflow", GEOMETRY_WORKFLOW)):
                gate = links[-2][1]
                if gate in (RNG_GATE, RNG_RELEASE_GATE):
                    path = check_rng_claim(links, gate)
                elif gate == CAPITAL_GATE:
                    path = check_capital_claim(links)
                elif gate == PLACEMENT_GATE:
                    path = check_placement_claim(links)
                elif gate == BOARD_TILES_DENSE_GATE:
                    path = gate
                    check_board_tiles_dense_binding(links, REPO, gate, GEOMETRY_WORKFLOW, check_lean_audits)
                elif gate == QUOTA_GATE:
                    path = check_v2_public_claim(links)
                else:
                    path = check_geometry_claim(links)
            else:
                path = check_anneal_claim(links, mapgen_requests)
            wording = " ".join(bullet[:matches[0].start()].split())
            if wording != CLAIM_TEXT.get(path):
                raise ValueError("Claim text differs from the reviewed wording for the linked proof")
            if path in documented:
                raise ValueError(f"Duplicate claim for {path.relative_to(REPO)}")
            documented.add(path)
        except (KeyError, SyntaxError, TypeError, ValueError) as exc:
            raise ValueError(f"Verified claim {number}: {exc}") from exc
    if set(CLAIM_TEXT) != documented or not mapgen_requests.keys() <= documented:
        raise ValueError("Reviewed wording must match the verified claims")
    check_proof_domains(requests)


def matrix_entry(path: Path) -> dict[str, str]:
    pilot = path == ANNEAL / "request.json"
    name = "map-bounds" if pilot else path.parent.name
    return {
        "name": name,
        "request": path.relative_to(REPO).as_posix(),
        "receipt": "anneal-receipt" if pilot else f"anneal-{name}-receipt",
    }


def main() -> None:
    requests = {path: read_request(path) for path in sorted(ANNEAL.rglob("request.json"))}
    if requests.keys() != {ANNEAL / path for path in ANNEAL_TARGETS}:
        raise ValueError("Anneal requests must match the reviewed bounds, spacing, and capital requests")
    used_lean = {file for request in requests.values() for file in (request.spec, request.proof, *request.auxiliary)}
    orphaned = sorted(path.relative_to(REPO).as_posix() for path in ANNEAL.rglob("*.lean") if path not in used_lean)
    if orphaned:
        raise ValueError(f"Lean files missing from verification requests: {', '.join(orphaned)}")
    for path, request in requests.items():
        source, entry = ANNEAL_TARGETS[path.relative_to(ANNEAL).as_posix()]
        if (request.source, request.entry) != (REPO / "polyfish-rs/src" / source, entry):
            raise ValueError(f"Anneal request must capture {entry} from {source}")
        required = ({ANNEAL / "CapitalAxisRun.lean"} if path.parent.name in
                    ("capital-axis-start", "capital-axis-end") else set())
        if request.auxiliary != required:
            raise ValueError(f"Unexpected auxiliary Lean modules in {path.relative_to(REPO)}")
        if (request.spec, request.proof) != (path.with_name("Spec.lean"), path.with_name("Proof.lean")):
            raise ValueError(f"Expected local Spec.lean and Proof.lean for {path.relative_to(REPO)}")
    bounds = requests[ANNEAL / "request.json"]
    check_anneal_claim([
        ("`is_in_bounds`", bounds.source), ("`Spec.mapBounds`", bounds.spec),
        ("`Proof.verify`", bounds.proof), ("Request", ANNEAL / "request.json"),
    ], requests)
    check_claims(requests)
    matrix = [matrix_entry(path) for path in requests]
    if len({item["name"] for item in matrix}) != len(matrix):
        raise ValueError("The Anneal matrix has duplicate proof names")
    print(json.dumps({"proof": matrix}, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"Mapgen verification bindings: {error}")
