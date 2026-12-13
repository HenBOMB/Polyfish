"""Check the mapgen claim links and emit the Anneal CI matrix as JSON."""

import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from mapgen_aeneas_completion import check_parallel_completion
from mapgen_board_init_binding import BOARD_INIT_CLAIM, BOARD_INIT_INVOCATION, check_board_init_binding
from mapgen_board_tiles_dense_binding import BOARD_TILES_DENSE_CLAIM, check_board_tiles_dense_binding
from mapgen_capital_writes_binding import CAPITAL_WRITES_CLAIM, CAPITAL_WRITES_INVOCATION, check_capital_writes_binding
from mapgen_late_features_source import check_late_feature_sources
from mapgen_next_float_binding import NEXT_FLOAT_CLAIM, check_next_float_binding
from mapgen_outer_village_binding import (
    OUTER_VILLAGE_CLAIM, OUTER_VILLAGE_INVOCATION, RELEASE_VILLAGE_INVOCATION,
    check_outer_village_binding, production_phase_is_bound,
)
from mapgen_quadrant_filter_binding import (
    QUADRANT_FILTER_CLAIM, QUADRANT_FILTER_INVOCATION, check_quadrant_filter_binding,
)
from mapgen_quadrant_scores_binding import (
    QUADRANT_SCORES_CLAIM, QUADRANT_SCORES_INVOCATION, check_quadrant_scores_binding,
)
from mapgen_quadrant_select_binding import (
    QUADRANT_SELECT_CLAIM, QUADRANT_SELECT_INVOCATION, check_quadrant_select_binding,
)
from mapgen_range_binding import (
    NEXT_FLOAT_INVOCATION, RANGE_INVOCATION, RELEASE_RANGE_CLAIM, RELEASE_RANGE_INVOCATION, check_range_binding,
)
from mapgen_release_capital_binding import CAPITAL_RELEASE_CLAIM, CAPITAL_RELEASE_INVOCATION, check_release_capital_binding
from mapgen_release_rng import RELEASE_CLAIM, RELEASE_INVOCATION, check_release_rng_gate
from mapgen_settlement_handoff_source import check_settlement_handoff_source
from mapgen_release_village_binding import (
    COVERAGE_CLAIM, COVERAGE_GATE, COVERAGE_PROOF, RELEASE_VILLAGE_CLAIM,
    check_release_village_binding, check_village_coverage_binding,
)
from mapgen_resource_roll_binding import (
    RESOURCE_ROLL_CLAIM, RESOURCE_ROLL_GATE, RESOURCE_ROLL_PROOF, check_resource_roll_binding,
)
from mapgen_resource_choice_binding import (
    RESOURCE_CHOICE_CLAIM, RESOURCE_CHOICE_GATE, RESOURCE_CHOICE_PROOF, check_resource_choice_binding,
)
from mapgen_resource_chooser_binding import (
    RESOURCE_CHOOSER_CLAIM, RESOURCE_CHOOSER_GATE, RESOURCE_CHOOSER_PROOF, check_resource_chooser_binding,
)
from mapgen_resource_square_binding import RESOURCE_CLAIMS, check_resource_binding
from mapgen_specification import check_public_specification
from mapgen_settlement_handoff_binding import (
    SETTLEMENT_HANDOFF_CLAIM, SETTLEMENT_HANDOFF_GATE, SETTLEMENT_HANDOFF_PROOF, check_settlement_handoff_binding,
)
from mapgen_settlement_resource_loop_binding import (
    BRIDGE_CLAIM, BRIDGE_GATE, BRIDGE_PROOF, check_settlement_resource_bridge_binding,
    SETTLEMENT_RESOURCE_LOOP_CLAIM, SETTLEMENT_RESOURCE_LOOP_GATE, SETTLEMENT_RESOURCE_LOOP_PROOF,
    check_settlement_resource_loop_binding,
)
from mapgen_post_settlement_binding import (
    POST_SETTLEMENT_CLAIM, POST_SETTLEMENT_GATE, POST_SETTLEMENT_PROOF, check_post_settlement_binding,
    PRESERVATION_CLAIM, PRESERVATION_GATE, PRESERVATION_PROOF, check_post_settlement_preservation_binding,
)
from mapgen_settlement_schedule_binding import (
    SETTLEMENT_SCHEDULE_CLAIM, SETTLEMENT_SCHEDULE_GATE, SETTLEMENT_SCHEDULE_PROOF, check_settlement_schedule_binding,
)
from mapgen_start_board_claim import START_BOARD_CLAIM, START_BOARD_INVOCATION, check_start_board_binding
from mapgen_structure_materialization_binding import (
    FINAL_STRUCTURE_FRAME_CLAIM, FINAL_STRUCTURE_FRAME_GATE, FINAL_STRUCTURE_FRAME_PROOF,
    check_final_structure_frame_binding,
    STRUCTURE_INSERTION_CLAIM, STRUCTURE_INSERTION_GATE, STRUCTURE_INSERTION_PROOF, check_structure_insertion_binding,
    check_structure_insertion_source,
    STRUCTURE_MATERIALIZATION_CLAIM, STRUCTURE_MATERIALIZATION_INVOCATION, check_structure_materialization_binding,
    STRUCTURE_LOOKUP_MODEL_CLAIM, check_structure_lookup_model_binding,
)
from mapgen_structure_tag_binding import STRUCTURE_TAG_CLAIM, STRUCTURE_TAG_INVOCATION, check_structure_tag_binding
from mapgen_tile_field_binding import TILE_FIELD_CLAIM, TILE_FIELD_GATE, TILE_FIELD_PROOF, check_tile_field_binding
from mapgen_late_features_binding import (
    LATE_FEATURE_CLAIM, LATE_FEATURE_GATE, LATE_FEATURE_PROOF, check_late_features_binding,
)
from mapgen_tile_key_binding import TILE_KEY_CLAIM, TILE_KEY_GATE, TILE_KEY_PROOF, check_tile_key_binding
from mapgen_verification_scope import check_aeneas_development_profile, check_anneal_compilation, check_scope_text
from mapgen_village_eligibility_binding import ELIGIBILITY_CLAIM, ELIGIBILITY_INVOCATION, check_village_eligibility_binding


ANNEAL = Path(__file__).resolve().parent
REPO = ANNEAL.parents[2]
PROOF_LEDGER = Path("Specifications/mapgen-proof-ledger.md")
SHEET = REPO / PROOF_LEDGER
MAPGEN = REPO / "polyfish-rs/src/mapgen"
GEOMETRY = ANNEAL.parent / "aeneas/geometry"
GEOMETRY_WORKFLOW = REPO / ".github/workflows/aeneas-geometry.yml"
GEOMETRY_GATE = GEOMETRY / "verify.py"
BOARD_INIT_GATE = GEOMETRY / "verify_board_init_release.py"
BOARD_TILES_DENSE_GATE = GEOMETRY / "verify_board_tiles_dense_release.py"
BOARD_TILES_DENSE_INVOCATION = (
    'python3 "$gate/verify_board_tiles_dense_release.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-board-tiles-dense-release-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib"'
)
GEOMETRY_NAMESPACE = "PolyfishGeometry"
GEOMETRY_THEOREM = f"{GEOMETRY_NAMESPACE}.square_indices_correct"
CAPITAL_GATE = GEOMETRY / "verify_capital.py"
CAPITAL_RELEASE_GATE = GEOMETRY / "verify_capital_release.py"
CAPITAL_WRITES_GATE = GEOMETRY / "verify_capital_writes_release.py"
QUADRANT_FILTER_GATE = GEOMETRY / "verify_quadrant_filter_release.py"
QUADRANT_SCORES_GATE = GEOMETRY / "verify_quadrant_scores_release.py"
QUADRANT_SELECT_GATE = GEOMETRY / "verify_quadrant_select_release.py"
START_BOARD_GATE = GEOMETRY / "verify_start_board_release.py"
STRUCTURE_TAG_GATE = GEOMETRY / "verify_structure_tag_release.py"
STRUCTURE_MATERIALIZATION_GATE = GEOMETRY / "verify_structure_materialization_release.py"
STRUCTURE_LOOKUP_MODEL = GEOMETRY / "StructureLookupModel.lean"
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
PRUNING_GATE = GEOMETRY / "verify_village_pruning.py"
OUTER_VILLAGE_GATE = GEOMETRY / "verify_village_placement.py"
RELEASE_VILLAGE_GATE = GEOMETRY / "verify_village_release.py"
ELIGIBILITY_GATE = GEOMETRY / "verify_village_eligibility.py"
PRUNING_PROOF = GEOMETRY / "VillagePruningProof.lean"
PRUNING_NAMESPACE = "PolyfishVillagePruning"
PRUNING_THEOREMS = tuple(
    f"{PRUNING_NAMESPACE}.{name}" for name in ("distance_spec", "prune_exact", "prune_shrinks", "pruning_trace")
)
RNG = ANNEAL.parent / "aeneas/rng"
RNG_GATE = RNG / "verify.py"
RNG_RELEASE_GATE = RNG / "verify_release.py"
RANGE = ANNEAL.parent / "aeneas/range_sampling"
RANGE_GATE = RANGE / "verify_model.py"
RANGE_RELEASE_GATE = RANGE / "verify_release.py"
NEXT_FLOAT_GATE = RANGE / "verify_next_float_release.py"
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
    CAPITAL_RELEASE_GATE: CAPITAL_RELEASE_CLAIM,
    CAPITAL_WRITES_GATE: CAPITAL_WRITES_CLAIM,
    QUADRANT_FILTER_GATE: QUADRANT_FILTER_CLAIM,
    QUADRANT_SCORES_GATE: QUADRANT_SCORES_CLAIM,
    QUADRANT_SELECT_GATE: QUADRANT_SELECT_CLAIM,
    START_BOARD_GATE: START_BOARD_CLAIM,
    STRUCTURE_TAG_GATE: STRUCTURE_TAG_CLAIM,
    STRUCTURE_MATERIALIZATION_GATE: STRUCTURE_MATERIALIZATION_CLAIM,
    STRUCTURE_LOOKUP_MODEL: STRUCTURE_LOOKUP_MODEL_CLAIM,
    GEOMETRY / STRUCTURE_INSERTION_PROOF: STRUCTURE_INSERTION_CLAIM,
    GEOMETRY / FINAL_STRUCTURE_FRAME_PROOF: FINAL_STRUCTURE_FRAME_CLAIM,
    ANNEAL / "tile-rotation/request.json": (
        "For a square board of width 1 through 30, rotating any valid row-major tile index by 180 "
        "degrees returns a valid index whose row and column are reversed. A second rotation returns "
        "the original index. Both calls terminate. The only fixed tile is the center of a board with "
        "odd width."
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
    PRUNING_GATE: (
        "For every profile and in-bounds indices on a square board of width 1 through 30, "
        "post-terrain village candidate pruning terminates and keeps exactly the candidates at or "
        "beyond the profile's Chebyshev spacing threshold of 2 or 3, preserving their order and "
        "multiplicity. Selecting a listed tile strictly reduces the candidate count. Across pruning "
        "calls whose selections come from their current lists, the selected tiles are pairwise "
        "spaced by that threshold, and the selection count plus the remaining count is at most the initial count."
    ),
    OUTER_VILLAGE_GATE: OUTER_VILLAGE_CLAIM,
    **{GEOMETRY / proof: claim for proof, claim in RESOURCE_CLAIMS.items()},
    RANGE / RESOURCE_ROLL_PROOF: RESOURCE_ROLL_CLAIM,
    GEOMETRY / RESOURCE_CHOICE_PROOF: RESOURCE_CHOICE_CLAIM,
    GEOMETRY / RESOURCE_CHOOSER_PROOF: RESOURCE_CHOOSER_CLAIM,
    GEOMETRY / TILE_KEY_PROOF: TILE_KEY_CLAIM,
    GEOMETRY / TILE_FIELD_PROOF: TILE_FIELD_CLAIM,
    GEOMETRY / LATE_FEATURE_PROOF: LATE_FEATURE_CLAIM,
    GEOMETRY / SETTLEMENT_SCHEDULE_PROOF: SETTLEMENT_SCHEDULE_CLAIM,
    GEOMETRY / SETTLEMENT_RESOURCE_LOOP_PROOF: SETTLEMENT_RESOURCE_LOOP_CLAIM,
    GEOMETRY / POST_SETTLEMENT_PROOF: POST_SETTLEMENT_CLAIM,
    GEOMETRY / PRESERVATION_PROOF: PRESERVATION_CLAIM,
    GEOMETRY / BRIDGE_PROOF: BRIDGE_CLAIM,
    GEOMETRY / SETTLEMENT_HANDOFF_PROOF: SETTLEMENT_HANDOFF_CLAIM,
    GEOMETRY / COVERAGE_PROOF: COVERAGE_CLAIM,
    ELIGIBILITY_GATE: ELIGIBILITY_CLAIM,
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
    RELEASE_VILLAGE_GATE: RELEASE_VILLAGE_CLAIM,
    RANGE_RELEASE_GATE: RELEASE_RANGE_CLAIM,
    NEXT_FLOAT_GATE: NEXT_FLOAT_CLAIM,
    BOARD_INIT_GATE: BOARD_INIT_CLAIM,
    BOARD_TILES_DENSE_GATE: BOARD_TILES_DENSE_CLAIM,
    RANGE_GATE: (
        "In the gate's checked Cargo development configuration, for ordered signed 32-bit endpoints "
        "`lo < hi` and a valid RNG state, `next_range` completes, "
        "returns a value in `[lo, hi)`, and preserves the RNG invariant. When `hi ≤ lo`, it returns `lo` "
        "and leaves the state unchanged. For widths 11, 14, 16, 18, 20, and 30, every `usize` player count, "
        "and an already selected valid quadrant, two axis draws and checked flattening produce an index "
        "whose replay classification recovers that quadrant. Both draws complete and leave a valid state "
        "when starting from any valid RNG state, including `DotNetRandom::new(seed)` for every signed "
        "32-bit seed. The source binding trusts the pinned compiler, Charon and its pretty printer, "
        "Aeneas, and the local LLBC validator and translator. It relies on the compiler and Charon for "
        "well-formed borrows and storage lifetimes."
    ),
}


@dataclass(frozen=True)
class Request:
    source: Path
    entry: str
    spec: Path
    proof: Path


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
        source_root = path.parent / compilation["source_root"]
        source = repo_file(source_root / compilation["crate_root"])
        sources = {
            repo_file(source_root / name) for name in compilation["source_files"]
        }
        if source not in sources:
            raise ValueError("The compiled crate root must be listed in source_files")

        scope = data["scope"]
        roots = scope["roots"]
        if scope["kind"] != "selected_unit" or not isinstance(roots, list) or len(roots) != 1:
            raise ValueError("Expected a selected_unit scope with one Rust entry point")
        (entry,) = roots
        if not re.fullmatch(r"[A-Za-z_]\w*", entry):
            raise ValueError("Expected a Rust function name as the selected root")

        proof_root = path.parent / data["proof"]["source_root"]
        proof_files = {}
        for item in data["proof"]["sources"]:
            module = item["module"]
            expected_role = "specification" if module == "Spec" else "proof"
            if module in proof_files or item["role"] != expected_role:
                raise ValueError(f"Expected one {module} module with role {expected_role}")
            proof_files[module] = repo_file(proof_root / item["path"])
        if not {"Spec", "Proof"} <= proof_files.keys():
            raise ValueError("Expected Spec and Proof modules")
        return Request(source, entry, proof_files["Spec"], proof_files["Proof"])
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


def check_workflow_gate(gate: Path, expected_invocation: str | None = None, *, job_name: str | None = None) -> None:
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
    conditional = r"['\"]?(?:if|continue-on-error)['\"]?:"
    for name, job in zip(job_blocks[::2], job_blocks[1::2]):
        if (job_name is not None and name != job_name) or re.search(rf"^    {conditional}", job, re.MULTILINE):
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
                if expected_invocation is not None and " ".join(call[0].split()) != expected_invocation:
                    continue
                output = re.search(r' --out "\$RUNNER_TEMP/([\w-]+)"(?:[ \t]|$)', call[0])
                if output and any(output[1] in required_completion_outputs(later) for later in steps[number + 1:]):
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
    check_workflow_gate(gate)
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
    check_workflow_gate(CAPITAL_GATE)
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
        check_workflow_gate(gate, RELEASE_INVOCATION)
        check_release_rng_gate(gate, RNG_GATE)
    else:
        check_workflow_gate(gate)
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
    check_workflow_gate(PLACEMENT_GATE)
    return PLACEMENT_GATE


def check_pruning_claim(links: list[tuple[str, Path]]) -> Path:
    functions_source = REPO / "polyfish-rs/src/functions.rs"
    placement_source = MAPGEN / "placement.rs"
    expected_links = [
        ("`get_chebyshev_distance`", functions_source),
        (f"`{PRUNING_THEOREMS[0]}`", PRUNING_PROOF),
        ("`MapgenProfile::prune_village_candidates`", placement_source),
        *((f"`{name}`", PRUNING_PROOF) for name in PRUNING_THEOREMS[1:]),
        ("Aeneas gate", PRUNING_GATE),
        ("CI workflow", GEOMETRY_WORKFLOW),
    ]
    if links != expected_links:
        raise ValueError("The pruning claim must link the production entries, theorem audits and CI gate")
    check_rust_entry(functions_source, "get_chebyshev_distance")
    check_rust_entry(placement_source, "prune_village_candidates")
    generator = MAPGEN.with_suffix(".rs").read_text(encoding="utf-8")
    writes = (MAPGEN / "village_writes.rs").read_text(encoding="utf-8")
    prune = r"^        profile\.prune_village_candidates\(&mut candidates, selected, width\);$"
    if not production_phase_is_bound(generator, writes) or len(re.findall(prune, writes, re.MULTILINE)) != 1:
        raise ValueError("Expected the bound pruning method in the production village selection loop")

    check_lean_audits(PRUNING_PROOF, PRUNING_NAMESPACE, set(PRUNING_THEOREMS), "pruning")
    proof_text = lean_source(PRUNING_PROOF)
    if re.findall(r"^import (\w+)$", proof_text, re.MULTILINE) != ["VillagePruning"]:
        raise ValueError("The pruning proof must import the generated model")
    contracts = (
        "private abbrev prune := polyfish.mapgen.placement.MapgenProfile.prune_village_candidates",
        "def distance (a b width : Int) : Int := max |a % width - b % width| |a / width - b / width|",
        "def spacing : Profile → Int | .DrylandsSpacing | .DenseDrylands => 2 | .Legacy | .DrylandsEdge => 3",
        "def on_board (width candidate : I32) : Prop := 0 ≤ candidate.val ∧ candidate.val < width.val * width.val",
        "def stays (profile : Profile) (selected width candidate : I32) : Bool := "
        "decide (spacing profile ≤ distance candidate.val selected.val width.val)",
        "theorem distance_spec (a b width : I32) (hw : 0 < width.val ∧ width.val ≤ 30) "
        "(ha : on_board width a) (hb : on_board width b) : polyfish.functions.get_chebyshev_distance a b width "
        "⦃ r => r.val = distance a.val b.val width.val ⦄ := by",
        "theorem prune_exact (profile : Profile) (candidates : Candidates) (selected width : I32) "
        "(hw : 0 < width.val ∧ width.val ≤ 30) (hs : on_board width selected) "
        "(hboard : ∀ a ∈ candidates.val, on_board width a) : prune profile candidates selected width "
        "⦃ result => result.val = candidates.val.filter (stays profile selected width) ⦄ := by",
        "theorem prune_shrinks (profile : Profile) (candidates : Candidates) (selected width : I32) "
        "(hw : 0 < width.val ∧ width.val ≤ 30) (hselected : selected ∈ candidates.val) "
        "(hboard : ∀ a ∈ candidates.val, on_board width a) : prune profile candidates selected width "
        "⦃ result => result.length < candidates.length ⦄ := by",
        "(member : a ∈ candidates.val) (pruning : prune profile candidates a width = .ok next) "
        "(rest : PruningTrace profile width next later remaining) : "
        "PruningTrace profile width candidates (a :: later) remaining",
        "theorem pruning_trace (profile : Profile) (width : I32) "
        "(hw : 0 < width.val ∧ width.val ≤ 30) {candidates remaining : Candidates} "
        "{selections : List I32} (trace : PruningTrace profile width candidates selections remaining) "
        "(hboard : ∀ a ∈ candidates.val, on_board width a) : selections ⊆ candidates.val ∧ "
        "selections.length + remaining.length ≤ candidates.length ∧ "
        "selections.Pairwise (fun a b => spacing profile ≤ distance b.val a.val width.val) := by",
    )
    normalized = " ".join(proof_text.split())
    if any(contract not in normalized for contract in contracts):
        raise ValueError("The pruning proof must retain the exact filter, strict decrease and trace contracts")

    try:
        script = ast.parse(PRUNING_GATE.read_text(encoding="utf-8"))
        settings = python_assignments(script.body)
        functions = {item.name: item for item in script.body if isinstance(item, ast.FunctionDef)}
        prepare, main = functions["prepare"], functions["main"]
        configured = {key: ast.literal_eval(settings[key]) for key in ("MODEL", "PROOF", "TARGET", "THEOREMS")}
    except (KeyError, SyntaxError, TypeError, ValueError) as exc:
        raise ValueError("Could not read the Aeneas pruning gate's capture and axiom checks") from exc
    source = ast.unparse(settings.get("SOURCE", ast.Constant(None)))
    if source != f"Path({placement_source.relative_to(REPO).as_posix()!r})" or configured != {
        "MODEL": "VillagePruning",
        "PROOF": PRUNING_PROOF.name,
        "TARGET": "crate::mapgen::placement::MapgenProfile::prune_village_candidates",
        "THEOREMS": set(PRUNING_THEOREMS),
    }:
        raise ValueError("The pruning gate must capture the production method and audit the linked theorems")
    capture_calls = {ast.unparse(call) for call in python_calls(prepare, "capture")}
    expected_capture = (
        "capture(repo / 'polyfish-rs', dest, env, args, model=MODEL, target=TARGET, "
        "source_path=SOURCE, generated_target=GENERATED_TARGET)"
    )
    imports = {
        alias.name for item in script.body if isinstance(item, ast.ImportFrom) and item.module == "verify"
        for alias in item.names if alias.asname is None
    }
    if capture_calls != {expected_capture} or not {"capture", "compile_model", "check_proof"} <= imports:
        raise ValueError("The pruning gate must use the audited production capture and proof helpers")
    if ast.unparse(prepare.body[-1]) != "return compile_model(dest, args, MODEL)":
        raise ValueError("The pruning gate must compile the generated production model")
    expected_nodes = (
        "proof = Path(__file__).with_name(PROOF).read_text()",
        "baseline = args.out / 'baseline'",
        "baseline_env = prepare(args.repo, baseline, env, args)",
        "check_proof(baseline, PROOF, proof, baseline_env, args, THEOREMS)",
    )
    nodes = {ast.unparse(node) for node in ast.walk(main) if isinstance(node, ast.stmt)}
    if any(statement not in nodes for statement in expected_nodes):
        raise ValueError("The pruning gate must check the linked proof against the production crate")
    check_workflow_gate(PRUNING_GATE)
    return PRUNING_GATE


def check_proof_domains(requests: dict[Path, Request]) -> None:
    widths = "def boardWidths : List Nat := [11, 14, 16, 18, 20, 30]"
    sides = "def gridSides : List Nat := [2, 3, 4]"
    axis_domain = (
        "∀ width, width ∈ boardWidths → ∀ side, side ∈ gridSides → ∀ region, region < side → "
        "let entry := entryProgForBody program program.entryDefId"
    )
    scopes = {
        requests[ANNEAL / "capital-quadrants/request.json"].spec: (
            "def playerCount (bits : BitVec 128) : ScalarVal := ⟨.isize, false, bits⟩",
            "∀ bits : BitVec 128, truncateBits .isize bits = bits → ∃ side : Int,",
        ),
        requests[ANNEAL / "capital-axis-start/request.json"].spec: (widths, sides, axis_domain),
        requests[ANNEAL / "capital-axis-end/request.json"].spec: (widths, sides, axis_domain),
        requests[ANNEAL / "tile-rotation/request.json"].spec: (
            "∀ width : Nat, 0 < width → width ≤ 30 → ∀ index : Nat, index < width * width → ∃ opposite : Nat,",
        ),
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


def check_claims(requests: dict[Path, Request]) -> None:
    check_public_specification(REPO)
    check_scope_text(SHEET.read_text(encoding="utf-8"))
    check_parallel_completion(GEOMETRY_WORKFLOW.read_text(encoding="utf-8"))
    check_aeneas_development_profile(
        GEOMETRY_WORKFLOW,
        REPO / ".github/actions/setup-aeneas/action.yml",
        (GEOMETRY_GATE, CAPITAL_GATE, PLACEMENT_GATE, PRUNING_GATE, RNG_GATE, RANGE_GATE, OUTER_VILLAGE_GATE,
         ELIGIBILITY_GATE),
    )
    check_workflow_gate(OUTER_VILLAGE_GATE, OUTER_VILLAGE_INVOCATION, job_name="geometry-development")
    check_workflow_gate(RELEASE_VILLAGE_GATE, RELEASE_VILLAGE_INVOCATION, job_name="geometry-release-rng")
    check_workflow_gate(NEXT_FLOAT_GATE, NEXT_FLOAT_INVOCATION, job_name="geometry-release-rng")
    check_workflow_gate(BOARD_INIT_GATE, BOARD_INIT_INVOCATION, job_name="geometry-release-independent")
    check_workflow_gate(BOARD_TILES_DENSE_GATE, BOARD_TILES_DENSE_INVOCATION, job_name="geometry-release-independent")
    for gate in ("verify_reserved_start.py", "verify_board_resources_dense.py", "verify_quota.py"):
        check_workflow_gate(GEOMETRY / gate, job_name="geometry-release-independent")
    check_workflow_gate(CAPITAL_WRITES_GATE, CAPITAL_WRITES_INVOCATION, job_name="geometry-release-independent")
    check_workflow_gate(QUADRANT_FILTER_GATE, QUADRANT_FILTER_INVOCATION, job_name="geometry-release-independent")
    check_workflow_gate(QUADRANT_SCORES_GATE, QUADRANT_SCORES_INVOCATION, job_name="geometry-release-independent")
    check_workflow_gate(QUADRANT_SELECT_GATE, QUADRANT_SELECT_INVOCATION, job_name="geometry-release-rng")
    check_workflow_gate(START_BOARD_GATE, START_BOARD_INVOCATION, job_name="geometry-release-rng")
    check_workflow_gate(STRUCTURE_TAG_GATE, STRUCTURE_TAG_INVOCATION, job_name="geometry-release-independent")
    check_workflow_gate(STRUCTURE_MATERIALIZATION_GATE, STRUCTURE_MATERIALIZATION_INVOCATION,
                        job_name="geometry-release-independent")
    check_workflow_gate(ELIGIBILITY_GATE, ELIGIBILITY_INVOCATION)
    mapgen_requests = {
        path: request
        for path, request in requests.items()
        if request.source == MAPGEN.with_suffix(".rs") or request.source.is_relative_to(MAPGEN)
    }
    documented = set()
    for number, bullet in enumerate(claim_bullets(), start=1):
        try:
            matches = list(re.finditer(LINK, bullet))
            links = [(match[1], repo_file(SHEET.parent / match[2])) for match in matches]
            if len(links) >= 3 and links[-2:] == [("Aeneas gate", CAPITAL_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_capital_claim(links)
            elif links[-2:] == [("Aeneas gate", CAPITAL_RELEASE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = CAPITAL_RELEASE_GATE
                check_workflow_gate(path, CAPITAL_RELEASE_INVOCATION)
                check_release_capital_binding(links, REPO, path, GEOMETRY_WORKFLOW,
                                              check_rust_entry, lean_source, check_lean_audits)
            elif any(links[-2:] == [("Aeneas gate", gate), ("CI workflow", GEOMETRY_WORKFLOW)]
                     for gate in (RNG_GATE, RNG_RELEASE_GATE)):
                path = check_rng_claim(links, links[-2][1])
            elif links[-2:] == [("Aeneas gate", PLACEMENT_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_placement_claim(links)
            elif links[-2:] == [("Aeneas gate", PRUNING_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_pruning_claim(links)
            elif links[-2:] == [("Aeneas gate", OUTER_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = OUTER_VILLAGE_GATE
                check_outer_village_binding(links, REPO, path, GEOMETRY_WORKFLOW, lean_source, check_lean_audits,
                                            check_late_feature_sources)
            elif links[-2:] == [("Village placement Aeneas gate", OUTER_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_resource_binding(links, REPO, OUTER_VILLAGE_GATE, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", ELIGIBILITY_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = ELIGIBILITY_GATE
                check_village_eligibility_binding(links, REPO, path, GEOMETRY_WORKFLOW, lean_source, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = RELEASE_VILLAGE_GATE
                check_release_village_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [(SETTLEMENT_SCHEDULE_GATE, RELEASE_VILLAGE_GATE),
                                 ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_settlement_schedule_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW,
                                                         check_lean_audits)
            elif links[-2:] == [(SETTLEMENT_HANDOFF_GATE, RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_settlement_handoff_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW,
                                                        check_lean_audits)
            elif links[-2:] == [(COVERAGE_GATE, RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_village_coverage_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW,
                                                      check_lean_audits)
            elif links[-2:] == [(RESOURCE_ROLL_GATE, RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_resource_roll_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW,
                                                   check_lean_audits)
            elif links[-2:] == [(RESOURCE_CHOICE_GATE, RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_resource_choice_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW,
                                                     check_lean_audits)
            elif links[-2:] == [(RESOURCE_CHOOSER_GATE, RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_resource_chooser_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW,
                                                      check_lean_audits)
            elif links[-2:] == [(SETTLEMENT_RESOURCE_LOOP_GATE, RELEASE_VILLAGE_GATE),
                                ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_settlement_resource_loop_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW,
                                                               check_lean_audits)
            elif links[-2:] == [(BRIDGE_GATE, RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_settlement_resource_bridge_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW,
                                                                 check_lean_audits)
            elif links[-2:] == [(POST_SETTLEMENT_GATE, RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_post_settlement_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW,
                                                     check_lean_audits)
            elif links[-2:] == [(PRESERVATION_GATE, RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_post_settlement_preservation_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW,
                                                                  check_lean_audits)
            elif links[-2:] == [("Aeneas gate", NEXT_FLOAT_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = NEXT_FLOAT_GATE
                check_next_float_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", BOARD_INIT_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = BOARD_INIT_GATE
                check_board_init_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", BOARD_TILES_DENSE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = BOARD_TILES_DENSE_GATE
                check_board_tiles_dense_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", CAPITAL_WRITES_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = CAPITAL_WRITES_GATE
                check_capital_writes_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", QUADRANT_FILTER_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = QUADRANT_FILTER_GATE
                check_quadrant_filter_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", QUADRANT_SCORES_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = QUADRANT_SCORES_GATE
                check_quadrant_scores_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", QUADRANT_SELECT_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = QUADRANT_SELECT_GATE
                check_quadrant_select_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", START_BOARD_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = START_BOARD_GATE
                check_start_board_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", STRUCTURE_TAG_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = STRUCTURE_TAG_GATE
                check_structure_tag_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Aeneas gate", STRUCTURE_MATERIALIZATION_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = STRUCTURE_MATERIALIZATION_GATE
                check_structure_materialization_binding(links, REPO, path, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [("Materialization Aeneas gate", STRUCTURE_MATERIALIZATION_GATE),
                                ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = STRUCTURE_LOOKUP_MODEL
                check_structure_lookup_model_binding(links, REPO, STRUCTURE_MATERIALIZATION_GATE,
                                                     GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [(STRUCTURE_INSERTION_GATE, STRUCTURE_MATERIALIZATION_GATE),
                                 ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_structure_insertion_binding(links, REPO, STRUCTURE_MATERIALIZATION_GATE,
                                                         GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [(FINAL_STRUCTURE_FRAME_GATE, STRUCTURE_MATERIALIZATION_GATE),
                                 ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_final_structure_frame_binding(links, REPO, STRUCTURE_MATERIALIZATION_GATE,
                                                            GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [(TILE_KEY_GATE, STRUCTURE_MATERIALIZATION_GATE),
                                 ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_tile_key_binding(links, REPO, STRUCTURE_MATERIALIZATION_GATE, GEOMETRY_WORKFLOW)
            elif links[-2:] == [(TILE_FIELD_GATE, RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_tile_field_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW, check_lean_audits)
            elif links[-2:] == [(LATE_FEATURE_GATE, RELEASE_VILLAGE_GATE), ("CI workflow", GEOMETRY_WORKFLOW)]:
                path = check_late_features_binding(links, REPO, RELEASE_VILLAGE_GATE, GEOMETRY_WORKFLOW, check_lean_audits)
            elif any(links[-2:] == [("Aeneas gate", gate), ("CI workflow", GEOMETRY_WORKFLOW)]
                     for gate in (RANGE_GATE, RANGE_RELEASE_GATE)):
                path = links[-2][1]
                invocation = RELEASE_RANGE_INVOCATION if path == RANGE_RELEASE_GATE else RANGE_INVOCATION
                check_workflow_gate(path, invocation)
                check_range_binding(links, REPO, path, GEOMETRY_WORKFLOW,
                                    check_rust_entry, lean_source, check_lean_audits)
            elif links and links[-1][1] == GEOMETRY_WORKFLOW:
                path = check_geometry_claim(links)
            else:
                path = check_anneal_claim(links, mapgen_requests)
            wording = " ".join(bullet[:matches[0].start()].split())
            if wording != CLAIM_TEXT.get(path):
                raise ValueError("Claim text differs from the reviewed wording for the linked proof")
            if path in documented:
                raise ValueError(f"Duplicate claim for {path.relative_to(REPO)}")
            documented.add(path)
        except ValueError as exc:
            raise ValueError(f"Verified claim {number}: {exc}") from exc
    missing = sorted(
        path.relative_to(REPO).as_posix() for path in mapgen_requests.keys() - documented
    )
    if missing:
        raise ValueError(f"Mapgen requests missing from the claim sheet: {', '.join(missing)}")
    if GEOMETRY_GATE not in documented:
        raise ValueError("Aeneas geometry verification is missing from the claim sheet")
    if CAPITAL_GATE not in documented:
        raise ValueError("Aeneas capital verification is missing from the claim sheet")
    if RNG_GATE not in documented:
        raise ValueError("Aeneas RNG verification is missing from the claim sheet")
    if PLACEMENT_GATE not in documented:
        raise ValueError("Aeneas placement verification is missing from the claim sheet")
    if PRUNING_GATE not in documented:
        raise ValueError("Aeneas pruning verification is missing from the claim sheet")
    if RANGE_GATE not in documented:
        raise ValueError("Ranged sampling verification is missing from the claim sheet")
    if set(CLAIM_TEXT) != documented:
        raise ValueError("Reviewed wording must match the verified claims")
    check_proof_domains(requests)
    source = REPO / "polyfish-rs/src"
    generator = (source / "mapgen.rs").read_bytes()
    check_settlement_handoff_source(generator, (source / "mapgen/settlement_handoff.rs").read_bytes())
    check_structure_insertion_source(generator, (source / "mapgen/board.rs").read_bytes(),
                                     STRUCTURE_MATERIALIZATION_GATE)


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
    used_lean = {file for request in requests.values() for file in (request.spec, request.proof)}
    orphaned = sorted(
        path.relative_to(REPO).as_posix()
        for filename in ("Spec.lean", "Proof.lean")
        for path in ANNEAL.rglob(filename)
        if path not in used_lean
    )
    if orphaned:
        raise ValueError(f"Lean files missing from verification requests: {', '.join(orphaned)}")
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
