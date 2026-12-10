import ast
import hashlib

from mapgen_range_binding import check_capital_calls


CAPITAL_RELEASE_CLAIM = (
    "In the pinned Cargo release capture of the production library for `x86_64-unknown-linux-gnu` "
    "with default features, for widths 11, 14, 16, 18, 20, and 30, every valid tile index and "
    "every `usize` player count, the replay classifier terminates and returns the quadrant determined "
    "by its half-open axis windows, or `None` if either coordinate belongs to no window. Starting with an "
    "already selected valid quadrant and a valid RNG state, two draws complete and wrapping row-major "
    "arithmetic gives an in-bounds index whose replay classification recovers that quadrant. The final RNG "
    "state is valid. The same result holds starting from `DotNetRandom::new(seed)` for every signed 32-bit seed. "
    "The source binding checks the production draw and flattening sequence. It trusts the pinned compiler, "
    "Charon and its pretty printer, Aeneas, and the local LLBC validator and translator for the floating range. "
    "The floating-range binding relies on the compiler and Charon for well-formed borrows and storage lifetimes."
)
CAPITAL_RELEASE_INVOCATION = (
    'python3 "$gate/verify_capital_release.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-capital-release-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib" '
    '--rng "$RUNNER_TEMP/aeneas-rng-release-evidence" --range "$RUNNER_TEMP/aeneas-range-release-evidence"'
)

# These scripts choose the captured source and execute the release proof,
# mutation controls, dependency checks and completion receipt.
REVIEWED_GATE_FILES = {
    "verify_capital_release.py": "e6a793722287f72fdadfba2d0337568f07a8b40b8f4d02b8ba28d487eb70e330",
    "verify_capital.py": "0a1a6998ec67968f5fd580ac93ad58949ac255341e97a4d0b9c2e6327a902c90",
    "verify_completion.py": "540d14dbe4048f1c47137ba13adb0bb74df368edb6d7d5ba3d879c4cff131a34",
}
REVIEWED_HELPERS = "339bd02ccb247fcb9cfea6afd59001ece38876edc61680f02fb050b7164e9262"
SHARED_HELPERS = {"run", "require", "check_axioms", "check_toolchain", "check_proof", "mutate"}
SHARED_CONSTANTS = {
    "ALLOWED_AXIOMS", "AENEAS_VERSION", "CHARON_VERSION", "LEAN_VERSION", "LEAN_COMMIT",
    "MATHLIB_COMMIT", "RUST_NIGHTLY", "RUST_COMMIT",
}

SAMPLING_NAMESPACE = "ReleaseCapitalSampling"
SAMPLING_THEOREMS = tuple(f"{SAMPLING_NAMESPACE}.{name}" for name in (
    "captured_release_range_mode", "sampled_wrapping_construction",
    "drawClassify_recovers_quadrant", "from_seed_recovers_quadrant",
))
RESULT = "result.1 = some (i32 (qy.val * side (playerBucket players) + qx.val)) ∧ Valid result.2 ⦄ := by"
CLASSIFIER_CONTRACTS = (
    "import CapitalModel import CapitalContract",
    "def playerBucket (players : Std.Usize) : Fin 3 := if players.val < 5 then 0 else if players.val < 10 then 1 else 2",
)
MODEL_CONTRACTS = (
    "def side (bucket : Fin 3) : Nat := bucket.val + 2",
    "def decodeAxis (w s c : Nat) : Option Nat := "
    "(List.range s).find? fun q => decide (axisStart w s q ≤ c ∧ c < axisStop w s q)",
    "def decode (w s idx : Nat) : Option Nat := do "
    "let qy ← decodeAxis w s (idx / w) let qx ← decodeAxis w s (idx % w) pure (qy * s + qx)",
)
SAMPLING_CONTRACTS = (
    "import CertifiedRange import CapitalPremises",
    "theorem captured_release_range_mode : rangeWraps = true := rfl",
    "theorem sampled_wrapping_construction (kind : Fin 6) (players : Usize) "
    "(qx qy : Fin (side (playerBucket players))) (x y : Nat) "
    "(hx : fits (width kind) (side (playerBucket players)) qx.val x) "
    "(hy : fits (width kind) (side (playerBucket players)) qy.val y) : "
    "let w := width kind let s := side (playerBucket players) "
    "let chosen := I32.wrapping_add (I32.wrapping_mul (i32 y) (i32 w)) (i32 x) "
    "chosen.val = (y * w + x : Nat) ∧ y * w + x < w * w ∧ "
    "mapgen.capital_spawn_quadrant chosen (i32 w) players = ok (some (i32 (qy.val * s + qx.val))) := by",
    "def drawClassify (rng : DotNetRandom) (kind : Fin 6) (players : Usize) "
    "(qx qy : Fin (side (playerBucket players))) : Result (Option I32 × DotNetRandom) := do "
    "let w := width kind let s := side (playerBucket players) "
    "let xr ← mapgen.capital_axis_range (i32 qx.val) (i32 (w / s)) (i32 w) "
    "let yr ← mapgen.capital_axis_range (i32 qy.val) (i32 (w / s)) (i32 w) "
    "let (x, next) ← nextRange rng xr.start xr.end let (y, final) ← nextRange next yr.start yr.end "
    "let chosen := I32.wrapping_add (I32.wrapping_mul y (i32 w)) x "
    "let quadrant ← mapgen.capital_spawn_quadrant chosen (i32 w) players ok (quadrant, final)",
    "theorem drawClassify_recovers_quadrant (rng : DotNetRandom) (valid : Valid rng) "
    "(kind : Fin 6) (players : Usize) (qx qy : Fin (side (playerBucket players))) : "
    "drawClassify rng kind players qx qy ⦃ result => " + RESULT,
    "theorem from_seed_recovers_quadrant (seed : I32) (kind : Fin 6) "
    "(players : Usize) (qx qy : Fin (side (playerBucket players))) : "
    "(do let rng ← DotNetRandom.new seed; drawClassify rng kind players qx qy) ⦃ result => " + RESULT,
)


def helper_digest(path, helper_names=SHARED_HELPERS):
    source = path.read_text(encoding="utf-8")
    snippets = []
    for node in ast.parse(source).body:
        if (
            isinstance(node, (ast.Import, ast.ImportFrom))
            or isinstance(node, ast.FunctionDef) and node.name in helper_names
            or isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in SHARED_CONSTANTS for target in node.targets)
        ):
            if isinstance(node, ast.FunctionDef):
                snippets.extend(ast.get_source_segment(source, decorator) for decorator in node.decorator_list)
            snippets.append(ast.get_source_segment(source, node))
    return hashlib.sha256("\n\n".join(snippets).encode("utf-8")).hexdigest()


def check_release_capital_binding(links, repo, gate, workflow, check_rust_entry, lean_source, check_lean_audits):
    directory = gate.parent
    aeneas = directory.parent
    generator = repo / "polyfish-rs/src/mapgen.rs"
    classifier = directory / "CapitalBinding.lean"
    sampling = aeneas / "range_sampling/ReleaseCapitalSampling.lean"
    premises = aeneas / "range_sampling/CapitalPremises.lean"
    expected_links = [
        ("`capital_spawn_quadrant`", generator),
        ("`generate_map` draw site", generator),
        ("`CapitalBinding.classifier_returns`", classifier),
        *[(f"`{name}`", sampling) for name in SAMPLING_THEOREMS],
        ("Release RNG gate", aeneas / "rng/verify_release.py"),
        ("Release range gate", aeneas / "range_sampling/verify_release.py"),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The release capital claim must link the production entries, theorem proofs and release gates")

    check_rust_entry(generator, "capital_spawn_quadrant")
    check_rust_entry(generator, "generate_map")
    check_capital_calls(generator)
    for filename, reviewed in REVIEWED_GATE_FILES.items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != reviewed:
            raise ValueError(f"Reviewed release capital capture, proof or completion binding changed in {filename}")
    if helper_digest(directory / "verify.py") != REVIEWED_HELPERS:
        raise ValueError("Reviewed release capital toolchain, audit or mutation helper changed in verify.py")

    check_lean_audits(sampling, SAMPLING_NAMESPACE, set(SAMPLING_THEOREMS), "release capital")
    check_lean_audits(premises, "CapitalPremises", {
        "CapitalPremises.extracted_axis_premises", "CapitalPremises.selected_quadrant_axes",
    }, "capital premises")
    for path, contracts in (
        (classifier, CLASSIFIER_CONTRACTS),
        (directory / "CapitalContract.lean", MODEL_CONTRACTS),
        (sampling, SAMPLING_CONTRACTS),
    ):
        normalized = " ".join(lean_source(path).split())
        if any(contract not in normalized for contract in contracts):
            raise ValueError(f"Release capital classifier or two-draw contract changed in {path.name}")

    boundary_check = "theorem exclusive_axis_end : mapgen.capital_spawn_quadrant 857#i32 30#i32 5#usize = Result.ok none"
    if boundary_check not in " ".join(lean_source(directory / "CapitalChecks.lean").split()):
        raise ValueError("The release capital mutation must check the original exclusive endpoint")
