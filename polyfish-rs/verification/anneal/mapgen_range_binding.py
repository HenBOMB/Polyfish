import hashlib
import re
from pathlib import Path

if __package__:
    from .mapgen_start_board_binding import start_board_dispatch_is_bound, start_board_sources
else:
    from mapgen_start_board_binding import start_board_dispatch_is_bound, start_board_sources


# The gate and translator sit on the trusted side of the Rust-to-Lean boundary.
# Changes to these files require reviewing how the gate constructs and checks its model.
REVIEWED_RANGE_PIPELINE = {
    "verify_model.py": "df76da6c91cae28bcfcadb51ec758d37559c21c65bebcd720877f4d4720dc00a",
    "../geometry/development_capture.py": "3c469c0bbaad418415276763732718ef804a7284319c1529ec7aebdee23f53e5",
    "../rng/verify.py": "441b79bff67aeaef1e763f90888fe7088e75f3ecff22032220acd4db20932cad",
    "verify_float.py": "4bba1e3aabd955ce14eaa7eb1a9e9e5fad11ecd1dea5526d6afaae52736a4899",
    "audit_range_llbc.py": "41b07d666c873dc3f08d2f93f72faf8509b084fa89ec9af73f62a628b0abb0c9",
    "map_range_slice.py": "68cbe8dba0b2ca216d180f40cacc1ac58be4469db9b08d714d91e7fc0a0bc232",
    "FloatRangePrimitives.lean": "d0d882fd92c5e398e272925d55cefe7cfbfe3a1561560b93c0ce8c9bd28e4005",
}
REVIEWED_RELEASE_GATE = "84ab3ac9a6aa1764df454973427c0cf1de6337cda2ed6032a0de415c117b8105"
RELEASE_RANGE_CLAIM = (
    "In the pinned Cargo release capture of the production library for `x86_64-unknown-linux-gnu` "
    "with default features, for ordered signed 32-bit endpoints `lo < hi` and a valid RNG state, "
    "`next_range` completes, returns an integer in `[lo, hi)`, and preserves the RNG invariant. "
    "This also holds for a call starting from `DotNetRandom::new(seed)` for every signed 32-bit seed. "
    "When `hi ≤ lo`, it returns `lo` and leaves the state unchanged. "
    "The source binding trusts the pinned compiler, Charon and its pretty printer, Aeneas for the RNG dependency, "
    "and the local LLBC validator and translator. It relies on the compiler and Charon for well-formed borrows "
    "and storage lifetimes."
)
RANGE_INVOCATION = (
    'python3 "$gate/verify_model.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-range-model-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib" '
    '--capital "$RUNNER_TEMP/aeneas-capital-evidence/baseline" --rng "$RUNNER_TEMP/aeneas-rng-evidence/baseline"'
)
RELEASE_RANGE_INVOCATION = (
    'python3 "$gate/verify_release.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-range-release-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib" --rng "$RUNNER_TEMP/aeneas-rng-release-evidence"'
)
NEXT_FLOAT_INVOCATION = (
    'python3 "$gate/verify_next_float_release.py" --repo "$GITHUB_WORKSPACE" '
    '--out "$RUNNER_TEMP/aeneas-next-float-release-evidence" --aeneas "$tools/aeneas" '
    '--lean "$tools/lean/bin/lean" --mathlib "$tools/mathlib" '
    '--rng "$RUNNER_TEMP/aeneas-rng-release-evidence" --range "$RUNNER_TEMP/aeneas-range-release-evidence"'
)

RANGE_AUDITS = {
    "CertifiedRange.lean": ("PolyfishBinary64", ("captured_offset", "nextRange_positive", "seeded_nextRange_positive")),
    "FloatPositiveRange.lean": ("PolyfishBinary64", ("offset_bounds", "sample_product_unpack")),
    "CapturedFloatProof.lean": ("CapturedFloatRange", (
        "degenerate_range", "reciprocal_bits", "wide_exact_binary64_witness",
        "sample_generated_normal_form", "seeded_wide_next_range",
    )),
    "CertifiedCapital.lean": ("CapturedFloatRange", ("drawClassify_recovers_quadrant", "from_seed_recovers_quadrant")),
}

QUADRANT_RESULT = "result.1 = some (i32 (qy.val * side (playerBucket players) + qx.val)) ∧ Valid result.2 ⦄ := by"
RANGE_CONTRACTS = {
    "CertifiedRange.lean": (
        "import CapturedFloatProof import FloatPositiveRange import RngSampleProof",
        "theorem nextRange_positive (rng : DotNetRandom) (valid : Valid rng) (lo hi : I32) "
        "(ordered : lo.val < hi.val) : nextRange rng lo hi ⦃ r => "
        "lo.val ≤ r.1.val ∧ r.1.val < hi.val ∧ Valid r.2 ⦄ := by",
        "theorem seeded_nextRange_positive (seed lo hi : I32) (ordered : lo.val < hi.val) : "
        "(do let rng ← DotNetRandom.new seed; nextRange rng lo hi) ⦃ r => "
        "lo.val ≤ r.1.val ∧ r.1.val < hi.val ∧ Valid r.2 ⦄ := by",
    ),
    "FloatPositiveRange.lean": (
        "theorem offset_bounds (raw span : Nat) (rawBound : raw < 2147483647) "
        "(spanPos : 0 < span) (spanBound : span < 2^32) : "
        "0 ≤ Binary64Reference.offset raw span ∧ Binary64Reference.offset raw span < (span : Int) := by",
    ),
    "Binary64Reference.lean": (
        "def reciprocal : Float.Model := div (ofNat 1) (ofNat 2147483647)",
        "def offset (sample span : Nat) : Int := "
        "(mul (mul (ofNat sample) reciprocal) (ofNat span)).toInt64.toInt",
    ),
    "CapturedFloatProof.lean": (
        "import CapturedFloatRange import RngSeedZero",
        "theorem degenerate_range (rng : DotNetRandom) (lo hi : I32) (h : hi.val ≤ lo.val) : "
        "nextRange rng lo hi ⦃ r => r = (lo, rng) ⦄ := by",
    ),
    "CertifiedCapital.lean": (
        "import CertifiedRange import ModeledCapitalSampling",
        "def drawClassify (rng : DotNetRandom) (kind : Fin 6) (players : Std.Usize) "
        "(qx qy : Fin (side (playerBucket players))) : Result (Option Std.I32 × DotNetRandom) := do "
        "let w := width kind let s := side (playerBucket players) "
        "let xr ← mapgen.capital_axis_range (i32 qx.val) (i32 (w / s)) (i32 w) "
        "let yr ← mapgen.capital_axis_range (i32 qy.val) (i32 (w / s)) (i32 w) "
        "let (x, next) ← nextRange rng xr.start xr.end let (y, final) ← nextRange next yr.start yr.end "
        "let quadrant ← ModeledCapitalSampling.flattenClassify kind players x.val.toNat y.val.toNat "
        "ok (quadrant, final)",
        "theorem drawClassify_recovers_quadrant (rng : DotNetRandom) (valid : Valid rng) "
        "(kind : Fin 6) (players : Std.Usize) (qx qy : Fin (side (playerBucket players))) : "
        "drawClassify rng kind players qx qy ⦃ result => " + QUADRANT_RESULT,
        "theorem from_seed_recovers_quadrant (seed : I32) (kind : Fin 6) "
        "(players : Usize) (qx qy : Fin (side (playerBucket players))) : "
        "(do let rng ← DotNetRandom.new seed; drawClassify rng kind players qx qy) ⦃ result => " + QUADRANT_RESULT,
    ),
    "ModeledCapitalSampling.lean": (
        "def flattenClassify (kind : Fin 6) (players : Std.Usize) (x y : Nat) : Result (Option Std.I32) := do "
        "let row ← i32 y * i32 (width kind) let idx ← row + i32 x "
        "mapgen.capital_spawn_quadrant idx (i32 (width kind)) players",
    ),
}


def check_reviewed_translation(directory: Path) -> None:
    for filename, reviewed_sha256 in REVIEWED_RANGE_PIPELINE.items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != reviewed_sha256:
            raise ValueError(f"Reviewed float capture, translation or audit changed in {filename}")


def check_capital_calls(generator: Path) -> None:
    sequence = (
        "let qx = quad % quads_per_side;",
        "let qy = quad / quads_per_side;",
        "let x_range = capital_axis_range(qx, quad_size, size);",
        "let y_range = capital_axis_range(qy, quad_size, size);",
        "let cx = draw(x_range.start, x_range.end);",
        "let cy = draw(y_range.start, y_range.end);",
        "let chosen = cy * size + cx;",
        "capital_cells.push(chosen);",
    )
    selector = generator.parent / 'mapgen/quadrant_capitals.rs'
    flags = re.MULTILINE | re.DOTALL
    generator_body, prefix_body = start_board_sources(generator)
    draw = "&settings.tribes, &mut |low, high| rng.next_range(low, high),"
    select = "capital_cells = quadrant_capitals::select(size, tribes.len(), draw);"
    shape = r"^pub\(super\) fn select\((?:(?!^\}).)*?" + r"\s+".join(map(re.escape, sequence))
    if not (start_board_dispatch_is_bound(generator_body)
            and generator_body.count(draw) == 1 and prefix_body.count(select) == 1
            and re.search(shape, selector.read_text(encoding="utf-8"), flags)):
        raise ValueError("The ranged claim requires the two production capital draws and row-major flattening")


def check_range_binding(links, repo, gate, workflow, check_rust_entry, lean_source, check_lean_audits):
    directory = gate.parent
    source = repo / "polyfish-rs/src/dotnet_rng.rs"
    generator = repo / "polyfish-rs/src/mapgen.rs"
    release = gate.name == "verify_release.py"
    expected_links = [("`DotNetRandom::next_range`", source)]
    expected_links.append(("`DotNetRandom::sample`", source) if release else ("`generate_map`", generator))
    expected_links += [
        ("`PolyfishBinary64.nextRange_positive`", directory / "CertifiedRange.lean"),
        ("`CapturedFloatRange.degenerate_range`", directory / "CapturedFloatProof.lean"),
    ]
    if release:
        expected_links += [
            ("`PolyfishBinary64.seeded_nextRange_positive`", directory / "CertifiedRange.lean"),
            ("`PolyfishBinary64.offset_bounds`", directory / "FloatPositiveRange.lean"),
            ("Release RNG gate", directory.parent / "rng/verify_release.py"),
        ]
    else:
        expected_links += [
            ("`CapturedFloatRange.drawClassify_recovers_quadrant`", directory / "CertifiedCapital.lean"),
            ("`CapturedFloatRange.from_seed_recovers_quadrant`", directory / "CertifiedCapital.lean"),
        ]
    expected_links += [
        ("LLBC validator", directory / "audit_range_llbc.py"),
        ("LLBC translator", directory / "map_range_slice.py"),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The ranged claim must link the production entries, theorem proofs, translator and CI gate")
    check_rust_entry(source, "next_range")
    check_reviewed_translation(directory)
    if release:
        check_rust_entry(source, "sample")
        if hashlib.sha256(gate.read_bytes()).hexdigest() != REVIEWED_RELEASE_GATE:
            raise ValueError("Reviewed release range capture, source or receipt binding changed in verify_release.py")
    else:
        check_rust_entry(generator, "generate_map")
        check_capital_calls(generator)
    capital_files = {"CertifiedCapital.lean", "ModeledCapitalSampling.lean"}
    for file, (namespace, names) in RANGE_AUDITS.items():
        if release and file in capital_files:
            continue
        check_lean_audits(directory / file, namespace, {f"{namespace}.{name}" for name in names}, "range")
    for file, contracts in RANGE_CONTRACTS.items():
        if release and file in capital_files:
            continue
        statement = " ".join(lean_source(directory / file).split())
        if any(contract not in statement for contract in contracts):
            raise ValueError(f"Float range or capital sampling contract changed in {file}")
