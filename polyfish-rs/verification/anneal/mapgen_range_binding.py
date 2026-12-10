import hashlib
import re
from pathlib import Path


# The gate and translator sit on the trusted side of the Rust-to-Lean boundary.
# Changes to these files require reviewing how the gate constructs and checks its model.
REVIEWED_RANGE_PIPELINE = {
    "verify_model.py": "80b3800a64bd9b83ba5d6d8c8b8c78200a3d21a337be383a35d057c557a16dd2",
    "verify_float.py": "0b2644c6a4bbc50ee76e5226247af70ef662c5eefd6e90bb45720a5abcfb6fda",
    "audit_range_llbc.py": "e8787c53f9ae57542963cbb6dc8a266585d61fe703d4f808e11bccb1ddc27f2e",
    "map_range_slice.py": "b9b01cb2f94eaf921508d16a34ebab73c62dcb700569114281be23f93f40fdf7",
    "FloatRangePrimitives.lean": "d321f51d529c24c80fc08692abafc1f0f13bb09bebb32c446b8383764d0e5083",
}

RANGE_AUDITS = {
    "CertifiedRange.lean": ("PolyfishBinary64", ("captured_offset", "nextRange_positive")),
    "FloatPositiveRange.lean": ("PolyfishBinary64", ("offset_bounds",)),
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


def check_range_pipeline(directory: Path, generator: Path) -> None:
    for filename, reviewed_sha256 in REVIEWED_RANGE_PIPELINE.items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != reviewed_sha256:
            raise ValueError(f"Reviewed float capture, translation or audit changed in {filename}")

    sequence = (
        "let qx = quad % quads_per_side;",
        "let qy = quad / quads_per_side;",
        "let x_range = capital_axis_range(qx, quad_size, size);",
        "let y_range = capital_axis_range(qy, quad_size, size);",
        "let cx = rng.next_range(x_range.start, x_range.end);",
        "let cy = rng.next_range(y_range.start, y_range.end);",
        "let chosen = cy * size + cx;",
        "capital_cells.push(chosen);",
    )
    shape = r"^fn generate_map\([^\n]*\{\n(?:(?!^\}).)*?" + r"\s+".join(map(re.escape, sequence))
    if not re.search(shape, generator.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL):
        raise ValueError("The ranged claim requires the two production capital draws and row-major flattening")
