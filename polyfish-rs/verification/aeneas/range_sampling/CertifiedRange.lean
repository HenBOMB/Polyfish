import CapturedFloatProof
import FloatPositiveRange
import RngSampleProof

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng PolyfishRandom
open CapturedFloatRange

namespace PolyfishBinary64

private theorem cast_i32_exact (x : I32) (nonnegative : 0 ≤ x.val) :
    (signedToF64 x).toModel = Float.Model.ofNat x.val.toNat := by
  have val := Int.toNat_of_nonneg nonnegative
  change Float.Model.ofInt x.val = Float.Model.ofNat x.val.toNat
  unfold Float.Model.ofInt Float.Model.ofNat Float.Model.UnpackedFloat.ofNat
  rw [val]

private theorem cast_i64_exact (x : I64) (nonnegative : 0 ≤ x.val) :
    (signedToF64 x).toModel = Float.Model.ofNat x.val.toNat := by
  have val := Int.toNat_of_nonneg nonnegative
  change Float.Model.ofInt x.val = Float.Model.ofNat x.val.toNat
  unfold Float.Model.ofInt Float.Model.ofNat Float.Model.UnpackedFloat.ofNat
  rw [val]

private theorem cast_bounded {src : IScalarTy} (dst : IScalarTy) (x : IScalar src)
    (h : IScalar.min dst ≤ x.val ∧ x.val ≤ IScalar.max dst) :
    (IScalar.cast dst x).val = x.val := by
  simpa only [lift, WP.spec_ok] using IScalar.cast_inBounds_spec dst x h

private theorem widen_i32 (x : I32) : (IScalar.cast .I64 x).val = x.val :=
  cast_bounded .I64 x (by scalar_tac)

private theorem cast_result (f : Float) :
    (f64ToI64 f).val = f.toModel.toInt64.toInt := rfl

private theorem reciprocal_agrees :
    CapturedFloatRange.reciprocal.toModel = Binary64Reference.reciprocal := by
  unfold CapturedFloatRange.reciprocal MBIG
  rfl

private theorem float_mul (a b : Float) :
    (a*b).toModel = Float.Model.mul a.toModel b.toModel := rfl

theorem captured_offset (raw : I32) (width : I64)
    (low : 0 ≤ raw.val) (high : raw.val < 2147483647)
    (spanPos : 0 < width.val) (spanBound : width.val < 4294967296) :
    let offset := f64ToI64
      ((signedToF64 raw * CapturedFloatRange.reciprocal) * signedToF64 width)
    0 ≤ offset.val ∧ offset.val < width.val := by
  dsimp only
  rw [cast_result, float_mul, float_mul, cast_i32_exact _ low, reciprocal_agrees,
    cast_i64_exact _ (by omega)]
  have result := offset_bounds raw.val.toNat width.val.toNat (by omega) (by omega) (by omega)
  have width_val : (width.val.toNat : Int) = width.val := Int.toNat_of_nonneg (by omega)
  rwa [width_val] at result

theorem nextRange_positive (rng : DotNetRandom) (valid : Valid rng) (lo hi : I32)
    (ordered : lo.val < hi.val) :
    nextRange rng lo hi ⦃ r => lo.val ≤ r.1.val ∧ r.1.val < hi.val ∧ Valid r.2 ⦄ := by
  unfold nextRange
  dsimp only
  have hlo : I64.min ≤ (IScalar.cast .I64 hi).val - (IScalar.cast .I64 lo).val := by
    rw [widen_i32, widen_i32]
    scalar_tac
  have hhi : (IScalar.cast .I64 hi).val - (IScalar.cast .I64 lo).val ≤ I64.max := by
    rw [widen_i32, widen_i32]
    scalar_tac
  apply WP.spec_bind (rangeSub_spec rangeWraps hlo hhi)
  intro span hs
  rw [widen_i32, widen_i32] at hs
  have positive : 0 < span.val := by omega
  have maxWidth : span.val < 4294967296 := by scalar_tac
  have branch : I64Le span 0#i64 = false := by
    unfold I64Le
    rw [decide_eq_false_iff_not]
    rw [IScalar.le_equiv]
    scalar_tac
  rw [branch]
  change (do
    let (a, updated) ← sample rng
    let offset := f64ToI64 (a * signedToF64 span)
    let total ← rangeAdd rangeWraps offset (IScalar.cast .I64 lo)
    ok (IScalar.cast .I32 total, updated)) ⦃ r =>
      lo.val ≤ r.1.val ∧ r.1.val < hi.val ∧ Valid r.2 ⦄
  rw [sample_generated_normal_form, Aeneas.Std.bind_assoc]
  apply WP.spec_bind (internal_sample_bounds rng valid)
  rintro ⟨raw, updated⟩ ⟨rawLo, rawHi, stillValid⟩
  change 0 ≤ raw.val at rawLo
  change raw.val < 2147483647 at rawHi
  change Valid updated at stillValid
  let a := f64ToI64
    ((signedToF64 raw * CapturedFloatRange.reciprocal) * signedToF64 span)
  have within : 0 ≤ a.val ∧ a.val < span.val := captured_offset raw span rawLo rawHi positive maxWidth
  change (do
    let pair ← ok (signedToF64 raw * CapturedFloatRange.reciprocal, updated)
    let offset := f64ToI64 (pair.1 * signedToF64 span)
    let total ← rangeAdd rangeWraps offset (IScalar.cast .I64 lo)
    ok (IScalar.cast .I32 total, pair.2)) ⦃ r =>
      lo.val ≤ r.1.val ∧ r.1.val < hi.val ∧ Valid r.2 ⦄
  simp only [bind_ok]
  change (do
    let total ← rangeAdd rangeWraps a (IScalar.cast .I64 lo)
    ok (IScalar.cast .I32 total, updated)) ⦃ r =>
      lo.val ≤ r.1.val ∧ r.1.val < hi.val ∧ Valid r.2 ⦄
  have safeLo : I64.min ≤ a.val + (IScalar.cast .I64 lo).val := by
    rw [widen_i32]
    scalar_tac
  have safeHi : a.val + (IScalar.cast .I64 lo).val ≤ I64.max := by
    rw [widen_i32]
    scalar_tac
  apply WP.spec_bind (rangeAdd_spec rangeWraps safeLo safeHi)
  intro total htotal
  rw [widen_i32] at htotal
  have eq := cast_bounded .I32 total (by scalar_tac)
  simp only [WP.spec_ok, eq]
  exact ⟨by omega, by omega, stillValid⟩

theorem seeded_nextRange_positive (seed lo hi : I32) (ordered : lo.val < hi.val) :
    (do let rng ← DotNetRandom.new seed; nextRange rng lo hi) ⦃ r =>
      lo.val ≤ r.1.val ∧ r.1.val < hi.val ∧ Valid r.2 ⦄ := by
  apply WP.spec_bind (new_valid seed)
  intro rng valid
  exact nextRange_positive rng valid lo hi ordered

#print axioms captured_offset
#print axioms nextRange_positive
#print axioms seeded_nextRange_positive

end PolyfishBinary64
