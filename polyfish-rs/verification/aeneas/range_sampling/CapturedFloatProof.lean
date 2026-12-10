import CapturedFloatRange
import RngSeedZero

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng PolyfishRandom

namespace CapturedFloatRange

private theorem widen_i32 (x : I32) : (IScalar.cast .I64 x).val = x.val := by
  have h := IScalar.cast_inBounds_spec .I64 x (by scalar_tac)
  simpa only [lift, WP.spec_ok] using h

theorem degenerate_range (rng : DotNetRandom) (lo hi : I32) (h : hi.val ≤ lo.val) :
    nextRange rng lo hi ⦃ r => r = (lo, rng) ⦄ := by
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
  have sp : span ≤ 0#i64 := by
    rw [IScalar.le_equiv, hs, widen_i32, widen_i32]
    scalar_tac
  simp [I64Le, sp, WP.spec_ok]

def reciprocal : Float := Float.ofBits 0x3ff0000000000000 / signedToF64 MBIG

theorem reciprocal_bits : reciprocal.toBits = 0x3e00000000200000 := by
  unfold reciprocal MBIG
  decide

theorem wide_exact_binary64_witness :
    (f64ToI64
      ((signedToF64 (1559595546#i32) * reciprocal) * signedToF64 (568587932#i64))).val =
      412933159 := by
  unfold reciprocal MBIG
  decide

theorem sample_generated_normal_form (rng : DotNetRandom) :
    sample rng = (do
      let (raw, updated) ← rng.internal_sample
      ok (signedToF64 raw * reciprocal, updated)) := rfl

private theorem width_witness :
    rangeSub rangeWraps (IScalar.cast .I64 (568587932#i32)) (IScalar.cast .I64 (0#i32)) =
      ok (568587932#i64) := by
  cbv

theorem seeded_wide_next_range :
    (do
      let rng ← DotNetRandom.new 0#i32
      let (value, _) ← nextRange rng 0#i32 568587932#i32
      ok value) = ok (412933159#i32) := by
  have htest : I64Le (568587932#i64) (0#i64) = false := by decide
  let project : I32 → Result I32 := fun raw => do
    let offset := f64ToI64
      ((signedToF64 raw * reciprocal) * signedToF64 (568587932#i64))
    let total ← rangeAdd rangeWraps offset (IScalar.cast .I64 (0#i32))
    ok (IScalar.cast .I32 total)
  have hproject : project (1559595546#i32) = ok (412933159#i32) := by
    unfold project reciprocal MBIG
    cbv
  calc
    _ = (do
      let raw ← (do
        let rng ← DotNetRandom.new 0#i32
        let (raw, _) ← rng.internal_sample
        ok raw)
      project raw) := by
        unfold nextRange
        simp only [width_witness, bind_ok, htest, Bool.false_eq_true, ↓reduceIte,
          sample_generated_normal_form, Aeneas.Std.bind_assoc]
        apply congrArg (Aeneas.Std.bind (DotNetRandom.new 0#i32))
        funext rng
        apply congrArg (Aeneas.Std.bind rng.internal_sample)
        funext draw
        rcases draw with ⟨raw, updated⟩
        change (do
          let pair ← ok (signedToF64 raw * reciprocal, updated)
          let value ← (do
            let total ← rangeAdd rangeWraps (f64ToI64 (pair.1 * signedToF64 (568587932#i64)))
              (IScalar.cast .I64 (0#i32))
            ok (IScalar.cast .I32 total, pair.2))
          ok value.1) = (do let r ← ok raw; project r)
        simp only [project, bind_tc_eq, bind_ok, Aeneas.Std.bind_assoc]
    _ = _ := by rw [seed_zero_sample, bind_ok, hproject]

#print axioms degenerate_range
#print axioms reciprocal_bits
#print axioms wide_exact_binary64_witness
#print axioms sample_generated_normal_form
#print axioms seeded_wide_next_range

end CapturedFloatRange
