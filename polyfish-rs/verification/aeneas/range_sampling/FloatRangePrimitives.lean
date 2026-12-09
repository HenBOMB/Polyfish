import Aeneas

open Aeneas Aeneas.Std Result

namespace CapturedFloatRange

def signedToF64 (value : IScalar ty) : Float :=
  Float.ofModel (Float.Model.ofInt value.val)

def f64ToI64 (value : Float) : I64 :=
  ⟨value.toModel.toInt64.toBitVec⟩

def rangeSub (wrap : Bool) (x y : I64) : Result I64 :=
  if wrap then ok (I64.wrapping_sub x y) else x - y

def rangeAdd (wrap : Bool) (x y : I64) : Result I64 :=
  if wrap then ok (I64.wrapping_add x y) else x + y

theorem rangeSub_spec (wrap : Bool) {x y : I64}
    (lo : I64.min ≤ x.val - y.val) (hi : x.val - y.val ≤ I64.max) :
    rangeSub wrap x y ⦃ z => z.val = x.val - y.val ⦄ := by
  cases wrap
  · exact I64.sub_spec lo hi
  · change (ok (I64.wrapping_sub x y)) ⦃ _ => _ ⦄
    rw [WP.spec_ok, I64.wrapping_sub_val_eq]
    apply Int.bmod_eq_of_le <;> scalar_tac

theorem rangeAdd_spec (wrap : Bool) {x y : I64}
    (lo : I64.min ≤ x.val + y.val) (hi : x.val + y.val ≤ I64.max) :
    rangeAdd wrap x y ⦃ z => z.val = x.val + y.val ⦄ := by
  cases wrap
  · exact I64.add_spec lo hi
  · change (ok (I64.wrapping_add x y)) ⦃ _ => _ ⦄
    rw [WP.spec_ok, I64.wrapping_add_val_eq]
    apply Int.bmod_eq_of_le <;> scalar_tac

end CapturedFloatRange
