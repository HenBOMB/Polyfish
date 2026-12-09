import Rng

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng

namespace PolyfishRandom

def Valid (rng : DotNetRandom) : Prop :=
  rng.inext.val < 56 ∧ rng.inextp.val < 56 ∧ ∀ x ∈ rng.seed_array.val, 0 ≤ x.val

end PolyfishRandom

namespace PolyfishRandom.Arithmetic

abbrev iadd (wrap : Bool) (x y : I32) : Result I32 :=
  if wrap then ok (I32.wrapping_add x y) else x + y

abbrev isub (wrap : Bool) (x y : I32) : Result I32 :=
  if wrap then ok (I32.wrapping_sub x y) else x - y

abbrev uadd (wrap : Bool) (x y : Usize) : Result Usize :=
  if wrap then ok (Usize.wrapping_add x y) else x + y

abbrev umul (wrap : Bool) (x y : Usize) : Result Usize :=
  if wrap then ok (Usize.wrapping_mul x y) else x * y

theorem iadd_spec (wrap : Bool) {x y : I32}
    (lo : I32.min ≤ x.val + y.val) (hi : x.val + y.val ≤ I32.max) :
    iadd wrap x y ⦃ z => z.val = x.val + y.val ⦄ := by
  cases wrap
  · exact I32.add_spec lo hi
  · change (ok (I32.wrapping_add x y)) ⦃ _ => _ ⦄
    rw [WP.spec_ok, I32.wrapping_add_val_eq]
    apply Int.bmod_eq_of_le <;> scalar_tac

theorem isub_spec (wrap : Bool) {x y : I32}
    (lo : I32.min ≤ x.val - y.val) (hi : x.val - y.val ≤ I32.max) :
    isub wrap x y ⦃ z => z.val = x.val - y.val ⦄ := by
  cases wrap
  · exact I32.sub_spec lo hi
  · change (ok (I32.wrapping_sub x y)) ⦃ _ => _ ⦄
    rw [WP.spec_ok, I32.wrapping_sub_val_eq]
    apply Int.bmod_eq_of_le <;> scalar_tac

private theorem lt_usize_size {n : Nat} (h : n ≤ Usize.max) : n < UScalar.size .Usize := by
  rw [Usize.max, Usize.numBits] at h
  rw [UScalar.size]
  have : 0 < 2 ^ UScalarTy.Usize.numBits := by positivity
  omega

theorem uadd_spec (wrap : Bool) {x y : Usize} (hi : x.val + y.val ≤ Usize.max) :
    uadd wrap x y ⦃ z => z.val = x.val + y.val ⦄ := by
  cases wrap
  · exact Usize.add_spec hi
  · change (ok (Usize.wrapping_add x y)) ⦃ _ => _ ⦄
    rw [WP.spec_ok, Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt (lt_usize_size hi)]

theorem umul_spec (wrap : Bool) {x y : Usize} (hi : x.val * y.val ≤ Usize.max) :
    umul wrap x y ⦃ z => z.val = x.val * y.val ⦄ := by
  cases wrap
  · exact Usize.mul_spec hi
  · change (ok (Usize.wrapping_mul x y)) ⦃ _ => _ ⦄
    rw [WP.spec_ok, Usize.wrapping_mul_val_eq, Nat.mod_eq_of_lt (lt_usize_size hi)]

end PolyfishRandom.Arithmetic
