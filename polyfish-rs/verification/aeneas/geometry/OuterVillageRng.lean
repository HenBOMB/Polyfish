import NextIndexSlice
import CertifiedRange

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng PolyfishRandom

namespace OuterVillage

theorem nextIndex_valid (rng : DotNetRandom) (len : Usize) (valid : Valid rng)
    (hpos : 0 < len.val) (hmax : len.val ≤ 900) :
    nextIndex rng len ⦃ r => r.1.val < len.val ∧ Valid r.2 ⦄ := by
  have hcast : (UScalar.hcast .I32 len).val = (len.val : Int) := by
    have hfit : (len.val : Int) ≤ IScalar.max .I32 := by
      rw [IScalar.max_I32_eq]
      omega
    simpa only [lift, WP.spec_ok] using UScalar.hcast_inBounds_spec .I32 len hfit
  unfold nextIndex
  have hzero : (0#i32 : I32).val = 0 := by decide
  apply WP.spec_bind (PolyfishBinary64.nextRange_positive rng valid 0#i32 (UScalar.hcast .I32 len)
    (by rw [hzero, hcast]; omega))
  rintro ⟨index, next⟩ ⟨hlo, hhi, hv⟩
  change (0#i32 : I32).val ≤ index.val at hlo
  change index.val < (UScalar.hcast .I32 len).val at hhi
  rw [hzero] at hlo
  rw [hcast] at hhi
  have hcastIndex : ((IScalar.hcast .Usize index).val : Int) = index.val := by
    have hfit : index.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
    simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize index ⟨hlo, hfit⟩
  change Result.ok (IScalar.hcast .Usize index, next) ⦃ r => r.1.val < len.val ∧ Valid r.2 ⦄
  apply (WP.spec_ok _).mpr
  change (IScalar.hcast .Usize index).val < len.val ∧ Valid next
  exact ⟨by omega, hv⟩

#print axioms nextIndex_valid

end OuterVillage
