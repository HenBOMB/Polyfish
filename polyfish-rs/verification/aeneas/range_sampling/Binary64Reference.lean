import Lean
import RangeArithmetic

namespace Binary64Reference

open Float.Model

def reciprocal : Float.Model := div (ofNat 1) (ofNat 2147483647)

def offset (sample span : Nat) : Int :=
  (mul (mul (ofNat sample) reciprocal) (ofNat span)).toInt64.toInt

theorem reciprocal_bits : reciprocal.toBits = 0x3e00000000200000 := by decide

theorem reciprocal_unpacked : reciprocal.unpack =
    .finite .positive 4503599629467648 (-83) (by decide) := by cbv

theorem wide_rational_floor_differs : offset 1559595546 568587932 = 412933159 ∧
    1559595546 * 568587932 / 2147483647 = 412933158 := by decide

theorem wide_dyadic_model_agrees :
    RangeArithmetic.scaledOffset 1559595546 568587932 = 412933159 := by decide

theorem capital_maximum_sample_model_agrees :
    offset 2147483646 11 = 10 ∧ RangeArithmetic.scaledOffset 2147483646 11 = 10 := by decide

#print axioms reciprocal_bits
#print axioms reciprocal_unpacked
#print axioms wide_rational_floor_differs
#print axioms wide_dyadic_model_agrees
#print axioms capital_maximum_sample_model_agrees

end Binary64Reference
