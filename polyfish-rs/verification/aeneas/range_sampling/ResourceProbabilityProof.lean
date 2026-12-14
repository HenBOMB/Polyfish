import CapturedResourceProbability

open Aeneas Aeneas.Std Result polyfish

namespace ResourceProbability

def NonnegativeFinite (probability : Float32.Model) : Prop :=
  match probability.unpack with
  | .zero _ | .finite .positive .. => True
  | _ => False

def fruitThresholds : List Float32.Model :=
  let inner := Float32.Model.ofBits 0x3e3851ec
  let outer := Float32.Model.ofBits 0x3d75c28f
  let multipliers := [0x40000000, 0x3dcccccd, 0x3f000000, 0x3fc00000, 0x3f800000].map Float32.Model.ofBits
  multipliers.map inner.mul ++ multipliers.map outer.mul

theorem fruit_threshold (tribe : types.TribeType) (inner : Bool) :
    chance .Fruit tribe inner ⦃ probability => probability ∈ fruitThresholds ⦄ := by
  cases tribe <;> cases inner <;> simp [chance, binary32, mapgen.resource_probability.factor_bits,
    WP.spec_ok, fruitThresholds]

theorem probability_nonnegative_finite (resource : types.ResourceType) (tribe : types.TribeType) (inner : Bool) :
    chance resource tribe inner ⦃ probability => NonnegativeFinite probability ⦄ := by
  cases resource <;> cases tribe <;> cases inner <;>
    simp [chance, binary32, mapgen.resource_probability.factor_bits, WP.spec_ok] <;> exact trivial

#print axioms fruit_threshold
#print axioms probability_nonnegative_finite

end ResourceProbability
