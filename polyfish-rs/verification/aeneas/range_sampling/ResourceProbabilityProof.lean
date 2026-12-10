import CapturedResourceProbability
import ResourceRollProof

open Aeneas Aeneas.Std Result polyfish

namespace ResourceProbability

theorem fruit_threshold (tribe : types.TribeType) (inner : Bool) :
    chance .Fruit tribe inner ⦃ probability => probability ∈ ResourceRoll.fruitThresholds ⦄ := by
  cases tribe <;> cases inner <;> simp [chance, binary32, mapgen.resource_probability.factor_bits,
    WP.spec_ok, ResourceRoll.fruitThresholds]

theorem capped_fruit_threshold (tribe : types.TribeType) (inner : Bool) (count : UInt64) (countTag : Bool) :
    (do
      let probability ← chance .Fruit tribe inner
      ok (capped probability count countTag)) ⦃ probability =>
        probability ∈ ResourceRoll.fruitThresholds ⦄ := by
  apply WP.spec_bind (fruit_threshold tribe inner)
  intro probability h
  apply (WP.spec_ok _).mpr
  unfold capped
  split
  · exact List.mem_cons_self ..
  · exact h

theorem probability_nonnegative_finite (resource : types.ResourceType) (tribe : types.TribeType) (inner : Bool) :
    chance resource tribe inner ⦃ probability => ResourceRoll.NonnegativeFinite probability ⦄ := by
  cases resource <;> cases tribe <;> cases inner <;>
    simp [chance, binary32, mapgen.resource_probability.factor_bits, WP.spec_ok] <;> exact trivial

#print axioms fruit_threshold
#print axioms capped_fruit_threshold
#print axioms probability_nonnegative_finite

end ResourceProbability
