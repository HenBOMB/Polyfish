import CapturedResourceRolls

namespace ResourceRoll

open CapturedResourceRolls

theorem selected_exact (tag : String) (count : UInt64) (countTag : Bool)
    (hcount : count.toNat + 1 < 2 ^ 64) :
    ((selected tag count countTag).1 = some tag) ∧
      (selected tag count countTag).2.toNat = count.toNat + (if countTag then 1 else 0) := by
  cases countTag <;> simp [selected, Nat.mod_eq_of_lt hcount]

theorem field_exact (sample fruit farm : Float32.Model) (farmTag : String) (count : UInt64)
    (countFruit countFarm : Bool) (hcount : count.toNat + 1 < 2 ^ 64) :
    (((field sample fruit farm farmTag count countFruit countFarm).1),
     ((field sample fruit farm farmTag count countFruit countFarm).2.toNat)) =
      if sample.lt fruit then (some "fruit", count.toNat + if countFruit then 1 else 0)
      else if sample.lt (fruit.add farm) then (some farmTag, count.toNat + if countFarm then 1 else 0)
      else (none, count.toNat) := by
  unfold field
  split
  · exact Prod.ext (selected_exact "fruit" count countFruit hcount).1
      (selected_exact "fruit" count countFruit hcount).2
  · split
    · exact Prod.ext (selected_exact farmTag count countFarm hcount).1
        (selected_exact farmTag count countFarm hcount).2
    · rfl

theorem single_exact (sample threshold : Float32.Model) (tag : String) (count : UInt64)
    (countTag : Bool) (hcount : count.toNat + 1 < 2 ^ 64) :
    (((single sample threshold tag count countTag).1),
     ((single sample threshold tag count countTag).2.toNat)) =
      if sample.lt threshold then (some tag, count.toNat + if countTag then 1 else 0)
      else (none, count.toNat) := by
  unfold single
  split
  · exact Prod.ext (selected_exact tag count countTag hcount).1 (selected_exact tag count countTag hcount).2
  · rfl

theorem field_count_step (sample fruit farm : Float32.Model) (farmTag : String) (count : UInt64)
    (countFruit countFarm : Bool) (hcount : count.toNat + 1 < 2 ^ 64) :
    let updated := (field sample fruit farm farmTag count countFruit countFarm).2.toNat
    count.toNat ≤ updated ∧ updated ≤ count.toNat + 1 := by
  dsimp only
  rw [show (field sample fruit farm farmTag count countFruit countFarm).2.toNat = _ from
    congrArg Prod.snd (field_exact sample fruit farm farmTag count countFruit countFarm hcount)]
  cases countFruit <;> cases countFarm <;> split <;> simp_all <;> split <;> simp_all

theorem single_count_step (sample threshold : Float32.Model) (tag : String) (count : UInt64)
    (countTag : Bool) (hcount : count.toNat + 1 < 2 ^ 64) :
    let updated := (single sample threshold tag count countTag).2.toNat
    count.toNat ≤ updated ∧ updated ≤ count.toNat + 1 := by
  dsimp only
  rw [show (single sample threshold tag count countTag).2.toNat = _ from
    congrArg Prod.snd (single_exact sample threshold tag count countTag hcount)]
  cases countTag <;> split <;> simp_all

theorem field_capped (sample fruit farm : Float32.Model) (farmTag : String) (count : UInt64)
    (countFruit countFarm : Bool)
    (hFruit : countFruit = true → sample.lt fruit = false)
    (hFarm : countFarm = true → sample.lt (fruit.add farm) = sample.lt fruit) :
    (field sample fruit farm farmTag count countFruit countFarm).2 = count := by
  cases countFruit <;> cases countFarm <;> by_cases h₁ : sample.lt fruit <;>
    by_cases h₂ : sample.lt (fruit.add farm) <;> simp_all [field, selected]

theorem single_capped (sample threshold : Float32.Model) (tag : String) (count : UInt64)
    (countTag : Bool) (hcapped : countTag = true → sample.lt threshold = false) :
    (single sample threshold tag count countTag).2 = count := by
  cases countTag <;> by_cases h : sample.lt threshold <;> simp_all [single, selected]

def positiveZero : Float32.Model := Float32.Model.ofBits 0

def NonnegativeFinite (sample : Float32.Model) : Prop :=
  match sample.unpack with
  | .zero _ | .finite .positive .. => True
  | _ => False

theorem nonnegative_sample_not_lt_zero (sample : Float32.Model) (h : NonnegativeFinite sample) :
    sample.lt positiveZero = false := by
  unfold NonnegativeFinite at h
  unfold Float32.Model.lt
  rw [show positiveZero.unpack = .zero .positive by rfl]
  generalize heq : sample.unpack = value at h ⊢
  cases value with
  | notANumber => rfl
  | infinity sign => contradiction
  | zero sign => rfl
  | finite sign _ _ _ => cases sign <;> first | rfl | contradiction

def fruitThresholds : List Float32.Model :=
  let inner := Float32.Model.ofBits 0x3e3851ec
  let outer := Float32.Model.ofBits 0x3d75c28f
  let multipliers := [0x40000000, 0x3dcccccd, 0x3f000000, 0x3fc00000, 0x3f800000].map Float32.Model.ofBits
  positiveZero :: (multipliers.map inner.mul ++ multipliers.map outer.mul)

theorem fruit_threshold_add_zero (fruit : Float32.Model) (h : fruit ∈ fruitThresholds) :
    fruit.add positiveZero = fruit := by
  simp only [fruitThresholds, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
    List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

theorem field_primary_cap (sample fruit farm : Float32.Model) (farmTag : String) (count : UInt64)
    (countFruit countFarm : Bool) (hsample : NonnegativeFinite sample) (hfruit : fruit ∈ fruitThresholds)
    (cappedFruit : 3 ≤ count.toNat → countFruit = true → fruit = positiveZero)
    (cappedFarm : 3 ≤ count.toNat → countFarm = true → farm = positiveZero) :
    (field sample fruit farm farmTag count countFruit countFarm).2.toNat ≤ max 3 count.toNat := by
  by_cases capped : 3 ≤ count.toNat
  · rw [field_capped sample fruit farm farmTag count countFruit countFarm]
    · exact Nat.le_max_right ..
    · intro counted
      rw [cappedFruit capped counted]
      exact nonnegative_sample_not_lt_zero sample hsample
    · intro counted
      rw [cappedFarm capped counted, fruit_threshold_add_zero fruit hfruit]
  · have hs : count.toNat + 1 < 2 ^ 64 := by omega
    exact Nat.le_trans (field_count_step sample fruit farm farmTag count countFruit countFarm hs).2
      (Nat.le_trans (by omega) (Nat.le_max_left ..))

theorem single_primary_cap (sample threshold : Float32.Model) (tag : String) (count : UInt64)
    (countTag : Bool) (hsample : NonnegativeFinite sample)
    (cappedThreshold : 3 ≤ count.toNat → countTag = true → threshold = positiveZero) :
    (single sample threshold tag count countTag).2.toNat ≤ max 3 count.toNat := by
  by_cases capped : 3 ≤ count.toNat
  · rw [single_capped sample threshold tag count countTag]
    · exact Nat.le_max_right ..
    · intro counted
      rw [cappedThreshold capped counted]
      exact nonnegative_sample_not_lt_zero sample hsample
  · have hs : count.toNat + 1 < 2 ^ 64 := by omega
    exact Nat.le_trans (single_count_step sample threshold tag count countTag hs).2
      (Nat.le_trans (by omega) (Nat.le_max_left ..))

#print axioms selected_exact
#print axioms field_exact
#print axioms single_exact
#print axioms field_count_step
#print axioms single_count_step
#print axioms field_capped
#print axioms single_capped
#print axioms nonnegative_sample_not_lt_zero
#print axioms fruit_threshold_add_zero
#print axioms field_primary_cap
#print axioms single_primary_cap

end ResourceRoll
