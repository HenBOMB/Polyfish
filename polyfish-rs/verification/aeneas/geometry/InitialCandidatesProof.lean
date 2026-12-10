import VillagePlacement
import VillagePruningProof

open Aeneas Aeneas.Std Result ControlFlow

namespace OuterVillage

private abbrev Candidates := alloc.vec.Vec I32

def eligibleIndices (eligible : Int → Bool) (tileCount : Nat) : List Int :=
  ((List.range tileCount).map Int.ofNat).filter eligible

private theorem eligible_length (eligible : Int → Bool) (n : Nat) : (eligibleIndices eligible n).length ≤ n := by
  simpa [eligibleIndices] using List.length_filter_le eligible ((List.range n).map Int.ofNat)

private theorem eligible_succ (eligible : Int → Bool) (i : Nat) :
    eligibleIndices eligible (i + 1) = eligibleIndices eligible i ++ [Int.ofNat i].filter eligible := by
  simp [eligibleIndices, List.range_succ, List.filter_append]

theorem collect_exact {Keep : Type} (keepInst : core.ops.function.Fn Keep I32 Bool) (keep : Keep)
    (tileCount : I32) (eligible : Int → Bool) (htiles : 0 ≤ tileCount.val ∧ tileCount.val ≤ 900)
    (hkeep : ∀ i : I32, 0 ≤ i.val → i.val < tileCount.val →
       keepInst.call keep i = .ok (eligible i.val)) :
    polyfish.mapgen.village_placement.collect keepInst tileCount keep ⦃ chosen =>
      chosen.val.map IScalar.val = eligibleIndices eligible tileCount.val.toNat ⦄ := by
  let stateInv (state : Candidates × I32) : Prop :=
    let (v, index) := state
    0 ≤ index.val ∧ index.val ≤ tileCount.val ∧
      v.val.map IScalar.val = eligibleIndices eligible index.val.toNat
  unfold polyfish.mapgen.village_placement.collect polyfish.mapgen.village_placement.collect_loop
  refine loop.spec_decr_nat (fun (state : Candidates × I32) => (tileCount.val - state.2.val).toNat)
    stateInv _ _ _ ?_ ?_
  · rintro ⟨v, index⟩ ⟨hlo, hhi, hv⟩
    unfold polyfish.mapgen.village_placement.collect_loop.body
    by_cases hlt : index.val < tileCount.val
    · have hcondition : index < tileCount := by simpa [IScalar.lt_equiv] using hlt
      simp only [hcondition, ite_true, hkeep index hlo hlt, bind_ok]
      have hlen : v.length ≤ index.val.toNat := by
        have hlength := congrArg List.length hv
        simpa only [List.length_map] using hlength.le.trans (eligible_length eligible index.val.toNat)
      have hcapacity : v.length < Usize.max := by
        have hmax : (901 : Nat) ≤ Usize.max := by scalar_tac
        omega
      have hpush : (if eligible index.val then alloc.vec.Vec.push v index else .ok v)
          ⦃ v' => v'.val.map IScalar.val =
            eligibleIndices eligible index.val.toNat ++ [index.val].filter eligible ⦄ := by
        cases eligibleAt : eligible index.val
        · simp [eligibleAt, hv, WP.spec_ok]
        · simp only [ite_true]
          apply WP.spec_mono (alloc.vec.Vec.push_spec v index hcapacity)
          intro v' hp
          simp [hp, hv, eligibleAt]
      apply WP.spec_bind hpush
      intro v' hv'
      have hone : (1#i32 : I32).val = 1 := by decide
      have low : I32.min ≤ index.val + (1#i32).val := by rw [I32.min_eq, hone]; omega
      have high : index.val + (1#i32).val ≤ I32.max := by rw [I32.max_eq, hone]; omega
      have step (next : I32) (hn : next.val = index.val + (1#i32).val) :
          stateInv (v', next) ∧ (tileCount.val - next.val).toNat < (tileCount.val - index.val).toNat := by
        have hsucc : next.val.toNat = index.val.toNat + 1 := by omega
        have hcast : Int.ofNat index.val.toNat = index.val := Int.toNat_of_nonneg hlo
        refine ⟨⟨by omega, by omega, ?_⟩, by omega⟩
        simpa only [hsucc, eligible_succ, hcast] using hv'
      first
      | apply WP.spec_bind (I32.add_spec low high)
        intro next hn
        simpa only [WP.spec_ok] using step next hn
      | have wrapped := VillageArithmetic.wrap_add_wp low high
        rw [lift, WP.spec_ok] at wrapped
        simpa only [lift, bind_ok, WP.spec_ok] using step _ wrapped
    · have hcondition : ¬ index < tileCount := by simpa [IScalar.lt_equiv] using hlt
      have hfinish : index.val = tileCount.val := by omega
      simpa only [hcondition, ite_false, WP.spec_ok, hfinish] using hv
  · simp [stateInv, htiles.1, eligibleIndices, alloc.vec.Vec.new]

theorem collect_bounds {Keep : Type} (keepInst : core.ops.function.Fn Keep I32 Bool) (keep : Keep)
    (tileCount : I32) (eligible : Int → Bool) (htiles : 0 ≤ tileCount.val ∧ tileCount.val ≤ 900)
    (hkeep : ∀ i : I32, 0 ≤ i.val → i.val < tileCount.val → keepInst.call keep i = .ok (eligible i.val)) :
    polyfish.mapgen.village_placement.collect keepInst tileCount keep ⦃ chosen =>
      chosen.length ≤ tileCount.val.toNat ∧
        ∀ x ∈ chosen.val, 0 ≤ x.val ∧ x.val < tileCount.val ∧ eligible x.val = true ⦄ := by
  apply WP.spec_mono (collect_exact keepInst keep tileCount eligible htiles hkeep)
  intro chosen hchosen
  have hlength := congrArg List.length hchosen
  refine ⟨?_, ?_⟩
  · simpa only [List.length_map] using hlength.le.trans (eligible_length eligible tileCount.val.toNat)
  · intro x hx
    have member : x.val ∈ chosen.val.map IScalar.val := List.mem_map_of_mem hx
    rw [hchosen, eligibleIndices, List.mem_filter, List.mem_map] at member
    obtain ⟨⟨i, hi, heq⟩, hpass⟩ := member
    have hil := List.mem_range.mp hi
    change (i : Int) = x.val at heq
    exact ⟨by omega, by omega, hpass⟩

#print axioms collect_exact
#print axioms collect_bounds

end OuterVillage
