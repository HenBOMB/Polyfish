import QuadrantCapitals

open Aeneas Aeneas.Std Result ControlFlow
open polyfish.mapgen.quadrant_capitals

namespace QuadrantFilterProof

abbrev Scores := alloc.vec.Vec (I32 × I32)
abbrev Candidates := alloc.vec.Vec I32

def accepts (threshold : I32) (row : I32 × I32) : Bool := decide (row.2 ≥ threshold)

private theorem scan_exact (scores : Scores) (threshold : I32) :
    filter_candidates_loop scores threshold (alloc.vec.Vec.new I32) 0#usize ⦃ r =>
      r.val = (scores.val.filter (accepts threshold)).map Prod.fst ⦄ := by
  let inv (state : Candidates × Usize) :=
    state.2.val ≤ scores.length ∧ state.1.val =
      ((scores.val.take state.2.val).filter (accepts threshold)).map Prod.fst
  unfold filter_candidates_loop
  refine loop.spec_decr_nat (fun (s : Candidates × Usize) => scores.length - s.2.val)
    inv _ _ _ ?_ ?_
  · rintro ⟨eligible, i⟩ ⟨hi, hprefix⟩
    change i.val ≤ scores.val.length at hi
    change eligible.val = ((scores.val.take i.val).filter (accepts threshold)).map Prod.fst at hprefix
    unfold filter_candidates_loop.body
    by_cases hlt : i.val < scores.length
    · have hcondition : i < scores.len := by simpa [UScalar.lt_equiv] using hlt
      simp only [hcondition, ite_true, alloc.vec.Vec.index_slice_index]
      apply WP.spec_bind (alloc.vec.Vec.index_usize_spec scores i hlt)
      rintro ⟨quad, distance⟩ hrow
      change (do
        let next ← if threshold ≤ distance then alloc.vec.Vec.push eligible quad else ok eligible
        let nextIndex ← lift (Usize.wrapping_add i 1#usize)
        ok (cont (β := Candidates) (next, nextIndex))) ⦃ r => _ ⦄
      have hn : (Usize.wrapping_add i 1#usize).val = i.val + 1 := by
        rw [Usize.wrapping_add_val_eq]
        have hcap := scores.len_ineq
        have hsize : Usize.max + 1 = UScalar.size .Usize := by
          simp [Usize.max, Usize.size, Usize.numBits, Nat.sub_add_cancel]
        change (i.val + 1) % UScalar.size .Usize = _
        rw [← hsize]
        exact Nat.mod_eq_of_lt (by change i.val < scores.val.length at hlt; omega)
      have hnext : scores.val.take (i.val + 1) = scores.val.take i.val ++ [(quad, distance)] := by
        rw [List.take_succ_eq_append_getElem hlt, ← hrow]
      by_cases hp : distance ≥ threshold
      · simp only [hp, ite_true]
        have hcapacity : eligible.length < Usize.max := by
          have hcap := scores.len_ineq
          have hfilter := (List.filter_sublist (p := accepts threshold)
            (l := scores.val.take i.val)).length_le
          change eligible.val.length < Usize.max
          rw [hprefix, List.length_map, List.length_take] at *
          change i.val < scores.val.length at hlt
          omega
        apply WP.spec_bind (alloc.vec.Vec.push_spec eligible quad hcapacity)
        intro next hpush
        simp only [lift, bind_ok, WP.spec_ok, inv, hn]
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hpush, hnext, List.filter_append, List.map_append, ← hprefix]
        simp [accepts, hp]
      · simp only [hp, ite_false, lift, bind_ok, WP.spec_ok, inv, hn]
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hnext, List.filter_append, List.map_append, ← hprefix]
        simp [accepts, hp]
    · have hcondition : ¬ i < scores.len := by simpa [UScalar.lt_equiv] using hlt
      simp only [hcondition, ite_false, WP.spec_ok]
      change ¬ i.val < scores.val.length at hlt
      have heq : i.val = scores.val.length := by omega
      simpa only [heq, List.take_length] using hprefix
  · simp [inv, alloc.vec.Vec.new]

theorem filter_exact (scores : Scores) (threshold : I32) :
    filter_candidates scores threshold ⦃ r =>
      r.val = (scores.val.filter (accepts threshold)).map Prod.fst ⦄ := by
  exact scan_exact scores threshold

#print axioms filter_exact

theorem filter_retains_witness (scores : Scores) (threshold quad distance : I32)
    (hrow : (quad, distance) ∈ scores.val) (haccept : distance ≥ threshold) :
    filter_candidates scores threshold ⦃ r => quad ∈ r.val ⦄ := by
  apply WP.spec_mono (filter_exact scores threshold)
  intro r hresult
  rw [hresult]
  exact List.mem_map.mpr ⟨(quad, distance), List.mem_filter.mpr ⟨hrow, by simp [accepts, haccept]⟩, rfl⟩

#print axioms filter_retains_witness

end QuadrantFilterProof
