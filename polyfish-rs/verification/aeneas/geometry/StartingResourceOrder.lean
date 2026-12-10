import VillagePruningProof

open Aeneas Aeneas.Std Result
open polyfish.mapgen VillageArithmetic

namespace StartingResources

private theorem swap_slots (sites : Slice I32) (a b : Usize)
    (ha : a.val < sites.length) (hb : b.val < sites.length) :
    core.slice.Slice.swap sites a b ⦃ next =>
      next.length = sites.length ∧
      ∀ i, next.val[i]? =
        if i = a.val then sites.val[b.val]?
        else if i = b.val then sites.val[a.val]?
        else sites.val[i]? ⦄ := by
  apply WP.spec_mono (core.slice.Slice.swap_spec sites a b ha hb)
  intro next hn
  refine ⟨hn.1, ?_⟩
  intro i
  have compare (j k : Nat) (hj : j < next.length) (hk : k < sites.length)
      (hread : next.val[j]! = sites.val[k]!) : next.val[j]? = sites.val[k]? := by
    rw [List.getElem?_eq_getElem hj, List.getElem?_eq_getElem hk]
    rw [getElem!_pos next.val j hj, getElem!_pos sites.val k hk] at hread
    exact congrArg some hread
  by_cases hia : i = a.val
  · subst i
    simpa using compare a.val b.val (by omega) hb hn.2.1
  by_cases hib : i = b.val
  · subst i
    simpa [hia] using compare b.val a.val (by omega) ha hn.2.2.1
  by_cases hi : i < sites.length
  · simpa [hia, hib] using compare i i (by omega) hi (hn.2.2.2 i hia hib)
  · have hnOut := List.getElem?_eq_none (l := next.val) (i := i) (by change next.length ≤ i; omega)
    have hsOut := List.getElem?_eq_none (l := sites.val) (i := i) (by change sites.length ≤ i; omega)
    simp [hia, hib, hnOut, hsOut]

private def shiftedIndex (pick source pos : Nat) : Nat :=
  if pos < pick then pos else
  if pos + 1 < source then pos + 1 else
  if pos + 1 = source then pick else pos

theorem remove_preserves_order (sites : Slice I32) (pick remaining : Usize)
    (hpick : pick.val < remaining.val) (hremaining : remaining.val ≤ sites.length) :
    starting_resources.remove_from_prefix sites pick remaining ⦃ result =>
      result.1 = sites.val[pick.val]'(lt_of_lt_of_le hpick hremaining) ∧ result.2.length = sites.length ∧
      result.2.val.take (remaining.val - 1) = (sites.val.take remaining.val).eraseIdx pick.val ⦄ := by
  unfold starting_resources.remove_from_prefix
  apply WP.spec_bind (Slice.index_usize_spec sites pick (by omega))
  intro selected hselected
  have hcap : sites.length ≤ Usize.max := by simp
  have hpickInc : pick.val + (1#usize).val ≤ Usize.max := by
    change pick.val + 1 ≤ Usize.max
    omega
  first
  | refine WP.spec_bind (bump_wp false hpickInc) ?_
  | refine WP.spec_bind (bump_wp true hpickInc) ?_
  intro source hsource
  have hinitial : source.val = pick.val + 1 := by scalar_tac
  let inv (state : Slice I32 × Usize) : Prop :=
    state.1.length = sites.length ∧ pick.val < state.2.val ∧ state.2.val ≤ remaining.val ∧
      ∀ pos, state.1.val[pos]? = sites.val[shiftedIndex pick.val state.2.val pos]?
  have hloop : starting_resources.remove_from_prefix_loop sites remaining source ⦃ result =>
      result.length = sites.length ∧
      result.val.take (remaining.val - 1) = (sites.val.take remaining.val).eraseIdx pick.val ⦄ := by
    unfold starting_resources.remove_from_prefix_loop
    refine loop.spec_decr_nat (fun (state : Slice I32 × Usize) => remaining.val - state.2.val)
      inv _ _ _ ?_ ?_
    · rintro ⟨current, cursor⟩ ⟨hlen, hpivot, hub, hpositions⟩
      change current.length = sites.length at hlen
      change pick.val < cursor.val at hpivot
      change cursor.val ≤ remaining.val at hub
      change ∀ pos, current.val[pos]? = sites.val[shiftedIndex pick.val cursor.val pos]? at hpositions
      unfold starting_resources.remove_from_prefix_loop.body
      by_cases hmore : cursor.val < remaining.val
      · have ht : cursor < remaining := by simpa [UScalar.lt_equiv] using hmore
        simp only [ht, ite_true]
        first
        | refine WP.spec_bind (usize_sub_wp false (x := cursor) (y := 1#usize) (by scalar_tac)) ?_
        | refine WP.spec_bind (usize_sub_wp true (x := cursor) (y := 1#usize) (by scalar_tac)) ?_
        intro previous hp
        have hprev : previous.val = cursor.val - 1 := by scalar_tac
        have hprevAdd : previous.val + 1 = cursor.val := by omega
        apply WP.spec_bind (swap_slots current previous cursor (by omega) (by omega))
        intro next ⟨hnextLength, hnextPositions⟩
        have hcursorInc : cursor.val + (1#usize).val ≤ Usize.max := by
          change cursor.val + 1 ≤ Usize.max
          omega
        first
        | refine WP.spec_bind (bump_wp false hcursorInc) ?_
        | refine WP.spec_bind (bump_wp true hcursorInc) ?_
        intro cursor' hc
        have hnext : cursor'.val = cursor.val + 1 := by scalar_tac
        have hlo : pick.val < cursor'.val := by omega
        have hup : cursor'.val ≤ remaining.val := by omega
        apply (WP.spec_ok _).mpr
        refine ⟨⟨hnextLength.trans hlen, hlo, hup, ?_⟩, ?_⟩
        · intro pos
          change next.val[pos]? = sites.val[shiftedIndex pick.val cursor'.val pos]?
          rw [hnextPositions, hnext]
          by_cases hpos : pos = previous.val
          · subst pos
            rw [ite_eq_left rfl, hpositions]
            simp [shiftedIndex, hprevAdd, show ¬ cursor.val < pick.val by omega,
              show ¬ previous.val < pick.val by omega,
              show ¬ cursor.val + 1 < cursor.val by omega]
          by_cases hcur : pos = cursor.val
          · subst pos
            rw [ite_eq_right hpos, ite_eq_left rfl, hpositions]
            simp [shiftedIndex, hprevAdd, show ¬ previous.val < pick.val by omega,
              show ¬ cursor.val < pick.val by omega]
          rw [ite_eq_right hpos, ite_eq_right hcur, hpositions]
          by_cases hbefore : pos < pick.val
          · simp [shiftedIndex, hbefore]
          by_cases hshift : pos + 1 < cursor.val
          · simp [shiftedIndex, hbefore, hshift, show pos + 1 < cursor.val + 1 by omega]
          · simp [shiftedIndex, hbefore, hshift, hcur, show ¬ pos + 1 < cursor.val + 1 by omega,
              show pos + 1 ≠ cursor.val by omega]
        · change remaining.val - cursor'.val < remaining.val - cursor.val
          omega
      · have ht : ¬ cursor < remaining := by simpa [UScalar.lt_equiv] using hmore
        simp only [ht, ite_false, WP.spec_ok]
        refine ⟨hlen, List.ext_getElem? fun pos => ?_⟩
        have hfinish : cursor.val = remaining.val := by omega
        by_cases hpos : pos < remaining.val - 1
        · rw [List.getElem?_take_of_lt hpos, hpositions, hfinish]
          by_cases hbefore : pos < pick.val
          · rw [List.getElem?_eraseIdx_of_lt hbefore, List.getElem?_take_of_lt (by omega)]
            simp [shiftedIndex, hbefore]
          · rw [List.getElem?_eraseIdx_of_ge (by omega), List.getElem?_take_of_lt (by omega)]
            simp [shiftedIndex, hbefore, show pos + 1 < remaining.val by omega]
        · rw [List.getElem?_take_eq_none (Nat.le_of_not_gt hpos)]
          symm
          apply List.getElem?_eq_none
          have htake : (sites.val.take remaining.val).length = remaining.val := by
            simp [List.length_take, Nat.min_eq_left hremaining]
          rw [List.length_eraseIdx_of_lt (by rw [htake]; exact hpick), htake]
          omega
    · have hsourceLo : pick.val < source.val := by omega
      have hsourceHi : source.val ≤ remaining.val := by omega
      refine ⟨rfl, hsourceLo, hsourceHi, ?_⟩
      intro pos
      change sites.val[pos]? = sites.val[shiftedIndex pick.val source.val pos]?
      rw [hinitial]
      by_cases hbefore : pos < pick.val
      · simp [shiftedIndex, hbefore]
      · by_cases heq : pos = pick.val
        · simp [shiftedIndex, heq]
        · simp [shiftedIndex, hbefore, show ¬ pos + 1 < pick.val + 1 by omega, heq]
  apply WP.spec_bind hloop
  intro result hresult
  exact (WP.spec_ok _).mpr ⟨hselected, hresult⟩

#print axioms remove_preserves_order

end StartingResources
