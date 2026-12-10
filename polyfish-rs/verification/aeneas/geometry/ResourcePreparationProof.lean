import GeometryUniversal

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen PolyfishGeometry

namespace ResourcePreparation

def matchingPrefix (map : Slice GenTile) (sites : Slice I32) (predicate : Option String → Bool) (slot : Nat) : Nat :=
  ((sites.val.take slot).filter fun index =>
    map.val[index.val.toNat]?.any fun tile => predicate tile.above).length

theorem count_exact_on_map {Match : Type} (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (map : Slice GenTile) (sites : Slice I32) (matcher : Match) (predicate : Option String → Bool)
    (hindices : ∀ index ∈ sites.val, 0 ≤ index.val ∧ index.val.toNat < map.length)
    (hmatch : ∀ tile ∈ map.val, matchInst.call matcher tile.above = ok (predicate tile.above)) :
    resource_preparation.count_matching matchInst map sites matcher ⦃ count =>
      count.val = matchingPrefix map sites predicate sites.length ∧ count.val ≤ sites.length ⦄ := by
  let inv (state : Usize × Usize) : Prop :=
    state.1.val ≤ sites.length ∧ state.2.val ≤ state.1.val ∧
      state.2.val = matchingPrefix map sites predicate state.1.val
  unfold resource_preparation.count_matching resource_preparation.count_matching_loop
  refine loop.spec_decr_nat (fun (state : Usize × Usize) => sites.length - state.1.val) inv _ _ _ ?_ ?_
  · rintro ⟨slot, count⟩ ⟨hslot, hcount, hprefix⟩
    change slot.val ≤ sites.length at hslot
    change count.val ≤ slot.val at hcount
    change count.val = matchingPrefix map sites predicate slot.val at hprefix
    unfold resource_preparation.count_matching_loop.body
    by_cases hmore : slot.val < sites.length
    · have hcondition : slot < sites.len := by simpa [UScalar.lt_equiv] using hmore
      simp only [hcondition, ite_true]
      apply WP.spec_bind (Slice.index_usize_spec sites slot hmore)
      intro index hindex
      have hmember : index ∈ sites.val := by rw [hindex]; exact List.getElem_mem _
      obtain ⟨hlo, hindexBound⟩ := hindices index hmember
      have hmax : index.val ≤ (UScalar.max .Usize : Int) := by
        have hlength : map.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
        omega
      apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize index ⟨hlo, hmax⟩)
      intro address haddress
      have hai : address.val = index.val.toNat := by scalar_tac
      have ha : address.val < map.length := by simpa only [hai] using hindexBound
      apply WP.spec_bind (Slice.index_usize_spec map address ha)
      intro tile htile
      have hmatching := hmatch tile (by rw [htile]; exact List.getElem_mem _)
      simp only [hmatching, lift, bind_ok, WP.spec_ok]
      let increment := UScalar.cast_fromBool .Usize (predicate tile.above)
      have hincrement : increment.val = (predicate tile.above).toNat := UScalar.cast_fromBool_val_eq ..
      have hsmall : increment.val ≤ 1 := UScalar.cast_fromBool_bound_eq ..
      have hlen : sites.length < UScalar.size .Usize := sites.len.hSize
      have hslotNext : (Usize.wrapping_add slot 1#usize).val = slot.val + 1 := by
        rw [Usize.wrapping_add_val_eq]
        exact Nat.mod_eq_of_lt (by scalar_tac)
      have hcountNext : (Usize.wrapping_add count increment).val = count.val + increment.val := by
        rw [Usize.wrapping_add_val_eq]
        exact Nat.mod_eq_of_lt (by omega)
      have htag : (map.val[index.val.toNat]?.any fun tile => predicate tile.above) = predicate tile.above := by
        rw [← hai, List.getElem?_eq_getElem ha, ← htile]
        rfl
      have hprefixNext : matchingPrefix map sites predicate (slot.val + 1) =
          matchingPrefix map sites predicate slot.val + increment.val := by
        unfold matchingPrefix
        have ht := List.take_succ_eq_append_getElem hmore
        rw [ht, List.filter_append, List.length_append, ← hindex, hincrement]
        simp only [List.filter_cons, List.filter_nil, htag]
        cases predicate tile.above <;> simp
      change inv (Usize.wrapping_add slot 1#usize, Usize.wrapping_add count increment) ∧
        sites.length - (Usize.wrapping_add slot 1#usize).val < sites.length - slot.val
      refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
      · change (Usize.wrapping_add slot 1#usize).val ≤ sites.length
        rw [hslotNext]
        omega
      · change (Usize.wrapping_add count increment).val ≤ (Usize.wrapping_add slot 1#usize).val
        rw [hcountNext, hslotNext]
        omega
      · change (Usize.wrapping_add count increment).val =
          matchingPrefix map sites predicate (Usize.wrapping_add slot 1#usize).val
        rw [hcountNext, hslotNext, hprefixNext, hprefix]
      · rw [hslotNext]
        omega
    · have hcondition : ¬ slot < sites.len := by simpa [UScalar.lt_equiv] using hmore
      have heq : slot.val = sites.length := by omega
      simp only [hcondition, ite_false, WP.spec_ok]
      exact ⟨by simpa only [heq] using hprefix, by omega⟩
  · simp [inv, matchingPrefix]

theorem count_exact {Match : Type} (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (map : Slice GenTile) (sites : Slice I32) (matcher : Match) (predicate : Option String → Bool)
    (hindices : ∀ index ∈ sites.val, 0 ≤ index.val ∧ index.val.toNat < map.length)
    (hmatch : ∀ tag, matchInst.call matcher tag = ok (predicate tag)) :
    resource_preparation.count_matching matchInst map sites matcher ⦃ count =>
      count.val = matchingPrefix map sites predicate sites.length ∧ count.val ≤ sites.length ⦄ :=
  count_exact_on_map matchInst map sites matcher predicate hindices (fun tile _ => hmatch tile.above)

theorem radius_one_count {Match : Type} (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (map : Slice GenTile) (center width : I32) (matcher : Match) (predicate : Option String → Bool)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hc : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hmatch : ∀ tag, matchInst.call matcher tag = ok (predicate tag)) :
    (do
      let sites ← functions.get_square_indices center 1#i32 width
      resource_preparation.count_matching matchInst map sites.slice matcher) ⦃ count => count.val ≤ 9 ⦄ := by
  apply WP.spec_bind (square_indices_correct center 1#i32 width hw (by decide) hc)
  intro sites hs
  have hr : (1#i32 : I32).val = 1 := by decide
  have hlen : sites.length ≤ 9 := by
    have hlen := congrArg List.length hs
    simp only [List.length_map] at hlen
    have hbound := length_square_le center.val (1#i32 : I32).val width.val
    rw [hr] at hbound
    exact hlen.trans_le hbound
  have hindices : ∀ index ∈ sites.slice.val, 0 ≤ index.val ∧ index.val.toNat < map.length := by
    intro index hmember
    have hsite : index.val ∈ squareSites center.val (1#i32 : I32).val width.val := by
      rw [← hs]
      exact List.mem_map_of_mem hmember
    have hbound := squareSites_index_in_bounds center.val (1#i32 : I32).val width.val index.val
      hw.1 (by decide) hsite
    exact ⟨hbound.1, by omega⟩
  apply WP.spec_mono (count_exact matchInst map sites.slice matcher predicate hindices hmatch)
  intro count ⟨_, hcount⟩
  exact hcount.trans hlen

#print axioms count_exact
#print axioms count_exact_on_map
#print axioms radius_one_count

end ResourcePreparation
