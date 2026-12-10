import VillagePruningProof
import GenTileFrame

open Aeneas Aeneas.Std Result
open polyfish.mapgen VillageArithmetic

namespace PrimaryTrim

def frame (initial current : Slice GenTile) (mayClear : Nat → Prop) : Prop :=
  current.length = initial.length ∧
    ∀ pos, ¬ mayClear pos → current.val[pos]? = initial.val[pos]?

private theorem frame_update (initial current : Slice GenTile) (mayClear : Nat → Prop)
    (position : Usize) (tile : GenTile) (hframe : frame initial current mayClear)
    (htarget : mayClear position.val) : frame initial (current.set position tile) mayClear := by
  refine ⟨by simpa using hframe.1, ?_⟩
  intro pos hpos
  have hne : position.val ≠ pos := fun heq => hpos (heq ▸ htarget)
  rw [Slice.set_val_eq, List.getElem?_set_ne hne]
  exact hframe.2 pos hpos

private theorem swap_members (sites : Slice I32) (pick last : Usize)
    (hpick : pick.val < sites.length) (hlast : last.val < sites.length) :
    core.slice.Slice.swap sites pick last ⦃ next =>
      next.length = sites.length ∧ ∀ site ∈ next.val, site ∈ sites.val ⦄ := by
  apply WP.spec_mono (core.slice.Slice.swap_spec sites pick last hpick hlast)
  intro next hs
  refine ⟨hs.1, ?_⟩
  intro site hsite
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hsite
  have hiBefore : i < sites.length := by simpa only [hs.1] using hi
  rw [← getElem!_pos next.val i hi]
  by_cases hp : i = pick.val
  · rw [hp, hs.2.1, getElem!_pos sites.val _ hlast]
    exact List.getElem_mem _
  by_cases hl : i = last.val
  · rw [hl, hs.2.2.1, getElem!_pos sites.val _ hpick]
    exact List.getElem_mem _
  rw [hs.2.2.2 _ hp hl, getElem!_pos sites.val _ hiBefore]
  exact List.getElem_mem _

private def clearTag (tile : GenTile) : GenTile := { tile with above := none }

theorem clear_preserves_non_tag {Draw : Type} (drawInst : core.ops.function.Fn Unit (Draw × Usize) (Draw × Usize))
    (map : Slice GenTile) (candidates : Slice I32) (draw : Draw) (valid : Draw → Prop)
    (mayClear : Nat → Prop) (hsize : candidates.length ≤ 900) (hvalid : valid draw)
    (hdraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call () (state, len) ⦃ r => r.2.val < len.val ∧ valid r.1 ⦄)
    (hindices : ∀ index ∈ candidates.val, 0 ≤ index.val ∧ index.val.toNat < map.length ∧ mayClear index.val.toNat) :
    trim_resources.clear_excess drawInst map candidates draw () ⦃ result =>
      frame map result.2.1 mayClear ∧ GenTileFrame.nonTag map result.2.1 ∧ valid result.1 ⦄ := by
  let inv (state : Slice GenTile × Slice I32 × Draw × Usize) : Prop :=
    let (current, active, rng, remaining) := state
    frame map current mayClear ∧ GenTileFrame.nonTag map current ∧ valid rng ∧ active.length = candidates.length ∧
      remaining.val ≤ active.length ∧ ∀ index ∈ active.val, index ∈ candidates.val
  unfold trim_resources.clear_excess trim_resources.clear_excess_loop
  refine loop.spec_decr_nat (fun (state : Slice GenTile × Slice I32 × Draw × Usize) => state.2.2.2.val)
    inv _ _ _ ?_ ⟨⟨rfl, fun _ _ => rfl⟩, fun _ => rfl, hvalid, rfl, le_rfl, fun _ h => h⟩
  rintro ⟨current, active, rng, remaining⟩ ⟨hframe, fields, hv, hlen, hremaining, hactive⟩
  change frame map current mayClear at hframe
  change valid rng at hv
  change active.length = candidates.length at hlen
  change remaining.val ≤ active.length at hremaining
  change ∀ index ∈ active.val, index ∈ candidates.val at hactive
  unfold trim_resources.clear_excess_loop.body
  by_cases hmore : PRIMARY_RESOURCE_CAP < remaining
  · simp only [hmore, ite_true]
    have hpos : 0 < remaining.val := by simp [PRIMARY_RESOURCE_CAP] at hmore; scalar_tac
    have hbound : remaining.val ≤ 900 := by omega
    apply WP.spec_bind (hdraw rng remaining hv hpos hbound)
    rintro ⟨nextRng, pick⟩ ⟨hpick, hnextRng⟩
    change pick.val < remaining.val at hpick
    have hpickBound : pick.val < active.length := lt_of_lt_of_le hpick hremaining
    apply WP.spec_bind (Slice.index_usize_spec active pick hpickBound)
    intro index hindex
    have hmem : index ∈ candidates.val := hactive index (by rw [hindex]; exact List.getElem_mem _)
    obtain ⟨hlo, hhi, hallowed⟩ := hindices index hmem
    first
    | refine WP.spec_bind (usize_sub_wp false (x := remaining) (y := 1#usize) (by scalar_tac)) ?_
    | refine WP.spec_bind (usize_sub_wp true (x := remaining) (y := 1#usize) (by scalar_tac)) ?_
    intro last hlast
    have hlastVal : last.val = remaining.val - 1 := by scalar_tac
    have hlastBound : last.val < active.length := by omega
    apply WP.spec_bind (swap_members active pick last hpickBound hlastBound)
    intro swapped ⟨hswapLen, hswapMem⟩
    have hcast : index.val ≤ (UScalar.max .Usize : Int) := by
      have hcap : map.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
      omega
    change (do
      let position ← lift (IScalar.hcast .Usize index)
      let (tile, back) ← current.index_mut_usize position
      ok (ControlFlow.cont (β := Draw × Slice GenTile × Slice I32)
        (back (clearTag tile), swapped, nextRng, last))) ⦃ _ ⦄
    apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize index ⟨hlo, hcast⟩)
    intro position hposition
    have hpositionVal : position.val = index.val.toNat := by scalar_tac
    have haddress : position.val < current.length := by have hfLength := hframe.1; omega
    apply WP.spec_bind (Slice.index_mut_usize_spec current position haddress)
    rintro ⟨tile, back⟩ ⟨htile, hback⟩
    apply (WP.spec_ok _).mpr
    refine ⟨⟨?_, ?_, hnextRng, hswapLen.trans hlen, by omega, ?_⟩, ?_⟩
    · rw [hback]
      exact frame_update map current mayClear position _ hframe (by simpa only [hpositionVal] using hallowed)
    · rw [hback]
      exact GenTileFrame.setting_tag map current position tile none haddress htile fields
    · exact fun selected hselected => hactive selected (hswapMem selected hselected)
    · change last.val < remaining.val
      omega
  · simp [hmore, WP.spec_ok, hframe, fields, hv]

theorem clear_preserves {Draw : Type} (drawInst : core.ops.function.Fn Unit (Draw × Usize) (Draw × Usize))
    (map : Slice GenTile) (candidates : Slice I32) (draw : Draw) (valid : Draw → Prop)
    (mayClear : Nat → Prop) (hsize : candidates.length ≤ 900) (hvalid : valid draw)
    (hdraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call () (state, len) ⦃ r => r.2.val < len.val ∧ valid r.1 ⦄)
    (hindices : ∀ index ∈ candidates.val, 0 ≤ index.val ∧ index.val.toNat < map.length ∧ mayClear index.val.toNat) :
    trim_resources.clear_excess drawInst map candidates draw () ⦃ result =>
      frame map result.2.1 mayClear ∧ valid result.1 ⦄ := by
  apply WP.spec_mono (clear_preserves_non_tag drawInst map candidates draw valid
    mayClear hsize hvalid hdraw hindices)
  rintro _ ⟨outside, _, validDone⟩
  exact ⟨outside, validDone⟩

#print axioms clear_preserves
#print axioms clear_preserves_non_tag

end PrimaryTrim
