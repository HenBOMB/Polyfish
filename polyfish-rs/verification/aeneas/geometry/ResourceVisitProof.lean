import GeometryUniversal
import VillagePruningProof

open Aeneas Aeneas.Std Result
open polyfish.mapgen PolyfishGeometry VillageArithmetic

namespace ResourceVisit

def withoutTag (tile : GenTile) : GenTile := { tile with above := none }

def occupiedAt (map : Slice GenTile) (cell : Nat) : Prop :=
  ∃ tile, map.val[cell]? = some tile ∧ tile.above.isSome

def frame (initial current : Slice GenTile) (sites : List Int) : Prop :=
  current.length = initial.length ∧
  ∀ cell,
    current.val[cell]?.map withoutTag = initial.val[cell]?.map withoutTag ∧
    (Int.ofNat cell ∉ sites ∨ occupiedAt initial cell → current.val[cell]? = initial.val[cell]?)

private theorem frame_update (initial current : Slice GenTile) (sites : List Int)
    (index : Usize) (tile : GenTile) (tag : Option String)
    (hframe : frame initial current sites) (hin : index.val < current.length)
    (hsite : Int.ofNat index.val ∈ sites) (htile : tile = current.val[index.val])
    (hoccupied : tile.above.isSome → tag = tile.above) :
    frame initial (current.set index {tile with above := tag}) sites := by
  refine ⟨by simpa using hframe.1, ?_⟩
  intro cell
  rw [Slice.set_val_eq]
  by_cases hcell : cell = index.val
  · subst cell
    rw [List.getElem?_set_self hin]
    have hprevious := hframe.2 index.val
    rw [List.getElem?_eq_getElem hin, ← htile] at hprevious
    refine ⟨hprevious.1, ?_⟩
    intro hprotected
    have hoc := hprotected.resolve_left (fun h => h hsite)
    have heq := hprevious.2 (.inr hoc)
    obtain ⟨old, hold, htag⟩ := hoc
    have ht : tile = old := by simpa only [hold, Option.some.injEq] using heq
    have hsome : tile.above.isSome := by simpa only [ht] using htag
    rw [hoccupied hsome]
    cases tile
    exact heq
  · rw [List.getElem?_set_ne (Ne.symm hcell)]
    exact hframe.2 cell

theorem visit_preserves_frame {Choose : Type}
    (chooseInst : core.ops.function.FnMut Choose (Bool × polyfish.types.TerrainType) (Option String))
    (map : Slice GenTile) (center radius width : I32) (choose : Choose) (valid : Choose → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hr : 0 ≤ radius.val ∧ radius.val ≤ 30)
    (hcenter : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hvalid : valid choose)
    (hchoose : ∀ state terrain, valid state →
      chooseInst.call_mut state (decide (radius = 1#i32), terrain) ⦃ r => valid r.2 ⦄) :
    resources.visit_unoccupied chooseInst map center radius width choose ⦃ result =>
      frame map result.1 (squareSites center.val radius.val width.val) ∧ valid result.2 ⦄ := by
  let indices := squareSites center.val radius.val width.val
  unfold resources.visit_unoccupied
  apply WP.spec_bind (square_indices_correct center radius width hw hr hcenter)
  intro sites hsites
  let inv (state : Slice GenTile × Choose × Usize) : Prop :=
    frame map state.1 indices ∧ valid state.2.1
  unfold resources.visit_unoccupied_loop
  refine loop.spec_decr_nat
    (fun (state : Slice GenTile × Choose × Usize) => sites.length - state.2.2.val)
    inv _ _ _ ?_ ⟨⟨rfl, fun _ => ⟨rfl, fun _ => rfl⟩⟩, hvalid⟩
  rintro ⟨current, state, slot⟩ ⟨hframe, hv⟩
  change frame map current indices at hframe
  change valid state at hv
  unfold resources.visit_unoccupied_loop.body
  by_cases hmore : slot.val < sites.length
  · have hcondition : slot < sites.len := by simpa [UScalar.lt_equiv] using hmore
    simp only [hcondition, ite_true, alloc.vec.Vec.index_slice_index]
    apply WP.spec_bind (alloc.vec.Vec.index_usize_spec sites slot hmore)
    intro index hindex
    have hmember : index.val ∈ indices := by
      unfold indices
      rw [← hsites, hindex]
      exact List.mem_map_of_mem (List.getElem_mem _)
    have hbound := squareSites_index_in_bounds center.val radius.val width.val index.val hw.1 hr.1 hmember
    have hmax : index.val ≤ (UScalar.max .Usize : Int) := by
      have hlen : current.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
      have hlength := hframe.1
      omega
    apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize index ⟨hbound.1, hmax⟩)
    intro position hposition
    have hposValue : (position.val : Int) = index.val := by scalar_tac
    have hpos : position.val < current.length := by
      have hlength := hframe.1
      omega
    apply WP.spec_bind (Slice.index_mut_usize_spec current position hpos)
    rintro ⟨tile, back⟩ ⟨htile, hback⟩
    let chooseTag : Result (Choose × Option String) :=
      if core.option.Option.is_none tile.above then do
        let (tag, next) ← chooseInst.call_mut state (decide (radius = 1#i32), tile.terrain_type)
        let tag' ← match tag with | none => ok tile.above | some _ => ok tag
        ok (next, tag')
      else ok (state, tile.above)
    have hstep : chooseTag ⦃ r => valid r.1 ∧ (tile.above.isSome → r.2 = tile.above) ⦄ := by
      unfold chooseTag
      cases tile.above with
      | none =>
        simp only [core.option.Option.is_none]
        apply WP.spec_bind (hchoose state tile.terrain_type hv)
        rintro ⟨tag, next⟩ hnext
        cases tag <;> simpa [WP.spec_ok] using hnext
      | some present => simp [core.option.Option.is_none, WP.spec_ok, hv]
    let advance (wrap : Bool) := do
      let (state', tag) ← chooseTag
      let slot' ← bump wrap slot
      ok (ControlFlow.cont (β := Slice GenTile × Choose) (back { tile with above := tag }, state', slot'))
    first
    | change advance false ⦃ _ ⦄
    | change advance true ⦃ _ ⦄
    apply WP.spec_bind hstep
    rintro ⟨next, tag⟩ ⟨hnext, htag⟩
    have hslot : slot.val + (1#usize).val ≤ Usize.max := by
      have hbound : sites.length ≤ Usize.max := sites.len_ineq
      change slot.val + 1 ≤ Usize.max
      omega
    first
    | refine WP.spec_bind (bump_wp false hslot) ?_
    | refine WP.spec_bind (bump_wp true hslot) ?_
    intro slot' hslot'
    have hslotEq : slot'.val = slot.val + 1 := by scalar_tac
    apply (WP.spec_ok _).mpr
    refine ⟨⟨?_, hnext⟩, ?_⟩
    · rw [hback]
      apply frame_update map current indices position tile tag hframe hpos _ htile htag
      change (position.val : Int) ∈ indices
      rw [hposValue]
      exact hmember
    · change sites.length - slot'.val < sites.length - slot.val
      omega
  · have hcondition : ¬ slot < sites.len := by simpa [UScalar.lt_equiv] using hmore
    simp [hcondition, WP.spec_ok, hframe, hv, indices]

#print axioms visit_preserves_frame

end ResourceVisit
