import PostSettlementFrames

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.dotnet_rng PolyfishGeometry PolyfishVillagePruning
open PostSettlementFrames

namespace PostSettlementTrim

abbrev TrimState := Slice GenTile × DotNetRandom × Usize

def tagsFit (map : Slice GenTile) : Prop :=
  ∀ tile ∈ map.val, ∀ tag ∈ tile.above, (ResourceWiring.stringBytes tag).length ≤ Usize.max

abbrev body (capitalCells : Slice I32) (width : I32) (state : TrimState) :=
  post_settlement.trim_all_loop.body PostSettlementOrder.draw capitalCells width () state.1 state.2.1 state.2.2

def Reached (capitalCells : Slice I32) (width : I32) (start : TrimState) : TrimState → Prop :=
  Relation.ReflTransGen (fun previous next : TrimState => body capitalCells width previous = ok (ControlFlow.cont next)) start

theorem succeeds {α : Type} (operation : Result α) (property : α → Prop)
    (verified : operation ⦃ property ⦄) : ∃ value, operation = ok value ∧ property value := by
  cases operation using Result.cases with
  | ret value => exact ⟨value, rfl, (WP.spec_ok _).mp verified⟩
  | vis effect next => exact False.elim (Iff.mp (@WP.spec_vis α property effect next) verified)
  | div => exact False.elim (Iff.mp (@WP.spec_div α property) verified)

private theorem primary_resource_total (tribe : types.TribeType) :
    primary_resource tribe ⦃ _ => True ⦄ := by
  cases tribe <;> simp only [primary_resource, WP.spec_ok]

private theorem matcher_total (resource : Str) (tag : Option String)
    (fits : ∀ text ∈ tag, (ResourceWiring.stringBytes text).length ≤ Usize.max) :
    (post_settlement.trim_all.closure.Insts.CoreOpsFunctionFnTupleShared4OptionStringBool
      PostSettlementOrder.draw).call resource tag ⦃ _ => True ⦄ := by
  change post_settlement.matches_primary tag resource ⦃ _ => True ⦄
  cases tag with
  | none => exact (WP.spec_ok _).mpr trivial
  | some text =>
    have hfit := fits text (by simp)
    let bytes : Str := Slice.from (ResourceWiring.stringBytes text) hfit
    have view : alloc.string.String.as_str text = ok bytes := by
      simp only [alloc.string.String.as_str, ResourceWiring.asStr, dite_eq_left hfit, bytes]
    change (Aeneas.Std.bind (alloc.string.String.as_str text)
      (fun borrowed => polyfish.Str.Insts.CoreCmpPartialEqStr.eq borrowed resource)) ⦃ _ ⦄
    rw [view, bind_ok bytes]
    exact (WP.spec_ok _).mpr trivial

theorem trim_all_carries (map : Slice GenTile) (capitals : Slice I32) (width : I32)
    (rng : DotNetRandom) (selectedCell : Nat → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hmap : (map.length : Int) = width.val * width.val)
    (hvalid : PolyfishRandom.Valid rng)
    (hcenters : ∀ center ∈ capitals.val, on_board width center ∧
      ∀ pos, selectedCell pos → Int.ofNat pos ∉ squareSites center.val 1 width.val)
    (fits : ∀ current, Reached capitals width (map, rng, 0#usize) current → tagsFit current.1) :
    post_settlement.trim_all PostSettlementOrder.draw map capitals width rng () ⦃ carries map selectedCell ⦄ := by
  let inv (value : TrimState) : Prop :=
    carries map selectedCell (value.2.1, value.1) ∧ Reached capitals width (map, rng, 0#usize) value
  unfold post_settlement.trim_all post_settlement.trim_all_loop
  refine loop.spec_decr_nat (fun (state : TrimState) => capitals.length - state.2.2.val)
    inv _ _ _ ?_ ⟨⟨rfl, hvalid, fun _ _ => rfl⟩, Relation.ReflTransGen.refl⟩
  rintro ⟨current, state, slot⟩ ⟨⟨hlen, hv, hcarry⟩, hreach⟩
  have currentFits := fits (current, state, slot) hreach
  have step : body capitals width (current, state, slot) ⦃ result =>
      match result with
      | .done endState => carries map selectedCell endState
      | .cont nextState => carries map selectedCell (nextState.2.1, nextState.1) ∧ nextState.2.2.val > slot.val ∧
          nextState.2.2.val ≤ capitals.length ⦄ := by
    unfold body post_settlement.trim_all_loop.body
    by_cases next : slot.val < capitals.length
    · have hcondition : slot < capitals.len := by simpa [UScalar.lt_equiv] using next
      simp only [hcondition, ite_true]
      apply WP.spec_bind (Slice.index_usize_spec capitals slot next)
      intro center hit
      have member : center ∈ capitals.val := by rw [hit]; exact List.getElem_mem next
      obtain ⟨position, outside⟩ := hcenters center member
      obtain ⟨nonneg, indexBound⟩ := position
      have uBound : center.val ≤ (UScalar.max .Usize : Int) := by
        have hcap : current.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
        change current.length = map.length at hlen
        omega
      apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize center ⟨nonneg, uBound⟩)
      intro address cast
      have within : address.val < current.length := by
        change current.length = map.length at hlen
        scalar_tac
      apply WP.spec_bind (Slice.index_usize_spec current address within)
      intro tile _
      simp only [lift, bind_ok]
      apply WP.spec_bind (primary_resource_total (core.option.Option.unwrap_or tile.tribe_affinity types.TribeType.Imperius))
      intro resource _
      have fitsMatch (pos : Nat) (_ : (pos : Int) ∈ squareSites center.val 1 width.val) (tile : GenTile)
          (tileAt : current.val[pos]? = some tile) :
          (post_settlement.trim_all.closure.Insts.CoreOpsFunctionFnTupleShared4OptionStringBool
            PostSettlementOrder.draw).call resource tile.above ⦃ yes => yes = true → True ⦄ := by
        have tileMem : tile ∈ current.val := List.mem_of_getElem? tileAt
        exact WP.spec_mono (matcher_total resource tile.above (currentFits tile tileMem)) (fun _ _ _ => trivial)
      apply WP.spec_bind (PrimaryTrim.trim_preserves
        (post_settlement.trim_all.closure.Insts.CoreOpsFunctionFnTupleShared4OptionStringBool PostSettlementOrder.draw)
        PostSettlementOrder.draw current center width resource state PolyfishRandom.Valid (fun _ => True) hw ⟨nonneg, indexBound⟩
        (by simpa only [hlen] using hmap) hv valid_draw fitsMatch)
      rintro ⟨updatedRng, updated⟩ ⟨frame, valid⟩
      have bump := slot_increments slot capitals.len next
      change (ok (ControlFlow.cont (β := BoardState) (updated, updatedRng, slot.wrapping_add 1#usize))) ⦃ _ ⦄
      apply (WP.spec_ok _).mpr
      refine ⟨⟨frame.1.trans hlen, valid, ?_⟩, ?_, ?_⟩
      · intro pos selected
        exact (frame.2 pos (fun h => outside pos selected h.1)).trans (hcarry pos selected)
      · change slot.val < (slot.wrapping_add 1#usize).val
        omega
      · change (slot.wrapping_add 1#usize).val ≤ capitals.length
        omega
    · have stop : ¬ slot < capitals.len := by simpa [UScalar.lt_equiv] using next
      simp only [stop, ite_false, WP.spec_ok]
      exact ⟨hlen, hv, hcarry⟩
  obtain ⟨result, exactResult, post⟩ := succeeds _ _ step
  change body capitals width (current, state, slot) ⦃ _ ⦄
  rw [exactResult, WP.spec_ok]
  cases result with
  | done r => exact post
  | cont updated =>
    refine ⟨⟨post.1, Relation.ReflTransGen.tail hreach exactResult⟩, ?_⟩
    have hnext := post.2.1
    have hbound := post.2.2
    change capitals.length - updated.2.2.val < capitals.length - slot.val
    omega

#print axioms succeeds
#print axioms trim_all_carries

end PostSettlementTrim
