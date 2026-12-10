import PostSettlementProof
import CapitalFairnessRng
import PrimaryTrimSquare

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.dotnet_rng PolyfishGeometry PolyfishRandom PolyfishVillagePruning

namespace PostSettlementFrames

abbrev BoardState := DotNetRandom × Slice GenTile

def carries (before : Slice GenTile) (selectedCell : Nat → Prop) (result : BoardState) : Prop :=
  result.2.length = before.length ∧ Valid result.1 ∧
    ∀ pos, selectedCell pos → result.2.val[pos]? = before.val[pos]?

theorem slot_increments (slot length : Usize) (next : slot.val < length.val) :
    (Usize.wrapping_add slot 1#usize).val = slot.val + 1 := by
  have one : (1#usize).val = 1 := by scalar_tac
  simp only [Usize.wrapping_add_val_eq, one]
  exact Nat.mod_eq_of_lt (by have bound := length.hSize; omega)

private theorem on_board_index (map : Slice GenTile) (center width : I32)
    (hmap : (map.length : Int) = width.val * width.val)
    (hcenter : on_board width center) :
    (IScalar.hcast .Usize center).val < map.length := by
  obtain ⟨nonneg, within⟩ := hcenter
  have max : center.val ≤ (UScalar.max .Usize : Int) := by
    have hlen : map.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
    omega
  have cast := IScalar.hcast_inBounds_spec .Usize center ⟨nonneg, max⟩
  simp only [lift, WP.spec_ok] at cast
  omega

theorem valid_draw (rng : DotNetRandom) (len : Usize)
    (valid : Valid rng) (positive : 0 < len.val) (bound : len.val ≤ 900) :
    PostSettlementOrder.draw.call () (rng, len) ⦃ result => result.2.val < len.val ∧ Valid result.1 ⦄ := by
  rw [PostSettlementOrder.draw_is_next_index]
  apply WP.spec_bind (OuterVillage.nextIndex_valid rng len valid positive bound)
  intro result hresult
  exact (WP.spec_ok _).mpr hresult

private theorem fallback_tag_total (tribe : types.TribeType) :
    post_settlement.fairness_fallback tribe ⦃ result =>
      (post_settlement.apply_fairness.closure.Insts.CoreOpsFunctionFnTupleString
        PostSettlementOrder.draw).call result.1 () ⦃ _ => True ⦄ ⦄ := by
  cases tribe <;> simp only [post_settlement.fairness_fallback, WP.spec_ok]
  all_goals
    change (ResourceWiring.fromStr _) ⦃ _ => True ⦄
    unfold ResourceWiring.fromStr
    first
    | have h : ResourceWiring.decodeBytes (toStr "fruit").val = some "fruit" := by decide +kernel
      rw [h]; simp only [WP.spec_ok]
    | have h : ResourceWiring.decodeBytes (toStr "fish").val = some "fish" := by decide +kernel
      rw [h]; simp only [WP.spec_ok]
    | have h : ResourceWiring.decodeBytes (toStr "game").val = some "game" := by decide +kernel
      rw [h]; simp only [WP.spec_ok]
    | have h : ResourceWiring.decodeBytes (toStr "crop").val = some "crop" := by decide +kernel
      rw [h]; simp only [WP.spec_ok]
    | have h : ResourceWiring.decodeBytes (toStr "spores").val = some "spores" := by decide +kernel
      rw [h]; simp only [WP.spec_ok]

theorem fairness_loop_carries (map : Slice GenTile) (width : I32) (rng : DotNetRandom)
    (scores : alloc.vec.Vec (I32 × I32)) (slot : Usize) (maximum : I32) (selectedCell : Nat → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hmap : (map.length : Int) = width.val * width.val)
    (hvalid : Valid rng) (hmax : maximum.val < I32.max)
    (hcenters : ∀ entry ∈ scores.val, on_board width entry.1 ∧ entry.2.val ≤ I32.max - 4 ∧
      ∀ pos, selectedCell pos → Int.ofNat pos ∉ squareSites entry.1.val 2 width.val) :
    post_settlement.apply_fairness_loop2 PostSettlementOrder.draw map width rng () scores slot maximum
      ⦃ carries map selectedCell ⦄ := by
  let inv (state : Slice GenTile × DotNetRandom × Usize) : Prop := carries map selectedCell (state.2.1, state.1)
  unfold post_settlement.apply_fairness_loop2
  refine loop.spec_decr_nat (fun (state : Slice GenTile × DotNetRandom × Usize) => scores.length - state.2.2.val)
    inv _ _ _ ?_ ⟨rfl, hvalid, fun _ _ => rfl⟩
  rintro ⟨current, state, nextSlot⟩ ⟨hlen, hv, hcarry⟩
  unfold post_settlement.apply_fairness_loop2.body
  by_cases next : nextSlot.val < scores.length
  · have within : nextSlot < scores.len := by simpa [UScalar.lt_equiv] using next
    simp only [within, ite_true, lift, alloc.vec.Vec.index_slice_index]
    apply WP.spec_bind (alloc.vec.Vec.index_usize_spec scores nextSlot next)
    rintro ⟨center, score⟩ hit
    have member : (center, score) ∈ scores.val := by rw [hit]; exact List.getElem_mem _
    obtain ⟨hcenter, hscore, outside⟩ := hcenters (center, score) member
    simp only [bind_ok]
    let update : Result (Slice GenTile × DotNetRandom) :=
      if I32.wrapping_add score 4#i32 < maximum then
        Aeneas.Std.bind (current.index_usize (IScalar.hcast .Usize center)) (fun tile =>
          Aeneas.Std.bind (post_settlement.fairness_fallback
            (core.option.Option.unwrap_or tile.tribe_affinity types.TribeType.Imperius)) (fun (tag, terrain) =>
              Aeneas.Std.bind (fairness.inject PostSettlementOrder.draw
                (post_settlement.apply_fairness.closure.Insts.CoreOpsFunctionFnTupleString PostSettlementOrder.draw)
                current center width score maximum terrain state () tag) (fun (rng, board) => ok (board, rng))))
      else ok (current, state)
    change (Aeneas.Std.bind update (fun (updated, nextRng) =>
      ok (ControlFlow.cont (β := BoardState) (updated, nextRng, Usize.wrapping_add nextSlot 1#usize)))) ⦃ _ ⦄
    have updatedFrame : update ⦃ output => carries map selectedCell (output.2, output.1) ⦄ := by
      unfold update
      split
      · apply WP.spec_bind (Slice.index_usize_spec current (IScalar.hcast .Usize center)
          (on_board_index current center width (by simpa only [hlen] using hmap) hcenter))
        intro tile _
        apply WP.spec_bind (fallback_tag_total (core.option.Option.unwrap_or tile.tribe_affinity types.TribeType.Imperius))
        rintro ⟨tag, terrain⟩ tagOk
        apply WP.spec_bind (CapitalFairness.inject_preserves_outside PostSettlementOrder.draw
          (post_settlement.apply_fairness.closure.Insts.CoreOpsFunctionFnTupleString PostSettlementOrder.draw)
          current center width score maximum terrain state tag Valid hw hcenter
          (by simpa only [hlen] using hmap) hscore hmax hv valid_draw tagOk)
        rintro ⟨updatedRng, updated⟩ ⟨frame, valid⟩
        apply (WP.spec_ok _).mpr
        refine ⟨frame.1.trans hlen, valid, ?_⟩
        intro pos selected
        exact (frame.2 pos (outside pos selected)).trans (hcarry pos selected)
      · exact (WP.spec_ok _).mpr ⟨hlen, hv, hcarry⟩
    apply WP.spec_bind updatedFrame
    rintro ⟨board, nextRng⟩ hframe
    apply (WP.spec_ok _).mpr
    refine ⟨hframe, ?_⟩
    have bump := slot_increments nextSlot scores.len next
    change scores.length - (Usize.wrapping_add nextSlot 1#usize).val < scores.length - nextSlot.val
    omega
  · have stop : ¬ nextSlot < scores.len := by simpa [UScalar.lt_equiv] using next
    simpa only [stop, ite_false, WP.spec_ok] using (show carries map selectedCell (state, current) from ⟨hlen, hv, hcarry⟩)

#print axioms slot_increments
#print axioms valid_draw
#print axioms fairness_loop_carries

end PostSettlementFrames
