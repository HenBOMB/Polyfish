import CapturedPostSettlement
import GeometryUniversal
import VillagePruningProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen PolyfishGeometry PolyfishVillagePruning

namespace PostSettlementScores

def tagsFit (map : Slice GenTile) : Prop :=
  ∀ tile ∈ map.val, ∀ tag ∈ tile.above, (ResourceWiring.stringBytes tag).length ≤ Usize.max

private theorem tag_score_bounds (text : Str) :
    post_settlement.tag_score text ⦃ score => 0 ≤ score.val ∧ score.val ≤ 3 ⦄ := by
  unfold post_settlement.tag_score polyfish.Str.Insts.CoreCmpPartialEqStr.eq
  simp only [bind_ok, decide_eq_true_eq]
  repeat' split
  all_goals
    simp only [WP.spec_ok]
    scalar_tac

private theorem terrain_eq_total (terrain : types.TerrainType) :
    types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq terrain types.TerrainType.Forest ⦃ _ => True ⦄ := by
  cases terrain <;> simp [types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq, WP.spec_ok]

private theorem add_small (acc increment : I32) (accLow : 0 ≤ acc.val) (accHigh : acc.val ≤ 100)
    (deltaLow : 0 ≤ increment.val) (deltaHigh : increment.val ≤ 4) :
    (acc.wrapping_add increment).val = acc.val + increment.val := by
  simp only [I32.wrapping_add_val_eq]
  apply Int.bmod_eq_of_le
  all_goals omega

private theorem slot_increments (slot length : Usize) (next : slot.val < length.val) :
    (Usize.wrapping_add slot 1#usize).val = slot.val + 1 := by
  have one : (1#usize).val = 1 := by scalar_tac
  simp only [Usize.wrapping_add_val_eq, one]
  exact Nat.mod_eq_of_lt (by have bound := length.hSize; omega)

private theorem score_tag_step (tile : GenTile) (acc : I32) (accLow : 0 ≤ acc.val) (accHigh : acc.val ≤ 100)
    (fits : ∀ tag ∈ tile.above, (ResourceWiring.stringBytes tag).length ≤ Usize.max) :
    (match tile.above with
      | none => ok acc
      | some tag => do
        let text ← alloc.string.String.as_str tag
        let delta ← post_settlement.tag_score text
        ok (acc.wrapping_add delta)) ⦃ score => acc.val ≤ score.val ∧ score.val ≤ acc.val + 3 ⦄ := by
  cases ht : tile.above with
  | none => simp only [WP.spec_ok]; omega
  | some tag =>
    have fits := fits tag (by simp [ht])
    let bytes : Str := Slice.from (ResourceWiring.stringBytes tag) fits
    have view : alloc.string.String.as_str tag = ok bytes := by
      unfold alloc.string.String.as_str ResourceWiring.asStr
      simp only [dite_eq_left fits, bytes]
    change (Aeneas.Std.bind (alloc.string.String.as_str tag) (fun text =>
      Aeneas.Std.bind (post_settlement.tag_score text) (fun delta => ok (acc.wrapping_add delta)))) ⦃ _ ⦄
    rw [view, bind_ok bytes]
    apply WP.spec_bind (tag_score_bounds bytes)
    intro delta ⟨low, high⟩
    simp only [WP.spec_ok]
    rw [add_small acc delta accLow accHigh low (by omega)]
    omega

theorem score_capital_bounds (map : Slice GenTile) (center width : I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hcenter : on_board width center)
    (hmap : (map.length : Int) = width.val * width.val) (fits : tagsFit map) :
    post_settlement.score_capital map center width ⦃ score => 0 ≤ score.val ∧ score.val ≤ 100 ⦄ := by
  unfold post_settlement.score_capital
  apply WP.spec_bind (square_indices_correct center 2#i32 width hw (by decide) hcenter)
  intro sites square
  have radius : (2#i32).val = 2 := by scalar_tac
  rw [radius] at square
  have count : sites.length ≤ 25 := by
    simpa [← square] using length_square_le center.val 2 width.val
  let inv (state : Usize × I32) : Prop :=
    state.1.val ≤ sites.length ∧ 0 ≤ state.2.val ∧ state.2.val ≤ 4 * (state.1.val : Int)
  unfold post_settlement.score_capital_loop
  refine loop.spec_decr_nat (fun (state : Usize × I32) => sites.length - state.1.val) inv _ _ _ ?_ ?_
  · rintro ⟨slot, acc⟩ ⟨hslot, low, high⟩
    unfold post_settlement.score_capital_loop.body
    change 0 ≤ acc.val at low
    change acc.val ≤ 4 * (slot.val : Int) at high
    have accHigh : acc.val ≤ 100 := by change slot.val ≤ sites.length at hslot; omega
    by_cases next : slot.val < sites.length
    · have hcondition : slot < sites.len := by simpa [UScalar.lt_equiv] using next
      simp only [hcondition, ite_true, alloc.vec.Vec.index_slice_index]
      apply WP.spec_bind (alloc.vec.Vec.index_usize_spec sites slot next)
      intro index hit
      have member : index ∈ sites.val := by rw [hit]; exact List.getElem_mem next
      have present : index.val ∈ squareSites center.val 2 width.val :=
        square ▸ List.mem_map_of_mem member
      obtain ⟨nonneg, indexBound⟩ := squareSites_index_in_bounds center.val 2 width.val index.val hw.1 (by decide) present
      have uBound : index.val ≤ (UScalar.max .Usize : Int) := by
        have hcap : map.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
        omega
      apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize index ⟨nonneg, uBound⟩)
      intro address cast
      have within : address.val < map.length := by scalar_tac
      apply WP.spec_bind (Slice.index_usize_spec map address within)
      intro tile htile
      have tileMem : tile ∈ map.val := by rw [htile]; exact List.getElem_mem within
      apply WP.spec_bind (score_tag_step tile acc low accHigh (fits tile tileMem))
      intro intermediate ⟨lower, upper⟩
      apply WP.spec_bind (terrain_eq_total tile.terrain_type)
      intro forest _
      have hfinish : (if forest then ok (intermediate.wrapping_add 1#i32) else ok intermediate) ⦃ updated =>
          0 ≤ updated.val ∧ updated.val ≤ 4 * (slot.val + 1 : Int) ⦄ := by
        cases forest <;> simp only [Bool.false_eq_true, ite_false, ite_true, WP.spec_ok]
        · omega
        · have interHigh : intermediate.val ≤ 100 := by omega
          rw [add_small intermediate 1#i32 (by omega) interHigh (by scalar_tac) (by scalar_tac)]
          scalar_tac
      apply WP.spec_bind hfinish
      intro updated ⟨updatedLow, updatedHigh⟩
      simp only [lift, bind_ok, WP.spec_ok]
      have bump := slot_increments slot sites.len next
      refine ⟨⟨?_, updatedLow, ?_⟩, ?_⟩
      · change (slot.wrapping_add 1#usize).val ≤ sites.length
        omega
      · change updated.val ≤ 4 * ((slot.wrapping_add 1#usize).val : Int)
        omega
      · change sites.length - (slot.wrapping_add 1#usize).val < sites.length - slot.val
        omega
    · have stop : ¬ slot < sites.len := by simpa [UScalar.lt_equiv] using next
      simp only [stop, ite_false, WP.spec_ok]
      exact ⟨low, accHigh⟩
  · simp [inv]

#print axioms score_capital_bounds

theorem snapshot_scores_bounded (map : Slice GenTile) (capitals : Slice I32) (width : I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hmap : (map.length : Int) = width.val * width.val)
    (centers : ∀ center ∈ capitals.val, on_board width center) (fits : tagsFit map) :
    post_settlement.apply_fairness_loop0 map capitals width (alloc.vec.Vec.new _) 0#usize ⦃ scores =>
      scores.val.map Prod.fst = capitals.val ∧ ∀ entry ∈ scores.val, 0 ≤ entry.2.val ∧ entry.2.val ≤ 100 ⦄ := by
  let inv (state : alloc.vec.Vec (I32 × I32) × Usize) : Prop :=
    state.1.val.map Prod.fst = capitals.val.take state.2.val ∧ state.2.val ≤ capitals.length ∧
      ∀ entry ∈ state.1.val, 0 ≤ entry.2.val ∧ entry.2.val ≤ 100
  unfold post_settlement.apply_fairness_loop0
  refine loop.spec_decr_nat (fun (state : alloc.vec.Vec (I32 × I32) × Usize) => capitals.length - state.2.val)
    inv _ _ _ ?_ ?_
  · rintro ⟨scores, slot⟩ ⟨hprefix, bound, hvalues⟩
    change scores.val.map Prod.fst = capitals.val.take slot.val at hprefix
    change slot.val ≤ capitals.length at bound
    unfold post_settlement.apply_fairness_loop0.body
    by_cases next : slot.val < capitals.length
    · have hcondition : slot < capitals.len := by simpa [UScalar.lt_equiv] using next
      simp only [hcondition, ite_true]
      change (do
        let center ← capitals.index_usize slot
        let score ← post_settlement.score_capital map center width
        let updated ← alloc.vec.Vec.push scores (center, score)
        let nextSlot ← lift (Usize.wrapping_add slot 1#usize)
        ok (ControlFlow.cont (β := alloc.vec.Vec (I32 × I32)) (updated, nextSlot))) ⦃ _ ⦄
      apply WP.spec_bind (Slice.index_usize_spec capitals slot next)
      intro center hit
      have member : center ∈ capitals.val := by rw [hit]; exact List.getElem_mem _
      apply WP.spec_bind (score_capital_bounds map center width hw (centers center member) hmap fits)
      intro score scoreBound
      have capacity : scores.length < Usize.max := by
        have equal : scores.length = slot.val := by
          simpa [List.length_take, Nat.min_eq_left bound] using congrArg List.length hprefix
        have maximum : capitals.length ≤ Usize.max := by simp
        omega
      apply WP.spec_bind (alloc.vec.Vec.push_spec scores (center, score) capacity)
      intro appended pushed
      simp only [lift, bind_ok, WP.spec_ok]
      have bump := slot_increments slot capitals.len next
      refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
      · change appended.val.map Prod.fst = capitals.val.take (Usize.wrapping_add slot 1#usize).val
        rw [bump, pushed, List.map_append, hprefix, List.take_succ_eq_append_getElem next]
        simp [hit]
      · change (Usize.wrapping_add slot 1#usize).val ≤ capitals.length
        omega
      · intro entry entryMember
        change entry ∈ appended.val at entryMember
        rw [pushed, List.mem_append, List.mem_singleton] at entryMember
        obtain prior | rfl := entryMember
        · exact hvalues entry prior
        · exact scoreBound
      · omega
    · have stop : ¬ slot < capitals.len := by simpa [UScalar.lt_equiv] using next
      simp only [stop, ite_false, WP.spec_ok]
      exact ⟨hprefix.trans (List.take_of_length_le (Nat.le_of_not_gt next)), hvalues⟩
  · simp [inv, alloc.vec.Vec.new]

#print axioms snapshot_scores_bounded

end PostSettlementScores
