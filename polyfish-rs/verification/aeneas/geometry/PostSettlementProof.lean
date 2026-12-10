import CapturedPostSettlement
import SettlementResourceBridgeProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.dotnet_rng

namespace PostSettlementOrder

abbrev Visit :=
  Slice GenTile → Slice I32 → I32 → I32 → DotNetRandom → Result (Slice GenTile × DotNetRandom)

abbrev Late := Slice GenTile → Slice I32 → Slice Bool → I32 → I32 → types.MapSize → types.MapType →
  I32 → Bool → DotNetRandom → Result (Slice GenTile × DotNetRandom)

abbrev draw := post_settlement.run.closure.Insts.CoreOpsFunctionFnPairDotNetRandomUsizePairDotNetRandomUsize

theorem draw_is_next_index (rng : DotNetRandom) (len : Usize) :
    draw.call () (rng, len) = (do
      let (pick, updated) ← OuterVillage.nextIndex rng len
      ok (updated, pick)) := by
  rfl

theorem exact_order (visit : Visit) (late : Late)
    (map : Slice GenTile) (settlements capitals : Slice I32) (land : Slice Bool)
    (tileCount width : I32) (mapSize : types.MapSize) (mapType : types.MapType)
    (version : I32) (shapeWater : Bool) (rng : DotNetRandom) :
    post_settlement.run visit late map settlements capitals land tileCount width mapSize mapType version shapeWater rng =
      (do
        let (afterVisit, visitRng) ← visit map settlements tileCount width rng
        let (fairnessRng, afterFairness) ← post_settlement.apply_fairness draw afterVisit capitals width visitRng ()
        let (trimRng, afterTrim) ← post_settlement.trim_all draw afterFairness capitals width fairnessRng ()
        let (afterLate, lateRng) ← late afterTrim settlements land tileCount width mapSize mapType version shapeWater trimRng
        ok (lateRng, afterLate)) := by
  rfl

theorem exact_order_concrete_visit (late : Late)
    (map : Slice GenTile) (settlements capitals : Slice I32) (land : Slice Bool)
    (tileCount width : I32) (mapSize : types.MapSize) (mapType : types.MapType)
    (version : I32) (shapeWater : Bool) (rng : DotNetRandom) :
    post_settlement.run settlement_resources.visit_all_concrete late
      map settlements capitals land tileCount width mapSize mapType version shapeWater rng = (do
        let (afterVisit, visitRng) ← settlement_resources.visit_all settlement_resources.visit_center
          map settlements tileCount width rng
        let (fairnessRng, afterFairness) ← post_settlement.apply_fairness draw afterVisit capitals width visitRng ()
        let (trimRng, afterTrim) ← post_settlement.trim_all draw afterFairness capitals width fairnessRng ()
        let (afterLate, lateRng) ← late afterTrim settlements land tileCount width mapSize mapType version shapeWater trimRng
        ok (lateRng, afterLate)) := by
  simp only [exact_order, SettlementResourceBridge.visit_all_exact]

theorem fairness_snapshot_before_writes (map : Slice GenTile) (capitals : Slice I32)
    (width : I32) (rng : DotNetRandom) (multiple : ¬ capitals.len ≤ 1#usize) :
    post_settlement.apply_fairness draw map capitals width rng () = (do
      let scores ← post_settlement.apply_fairness_loop0 map capitals width (alloc.vec.Vec.new (I32 × I32)) 0#usize
      let (_, firstScore) ← scores.index_usize 0#usize
      let maximum ← post_settlement.apply_fairness_loop1 scores 1#usize firstScore
      post_settlement.apply_fairness_loop2 draw map width rng () scores 0#usize maximum) := by
  simp only [post_settlement.apply_fairness, multiple, ite_false, alloc.vec.Vec.index_slice_index]

theorem threshold_does_not_draw (map : Slice GenTile) (rng : DotNetRandom)
    (width center score maximum : I32) (scores : alloc.vec.Vec (I32 × I32)) (slot : Usize)
    (within : slot.val < scores.length) (atSlot : scores.val[slot.val]? = some (center, score))
    (threshold : I32.wrapping_add score 4#i32 = maximum) :
    post_settlement.apply_fairness_loop2.body draw width () scores maximum map rng slot =
      ok (ControlFlow.cont (β := DotNetRandom × Slice GenTile) (map, rng, Usize.wrapping_add slot 1#usize)) := by
  have hslot : slot < scores.len := by simpa [UScalar.lt_equiv] using within
  have hscore : scores.index_usize slot = ok (center, score) := by
    simp [alloc.vec.Vec.index_usize, atSlot]
  simp only [post_settlement.apply_fairness_loop2.body, hslot, ite_true, alloc.vec.Vec.index_slice_index]
  rw [hscore]
  have equalValues : (score.val + 4).bmod 4294967296 = maximum.val := by
    simpa using congrArg (fun x : I32 => x.val) threshold
  simp [lift, equalValues]

#print axioms draw_is_next_index
#print axioms exact_order
#print axioms exact_order_concrete_visit
#print axioms fairness_snapshot_before_writes
#print axioms threshold_does_not_draw

private theorem slot_increments (slot length : Usize) (next : slot.val < length.val) :
    (Usize.wrapping_add slot 1#usize).val = slot.val + 1 := by
  have one : (1#usize).val = 1 := by scalar_tac
  simp only [Usize.wrapping_add_val_eq, one]
  exact Nat.mod_eq_of_lt (by have bound := length.hSize; omega)

theorem snapshot_each_capital (map : Slice GenTile) (capitals : Slice I32) (width : I32)
    (scoreSucceeds : ∀ center ∈ capitals.val, post_settlement.score_capital map center width ⦃ _ => True ⦄) :
    post_settlement.apply_fairness_loop0 map capitals width (alloc.vec.Vec.new _) 0#usize ⦃ scores =>
      scores.val.map Prod.fst = capitals.val ⦄ := by
  let inv (state : alloc.vec.Vec (I32 × I32) × Usize) : Prop :=
    state.1.val.map Prod.fst = capitals.val.take state.2.val ∧ state.2.val ≤ capitals.length
  unfold post_settlement.apply_fairness_loop0
  refine loop.spec_decr_nat (fun (state : alloc.vec.Vec (I32 × I32) × Usize) => capitals.length - state.2.val)
    inv _ _ _ ?_ ?_
  · rintro ⟨scores, slot⟩ ⟨hprefix, bound⟩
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
      apply WP.spec_bind (scoreSucceeds center member)
      intro score _
      have capacity : scores.length < Usize.max := by
        have equal : scores.length = slot.val := by
          simpa [List.length_take, Nat.min_eq_left bound] using congrArg List.length hprefix
        have maximum : capitals.length ≤ Usize.max := by simp
        omega
      apply WP.spec_bind (alloc.vec.Vec.push_spec scores (center, score) capacity)
      intro appended pushed
      simp only [lift, bind_ok, WP.spec_ok]
      have bump := slot_increments slot capitals.len next
      refine ⟨⟨?_, ?_⟩, ?_⟩
      · change appended.val.map Prod.fst = capitals.val.take (Usize.wrapping_add slot 1#usize).val
        rw [bump, pushed, List.map_append, hprefix, List.take_succ_eq_append_getElem next]
        simp [hit]
      · change (Usize.wrapping_add slot 1#usize).val ≤ capitals.length
        omega
      · omega
    · have stop : ¬ slot < capitals.len := by simpa [UScalar.lt_equiv] using next
      simp only [stop, ite_false, WP.spec_ok]
      exact hprefix.trans (List.take_of_length_le (Nat.le_of_not_gt next))
  · simp [inv, alloc.vec.Vec.new]

#print axioms snapshot_each_capital

theorem maximum_of_scores (scores : alloc.vec.Vec (I32 × I32)) (center firstScore : I32)
    (first : scores.val[0]? = some (center, firstScore)) :
    post_settlement.apply_fairness_loop1 scores 1#usize firstScore ⦃ maximum =>
      maximum ∈ scores.val.map Prod.snd ∧ ∀ item ∈ scores.val, item.2 ≤ maximum ⦄ := by
  let inv (state : Usize × I32) : Prop :=
    state.1.val ≤ scores.length ∧ state.2 ∈ scores.val.map Prod.snd ∧
      ∀ item ∈ scores.val.take state.1.val, item.2 ≤ state.2
  have nonempty : 0 < scores.length := by
    by_contra hn
    have empty : scores.val = [] := List.length_eq_zero_iff.mp (Nat.eq_zero_of_not_pos hn)
    simp [empty] at first
  have firstAt : scores.val[0]'nonempty = (center, firstScore) := by simpa [List.getElem?_eq_getElem nonempty] using first
  unfold post_settlement.apply_fairness_loop1
  refine loop.spec_decr_nat (fun (state : Usize × I32) => scores.length - state.1.val) inv _ _ _ ?_ ?_
  · rintro ⟨slot, best⟩ ⟨bound, witnessed, dominates⟩
    change slot.val ≤ scores.length at bound
    change best ∈ scores.val.map Prod.snd at witnessed
    change ∀ item ∈ scores.val.take slot.val, item.2 ≤ best at dominates
    unfold post_settlement.apply_fairness_loop1.body
    by_cases next : slot.val < scores.length
    · have hcondition : slot < scores.len := by simpa [UScalar.lt_equiv] using next
      simp only [hcondition, ite_true, alloc.vec.Vec.index_slice_index]
      apply WP.spec_bind (alloc.vec.Vec.index_usize_spec scores slot next)
      rintro ⟨currentCenter, currentScore⟩ hit
      have currentMember : currentScore ∈ scores.val.map Prod.snd :=
        List.mem_map.mpr ⟨_, List.getElem_mem next, by rw [← hit]⟩
      have update : (if best < currentScore then ok currentScore else ok best) ⦃ r =>
          r ∈ scores.val.map Prod.snd ∧ best ≤ r ∧ currentScore ≤ r ⦄ := by
        by_cases pick : best < currentScore
        · simp only [pick, ite_true, WP.spec_ok]
          exact ⟨currentMember, le_of_lt pick, le_refl _⟩
        · simp only [pick, ite_false, WP.spec_ok]
          exact ⟨witnessed, le_refl _, le_of_not_gt pick⟩
      apply WP.spec_bind update
      intro updated ⟨witness, oldBelow, currentBelow⟩
      simp only [lift, bind_ok, WP.spec_ok]
      have bump := slot_increments slot scores.len next
      refine ⟨⟨by simpa only [bump] using Nat.succ_le_of_lt next, witness, ?_⟩, ?_⟩
      · intro item member
        change item ∈ scores.val.take (Usize.wrapping_add slot 1#usize).val at member
        rw [bump, List.take_succ_eq_append_getElem next, List.mem_append, List.mem_singleton] at member
        obtain member | rfl := member
        · exact le_trans (dominates _ member) oldBelow
        · simpa only [← hit] using currentBelow
      · change scores.length - (Usize.wrapping_add slot 1#usize).val < scores.length - slot.val
        omega
    · have stop : ¬ slot < scores.len := by simpa [UScalar.lt_equiv] using next
      simp only [stop, ite_false, WP.spec_ok]
      exact ⟨witnessed, by simpa [List.take_of_length_le (Nat.le_of_not_gt next)] using dominates⟩
  · change (1#usize).val ≤ scores.length ∧ firstScore ∈ scores.val.map Prod.snd ∧
      ∀ item ∈ scores.val.take (1#usize).val, item.2 ≤ firstScore
    have one : (1#usize).val = 1 := by scalar_tac
    rw [one]
    refine ⟨nonempty, List.mem_map.mpr ⟨_, List.getElem_mem nonempty, by rw [firstAt]⟩, ?_⟩
    rw [List.take_succ_eq_append_getElem nonempty, firstAt]
    simp

#print axioms maximum_of_scores

end PostSettlementOrder
