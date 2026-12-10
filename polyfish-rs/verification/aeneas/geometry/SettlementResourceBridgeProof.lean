import CapturedSettlementResourceBridge

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.dotnet_rng polyfish.mapgen PolyfishRandom
open SettlementResourceLoop

set_option backward.do.legacy true

namespace SettlementResourceBridge

private abbrev centerRoll :=
  settlement_resources.CenterResources.Insts.PolyfishMapgenResourcesResourceRoll

private abbrev FlatResult := Slice GenTile × DotNetRandom × Usize

private def choiceContext (choice : ChoiceState) : settlement_resources.CenterResources :=
  ⟨choice.tribe, choice.primary⟩

private def choiceResult (choice : ChoiceState) (flat : FlatResult) : Slice GenTile × ChoiceState :=
  (flat.1, {choice with rng := flat.2.1, count := flat.2.2})

private theorem radiusLoop_exact (sites : alloc.vec.Vec I32) (inner : Bool) (slot : Usize)
    (map : Slice GenTile) (choice : ChoiceState) :
    resources.visit_unoccupied_loop chooseInst map choice sites inner slot = (do
      let out ← resources.visit_unoccupied_with_roll_loop centerRoll map (choiceContext choice)
        choice.rng choice.count sites inner slot
      ok (choiceResult choice out)) := by
  generalize hdecr : sites.length - slot.val = remaining
  induction remaining using Nat.strong_induction_on generalizing slot map choice with
  | ind remaining ih =>
    unfold resources.visit_unoccupied_loop resources.visit_unoccupied_with_roll_loop
    rw [loop.eq_def, loop.eq_def]
    conv => lhs; arg 1; simp only [resources.visit_unoccupied_loop.body]
    conv => rhs; arg 1; arg 1; simp only [resources.visit_unoccupied_with_roll_loop.body]
    simp only [Aeneas.Std.bind_assoc]
    by_cases more : slot < sites.len
    · simp only [more, ite_true, Aeneas.Std.bind_assoc, lift, bind_ok]
      apply congrArg (Aeneas.Std.bind (alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice I32) sites slot))
      funext rawIndex
      apply congrArg (Aeneas.Std.bind (map.index_mut_usize (IScalar.hcast .Usize rawIndex)))
      funext ⟨tile, putBack⟩
      let next := slot.wrapping_add 1#usize
      have hslot : slot.val < sites.length := by simpa [UScalar.lt_equiv] using more
      have hnext : next.val = slot.val + 1 := by
        have hbound := sites.len.hSize
        dsimp only [next]
        rw [Usize.wrapping_add_val_eq]
        exact Nat.mod_eq_of_lt (by scalar_tac)
      have reached : sites.length - next.val < remaining := by rw [hnext, ← hdecr]; omega
      have tail (tag : Option String) (rng : DotNetRandom) (count : Usize) :
          resources.visit_unoccupied_loop chooseInst (putBack {tile with above := tag})
            {choice with rng, count} sites inner next = (do
            let out ← resources.visit_unoccupied_with_roll_loop centerRoll (putBack {tile with above := tag})
              (choiceContext choice) rng count sites inner next
            ok (choiceResult choice out)) := by
        have follow := ih _ reached next (putBack {tile with above := tag}) {choice with rng, count} rfl
        exact follow
      let existing := core.option.Option.is_none tile.above
      let oldChoice : Result (ChoiceState × Option String) := if existing then do
        let (tag, updated) ← chooseInst.call_mut choice (inner, tile.terrain_type)
        let write ← match tag with
          | none => ok tile.above
          | some _ => ok tag
        ok (updated, write)
      else ok (choice, tile.above)
      let newChoice : Result (DotNetRandom × Usize × Option String) := if existing then do
        let (tag, rng, count) ← centerRoll.roll (choiceContext choice) choice.rng choice.count inner tile.terrain_type
        let write ← match tag with
          | none => ok tile.above
          | some _ => ok tag
        ok (rng, count, write)
      else ok (choice.rng, choice.count, tile.above)
      conv =>
        lhs
        arg 1
        change (do
          let (updated, tag) ← oldChoice
          ok (cont (putBack {tile with above := tag}, updated, next)))
      conv =>
        rhs
        arg 1
        change (do
          let (rng, count, tag) ← newChoice
          ok (cont (putBack {tile with above := tag}, rng, count, next)))
      by_cases vacant : core.option.Option.is_none tile.above = true
      · simp only [oldChoice, newChoice, existing, vacant, ite_true, chooseInst, chooseStep, choiceContext,
          settlement_resources.CenterResources.Insts.PolyfishMapgenResourcesResourceRoll.roll,
          Aeneas.Std.bind_assoc]
        apply congrArg (Aeneas.Std.bind (resource_chooser.choose choice.rng choice.count choice.tribe choice.primary
          inner tile.terrain_type))
        funext ⟨tag, rng, count⟩
        cases tag with
        | none => simpa [bind_ok, Aeneas.Std.bind_assoc, resources.visit_unoccupied_loop,
            resources.visit_unoccupied_with_roll_loop, chooseInst, chooseStep, choiceContext] using tail tile.above rng count
        | some tag => simpa [bind_ok, Aeneas.Std.bind_assoc, resources.visit_unoccupied_loop,
            resources.visit_unoccupied_with_roll_loop, chooseInst, chooseStep, choiceContext] using tail (some tag) rng count
      · simp only [oldChoice, newChoice, existing, vacant, Bool.false_eq_true, ite_false, bind_ok]
        have same : {choice with rng := choice.rng, count := choice.count} = choice := by cases choice; rfl
        simpa [same, bind_ok, Aeneas.Std.bind_assoc, resources.visit_unoccupied_loop,
          resources.visit_unoccupied_with_roll_loop] using tail tile.above choice.rng choice.count
    · simp only [more, ite_false, bind_ok]
      cases choice
      rfl

private theorem radius_exact (map : Slice GenTile) (center radius width : I32) (choice : ChoiceState) :
    resources.visit_unoccupied chooseInst map center radius width choice = (do
      let out ← resources.visit_unoccupied_with_roll centerRoll map center radius width (choiceContext choice)
        choice.rng choice.count
      ok (choiceResult choice out)) := by
  simp only [resources.visit_unoccupied, resources.visit_unoccupied_with_roll, Aeneas.Std.bind_assoc, radiusLoop_exact]

theorem visit_settlement_exact (map : Slice GenTile) (center width : I32) (choice : ChoiceState) :
    resources.visit_settlement chooseInst map center width choice = (do
      let out ← resources.visit_settlement_with_roll centerRoll map center width (choiceContext choice)
        choice.rng choice.count
      ok (choiceResult choice out)) := by
  simp only [resources.visit_settlement, resources.visit_settlement_with_roll, radius_exact, Aeneas.Std.bind_assoc]
  apply congrArg (Aeneas.Std.bind (resources.visit_unoccupied_with_roll centerRoll map center 1#i32 width
    (choiceContext choice) choice.rng choice.count))
  funext ⟨after, rng, count⟩
  simp [bind_ok, choiceContext, choiceResult]

theorem visit_center_exact (map : Slice GenTile) (center width : I32) (rng : DotNetRandom) :
    settlement_resources.visit_center map center width rng = modeledVisitCenter map center width rng := by
  simp only [settlement_resources.visit_center, modeledVisitCenter, visit_settlement_exact, Aeneas.Std.bind_assoc]
  apply congrArg (Aeneas.Std.bind (settlement_resources.prepare_center map center width))
  funext ⟨tribe, primary, count⟩
  simp [bind_ok, choiceContext, choiceResult]
  apply congrArg (Aeneas.Std.bind (resources.visit_settlement_with_roll centerRoll map center width
    ⟨tribe, primary⟩ rng count))
  funext ⟨board, updated, remaining⟩
  rfl

theorem visit_all_exact (map : Slice GenTile) (settlements : Slice I32) (tileCount width : I32) (rng : DotNetRandom) :
    settlement_resources.visit_all_concrete map settlements tileCount width rng =
      settlement_resources.visit_all settlement_resources.visit_center map settlements tileCount width rng := by
  rfl

theorem visit_all_carry (map : Slice GenTile) (settlements : Slice I32)
    (tileCount width : I32) (rng : DotNetRandom) (valid : Valid rng)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hsettlements : (settlements.length : Int) = tileCount.val) (hmap : (map.length : Int) = tileCount.val)
    (htags : representableTags map) :
    settlement_resources.visit_all_concrete map settlements tileCount width rng ⦃ output =>
      output.1.length = map.length ∧ Valid output.2 ∧ ResourceVisit.tagsFrom map output.1 allowedTag ∧
        unchangedFields map output.1 ∧ ∃ centers : List I32,
          centers.map IScalar.val = SettlementCenters.positiveCenters settlements ∧
            orderedVisits settlement_resources.visit_center width centers (map, rng) = ok output ⦄ := by
  rw [visit_all_exact]
  exact visit_all_modeled_carry settlement_resources.visit_center map settlements tileCount width rng
    valid hw htiles hsettlements hmap htags (fun board center state _ _ _ _ _ => visit_center_exact board center width state)

#print axioms visit_settlement_exact
#print axioms visit_center_exact
#print axioms visit_all_exact
#print axioms visit_all_carry

end SettlementResourceBridge
