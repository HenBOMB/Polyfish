import SettlementHandoff

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen.settlement_handoff

namespace DrylandsSettlementHandoff

private def drylands (statuses : alloc.vec.Vec I32) : SettlementHandoff :=
  ⟨.Drylands, false, statuses⟩

theorem new_keeps_statuses (players : Usize) (symmetric : Bool) (statuses : alloc.vec.Vec I32) :
    SettlementHandoff.new .Drylands players symmetric statuses = ok (drylands statuses) := by
  by_cases h : players = 2#usize <;> cases symmetric <;> simp [SettlementHandoff.new, drylands, h]

theorem shape_water_disabled (statuses : alloc.vec.Vec I32) :
    SettlementHandoff.shapes_water (drylands statuses) = ok false := by
  rfl

theorem marks_keep_statuses (statuses : alloc.vec.Vec I32) (index : Usize) (status : I32) :
    SettlementHandoff.mark_before_placement (drylands statuses) index status = ok (drylands statuses) := by
  simp [SettlementHandoff.mark_before_placement, drylands, core.cmp.PartialEq.ne.trait_default,
    core.cmp.PartialEq.ne.default, types.MapType.Insts.CoreCmpPartialEqMapType.eq]

theorem water_cannot_borrow (statuses : alloc.vec.Vec I32) :
    SettlementHandoff.water_statuses (drylands statuses) = ok (none, fun _ => drylands statuses) := by
  rfl

theorem placement_receives_statuses {Place : Type}
    (inst : core.ops.function.FnOnce Place (alloc.vec.Vec I32) (alloc.vec.Vec I32))
    (place : Place) (statuses : alloc.vec.Vec I32) :
    SettlementHandoff.place_post_terrain inst (drylands statuses) place = inst.call_once place statuses := by
  simp [SettlementHandoff.place_post_terrain, drylands]

theorem handoff_after_marks {Place : Type}
    (inst : core.ops.function.FnOnce Place (alloc.vec.Vec I32) (alloc.vec.Vec I32))
    (place : Place) (players : Usize) (symmetric : Bool) (statuses : alloc.vec.Vec I32)
    (marks : List (Usize × I32)) :
    (do
      let handoff ← SettlementHandoff.new .Drylands players symmetric statuses
      let handoff ← marks.foldlM (fun current mark =>
        SettlementHandoff.mark_before_placement current mark.1 mark.2) handoff
      SettlementHandoff.place_post_terrain inst handoff place) = inst.call_once place statuses := by
  rw [new_keeps_statuses]
  have preserved : marks.foldlM (m := Result) (fun current mark =>
      SettlementHandoff.mark_before_placement current mark.1 mark.2) (drylands statuses) =
      ok (drylands statuses) := by
    induction marks with
    | nil => rfl
    | cons mark rest ih => simpa [List.foldlM, marks_keep_statuses, bind_ok] using ih
  simp only [bind_ok, preserved, placement_receives_statuses]

#print axioms new_keeps_statuses
#print axioms shape_water_disabled
#print axioms marks_keep_statuses
#print axioms water_cannot_borrow
#print axioms placement_receives_statuses
#print axioms handoff_after_marks

end DrylandsSettlementHandoff
