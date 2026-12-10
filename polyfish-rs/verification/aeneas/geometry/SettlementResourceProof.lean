import ResourceVisitProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen

namespace SettlementResource

theorem visit_settlement_exact {Choose : Type}
    (chooseInst : core.ops.function.FnMut Choose (Bool × types.TerrainType) (Option String))
    (map : Slice GenTile) (center width : I32) (choose : Choose) :
    resources.visit_settlement chooseInst map center width choose = (do
      let (afterInner, next) ← resources.visit_unoccupied chooseInst map center 1#i32 width choose
      resources.visit_unoccupied chooseInst afterInner center 2#i32 width next) := by
  unfold resources.visit_settlement
  rfl

theorem visit_settlement_preserves {Choose : Type}
    (chooseInst : core.ops.function.FnMut Choose (Bool × types.TerrainType) (Option String))
    (map : Slice GenTile) (center width : I32) (choose : Choose) (valid : Choose → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30)
    (hc : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hvalid : valid choose)
    (hchoose : ∀ state inner terrain, valid state →
      chooseInst.call_mut state (inner, terrain) ⦃ r => valid r.2 ⦄) :
    resources.visit_settlement chooseInst map center width choose ⦃ result =>
      result.1.length = map.length ∧ valid result.2 ∧
        ∀ pos, result.1.val[pos]?.map ResourceVisit.withoutTag = map.val[pos]?.map ResourceVisit.withoutTag ∧
          (ResourceVisit.occupiedAt map pos → result.1.val[pos]? = map.val[pos]?) ⦄ := by
  rw [visit_settlement_exact]
  apply WP.spec_bind (ResourceVisit.visit_preserves_frame chooseInst map center 1#i32 width choose valid
    hw (by decide) hc hmap hvalid (fun st ter hv => hchoose st _ ter hv))
  rintro ⟨afterInner, next⟩ ⟨hinner, hnext⟩
  change valid next at hnext
  have hlen : afterInner.length = map.length := hinner.1
  apply WP.spec_mono (ResourceVisit.visit_preserves_frame chooseInst afterInner center 2#i32 width next valid
    hw (by decide) hc (by simpa only [hlen] using hmap) hnext (fun st ter hv => hchoose st _ ter hv))
  rintro ⟨afterOuter, done⟩ ⟨houter, hdone⟩
  refine ⟨houter.1.trans hlen, hdone, ?_⟩
  intro pos
  refine ⟨(houter.2 pos).1.trans (hinner.2 pos).1, ?_⟩
  intro occupied
  have hinnerEq := (hinner.2 pos).2 (Or.inr occupied)
  have hinnerOccupied : ResourceVisit.occupiedAt afterInner pos := by
    obtain ⟨tile, htile, htag⟩ := occupied
    exact ⟨tile, hinnerEq.trans htile, htag⟩
  exact ((houter.2 pos).2 (Or.inr hinnerOccupied)).trans hinnerEq

#print axioms visit_settlement_exact
#print axioms visit_settlement_preserves

end SettlementResource
