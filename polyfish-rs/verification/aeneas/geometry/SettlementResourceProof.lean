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

theorem visit_settlement_preserves_and_tags {Choose : Type}
    (chooseInst : core.ops.function.FnMut Choose (Bool × types.TerrainType) (Option String))
    (map : Slice GenTile) (center width : I32) (choose : Choose) (valid : Choose → Prop)
    (allowed : String → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30)
    (hc : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hvalid : valid choose)
    (hchoose : ∀ state inner terrain, valid state →
      chooseInst.call_mut state (inner, terrain) ⦃ r => valid r.2 ∧ ∀ value, r.1 = some value → allowed value ⦄) :
    resources.visit_settlement chooseInst map center width choose ⦃ result =>
      result.1.length = map.length ∧ valid result.2 ∧
        ResourceVisit.tagsFrom map result.1 allowed ∧
        (∀ pos, result.1.val[pos]?.map ResourceVisit.withoutTag = map.val[pos]?.map ResourceVisit.withoutTag ∧
          (ResourceVisit.occupiedAt map pos → result.1.val[pos]? = map.val[pos]?)) ⦄ := by
  rw [visit_settlement_exact]
  apply WP.spec_bind (ResourceVisit.visit_preserves_frame_and_tags chooseInst map center 1#i32 width choose valid allowed
    hw (by decide) hc hmap hvalid (fun st ter hv => hchoose st _ ter hv))
  rintro ⟨afterInner, next⟩ ⟨hinner, hnext, hinnerTags⟩
  change valid next at hnext
  have hlen : afterInner.length = map.length := hinner.1
  apply WP.spec_mono (ResourceVisit.visit_preserves_frame_and_tags chooseInst afterInner center 2#i32 width next valid allowed
    hw (by decide) hc (by simpa only [hlen] using hmap) hnext (fun st ter hv => hchoose st _ ter hv))
  rintro ⟨afterOuter, done⟩ ⟨houter, hdone, houterTags⟩
  refine ⟨houter.1.trans hlen, hdone, ResourceVisit.tagsFrom_trans hinnerTags houterTags, ?_⟩
  intro pos
  refine ⟨(houter.2 pos).1.trans (hinner.2 pos).1, ?_⟩
  intro occupied
  have hinnerEq := (hinner.2 pos).2 (Or.inr occupied)
  have hinnerOccupied : ResourceVisit.occupiedAt afterInner pos := by
    obtain ⟨tile, htile, htag⟩ := occupied
    exact ⟨tile, hinnerEq.trans htile, htag⟩
  exact ((houter.2 pos).2 (Or.inr hinnerOccupied)).trans hinnerEq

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
  apply WP.spec_mono (visit_settlement_preserves_and_tags chooseInst map center width choose valid (fun _ => True)
    hw hc hmap hvalid (fun state inner terrain h => WP.spec_mono (hchoose state inner terrain h) (fun _ h => ⟨h, by simp⟩)))
  intro _ h
  exact ⟨h.1, h.2.1, h.2.2.2⟩

#print axioms visit_settlement_exact
#print axioms visit_settlement_preserves_and_tags
#print axioms visit_settlement_preserves

end SettlementResource
