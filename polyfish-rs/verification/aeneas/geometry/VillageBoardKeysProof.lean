import BoardVillagePlacementProof
import SettlementResourceProof
import LighthouseWritesProof
import StarfishProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen PolyfishVillagePruning VillageWrites VillageEligibility

namespace VillageBoardKeys

def storedKeys (tiles : Slice GenTile) : List Int :=
  tiles.val.map (fun tile => tile.idx.val)

theorem recorded_keys (before after : Slice GenTile) (change : GenTile → GenTile)
    (cells : List I32) (key : ∀ tile, (change tile).idx.val = tile.idx.val)
    (write : recorded before change cells after) :
    storedKeys after = storedKeys before := by
  apply List.ext_getElem?
  intro pos
  simp only [storedKeys, List.getElem?_map, write.2 pos]
  split
  · cases before.val[pos]? with
    | none => rfl
    | some tile => simp [key]
  · rfl

theorem place_post_terrain_keys {Draw Tag : Type}
    (drawInst : core.ops.function.FnMut Draw Usize Usize)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (tileCount width : I32) (profile : placement.MapgenProfile)
    (map : Slice GenTile) (land : Slice Bool) (settlements : Slice I32) (draw : Draw)
    (tagState : Tag) (drawValid : Draw → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (map.length : Int) = tileCount.val) (hland : (land.length : Int) = tileCount.val)
    (hsettlements : (settlements.length : Int) = tileCount.val) (hdrawInit : drawValid draw)
    (hdraw : ∀ d len, drawValid d → 0 < len.val → len.val ≤ 900 →
      drawInst.call_mut d len ⦃ r => r.1.val < len.val ∧ drawValid r.2 ⦄)
    (htag : tagInst.call tagState () = .ok "village") :
    village_writes.place_post_terrain drawInst tagInst tileCount width profile map land settlements draw tagState
      ⦃ result => storedKeys result.1 = storedKeys map ⦄ := by
  apply WP.spec_mono (BoardVillagePlacement.place_post_terrain_exact drawInst tagInst tileCount width
    profile map land settlements draw tagState drawValid hw htiles hmap hland hsettlements hdrawInit hdraw htag)
  rintro r ⟨_, _, chosen, _, _, _, _, _, _, write, _, _⟩
  exact recorded_keys map r.1 finishedTile chosen (fun _ => rfl) write

theorem visit_settlement_keys {Choose : Type}
    (chooseInst : core.ops.function.FnMut Choose (Bool × types.TerrainType) (Option String))
    (map : Slice GenTile) (center width : I32) (choose : Choose) (valid : Choose → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30)
    (hc : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hvalid : valid choose)
    (hchoose : ∀ state inner terrain, valid state →
      chooseInst.call_mut state (inner, terrain) ⦃ r => valid r.2 ⦄) :
    resources.visit_settlement chooseInst map center width choose ⦃ result =>
      storedKeys result.1 = storedKeys map ∧ valid result.2 ⦄ := by
  apply WP.spec_mono (SettlementResource.visit_settlement_preserves chooseInst map center width
    choose valid hw hc hmap hvalid hchoose)
  rintro r ⟨_, validDone, frame⟩
  refine ⟨?_, validDone⟩
  apply List.ext_getElem?
  intro pos
  simpa only [storedKeys, List.getElem?_map, Option.map_map, Function.comp_def,
    ResourceVisit.withoutTag] using
    congrArg (Option.map (fun tile : GenTile => tile.idx.val)) (frame pos).1

theorem lighthouse_keys {Tag : Type} (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (width version : I32) (tagState : Tag) (tag : String)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hmap : (map.length : Int) = width.val * width.val)
    (htag : 114 ≤ version.val → makeTag.call tagState () = .ok tag) :
    lighthouses.place makeTag map width version tagState ⦃ result =>
      storedKeys result = storedKeys map ⦄ := by
  apply WP.spec_mono (LighthouseWrites.place_exact makeTag map width version tagState tag hw hmap htag)
  intro result h
  by_cases versionOk : version.val < 114
  · rw [h.2.1 versionOk]
  · obtain ⟨sites, _, _, write⟩ := h.2.2 (by omega)
    refine recorded_keys map result _ sites.val ?_ write
    intro tile
    rfl

theorem starfish_keys {Draw Neighbors Tag : Type}
    (drawInst : core.ops.function.FnMut Draw I32 I32)
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (tileCount starfishCount : I32) (draw : Draw)
    (neighbors : Neighbors) (tagState : Tag) (valid : Draw → Prop)
    (hmap : (map.length : Int) = tileCount.val) (hvalid : valid draw)
    (hdraw : ∀ rng, valid rng → drawInst.call_mut rng tileCount ⦃ r =>
      (0 ≤ r.1.val ∧ r.1.val < tileCount.val) ∧ valid r.2 ⦄)
    (hneighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < tileCount.val → neighborsInst.call neighbors (current, index) ⦃ _ => True ⦄)
    (htag : tagInst.call tagState () ⦃ _ => True ⦄) :
    starfish.place drawInst neighborsInst tagInst map tileCount starfishCount draw neighbors tagState
      ⦃ result => storedKeys result.1 = storedKeys map ∧ valid result.2 ⦄ := by
  apply WP.spec_mono (Starfish.place_preserves_tagged drawInst neighborsInst tagInst map tileCount
    starfishCount draw neighbors tagState valid hmap hvalid hdraw hneighbors htag)
  rintro r ⟨⟨_, frame⟩, validDone⟩
  refine ⟨?_, validDone⟩
  apply List.ext_getElem?
  intro pos
  have keys := congrArg (Option.map (fun tile : GenTile => tile.idx.val)) (frame pos).1
  simp only [Option.map_map, Function.comp_def] at keys
  change r.1.val[pos]?.map (fun tile => tile.idx.val) =
    map.val[pos]?.map (fun tile => tile.idx.val) at keys
  simpa only [storedKeys, List.getElem?_map] using keys

#print axioms place_post_terrain_keys
#print axioms visit_settlement_keys
#print axioms lighthouse_keys
#print axioms starfish_keys

end VillageBoardKeys
