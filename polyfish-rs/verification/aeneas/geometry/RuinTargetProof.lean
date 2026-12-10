import BoardVillagePlacementProof
import GenTileFrame

open Aeneas Aeneas.Std Result
open polyfish.mapgen PolyfishVillagePruning VillageWrites

namespace RuinTarget

private theorem position_usize (map : Slice GenTile) (index : I32)
    (hpos : 0 ≤ index.val) (hmap : Position index < map.length) :
    (IScalar.hcast .Usize index).val = Position index := by
  have hbounded : map.length ≤ UScalar.max .Usize := by
    rw [UScalar.max_USize_eq]
    exact map.property
  have hfit : index.val ≤ (UScalar.max .Usize : Int) := by
    change index.val.toNat < map.length at hmap
    omega
  have hcast : ((IScalar.hcast .Usize index).val : Int) = index.val := by
    simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize index ⟨hpos, hfit⟩
  unfold Position
  omega

theorem target_excluded_exact (map : Slice GenTile) (settlements : Slice I32) (index : I32)
    (hpos : 0 ≤ index.val) (hmap : Position index < map.length)
    (hsettlements : Position index < settlements.length) :
    ruins.target_excluded map settlements index ⦃ excluded =>
      excluded = (map.val[Position index].above.isSome || decide (0 < settlements.val[Position index].val)) ⦄ := by
  have hcastNat := position_usize map index hpos hmap
  unfold ruins.target_excluded
  simp only [lift, bind_ok]
  apply WP.spec_bind (Slice.index_usize_spec map (IScalar.hcast .Usize index) (hcastNat ▸ hmap))
  intro tile htile
  have htile' : tile = map.val[Position index] := by simpa only [hcastNat] using htile
  rw [← htile']
  cases tile.above with
  | some tag => simp [core.option.Option.is_some, WP.spec_ok]
  | none =>
    simp only [core.option.Option.is_some, Option.isSome_none, Bool.false_eq_true, ite_false, Bool.false_or]
    apply WP.spec_bind (Slice.index_usize_spec settlements (IScalar.hcast .Usize index) (hcastNat ▸ hsettlements))
    intro status hstatus
    have hstatus' : status = settlements.val[Position index] := by simpa only [hcastNat] using hstatus
    have hzero : (0#i32 : I32).val = 0 := by decide
    simp [WP.spec_ok, gt_iff_lt, IScalar.lt_equiv, hstatus', hzero]

theorem target_excluded_at_positive_status (map : Slice GenTile) (settlements : Slice I32) (index : I32)
    (hpos : 0 ≤ index.val) (hmap : Position index < map.length)
    (hsettlements : Position index < settlements.length)
    (hstatus : 0 < settlements.val[Position index].val) :
    ruins.target_excluded map settlements index ⦃ excluded => excluded = true ⦄ := by
  apply WP.spec_mono (target_excluded_exact map settlements index hpos hmap hsettlements)
  intro excluded hexcluded
  simpa [hstatus] using hexcluded

private theorem terrain_eq_total (a b : polyfish.types.TerrainType) :
    polyfish.types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq a b ⦃ _ => True ⦄ := by
  simp [polyfish.types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq, WP.spec_ok]

theorem try_place_preserves_excluded_tile {Neighbors Tag : Type}
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × Slice I32 × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (index : I32) (canPlaceInWater : Bool)
    (neighbors : Neighbors) (tagState : Tag)
    (hpos : 0 ≤ index.val) (hmap : Position index < map.length)
    (hexcluded : ruins.target_excluded map settlements index ⦃ excluded => excluded = true ⦄) :
    ruins.try_place neighborsInst tagInst map settlements index canPlaceInWater neighbors tagState ⦃ result =>
      result = (none, map) ⦄ := by
  have hcastNat := position_usize map index hpos hmap
  unfold ruins.try_place
  simp only [lift, bind_ok]
  apply WP.spec_bind (Slice.index_usize_spec map (IScalar.hcast .Usize index) (hcastNat ▸ hmap))
  intro tile _
  apply WP.spec_bind (terrain_eq_total tile.terrain_type .Water)
  intro water _
  have hisWater : (if water then ok true else
      polyfish.types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq tile.terrain_type .Ocean) ⦃ _ => True ⦄ := by
    cases water <;> simp [terrain_eq_total, WP.spec_ok]
  apply WP.spec_bind hisWater
  intro isWater _
  apply WP.spec_bind hexcluded
  intro excluded hexcluded
  simp only [hexcluded, ite_true, WP.spec_ok]

private theorem write_tag_exact (map : Slice GenTile) (index : I32) (tag : String)
    (hpos : 0 ≤ index.val) (hmap : Position index < map.length) :
    ruins.write_tag map index tag ⦃ next =>
      next.val = map.val.set (Position index) { map.val[Position index] with above := some tag } ⦄ := by
  have hcast := position_usize map index hpos hmap
  unfold ruins.write_tag
  simp only [lift, bind_ok]
  apply WP.spec_bind (Slice.index_mut_usize_spec map (IScalar.hcast .Usize index) (hcast ▸ hmap))
  rintro ⟨tile, back⟩ ⟨htile, hback⟩
  have ht : tile = map.val[Position index] := by simpa only [hcast] using htile
  change Result.ok (back { tile with above := some tag }) ⦃ _ ⦄
  simp only [WP.spec_ok, hback, Slice.set_val_eq, hcast, ht]

private def unchangedOutside (map : Slice GenTile) (index : I32)
    (result : Option Bool × Slice GenTile) : Prop :=
  result.2.length = map.length ∧
    ∀ cell, cell ≠ Position index → result.2.val[cell]? = map.val[cell]?

private theorem try_place_preserves_other_and_non_tag {Neighbors Tag : Type}
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × Slice I32 × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (index : I32) (canPlaceInWater : Bool)
    (neighbors : Neighbors) (tagState : Tag)
    (hpos : 0 ≤ index.val) (hmap : Position index < map.length)
    (hsettlements : Position index < settlements.length)
    (hneighbors : neighborsInst.call neighbors (map, settlements, index) ⦃ _ => True ⦄)
    (htag : tagInst.call tagState () ⦃ _ => True ⦄) :
    ruins.try_place neighborsInst tagInst map settlements index canPlaceInWater neighbors tagState
      ⦃ fun result => unchangedOutside map index result ∧ GenTileFrame.nonTag map result.2 ⦄ := by
  have hcast := position_usize map index hpos hmap
  have finishAttempt (isWater : Bool) : (do
      let permitted ← neighborsInst.call neighbors (map, settlements, index)
      if permitted then
        let tag ← tagInst.call tagState ()
        let next ← ruins.write_tag map index tag
        ok (some isWater, next)
      else ok (none, map)) ⦃ fun result => unchangedOutside map index result ∧ GenTileFrame.nonTag map result.2 ⦄ := by
    apply WP.spec_bind hneighbors
    intro permitted _
    cases permitted
    · simp [unchangedOutside, GenTileFrame.nonTag, WP.spec_ok]
    · simp only [ite_true]
      apply WP.spec_bind htag
      intro tag _
      apply WP.spec_bind (write_tag_exact map index tag hpos hmap)
      intro next hnext
      apply (WP.spec_ok _).mpr
      unfold unchangedOutside
      refine ⟨⟨by change next.val.length = map.length; rw [hnext, List.length_set], ?_⟩, ?_⟩
      · intro cell hcell
        change next.val[cell]? = map.val[cell]?
        rw [hnext, List.getElem?_set_ne (Ne.symm hcell)]
      · intro pos
        rw [hnext]
        by_cases atWrite : pos = Position index
        · subst pos
          rw [List.getElem?_set_self hmap, List.getElem?_eq_getElem hmap]
          rfl
        · rw [List.getElem?_set_ne (Ne.symm atWrite)]
  unfold ruins.try_place
  simp only [lift, bind_ok]
  apply WP.spec_bind (Slice.index_usize_spec map (IScalar.hcast .Usize index) (hcast ▸ hmap))
  intro tile _
  apply WP.spec_bind (terrain_eq_total tile.terrain_type .Water)
  intro water _
  have hisWater : (if water then ok true else
      polyfish.types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq tile.terrain_type .Ocean) ⦃ _ => True ⦄ := by
    cases water <;> simp [terrain_eq_total, WP.spec_ok]
  apply WP.spec_bind hisWater
  intro isWater _
  apply WP.spec_bind (target_excluded_exact map settlements index hpos hmap hsettlements)
  intro excluded _
  cases excluded <;> simp only [Bool.false_eq_true, ite_true, ite_false]
  · cases isWater <;> cases canPlaceInWater <;> simp only [Bool.false_eq_true, ite_true, ite_false]
    all_goals first | exact finishAttempt _ | simp [unchangedOutside, GenTileFrame.nonTag, WP.spec_ok]
  · simp [unchangedOutside, GenTileFrame.nonTag, WP.spec_ok]

theorem try_place_preserves_other_tiles {Neighbors Tag : Type}
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × Slice I32 × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (index : I32) (canPlaceInWater : Bool)
    (neighbors : Neighbors) (tagState : Tag)
    (hpos : 0 ≤ index.val) (hmap : Position index < map.length)
    (hsettlements : Position index < settlements.length)
    (hneighbors : neighborsInst.call neighbors (map, settlements, index) ⦃ _ => True ⦄)
    (htag : tagInst.call tagState () ⦃ _ => True ⦄) :
    ruins.try_place neighborsInst tagInst map settlements index canPlaceInWater neighbors tagState
      ⦃ unchangedOutside map index ⦄ := by
  apply WP.spec_mono (try_place_preserves_other_and_non_tag neighborsInst tagInst map settlements index
    canPlaceInWater neighbors tagState hpos hmap hsettlements hneighbors htag)
  exact fun _ h => h.1

theorem try_place_preserves_non_tag_and_positive {Neighbors Tag : Type}
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × Slice I32 × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (index : I32) (canPlaceInWater : Bool)
    (neighbors : Neighbors) (tagState : Tag)
    (hpos : 0 ≤ index.val) (hmap : Position index < map.length)
    (hsettlements : Position index < settlements.length)
    (hneighbors : neighborsInst.call neighbors (map, settlements, index) ⦃ _ => True ⦄)
    (htag : tagInst.call tagState () ⦃ _ => True ⦄) :
    ruins.try_place neighborsInst tagInst map settlements index canPlaceInWater neighbors tagState ⦃ result =>
      result.2.length = map.length ∧
      (∀ cell : Fin settlements.length, 0 < (settlements.val[cell.val]'cell.isLt).val →
        result.2.val[cell.val]? = map.val[cell.val]?) ∧ GenTileFrame.nonTag map result.2 ⦄ := by
  by_cases hstatus : 0 < settlements.val[Position index].val
  · have excluded := target_excluded_at_positive_status map settlements index hpos hmap hsettlements hstatus
    apply WP.spec_mono (try_place_preserves_excluded_tile neighborsInst tagInst map settlements index
      canPlaceInWater neighbors tagState hpos hmap excluded)
    intro result hresult
    simp [hresult, GenTileFrame.nonTag]
  · apply WP.spec_mono (try_place_preserves_other_and_non_tag neighborsInst tagInst map settlements index
      canPlaceInWater neighbors tagState hpos hmap hsettlements hneighbors htag)
    rintro result ⟨⟨hlength, hother⟩, fields⟩
    refine ⟨hlength, fun cell hpositive => hother cell.val ?_, fields⟩
    rintro hcell
    obtain ⟨offset, hoffset⟩ := cell
    simp only at hcell hpositive
    subst offset
    exact hstatus hpositive

theorem try_place_preserves_all_positive_statuses {Neighbors Tag : Type}
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × Slice I32 × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (index : I32) (canPlaceInWater : Bool)
    (neighbors : Neighbors) (tagState : Tag)
    (hpos : 0 ≤ index.val) (hmap : Position index < map.length)
    (hsettlements : Position index < settlements.length)
    (hneighbors : neighborsInst.call neighbors (map, settlements, index) ⦃ _ => True ⦄)
    (htag : tagInst.call tagState () ⦃ _ => True ⦄) :
    ruins.try_place neighborsInst tagInst map settlements index canPlaceInWater neighbors tagState ⦃ result =>
      result.2.length = map.length ∧
      ∀ cell : Fin settlements.length, 0 < (settlements.val[cell.val]'cell.isLt).val →
        result.2.val[cell.val]? = map.val[cell.val]? ⦄ := by
  apply WP.spec_mono (try_place_preserves_non_tag_and_positive neighborsInst tagInst map settlements index
    canPlaceInWater neighbors tagState hpos hmap hsettlements hneighbors htag)
  rintro _ ⟨hlen, hsettled, _⟩
  exact ⟨hlen, hsettled⟩

theorem selected_villages_reject_ruin_targets {Draw Neighbors Tag : Type}
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × Slice I32 × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (neighbors : Neighbors) (tagState : Tag) (canPlaceInWater : Bool)
    (tileCount width : I32) (profile : polyfish.mapgen.placement.MapgenProfile)
    (map : Slice GenTile) (land : Slice Bool) (settlements : Slice I32) (valid : Draw → Prop)
    (result : Slice GenTile × Slice I32 × Draw) (ruinMap : Slice GenTile)
    (htiles : tileCount.val = width.val * width.val)
    (hsettlements : (settlements.length : Int) = tileCount.val)
    (hruinMap : (ruinMap.length : Int) = tileCount.val)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile map land settlements valid result) :
    ∃ (initial remaining : alloc.vec.Vec I32) (chosen : List I32),
      remaining.val = [] ∧ PruningTrace profile width initial chosen remaining ∧
      recorded settlements (fun _ => 1#i32) chosen result.2.1 ∧
      ∀ index ∈ chosen,
        ruins.try_place neighborsInst tagInst ruinMap result.2.1 index canPlaceInWater neighbors tagState
          ⦃ attempt => attempt = (none, ruinMap) ⦄ := by
  obtain ⟨initial, remaining, chosen, _, hempty, htrace, _, _, hchosen, _, hmarks, _⟩ := hphase
  refine ⟨initial, remaining, chosen, hempty, htrace, hmarks, ?_⟩
  intro index hi
  obtain ⟨⟨hpos, hupp⟩, _, _⟩ := hchosen index hi
  have hlen := hmarks.1
  have hruin : Position index < ruinMap.length := by unfold Position; omega
  have hbefore : Position index < settlements.length := by unfold Position; omega
  have hafter : Position index < result.2.1.length := by omega
  have hmem : Position index ∈ chosen.map Position := List.mem_map_of_mem hi
  have hread := hmarks.2 (Position index)
  have hstatus : result.2.1.val[Position index] = 1#i32 := by
    change result.2.1.val[Position index]? =
      (if Position index ∈ chosen.map Position then (settlements.val[Position index]?).map (fun _ => 1#i32)
       else settlements.val[Position index]?) at hread
    have hval : result.2.1.val[Position index]? = some result.2.1.val[Position index] :=
      List.getElem?_eq_getElem hafter
    rw [hval, ite_eq_left hmem, List.getElem?_eq_getElem hbefore, Option.map_some, Option.some.injEq] at hread
    exact hread
  apply try_place_preserves_excluded_tile neighborsInst tagInst ruinMap result.2.1 index
    canPlaceInWater neighbors tagState hpos hruin
  apply target_excluded_at_positive_status ruinMap result.2.1 index hpos hruin hafter
  rw [hstatus]
  decide

#print axioms target_excluded_exact
#print axioms target_excluded_at_positive_status
#print axioms try_place_preserves_excluded_tile
#print axioms try_place_preserves_other_tiles
#print axioms try_place_preserves_non_tag_and_positive
#print axioms try_place_preserves_all_positive_statuses
#print axioms selected_villages_reject_ruin_targets

end RuinTarget
