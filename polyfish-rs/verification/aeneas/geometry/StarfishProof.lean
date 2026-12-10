import VillagePruningProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen VillageArithmetic

namespace Starfish

private def withoutTag (tile : GenTile) : GenTile := { tile with above := none }

def frame (initial current : Slice GenTile) : Prop :=
  current.length = initial.length ∧ ∀ (pos : Nat),
    current.val[pos]?.map withoutTag = initial.val[pos]?.map withoutTag ∧
      (∀ (tile : GenTile), initial.val[pos]? = some tile → tile.above.isSome → current.val[pos]? = some tile)

private theorem frame_refl (map : Slice GenTile) : frame map map :=
  ⟨rfl, fun _ => ⟨rfl, fun _ h _ => h⟩⟩

private theorem frame_trans {initial current next : Slice GenTile}
    (hcurrent : frame initial current) (hnext : frame current next) : frame initial next := by
  refine ⟨hnext.1.trans hcurrent.1, ?_⟩
  intro pos
  obtain ⟨hfields, htag⟩ := hcurrent.2 pos
  obtain ⟨hnextFields, hnextTag⟩ := hnext.2 pos
  exact ⟨hnextFields.trans hfields, fun tile hold hoccupied => hnextTag tile (htag tile hold hoccupied) hoccupied⟩

private theorem setting_empty_preserves (map : Slice GenTile) (position : Usize)
    (tile : GenTile) (tag : String) (hbound : position.val < map.length)
    (htile : tile = map.val[position.val]) (hempty : tile.above = none) :
    frame map (map.set position {tile with above := some tag}) := by
  refine ⟨by simp, ?_⟩
  intro pos
  rw [Slice.set_val_eq]
  by_cases hpos : pos = position.val
  · subst pos
    rw [List.getElem?_set_self hbound, List.getElem?_eq_getElem hbound, ← htile]
    refine ⟨by simp [withoutTag], ?_⟩
    intro old hold htag
    have heq : tile = old := Option.some.inj hold
    simp [← heq, hempty] at htag
  · rw [List.getElem?_set_ne (Ne.symm hpos)]
    exact ⟨rfl, fun _ hold _ => hold⟩

private theorem eligible_requires_empty (tile : GenTile) :
    starfish.eligible tile ⦃ eligible => eligible = true → tile.above = none ⦄ := by
  unfold starfish.eligible
  change (do
    let water ← types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq tile.terrain_type types.TerrainType.Water
    if water then ok (core.option.Option.is_none tile.above)
    else do
      let ocean ← types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq tile.terrain_type types.TerrainType.Ocean
      if ocean then ok (core.option.Option.is_none tile.above) else ok false) ⦃ _ ⦄
  unfold types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq
  simp only [bind_ok]
  split
  · cases tile.above <;> simp [WP.spec_ok, core.option.Option.is_none]
  · split
    · cases tile.above <;> simp [WP.spec_ok, core.option.Option.is_none]
    · simp [WP.spec_ok]

theorem try_place_preserves_tagged {Neighbors Tag : Type}
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String) (map : Slice GenTile)
    (index : I32) (neighbors : Neighbors) (tagState : Tag)
    (hlo : 0 ≤ index.val) (hbound : index.val.toNat < map.length)
    (hneighbors : neighborsInst.call neighbors (map, index) ⦃ _ => True ⦄)
    (htag : tagInst.call tagState () ⦃ _ => True ⦄) :
    starfish.try_place neighborsInst tagInst map index neighbors tagState ⦃ result => frame map result.2 ⦄ := by
  have hmax : index.val ≤ (UScalar.max .Usize : Int) := by
    have hm : map.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
    omega
  have hcast := IScalar.hcast_inBounds_spec .Usize index ⟨hlo, hmax⟩
  unfold starfish.try_place
  apply WP.spec_bind hcast
  intro position hposition
  have hpos : position.val = index.val.toNat := by scalar_tac
  have hin : position.val < map.length := by simpa only [hpos] using hbound
  apply WP.spec_bind (Slice.index_usize_spec map position hin)
  intro tile htile
  apply WP.spec_bind (eligible_requires_empty tile)
  intro eligible hempty
  cases eligible with
  | false => simpa [WP.spec_ok] using frame_refl map
  | true =>
    simp only [ite_true]
    apply WP.spec_bind hneighbors
    intro allowed _
    cases allowed with
    | false => simpa [WP.spec_ok] using frame_refl map
    | true =>
      simp only [ite_true]
      apply WP.spec_bind htag
      intro tag _
      apply WP.spec_bind hcast
      intro writePosition hwritePosition
      have hwrite : writePosition = position := by scalar_tac
      subst writePosition
      apply WP.spec_bind (Slice.index_mut_usize_spec map position hin)
      rintro ⟨old, back⟩ ⟨hold, hback⟩
      apply (WP.spec_ok _).mpr
      change frame map (back { old with above := some tag })
      rw [hback]
      have hsame : old = tile := hold.trans htile.symm
      exact setting_empty_preserves map position old tag hin hold (by simpa only [hsame] using hempty rfl)

theorem place_preserves_tagged {Draw Neighbors Tag : Type}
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
    starfish.place drawInst neighborsInst tagInst map tileCount starfishCount draw neighbors tagState ⦃ result =>
      frame map result.1 ∧ valid result.2 ⦄ := by
  let inv (state : Slice GenTile × Draw × I32 × I32) : Prop :=
    let (current, rng, attempted, placed) := state
    frame map current ∧ valid rng ∧ 0 ≤ placed.val ∧ placed.val ≤ attempted.val ∧ attempted.val ≤ 1000
  unfold starfish.place starfish.place_loop
  refine loop.spec_decr_nat
    (fun (state : Slice GenTile × Draw × I32 × I32) => (1000 - state.2.2.1.val).toNat)
    inv _ _ _ ?_ ⟨frame_refl map, hvalid, by decide, le_refl _, by decide⟩
  rintro ⟨current, rng, attempted, placed⟩ ⟨hframe, hv, hplaced, hpa, hattempted⟩
  change frame map current at hframe
  change 0 ≤ placed.val at hplaced
  change placed.val ≤ attempted.val at hpa
  change attempted.val ≤ 1000 at hattempted
  unfold starfish.place_loop.body
  by_cases hmore : attempted.val < 1000
  · have hcondition : attempted < 1000#i32 := by simpa [IScalar.lt_equiv] using hmore
    simp only [hcondition, ite_true]
    by_cases hneeded : placed < starfishCount
    · simp only [hneeded, ite_true]
      apply WP.spec_bind (hdraw rng hv)
      rintro ⟨index, nextRng⟩ ⟨⟨hlo, hhi⟩, hnextRng⟩
      change 0 ≤ index.val at hlo
      change index.val < tileCount.val at hhi
      have hlength := hframe.1
      have hbound : index.val.toNat < current.length := by omega
      apply WP.spec_bind (try_place_preserves_tagged neighborsInst tagInst current index neighbors tagState
        hlo hbound (hneighbors current index hlength hlo hhi) htag)
      rintro ⟨placedNow, updated⟩ hupdated
      have hcounts (wrap : Bool) : (if placedNow then addBy wrap placed 1#i32 else ok placed) ⦃ next =>
          0 ≤ next.val ∧ next.val ≤ attempted.val + 1 ⦄ := by
        cases placedNow with
        | false => simp only [Bool.false_eq_true, ite_false, WP.spec_ok]; exact ⟨hplaced, by omega⟩
        | true =>
          simp only [ite_true]
          apply WP.spec_mono (add_wp wrap (x := placed) (y := 1#i32) (by scalar_tac) (by scalar_tac))
          intro next hnext
          have hnextVal : next.val = placed.val + 1 := by scalar_tac
          exact ⟨by omega, by omega⟩
      first
      | refine WP.spec_bind (hcounts false) ?_
      | refine WP.spec_bind (hcounts true) ?_
      intro nextPlaced ⟨hnextPlacedLo, hnextPlacedHi⟩
      first
      | refine WP.spec_bind (add_wp false (x := attempted) (y := 1#i32) (by scalar_tac) (by scalar_tac)) ?_
      | refine WP.spec_bind (add_wp true (x := attempted) (y := 1#i32) (by scalar_tac) (by scalar_tac)) ?_
      intro nextAttempted hnextAttempted
      have hnextVal : nextAttempted.val = attempted.val + 1 := by scalar_tac
      apply (WP.spec_ok _).mpr
      refine ⟨⟨frame_trans hframe hupdated, hnextRng, hnextPlacedLo, by omega, by omega⟩, ?_⟩
      change (1000 - nextAttempted.val).toNat < (1000 - attempted.val).toNat
      omega
    · simp [hneeded, WP.spec_ok, hframe, hv]
  · have hcondition : ¬ attempted < 1000#i32 := by simpa [IScalar.lt_equiv] using hmore
    simp [hcondition, WP.spec_ok, hframe, hv]

#print axioms try_place_preserves_tagged
#print axioms place_preserves_tagged

end Starfish
