import VillagePruning

open Aeneas Aeneas.Std Result
open polyfish.mapgen (GenTile)
open polyfish.types (TerrainType)

namespace VillageWrites

abbrev Position (i : I32) := i.val.toNat

def finishedTile (tile : GenTile) : GenTile :=
  let terrain := match tile.terrain_type with
    | .Forest => TerrainType.Field
    | terrain => terrain
  { tile with terrain_type := terrain, above := some "village" }

private theorem position_cast {α : Type} (board : Slice α) (index : I32)
    (hpos : 0 ≤ index.val) (hin : Position index < board.length) :
    lift (IScalar.hcast .Usize index) ⦃ i => i.val = Position index ⦄ := by
  have hbounded : board.length ≤ UScalar.max .Usize := by
    rw [UScalar.max_USize_eq]
    exact board.property
  have hle : index.val ≤ (UScalar.max .Usize : Int) := by
    change index.val.toNat < board.length at hin
    omega
  apply WP.spec_mono (IScalar.hcast_inBounds_spec .Usize index ⟨hpos, hle⟩)
  intro i hi
  change i.val = index.val.toNat
  omega

theorem mark_exact (settlements : Slice I32) (index : I32)
    (hpos : 0 ≤ index.val) (hin : Position index < settlements.length) :
    polyfish.mapgen.village_writes.mark settlements index ⦃ next =>
      next.val = settlements.val.set (Position index) 1#i32 ⦄ := by
  unfold polyfish.mapgen.village_writes.mark
  apply WP.spec_bind (position_cast settlements index hpos hin)
  intro i hi
  apply WP.spec_mono (Slice.update_spec settlements i 1#i32 (hi ▸ hin))
  intro next hn
  simp only [hn, Slice.set_val_eq, hi]

private theorem forest_eq (terrain : TerrainType) :
    TerrainType.Insts.CoreCmpPartialEqTerrainType.eq terrain .Forest ⦃ equal =>
      (if equal then TerrainType.Field else terrain) =
        (match terrain with | .Forest => .Field | terrain => terrain) ⦄ := by
  unfold TerrainType.Insts.CoreCmpPartialEqTerrainType.eq
  simp only [WP.spec_ok]
  cases terrain <;> rfl

theorem finish_exact {Tag : Type} (tagInst : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (index : I32) (tagState : Tag)
    (htag : tagInst.call tagState () = .ok "village")
    (hpos : 0 ≤ index.val) (hin : Position index < map.length) :
    polyfish.mapgen.village_writes.finish tagInst map index tagState ⦃ next =>
      next.val = map.val.set (Position index) (finishedTile map.val[Position index]) ⦄ := by
  unfold polyfish.mapgen.village_writes.finish
  apply WP.spec_bind (position_cast map index hpos hin)
  intro i hi
  apply WP.spec_bind (Slice.index_mut_usize_spec map i (hi ▸ hin))
  rintro ⟨tile, back⟩ ⟨htile, hback⟩
  apply WP.spec_bind (forest_eq tile.terrain_type)
  intro equal hequal
  cases equal <;>
    simp only [Bool.false_eq_true, ite_false, ite_true, bind_ok, htag, WP.spec_ok] at *
  all_goals
    rw [hback, Slice.set_val_eq]
    have htile' : tile = map.val[Position index] := by simpa only [hi] using htile
    rw [← htile', hi]
    simp only [finishedTile, ← hequal]

def recorded {α : Type} (initial : Slice α) (change : α → α)
    (chosen : List I32) (current : Slice α) : Prop :=
  current.length = initial.length ∧
    ∀ cell, current.val[cell]? =
      if cell ∈ chosen.map Position then initial.val[cell]?.map change else initial.val[cell]?

#print axioms mark_exact
#print axioms finish_exact

end VillageWrites
