import VillagePruning

open Aeneas Aeneas.Std
open polyfish.mapgen

namespace GenTileFrame

def withoutTag (tile : GenTile) : GenTile := { tile with above := none }

def nonTag (initial current : Slice GenTile) : Prop :=
  ∀ (pos : Nat), current.val[pos]?.map withoutTag = initial.val[pos]?.map withoutTag

theorem setting_tag (initial current : Slice GenTile) (position : Usize)
    (tile : GenTile) (tag : Option String)
    (bound : position.val < current.length) (same : tile = current.val[position.val])
    (frame : nonTag initial current) :
    nonTag initial (current.set position {tile with above := tag}) := by
  intro pos
  rw [Slice.set_val_eq]
  by_cases address : pos = position.val
  · subst pos
    rw [List.getElem?_set_self bound, ← frame position.val, List.getElem?_eq_getElem bound, ← same]
    rfl
  · rw [List.getElem?_set_ne (Ne.symm address)]
    exact frame pos

theorem keys_and_terrain (initial current : Slice GenTile) (frame : nonTag initial current) :
    current.val.map (fun tile => tile.idx.val) = initial.val.map (fun tile => tile.idx.val) ∧
      current.val.map GenTile.terrain_type = initial.val.map GenTile.terrain_type := by
  have project {α : Type} (field : GenTile → α) (unchanged : ∀ tile, field (withoutTag tile) = field tile) :
      current.val.map field = initial.val.map field := by
    apply List.ext_getElem?
    intro pos
    simpa only [List.getElem?_map, Option.map_map, Function.comp_def, unchanged] using
      congrArg (Option.map field) (frame pos)
  exact ⟨project (fun tile => tile.idx.val) (fun _ => rfl), project GenTile.terrain_type (fun _ => rfl)⟩

#print axioms setting_tag
#print axioms keys_and_terrain

end GenTileFrame
