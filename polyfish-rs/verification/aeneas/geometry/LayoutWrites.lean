import Quota
import BoardTilesDenseProof

open Aeneas Aeneas.Std Result
open polyfish.mapgen.board polyfish.states

namespace LayoutWrites

structure Cell where
  tile : TileState
  building : Option StructureState
  item : Option ResourceState

structure Encodes (layout : Layout) (cells : List Cell) : Prop where
  tiles : layout.tiles.val.map (fun row => (row.1.val, row.2)) =
    cells.zipIdx.map (fun row => (Int.ofNat row.2, row.1.tile))
  structures : layout.structures.val = cells.map (fun cell => cell.building.map some)
  structureOrder : layout.structure_order.val.map (fun key => key.val) =
    cells.zipIdx.filterMap (fun row => row.1.building.map (fun _ => Int.ofNat row.2))
  resources : layout.resources.val = cells.map (fun cell => cell.item.map some)
  resourceOrder : layout.resource_order.val.map (fun key => key.val) =
    cells.zipIdx.filterMap (fun row => row.1.item.map (fun _ => row.2))

theorem size {layout cells} (h : Encodes layout cells) : layout.tiles.val.length = cells.length := by
  simpa using congrArg List.length h.tiles

theorem major {layout cells} (h : Encodes layout cells) : BoardTilesDenseProof.RowMajor layout.tiles.val := by
  unfold BoardTilesDenseProof.RowMajor
  rw [size h, List.range_eq_range', ← List.zipIdx_map_snd 0 cells]
  simpa only [List.map_map, Function.comp_def] using congrArg (List.map Prod.fst) h.tiles

theorem at_cell {layout cells} (h : Encodes layout cells) (k : I32) (c : Cell)
    (hit : cells[k.val.toNat]? = some c) :
    ∃ stored, layout.tiles.val[k.val.toNat]? = some (stored, c.tile) := by
  have same := congrArg (fun rows : List (Int × TileState) => rows[k.val.toNat]?) h.tiles
  simp only [List.getElem?_map, List.getElem?_zipIdx, Nat.zero_add, hit, Option.map_some] at same
  cases atTile : layout.tiles.val[k.val.toNat]? with
  | none => simp [atTile] at same
  | some row =>
    rcases row with ⟨stored, tile⟩
    simp only [atTile, Option.map_some, Option.some.injEq, Prod.mk.injEq] at same
    exact ⟨stored, congrArg (fun tile => some (stored, tile)) same.2⟩

private theorem position (key : I32) (bounds : 0 ≤ key.val ∧ key.val ≤ 900) :
    (IScalar.hcast .Usize key).val = key.val.toNat := by
  have fits : key.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
  have same : ((IScalar.hcast .Usize key).val : Int) = key.val := by
    simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize key ⟨bounds.1, fits⟩
  omega

theorem structure_read {layout cells} (h : Encodes layout cells) (k : I32) (c : Cell)
    (bounds : 0 ≤ k.val ∧ k.val ≤ 900) (hit : cells[k.val.toNat]? = some c) :
    board_structures.BoardStructures.get ⟨layout.structures, layout.structure_order, alloc.vec.Vec.new _⟩ k =
      ok (c.building.map some) := by
  have slot : layout.structures.val[k.val.toNat]? = some (c.building.map some) := by
    simp [h.structures, hit]
  simp only [board_structures.BoardStructures.get, lift, bind_ok, alloc.vec.Vec.deref,
    core.slice.Slice.get, core.slice.index.Usize.get, Slice.getElem?_Usize_eq,
    Slice.from_val, position k bounds, slot]
  cases c.building <;> rfl

theorem resource_read {layout cells} (h : Encodes layout cells) (k : I32) (c : Cell)
    (bounds : 0 ≤ k.val ∧ k.val ≤ 900) (hit : cells[k.val.toNat]? = some c) :
    board_resources.BoardResources.get (.Dense layout.resources layout.resource_order) k =
      ok (c.item.map some) := by
  have slot : layout.resources.val[k.val.toNat]? = some (c.item.map some) := by
    simp [h.resources, hit]
  simp only [board_resources.BoardResources.get, board_resources.slots.get, lift, bind_ok,
    alloc.vec.Vec.deref, core.slice.Slice.get, core.slice.index.Usize.get, Slice.getElem?_Usize_eq,
    Slice.from_val, position k bounds, slot]
  cases c.item <;> rfl

private theorem pushSmall {α : Type u} (rows : alloc.vec.Vec α) (row : α)
    (bounded : rows.val.length < 900) :
    alloc.vec.Vec.push rows row ⦃ next => next.val = rows.val ++ [row] ⦄ := by
  apply alloc.vec.Vec.push_spec
  rcases Usize.bounds_eq with h | h <;> rw [h] <;> simp only [U32.max_eq, U64.max_eq] <;> omega

private theorem tileKey (index : Usize) (bounded : index.val < 900) :
    lift (UScalar.hcast .I32 index) ⦃ key => key.val = index.val ⦄ := by
  apply UScalar.hcast_inBounds_spec
  rw [IScalar.max_I32_eq]
  omega

private theorem resourceKey (key : I32) (index : Nat) (exactKey : key.val = index)
    (bounded : index < 900) :
    lift (IScalar.hcast .U16 key) ⦃ stored => stored.val = index ⦄ := by
  have bounds : 0 ≤ key.val ∧ key.val ≤ (UScalar.max .U16 : Int) := by
    rw [UScalar.max_U16_eq]
    omega
  apply WP.spec_mono (IScalar.hcast_inBounds_spec .U16 key bounds)
  intro stored hstored
  omega

private theorem pushStructure (slots : alloc.vec.Vec (Option (Option StructureState)))
    (order : alloc.vec.Vec I32) (entry : Option StructureState) (key : I32)
    (slotsBound : slots.val.length < 900) (orderBound : order.val.length < 900) :
    (match entry with
    | none => do
      let next ← alloc.vec.Vec.push slots none
      ok (next, order)
    | some _ => do
      let next ← alloc.vec.Vec.push slots (some entry)
      let nextOrder ← alloc.vec.Vec.push order key
      ok (next, nextOrder)) ⦃ result =>
      result.1.val = slots.val ++ [entry.map some] ∧
      result.2.val.map (fun key => key.val) =
        order.val.map (fun key => key.val) ++ entry.toList.map (fun _ => key.val) ⦄ := by
  cases entry with
  | none =>
    apply WP.spec_bind (pushSmall slots none slotsBound)
    intro next hnext
    exact (WP.spec_ok _).mpr ⟨hnext, by simp⟩
  | some entry =>
    apply WP.spec_bind (pushSmall slots (some (some entry)) slotsBound)
    intro next hnext
    apply WP.spec_bind (pushSmall order key orderBound)
    intro nextOrder horder
    exact (WP.spec_ok _).mpr ⟨hnext, by simp [horder]⟩

theorem new_exact (count : Usize) (_bound : count.val ≤ 900) :
    Layout.new count ⦃ layout => Encodes layout [] ⦄ := by
  exact (WP.spec_ok _).mpr ⟨rfl, rfl, rfl, rfl, rfl⟩

theorem push_exact (layout : Layout) (cells : List Cell) (cell : Cell)
    (encoded : Encodes layout cells) (bounded : cells.length < 900) :
    layout.push cell.tile cell.building cell.item ⦃ next => Encodes next (cells ++ [cell]) ⦄ := by
  have tileLength := size encoded
  have structureLength : layout.structures.val.length = cells.length := by
    simpa using congrArg List.length encoded.structures
  have resourceLength : layout.resources.val.length = cells.length := by
    simpa using congrArg List.length encoded.resources
  have structureBound : layout.structure_order.val.length ≤ cells.length := by
    have length := congrArg List.length encoded.structureOrder
    simp only [List.length_map] at length
    rw [length]
    simpa only [List.length_zipIdx] using
      List.length_filterMap_le (fun row => row.1.building.map (fun _ => Int.ofNat row.2)) cells.zipIdx
  have resourceBound : layout.resource_order.val.length ≤ cells.length := by
    have length := congrArg List.length encoded.resourceOrder
    simp only [List.length_map] at length
    rw [length]
    simpa only [List.length_zipIdx] using
      List.length_filterMap_le (fun row => row.1.item.map (fun _ => row.2)) cells.zipIdx
  have index : layout.tiles.len.val = cells.length := by
    simpa only [alloc.vec.Vec.len_val] using tileLength
  unfold Layout.push
  apply WP.spec_bind (tileKey layout.tiles.len (by omega))
  intro key hkey
  have keyAt : key.val = cells.length := by omega
  apply WP.spec_bind (pushSmall layout.tiles (key, cell.tile) (by omega))
  intro tiles htiles
  apply WP.spec_bind (pushStructure layout.structures layout.structure_order cell.building key
    (by omega) (by omega))
  rintro ⟨structures, structureOrder⟩ ⟨hstructures, hstructureOrder⟩
  have tileColumn : tiles.val.map (fun row => (row.1.val, row.2)) =
      (cells ++ [cell]).zipIdx.map (fun row => (Int.ofNat row.2, row.1.tile)) := by
    simp [htiles, encoded.tiles, keyAt, List.zipIdx_append]
  have structureColumn : structures.val =
      (cells ++ [cell]).map (fun cell => cell.building.map some) := by
    simp [hstructures, encoded.structures]
  have structureOrderColumn : structureOrder.val.map (fun key => key.val) =
      (cells ++ [cell]).zipIdx.filterMap (fun row => row.1.building.map (fun _ => Int.ofNat row.2)) := by
    cases building : cell.building <;>
      simp [hstructureOrder, encoded.structureOrder, keyAt, List.zipIdx_append, building]
  cases item : cell.item with
  | none =>
    apply WP.spec_bind (pushSmall layout.resources none (by omega))
    intro resources hresources
    apply (WP.spec_ok _).mpr
    exact ⟨tileColumn, structureColumn, structureOrderColumn,
      by simp [hresources, encoded.resources, item],
      by simp [encoded.resourceOrder, item, List.zipIdx_append]⟩
  | some entry =>
    apply WP.spec_bind (pushSmall layout.resources (some (some entry)) (by omega))
    intro resources hresources
    apply WP.spec_bind (resourceKey key cells.length keyAt bounded)
    intro stored hstored
    apply WP.spec_bind (pushSmall layout.resource_order stored (by omega))
    intro resourceOrder hresourceOrder
    apply (WP.spec_ok _).mpr
    exact ⟨tileColumn, structureColumn, structureOrderColumn,
      by simp [hresources, encoded.resources, item],
      by simp [hresourceOrder, encoded.resourceOrder, hstored, item, List.zipIdx_append]⟩

#print axioms new_exact
#print axioms push_exact
#print axioms structure_read
#print axioms resource_read

end LayoutWrites
