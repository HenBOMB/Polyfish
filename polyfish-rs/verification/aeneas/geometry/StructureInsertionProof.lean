import StructureLookupModel

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.mapgen.materialize
open StructureMaterializationProof StructureLookupModel

namespace StructureInsertionProof

theorem insert_some_exact {Store : Type u}
    (insert : core.ops.function.FnMut Store (I32 × Option states.StructureState) Unit)
    (store : Store) (index : I32) (value : states.StructureState) :
    insert_structure insert index (some value) store = (do
      let (_, afterInsert) ← insert.call_mut store (index, some value)
      ok (true, afterInsert)) := by
  unfold insert_structure
  rfl

theorem insert_none_exact {Store : Type u}
    (insert : core.ops.function.FnMut Store (I32 × Option states.StructureState) Unit)
    (store : Store) (index : I32) :
    insert_structure insert index none store = ok (false, store) := by rfl

private def storeInsert (laws : StoreLaws Store) :
    core.ops.function.FnMut Store (I32 × Option states.StructureState) Unit :=
  { FnOnceInst := ⟨fun _ _ => ok ()⟩
    call_mut := fun store (key, value) => ok ((), laws.insert store key value) }

structure InsertionTrace (Store : Type u) where
  rows : List Row
  store : Store

def initialTrace (laws : StoreLaws Store) : InsertionTrace Store := ⟨[], laws.empty⟩

private def reached (laws : StoreLaws Store) (state : InsertionTrace Store) : Prop :=
  state.store = insertEvents laws laws.empty (structureEvents state.rows)

def capturedEmit (laws : StoreLaws Store) :
    core.ops.function.FnMut (InsertionTrace Store) (GenTile × Prepared × Option states.StructureState) Unit :=
  { FnOnceInst := ⟨fun _ _ => ok ()⟩
    call_mut := fun emission (tile, _, value) => do
      let (_, store) ← insert_structure (storeInsert laws) tile.idx value emission.store
      ok ((), ⟨emission.rows ++ [(tile, value)], store⟩) }

private theorem emitted_store (laws : StoreLaws Store) (state : InsertionTrace Store) (tile : GenTile)
    (payload : Prepared) (value : Option states.StructureState) (previous : reached laws state) :
    (capturedEmit laws).call_mut state (tile, payload, value) ⦃ r =>
      r.2.rows = state.rows ++ [(tile, value)] ∧ reached laws r.2 ⦄ := by
  unfold reached at previous
  cases value <;> simp [capturedEmit, insert_none_exact, insert_some_exact, storeInsert, bind_ok,
    WP.spec_ok, reached, structureEvents, insertEvents, List.foldl_append, previous]

def RowMajorKeys (tiles : alloc.vec.Vec GenTile) : Prop :=
  tiles.val.map (fun tile => tile.idx.val) = (List.range tiles.val.length).map Int.ofNat

theorem row_major_keys_unique (tiles : alloc.vec.Vec GenTile) (rowMajor : RowMajorKeys tiles) :
    (tiles.val.map GenTile.idx).Nodup := by
  have h : ((tiles.val.map GenTile.idx).map IScalar.val).Nodup := by
    rw [List.map_map]
    change (tiles.val.map (fun tile => tile.idx.val)).Nodup
    rw [rowMajor]
    exact List.Nodup.map Int.ofNat_injective List.nodup_range
  exact h.of_map

theorem row_major_key_at (tiles : alloc.vec.Vec GenTile) (rowMajor : RowMajorKeys tiles)
    (slot : Nat) (tile : GenTile) (atSlot : tiles.val[slot]? = some tile) : tile.idx.val = slot := by
  obtain ⟨inBounds, atIndex⟩ := List.getElem?_eq_some_iff.mp atSlot
  have key := congrArg (fun values : List Int => values[slot]?) rowMajor
  simpa [List.getElem?_map, List.getElem?_range, atIndex, inBounds] using key

theorem lookup_after_visit (laws : StoreLaws Store) (tiles : alloc.vec.Vec GenTile)
    (start : Prepare) (prepare : core.ops.function.FnMut Prepare GenTile Prepared)
    (hvalid : ∀ tile ∈ tiles.val, validTag tile)
    (hprepare : ∀ state tile, prepare.call_mut state tile ⦃ _ => True ⦄)
    (rowMajor : RowMajorKeys tiles) (key : I32) :
    visit_materialization prepare (capturedEmit laws) tiles start (initialTrace laws) ⦃ r =>
      laws.lookup r.2.store key = (findStructure (structureEvents (tiles.val.map expectedRow)) key).map some ∧
      (laws.lookup r.2.store key).join = findStructure (structureEvents (tiles.val.map expectedRow)) key ⦄ := by
  have initialReached : reached laws (initialTrace laws) := rfl
  apply WP.spec_mono (visit_exact_with_invariant tiles start (initialTrace laws) prepare (capturedEmit laws)
    InsertionTrace.rows (reached laws) initialReached hvalid hprepare (emitted_store laws))
  rintro ⟨_, result⟩ ⟨_, events, hstore⟩
  have eventKeys : ((structureEvents (tiles.val.map expectedRow)).map Prod.fst).Nodup :=
    (emitted_keys tiles.val).nodup (row_major_keys_unique tiles rowMajor)
  have exactEvents : structureEvents result.rows = structureEvents (tiles.val.map expectedRow) := by
    simpa [initialTrace, structureEvents] using events
  change result.store = insertEvents laws laws.empty (structureEvents result.rows) at hstore
  rw [hstore, exactEvents, lookup_from_empty_unique laws _ key eventKeys]
  cases findStructure (structureEvents (tiles.val.map expectedRow)) key <;> exact ⟨rfl, rfl⟩

theorem lookup_at_classified_row (laws : StoreLaws Store) (tiles : alloc.vec.Vec GenTile)
    (start : Prepare) (prepare : core.ops.function.FnMut Prepare GenTile Prepared)
    (hvalid : ∀ tile ∈ tiles.val, validTag tile)
    (hprepare : ∀ state tile, prepare.call_mut state tile ⦃ _ => True ⦄)
    (rowMajor : RowMajorKeys tiles) (slot : Nat) (tile : GenTile) (value : states.StructureState)
    (atSlot : tiles.val[slot]? = some tile) (classified : expectedStructure tile = some value) :
    visit_materialization prepare (capturedEmit laws) tiles start (initialTrace laws) ⦃ r =>
      tile.idx.val = slot ∧ laws.lookup r.2.store tile.idx = some (some value) ∧
      (laws.lookup r.2.store tile.idx).join = some value ⦄ := by
  have member : tile ∈ tiles.val := List.mem_of_getElem? atSlot
  have event : (tile.idx, value) ∈ structureEvents (tiles.val.map expectedRow) := by
    refine List.mem_filterMap.mpr ⟨expectedRow tile, List.mem_map.mpr ⟨tile, member, rfl⟩, ?_⟩
    simp [expectedRow, classified]
  have found := findStructure_of_event _ tile.idx value
    ((emitted_keys tiles.val).nodup (row_major_keys_unique tiles rowMajor)) event
  apply WP.spec_mono (lookup_after_visit laws tiles start prepare hvalid hprepare rowMajor tile.idx)
  rintro result ⟨raw, flat⟩
  exact ⟨row_major_key_at tiles rowMajor slot tile atSlot, by simpa [found] using raw, by simpa [found] using flat⟩

#print axioms insert_some_exact
#print axioms insert_none_exact
#print axioms row_major_keys_unique
#print axioms row_major_key_at
#print axioms lookup_after_visit
#print axioms lookup_at_classified_row

end StructureInsertionProof
