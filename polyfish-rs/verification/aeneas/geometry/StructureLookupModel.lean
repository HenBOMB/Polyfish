import StructureMaterializationProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.mapgen.materialize
open StructureMaterializationProof

namespace StructureLookupModel

/-- Assumed laws for an executable store model. There is no `IndexMap` instance. -/
structure StoreLaws (Store : Type u) where
  empty : Store
  insert : Store → I32 → Option states.StructureState → Store
  lookup : Store → I32 → Option (Option states.StructureState)
  lookup_empty : ∀ key, lookup empty key = none
  lookup_insert : ∀ state key value query,
    lookup (insert state key value) query = if key = query then some value else lookup state query

def insertEvents (laws : StoreLaws Store) (initial : Store) (events : List Event) : Store :=
  events.foldl (fun state (key, value) => laws.insert state key (some value)) initial

def findStructure (events : List Event) (key : I32) : Option states.StructureState :=
  (events.find? (fun event => decide (event.1 = key))).map Prod.snd

private theorem lookup_untouched (laws : StoreLaws Store) (initial : Store)
    (events : List Event) (key : I32) (absent : key ∉ events.map Prod.fst) :
    laws.lookup (insertEvents laws initial events) key = laws.lookup initial key := by
  induction events generalizing initial with
  | nil => rfl
  | cons event rest ih =>
      rcases event with ⟨index, value⟩
      simp only [List.map_cons, List.mem_cons, not_or] at absent
      change laws.lookup (insertEvents laws (laws.insert initial index (some value)) rest) key = _
      rw [ih _ absent.2, laws.lookup_insert, ite_eq_right (Ne.symm absent.1)]

private theorem lookup_after_unique (laws : StoreLaws Store) (initial : Store)
    (events : List Event) (key : I32) (unique : (events.map Prod.fst).Nodup) :
    laws.lookup (insertEvents laws initial events) key =
      match findStructure events key with
      | some value => some (some value)
      | none => laws.lookup initial key := by
  induction events generalizing initial with
  | nil => rfl
  | cons event rest ih =>
      rcases event with ⟨index, value⟩
      simp only [List.map_cons, List.nodup_cons] at unique
      change laws.lookup (insertEvents laws (laws.insert initial index (some value)) rest) key = _
      by_cases same : index = key
      · subst index
        rw [lookup_untouched laws _ _ key unique.1, laws.lookup_insert, ite_eq_left rfl]
        simp [findStructure]
      · rw [ih _ unique.2, laws.lookup_insert, ite_eq_right same]
        cases hFind : rest.find? (fun row => decide (row.1 = key)) <;>
          simp [findStructure, same, hFind]

theorem lookup_from_empty_unique (laws : StoreLaws Store) (events : List Event)
    (key : I32) (unique : (events.map Prod.fst).Nodup) :
    laws.lookup (insertEvents laws laws.empty events) key = (findStructure events key).map some := by
  rw [lookup_after_unique laws _ events key unique, laws.lookup_empty]
  cases findStructure events key <;> rfl

theorem findStructure_of_event (events : List Event) (key : I32) (value : states.StructureState)
    (unique : (events.map Prod.fst).Nodup) (present : (key, value) ∈ events) :
    findStructure events key = some value := by
  induction events with
  | nil => simp at present
  | cons event rest ih =>
      rcases event with ⟨index, hit⟩
      simp only [List.map_cons, List.nodup_cons] at unique
      simp only [List.mem_cons] at present
      rcases present with same | inRest
      · cases same
        simp [findStructure]
      · have keyInRest : key ∈ rest.map Prod.fst := List.mem_map.mpr ⟨(key, value), inRest, rfl⟩
        have different : index ≠ key := by
          intro same
          exact unique.1 (same.symm ▸ keyInRest)
        simpa [findStructure, different] using ih unique.2 inRest

structure Emission (laws : StoreLaws Store) where
  rows : List Row
  store : Store
  reached : store = insertEvents laws laws.empty (structureEvents rows)

def emptyEmission (laws : StoreLaws Store) : Emission laws := ⟨[], laws.empty, rfl⟩

private def recordRow (laws : StoreLaws Store) (emission : Emission laws) (row : Row) : Emission laws :=
  { rows := emission.rows ++ [row]
    store := match row.2 with
      | none => emission.store
      | some value => laws.insert emission.store row.1.idx (some value)
    reached := by
      rw [emission.reached]
      rcases row with ⟨tile, value⟩
      cases value <;> simp [structureEvents, insertEvents, List.foldl_append] }

/-- The modeled sink records the traversal's callbacks and folds their events into the abstract store. -/
def modelEmit (laws : StoreLaws Store) :
    core.ops.function.FnMut (Emission laws) (GenTile × Prepared × Option states.StructureState) Unit :=
  { FnOnceInst := ⟨fun _ _ => ok ()⟩
    call_mut := fun emission (tile, _, value) => ok ((), recordRow laws emission (tile, value)) }

theorem emitted_keys (tiles : List GenTile) :
    List.Sublist ((structureEvents (tiles.map expectedRow)).map Prod.fst) (tiles.map GenTile.idx) := by
  induction tiles with
  | nil => simp [structureEvents]
  | cons tile more ih =>
      cases hValue : expectedStructure tile with
      | none => simpa [structureEvents, expectedRow, hValue] using List.Sublist.cons tile.idx ih
      | some value => simpa [structureEvents, expectedRow, hValue] using List.Sublist.cons_cons tile.idx ih

theorem lookup_after_materialization (laws : StoreLaws Store) (tiles : alloc.vec.Vec GenTile)
    (start : Prepare) (prepare : core.ops.function.FnMut Prepare GenTile Prepared)
    (hvalid : ∀ tile ∈ tiles.val, validTag tile)
    (hprepare : ∀ state tile, prepare.call_mut state tile ⦃ _ => True ⦄)
    (unique : (tiles.val.map GenTile.idx).Nodup) (key : I32) :
    visit_materialization prepare (modelEmit laws) tiles start (emptyEmission laws) ⦃ r =>
      laws.lookup r.2.store key = (findStructure (structureEvents (tiles.val.map expectedRow)) key).map some ∧
      (laws.lookup r.2.store key).join = findStructure (structureEvents (tiles.val.map expectedRow)) key ⦄ := by
  have emitTrace : ∀ state tile (payload : Prepared) value,
      (modelEmit laws).call_mut state (tile, payload, value) ⦃ r =>
        r.2.rows = state.rows ++ [(tile, value)] ⦄ := by
    intro state tile payload value
    exact (WP.spec_ok _).2 rfl
  apply WP.spec_mono (visit_exact tiles start (emptyEmission laws) prepare (modelEmit laws)
    Emission.rows hvalid hprepare emitTrace)
  rintro ⟨_, result⟩ ⟨_, events⟩
  have eventKeys : ((structureEvents (tiles.val.map expectedRow)).map Prod.fst).Nodup :=
    (emitted_keys tiles.val).nodup unique
  have exactEvents : structureEvents result.rows = structureEvents (tiles.val.map expectedRow) := by
    simpa [emptyEmission, structureEvents] using events
  have exactLookup := lookup_from_empty_unique laws _ key eventKeys
  rw [result.reached, exactEvents, exactLookup]
  cases findStructure (structureEvents (tiles.val.map expectedRow)) key <;> exact ⟨rfl, rfl⟩

#print axioms lookup_from_empty_unique
#print axioms findStructure_of_event
#print axioms lookup_after_materialization
#print axioms emitted_keys

end StructureLookupModel
