import StructureTagProof
import StringByteView

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen polyfish.mapgen.materialize

namespace StructureMaterializationProof

abbrev Row := GenTile × Option states.StructureState
abbrev Event := I32 × states.StructureState
abbrev Iterator := alloc.vec.into_iter.IntoIter GenTile

private def remaining (iter : Iterator) : List GenTile := alloc.vec.Vec.val iter

def validTag (tile : GenTile) : Prop :=
  ∀ text ∈ tile.above, text.toByteArray.size ≤ Usize.max

def expectedStructure (tile : GenTile) : Option states.StructureState :=
  tile.above.bind fun text =>
    if fits : text.toByteArray.size ≤ Usize.max then
      (StructureTagProof.expectedType (PolyfishStringView.bytes text fits)).map
        StructureTagProof.defaultStructure
    else none

def expectedRow (tile : GenTile) : Row := (tile, expectedStructure tile)

def structureEvents (trace : List Row) : List Event :=
  trace.filterMap fun (tile, value) => value.map fun state => (tile.idx, state)

private theorem classify_with_original_tag (tile : GenTile) (valid : validTag tile) :
    (match tile.above with
      | none => ok (none, none)
      | some text => do
        let tag ← polyfish.alloc.string.String.as_str text
        let value ← structure_tag.from_tag tag
        ok (tile.above, value)) = ok (tile.above, expectedStructure tile) := by
  cases htag : tile.above with
  | none => simp [expectedStructure, htag]
  | some text =>
      have hbytes : text.utf8ByteSize ≤ Usize.max := valid text (by simp [htag])
      simp [polyfish.alloc.string.String.as_str, PolyfishStringView.view, htag, hbytes,
        StructureTagProof.from_tag_exact, expectedStructure]

private theorem next_empty (iter : Iterator) (empty : remaining iter = []) :
    alloc.vec.into_iter.IteratorIntoIter.next iter = ok (none, iter) := by
  unfold alloc.vec.into_iter.IteratorIntoIter.next
  unfold remaining at empty
  split
  · rfl
  · rename_i head tail step
    rw [empty] at step
    cases step

private theorem next_cons (iter : Iterator) (tile : GenTile) (more : List GenTile)
    (cons : remaining iter = tile :: more) :
    ∃ next : Iterator, remaining next = more ∧
      alloc.vec.into_iter.IteratorIntoIter.next iter = ok (some tile, next) := by
  unfold alloc.vec.into_iter.IteratorIntoIter.next
  unfold remaining at cons
  split
  · rename_i empty
    rw [cons] at empty
    cases empty
  · rename_i head tail step
    have same : head = tile ∧ tail = more := by simpa [cons, eq_comm] using step
    obtain ⟨rfl, rfl⟩ := same
    exact ⟨_, alloc.vec.Vec.from_val _ _, rfl⟩

theorem visit_exact_with_invariant (tiles : alloc.vec.Vec GenTile) (prepareStart : Prepare) (emitStart : Emit)
    (prepare : core.ops.function.FnMut Prepare GenTile Prepared)
    (emit : core.ops.function.FnMut Emit (GenTile × Prepared × Option states.StructureState) Unit)
    (rows : Emit → List Row) (emitInv : Emit → Prop) (initialInv : emitInv emitStart)
    (hvalid : ∀ tile ∈ tiles.val, validTag tile)
    (hprepare : ∀ state tile, prepare.call_mut state tile ⦃ _ => True ⦄)
    (hemit : ∀ state tile payload value, emitInv state →
      emit.call_mut state (tile, payload, value) ⦃ r =>
        rows r.2 = rows state ++ [(tile, value)] ∧ emitInv r.2 ⦄) :
    visit_materialization prepare emit tiles prepareStart emitStart ⦃ r =>
      rows r.2 = rows emitStart ++ tiles.val.map expectedRow ∧
      structureEvents (rows r.2) = structureEvents (rows emitStart) ++
        structureEvents (tiles.val.map expectedRow) ∧ emitInv r.2 ⦄ := by
  let inv (state : Iterator × Prepare × Emit) :=
    (∀ tile ∈ remaining state.1, validTag tile) ∧
      rows state.2.2 ++ (remaining state.1).map expectedRow = rows emitStart ++ tiles.val.map expectedRow ∧
      emitInv state.2.2
  unfold visit_materialization
  have hInto : alloc.vec.IntoIteratorVec.into_iter tiles ⦃ r => r = tiles ⦄ := by
    exact (WP.spec_ok tiles).2 rfl
  apply WP.spec_bind hInto
  intro iter hInit
  subst iter
  unfold visit_materialization_loop
  refine loop.spec_decr_nat (fun (s : Iterator × Prepare × Emit) => (remaining s.1).length)
    inv _ _ _ ?_ ⟨hvalid, rfl, initialInv⟩
  rintro ⟨iter, ps, es⟩ ⟨hRest, hTrace, hInv⟩
  unfold visit_materialization_loop.body
  cases hiter : remaining iter with
  | nil =>
      have traceEnd : rows es = rows emitStart ++ tiles.val.map expectedRow := by
        simpa [hiter] using hTrace
      simp [next_empty iter hiter, bind_ok, WP.spec_ok, structureEvents, traceEnd, hInv]
  | cons tile more =>
      obtain ⟨next, hNext, runNext⟩ := next_cons iter tile more hiter
      simp only [runNext, bind_ok]
      apply WP.spec_bind (hprepare ps tile)
      rintro ⟨payload, ps1⟩ _
      have hTile : validTag tile := hRest tile (by simp [hiter])
      change (do
        let (tag, value) ← match tile.above with
          | none => ok (none, none)
          | some text => do
            let view ← polyfish.alloc.string.String.as_str text
            let value ← structure_tag.from_tag view
            ok (tile.above, value)
        let (_, es1) ← emit.call_mut es ({ tile with above := tag }, payload, value)
        ok (cont (β := Prepare × Emit) (next, ps1, es1))) ⦃ _ => _ ⦄
      rw [classify_with_original_tag tile hTile]
      simp only [bind_ok]
      apply WP.spec_bind (hemit es tile payload (expectedStructure tile) hInv)
      rintro ⟨_, es1⟩ ⟨hRows, hKeep⟩
      change ok (cont (β := Prepare × Emit) (next, ps1, es1)) ⦃ _ => _ ⦄
      simp only [WP.spec_ok]
      refine ⟨⟨?_, ?_, hKeep⟩, ?_⟩
      · intro entry member
        exact hRest entry (by simpa [hiter] using List.mem_cons_of_mem tile (hNext ▸ member))
      · simpa [hiter, hNext, hRows, List.append_assoc, expectedRow] using hTrace
      · simp [hNext]

theorem visit_exact (tiles : alloc.vec.Vec GenTile) (prepareStart : Prepare) (emitStart : Emit)
    (prepare : core.ops.function.FnMut Prepare GenTile Prepared)
    (emit : core.ops.function.FnMut Emit (GenTile × Prepared × Option states.StructureState) Unit)
    (rows : Emit → List Row)
    (hvalid : ∀ tile ∈ tiles.val, validTag tile)
    (hprepare : ∀ state tile, prepare.call_mut state tile ⦃ _ => True ⦄)
    (hemit : ∀ state tile payload value,
      emit.call_mut state (tile, payload, value) ⦃ r => rows r.2 = rows state ++ [(tile, value)] ⦄) :
    visit_materialization prepare emit tiles prepareStart emitStart ⦃ r =>
      rows r.2 = rows emitStart ++ tiles.val.map expectedRow ∧
      structureEvents (rows r.2) = structureEvents (rows emitStart) ++
        structureEvents (tiles.val.map expectedRow) ⦄ := by
  have emitStable : ∀ state tile payload value, True → emit.call_mut state (tile, payload, value) ⦃ r =>
      rows r.2 = rows state ++ [(tile, value)] ∧ True ⦄ := by
    intro state tile payload value _
    exact WP.spec_mono (hemit state tile payload value) (fun _ exactRows => ⟨exactRows, trivial⟩)
  apply WP.spec_mono (visit_exact_with_invariant tiles prepareStart emitStart prepare emit rows
    (fun _ => True) trivial hvalid hprepare emitStable)
  intro result h
  exact ⟨h.1, h.2.1⟩

#print axioms visit_exact
#print axioms visit_exact_with_invariant

end StructureMaterializationProof
