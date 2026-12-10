import StructureMaterializationProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.mapgen.materialize
open StructureMaterializationProof

namespace MaterializationKeys

theorem visit_emits_stored_keys (tiles : alloc.vec.Vec GenTile) (prepareStart : Prepare) (emitStart : Emit)
    (prepare : core.ops.function.FnMut Prepare GenTile Prepared)
    (emit : core.ops.function.FnMut Emit (GenTile × Prepared × Option states.StructureState) Unit)
    (rows : Emit → List Row)
    (hvalid : ∀ tile ∈ tiles.val, validTag tile)
    (hprepare : ∀ state tile, prepare.call_mut state tile ⦃ _ => True ⦄)
    (hemit : ∀ state tile payload value,
      emit.call_mut state (tile, payload, value) ⦃ r => rows r.2 = rows state ++ [(tile, value)] ⦄) :
    visit_materialization prepare emit tiles prepareStart emitStart ⦃ result =>
      (rows result.2).map (fun row => row.1.idx.val) =
        (rows emitStart).map (fun row => row.1.idx.val) ++ tiles.val.map (fun tile => tile.idx.val) ⦄ := by
  apply WP.spec_mono (visit_exact tiles prepareStart emitStart prepare emit rows hvalid hprepare hemit)
  intro result h
  rw [h.1, List.map_append, List.map_map]
  rfl

#print axioms visit_emits_stored_keys

end MaterializationKeys
