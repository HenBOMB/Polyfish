import InitialCandidatesProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen

namespace SettlementCenters

def positiveCenters (settlements : Slice I32) : List Int :=
  ((List.range settlements.length).filter (fun pos =>
    settlements.val[pos]?.any (fun status => decide (0 < status.val)))).map Int.ofNat

theorem collect_exact (tileCount : I32) (settlements : Slice I32)
    (htiles : 0 ≤ tileCount.val ∧ tileCount.val ≤ 900)
    (hcount : (settlements.length : Int) = tileCount.val) :
    settlement_centers.collect tileCount settlements ⦃ centers =>
      centers.val.map IScalar.val = positiveCenters settlements ⦄ := by
  let eligible (position : Int) :=
    settlements.val[position.toNat]?.any (fun status => decide (0 < status.val))
  unfold settlement_centers.collect
  apply WP.spec_mono (OuterVillage.collect_exact _ settlements tileCount eligible htiles ?_)
  · intro centers hseen
    rw [OuterVillage.eligibleIndices, List.filter_map] at hseen
    simpa [positiveCenters, eligible, Function.comp_def, ← hcount] using hseen
  · intro index hlo hhi
    change settlement_centers.collect.closure.Insts.CoreOpsFunctionFnTupleI32Bool.call
      settlements index = .ok (eligible index.val)
    unfold settlement_centers.collect.closure.Insts.CoreOpsFunctionFnTupleI32Bool.call
    let position := IScalar.hcast .Usize index
    have hmax : index.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
    have hcast : position.val = index.val.toNat := by
      have h := IScalar.hcast_inBounds_spec .Usize index ⟨hlo, hmax⟩
      rw [lift, WP.spec_ok] at h
      scalar_tac
    have hrange : position.val < settlements.length := by omega
    simp only [lift, bind_ok]
    change (do
      let status ← Slice.index_usize settlements position
      (ok (decide (status > 0#i32)) : Result Bool)) = .ok (eligible index.val)
    simp [Slice.index_usize, hrange, eligible, ← hcast, IScalar.lt_equiv]

#print axioms collect_exact

end SettlementCenters
