import VillageEligibilityProof
import InitialCandidatesProof

open Aeneas Aeneas.Std Result
open polyfish.mapgen polyfish.mapgen.placement PolyfishVillagePruning

namespace VillageEligibility

def boardEligibility (profile : MapgenProfile) (width : I32) (map : Slice GenTile) (land : Slice Bool)
    (settlements : Slice I32) (raw : Int) : Prop :=
  ∃ (index : I32) (tile : GenTile) (landAt : Bool),
    index.val = raw ∧ map.val[raw.toNat]? = some tile ∧ land.val[raw.toNat]? = some landAt ∧
      eligible profile index width tile.terrain_type landAt settlements

noncomputable def boardEligibilityFlag (profile : MapgenProfile) (width : I32) (map : Slice GenTile) (land : Slice Bool)
    (settlements : Slice I32) (raw : Int) : Bool :=
  @decide (boardEligibility profile width map land settlements raw) (Classical.propDecidable _)

private abbrev keep := village_eligibility.collect.closure.Insts.CoreOpsFunctionFnTupleI32Bool

private theorem actual_callback (profile : MapgenProfile) (index width : I32) (map : Slice GenTile)
    (land : Slice Bool) (settlements : Slice I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hi : on_board width index)
    (hmap : (map.length : Int) = width.val * width.val)
    (hland : (land.length : Int) = width.val * width.val)
    (hsettlements : (settlements.length : Int) = width.val * width.val) :
    keep.call (profile, width, map, land, settlements) index =
      .ok (boardEligibilityFlag profile width map land settlements index.val) := by
  have h : keep.call (profile, width, map, land, settlements) index ⦃ result =>
      result = true ↔ boardEligibility profile width map land settlements index.val ⦄ := by
    open village_eligibility.collect.closure.Insts in
    unfold keep CoreOpsFunctionFnTupleI32Bool CoreOpsFunctionFnTupleI32Bool.call
    simp only [lift, bind_ok]
    have hcap : width.val * width.val ≤ 900 := by
      nlinarith [mul_nonneg (by omega : 0 ≤ width.val) (by omega : 0 ≤ 30 - width.val)]
    have hi0 := hi.1
    have hil := hi.2
    have hcast : (IScalar.hcast .Usize index).val = index.val.toNat := by
      have hfit : index.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
      have heq : ((IScalar.hcast .Usize index).val : Int) = index.val := by
        simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize index ⟨hi0, hfit⟩
      omega
    have hbMap : (IScalar.hcast .Usize index).val < map.length := by omega
    have hbLand : (IScalar.hcast .Usize index).val < land.length := by omega
    apply WP.spec_bind (Slice.index_usize_spec map (IScalar.hcast .Usize index) hbMap)
    intro tile ht
    apply WP.spec_bind (Slice.index_usize_spec land (IScalar.hcast .Usize index) hbLand)
    intro landAt hl
    apply WP.spec_mono (candidate_exact profile index width tile.terrain_type landAt settlements hw hi hsettlements)
    intro result hresult
    have hm : map.val[index.val.toNat]? = some tile := by rw [← hcast, List.getElem?_eq_getElem hbMap, ht]
    have hlandAt : land.val[index.val.toNat]? = some landAt := by rw [← hcast, List.getElem?_eq_getElem hbLand, hl]
    rw [hresult]
    constructor
    · intro accepted
      exact ⟨index, tile, landAt, rfl, hm, hlandAt, accepted⟩
    · rintro ⟨i, t, l, heq, htile, hl', accepted⟩
      have hi' : i = index := (IScalar.eq_equiv i index).mpr heq
      have ht' : tile = t := by simpa [hm] using htile
      have hland' : landAt = l := by simpa [hlandAt] using hl'
      simpa only [hi', ← ht', ← hland'] using accepted
  generalize keep.call (profile, width, map, land, settlements) index = result at h ⊢
  cases result using Result.cases with
  | ret b =>
    apply congrArg Result.ok
    apply Bool.eq_iff_iff.mpr
    exact ((WP.spec_ok b).mp h).trans (by simp [boardEligibilityFlag])
  | vis effect k => simp at h
  | div => simp at h

theorem collect_board_exact (tileCount width : I32) (profile : MapgenProfile) (map : Slice GenTile)
    (land : Slice Bool) (settlements : Slice I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (map.length : Int) = tileCount.val) (hland : (land.length : Int) = tileCount.val)
    (hsettlements : (settlements.length : Int) = tileCount.val) :
    village_eligibility.collect tileCount width profile map land settlements ⦃ candidates =>
      candidates.val.map IScalar.val = OuterVillage.eligibleIndices
        (boardEligibilityFlag profile width map land settlements) tileCount.val.toNat ⦄ := by
  have htileBounds : 0 ≤ tileCount.val ∧ tileCount.val ≤ 900 := by
    rw [htiles]
    have hnonnegative : 0 ≤ width.val := by omega
    exact ⟨mul_nonneg hnonnegative hnonnegative, by
      nlinarith [mul_nonneg hnonnegative (by omega : 0 ≤ 30 - width.val)]⟩
  unfold village_eligibility.collect
  apply OuterVillage.collect_exact keep (profile, width, map, land, settlements) tileCount _ htileBounds
  intro index hi0 hil
  exact actual_callback profile index width map land settlements hw ⟨hi0, htiles ▸ hil⟩
    (hmap.trans htiles) (hland.trans htiles) (hsettlements.trans htiles)

theorem collected_clearance (tileCount width : I32) (profile : MapgenProfile) (map : Slice GenTile)
    (land : Slice Bool) (settlements : Slice I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (map.length : Int) = tileCount.val) (hland : (land.length : Int) = tileCount.val)
    (hsettlements : (settlements.length : Int) = tileCount.val) :
    village_eligibility.collect tileCount width profile map land settlements ⦃ candidates =>
      ∀ index ∈ candidates.val, clearance profile index width settlements ⦄ := by
  apply WP.spec_mono (collect_board_exact tileCount width profile map land settlements hw htiles hmap hland hsettlements)
  intro chosen hchosen index hindex
  have hmem : index.val ∈ chosen.val.map IScalar.val := List.mem_map_of_mem hindex
  rw [hchosen] at hmem
  have hflag := (List.mem_filter.mp hmem).2
  obtain ⟨i, tile, l, heq, htile, hl, accepted⟩ : boardEligibility profile width map land settlements index.val := by
    simpa [boardEligibilityFlag] using hflag
  have hi : i = index := (IScalar.eq_equiv i index).mpr heq
  subst i
  exact accepted.2.2.2.2

theorem collected_capital_clearance (tileCount width : I32) (profile : MapgenProfile) (map : Slice GenTile)
    (land : Slice Bool) (settlements : Slice I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (map.length : Int) = tileCount.val) (hland : (land.length : Int) = tileCount.val)
    (hsettlements : (settlements.length : Int) = tileCount.val) :
    village_eligibility.collect tileCount width profile map land settlements ⦃ candidates =>
      ∀ index ∈ candidates.val, ∀ capital : Fin settlements.length,
        settlements.val[capital.val]'capital.isLt = 2#i32 →
        3 ≤ distance index.val (Int.ofNat capital.val) width.val ⦄ := by
  apply WP.spec_mono (collected_clearance tileCount width profile map land settlements hw htiles hmap hland hsettlements)
  intro _ hclear index hi capital hcapital
  have h := hclear index hi capital
  simpa [clearAt, hcapital, threshold] using h

#print axioms collect_board_exact
#print axioms collected_clearance
#print axioms collected_capital_clearance

end VillageEligibility
