import BoardVillagePlacementProof

open Aeneas Aeneas.Std Result
open polyfish.mapgen PolyfishVillagePruning VillageEligibility VillageArithmetic

namespace LighthouseCorners

private def cornerIndices (w : Int) : List Int := [0, w - 1, w * (w - 1), w * w - 1]

private def cornersBy (wrap : Bool) (width : I32) : Result (Array I32 4#usize) := do
  let last ← subBy wrap width 1#i32
  let bottom ← mulBy wrap width last
  let area ← mulBy wrap width width
  let lastIndex ← subBy wrap area 1#i32
  ok (Array.make 4#usize [0#i32, last, bottom, lastIndex])

theorem corners_exact (width : I32) (hw : 0 < width.val ∧ width.val ≤ 30) :
    lighthouses.corners width ⦃ r => r.val.map IScalar.val = cornerIndices width.val ⦄ := by
  have hnonnegative : 0 ≤ width.val := by omega
  have hleft : 0 ≤ width.val - 1 := by omega
  have hleftUpper : 0 ≤ 30 - width.val := by omega
  have hproduct := Int.mul_nonneg hnonnegative hleft
  have hsquareLower : 1 ≤ width.val * width.val := by nlinarith
  have hsquareUpper : width.val * width.val ≤ 900 := by
    nlinarith [Int.mul_nonneg hnonnegative hleftUpper]
  have hshape : ∃ wrap, lighthouses.corners width = cornersBy wrap width := by
    first
    | exact ⟨false, rfl⟩
    | refine ⟨true, ?_⟩
      simp [lighthouses.corners, cornersBy, subBy, mulBy, lift]
  obtain ⟨wrap, hshape⟩ := hshape
  rw [hshape]
  unfold cornersBy
  apply WP.spec_bind (sub_wp wrap (x := width) (y := 1#i32) (by scalar_tac) (by scalar_tac))
  intro last hlast
  have hl : last.val = width.val - 1 := by scalar_tac
  have hb : width.val * last.val ≤ width.val * width.val := by rw [hl]; nlinarith
  apply WP.spec_bind (mul_wp wrap (x := width) (y := last) (by rw [hl]; scalar_tac) (by scalar_tac))
  intro bottom hbottom
  apply WP.spec_bind (mul_wp wrap (x := width) (y := width) (by scalar_tac) (by scalar_tac))
  intro area harea
  apply WP.spec_bind (sub_wp wrap (x := area) (y := 1#i32) (by scalar_tac) (by scalar_tac))
  intro lastIndex hlastIndex
  simp [cornerIndices, hlast, hbottom, harea, hlastIndex]

private theorem corner_edges (w i : Int) (hw : 0 < w) (hi : i ∈ cornerIndices w) :
    edgeDistance i w = 0 := by
  have hm : 0 ≤ w - 1 := by omega
  have hone : 1 ≤ w := by omega
  have hmlt : w - 1 < w := by omega
  have hmod : (w - 1) % w = w - 1 := Int.emod_eq_of_lt hm hmlt
  have hdiv : (w - 1) / w = 0 := Int.ediv_eq_zero_of_lt hm hmlt
  have hlast : w * w - 1 = (w - 1) + w * (w - 1) := by ring
  simp only [cornerIndices, List.mem_cons, List.not_mem_nil, or_false] at hi
  rcases hi with h | h | h | h
  · rw [h]
    simp [edgeDistance, hone]
  · rw [h]
    simp [edgeDistance, hmod, hdiv, hone]
  · rw [h]
    simp [edgeDistance, Int.mul_ediv_cancel_left _ (by omega : w ≠ 0), hone]
  · rw [h, hlast]
    simp [edgeDistance, Int.add_mul_ediv_left _ _ (by omega : w ≠ 0), hmod, hdiv, hone]

private theorem corner_on_board (w i : Int) (hw : 0 < w) (hi : i ∈ cornerIndices w) :
    0 ≤ i ∧ i < w * w := by
  have hl : 0 ≤ w := by omega
  have hr : 0 ≤ w - 1 := by omega
  have hbottom := Int.mul_nonneg hl hr
  have harea : w ≤ w * w := by nlinarith
  have hrow : w * (w - 1) = w * w - w := by ring
  simp only [cornerIndices, List.mem_cons, List.not_mem_nil, or_false] at hi
  rcases hi with h | h | h | h <;> omega

theorem corners_exclude_village_edges (width : I32) (hw : 0 < width.val ∧ width.val ≤ 30) :
    lighthouses.corners width ⦃ r =>
      ∀ index ∈ r.val, on_board width index ∧
        ∀ profile : polyfish.mapgen.placement.MapgenProfile,
          edgePolicy profile (edgeDistance index.val width.val) = false ⦄ := by
  apply WP.spec_mono (corners_exact width hw)
  intro r h index hi
  have hmem : index.val ∈ cornerIndices width.val := h ▸ List.mem_map_of_mem hi
  refine ⟨corner_on_board width.val index.val hw.1 hmem, ?_⟩
  intro profile
  rw [corner_edges width.val index.val hw.1 hmem]
  cases profile <;> decide

theorem eligible_disjoint_from_corners (width : I32) (profile : polyfish.mapgen.placement.MapgenProfile)
    (map : Slice GenTile) (land : Slice Bool) (settlements : Slice I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) :
    lighthouses.corners width ⦃ r =>
      ∀ index ∈ r.val, on_board width index ∧
        ¬ boardEligibility profile width map land settlements index.val ⦄ := by
  apply WP.spec_mono (corners_exclude_village_edges width hw)
  intro r h index hi
  refine ⟨(h index hi).1, ?_⟩
  intro heligible
  obtain ⟨actual, tile, landAt, hvalue, _, _, hpolicy⟩ := heligible
  have hedge := hpolicy.2.2.2.1
  rw [hvalue, (h index hi).2 profile] at hedge
  contradiction

theorem placement_excludes_lighthouse_corners {Draw : Type}
    (tileCount width : I32) (profile : polyfish.mapgen.placement.MapgenProfile)
    (map : Slice GenTile) (land : Slice Bool) (settlements : Slice I32) (valid : Draw → Prop)
    (result : Slice GenTile × Slice I32 × Draw) (hw : 0 < width.val ∧ width.val ≤ 30)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile map land settlements valid result) :
    lighthouses.corners width ⦃ r =>
      ∀ index ∈ r.val, result.1.val[index.val.toNat]? = map.val[index.val.toNat]? ∧
        result.2.1.val[index.val.toNat]? = settlements.val[index.val.toNat]? ⦄ := by
  obtain ⟨_, _, chosen, _, _, _, _, _, hselected, hmap, hsettlements, _⟩ := hphase
  apply WP.spec_mono (eligible_disjoint_from_corners width profile map land settlements hw)
  intro r h index hi
  obtain ⟨hcorner, hnotEligible⟩ := h index hi
  have hnot : index.val.toNat ∉ chosen.map VillageWrites.Position := by
    intro hmem
    obtain ⟨selected, hmember, hpos⟩ := List.mem_map.mp hmem
    obtain ⟨hboard, heligible, _⟩ := hselected selected hmember
    have heq : selected.val = index.val := by
      have hpositive := hboard.1
      have hnonnegative := hcorner.1
      change selected.val.toNat = index.val.toNat at hpos
      omega
    exact hnotEligible (heq ▸ heligible)
  exact ⟨by simpa only [hnot, ite_false] using hmap.2 index.val.toNat,
    by simpa only [hnot, ite_false] using hsettlements.2 index.val.toNat⟩

#print axioms corners_exact
#print axioms corners_exclude_village_edges
#print axioms eligible_disjoint_from_corners
#print axioms placement_excludes_lighthouse_corners

end LighthouseCorners
