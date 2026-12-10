import GeometryUniversal
import BoardVillagePlacementProof

open Aeneas Aeneas.Std Result
open polyfish.mapgen PolyfishGeometry PolyfishVillagePruning VillageWrites

namespace CapitalResourceSquares

private theorem distance_of_square_site (center radius width site : Int)
    (hw : 0 < width) (hr : 0 ≤ radius) (hsite : site ∈ squareSites center radius width) :
    distance site center width ≤ radius := by
  obtain ⟨y, x, hy, hx, hylo, hyhi, hxlo, hxhi, rfl⟩ :=
    (mem_squareSites center radius width site hr).mp hsite
  have hcolumn : (y * width + x) % width = x := by
    rw [Int.add_comm]
    simp [Int.emod_eq_of_lt hx.1 hx.2]
  have hrow : (y * width + x) / width = y := by
    rw [Int.add_comm, Int.mul_comm y width, Int.add_mul_ediv_left _ _ (by omega : width ≠ 0),
      Int.ediv_eq_zero_of_lt hx.1 hx.2, zero_add]
  unfold distance
  rw [hcolumn, hrow]
  exact max_le (abs_le.mpr ⟨by omega, by omega⟩) (abs_le.mpr ⟨by omega, by omega⟩)

theorem excludes_selected_villages {Draw : Type}
    (tileCount width radius center : I32) (profile : polyfish.mapgen.placement.MapgenProfile)
    (map : Slice GenTile) (land : Slice Bool) (settlements : Slice I32) (valid : Draw → Prop)
    (result : Slice GenTile × Slice I32 × Draw) (capital : Fin settlements.length)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hr : 0 ≤ radius.val ∧ radius.val ≤ 2)
    (hcenter : on_board width center) (hindex : center.val = (capital.val : Int))
    (hcapital : settlements.val[capital.val]'capital.isLt = 2#i32)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile map land settlements valid result) :
    polyfish.functions.get_square_indices center radius width ⦃ sites =>
      ∃ (initial remaining : alloc.vec.Vec I32) (chosen : List I32),
        remaining.val = [] ∧ PruningTrace profile width initial chosen remaining ∧
        recorded map finishedTile chosen result.1 ∧
        recorded settlements (fun _ => 1#i32) chosen result.2.1 ∧
        ∀ selected ∈ chosen, selected ∉ sites.val ⦄ := by
  obtain ⟨initial, remaining, chosen, _, hempty, htrace, _, _, hchosen, htiles, hsettlements, _⟩ := hphase
  apply WP.spec_mono (square_indices_correct center radius width hw ⟨hr.1, by omega⟩ hcenter)
  intro sites hsites
  refine ⟨initial, remaining, chosen, hempty, htrace, htiles, hsettlements, ?_⟩
  intro selected hselected hin
  have hsite : selected.val ∈ squareSites center.val radius.val width.val :=
    hsites ▸ List.mem_map_of_mem hin
  have hupper := distance_of_square_site center.val radius.val width.val selected.val hw.1 hr.1 hsite
  have hlower := (hchosen selected hselected).2.2 capital hcapital
  change center.val = Int.ofNat capital.val at hindex
  rw [← hindex] at hlower
  omega

#print axioms excludes_selected_villages

end CapitalResourceSquares
