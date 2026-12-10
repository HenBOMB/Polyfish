import CapitalFairnessProof
import CapitalResourceSquaresProof

open Aeneas Aeneas.Std Result
open polyfish.mapgen PolyfishGeometry PolyfishVillagePruning VillageWrites

namespace CapitalFairness

theorem preserves_selected_villages {Draw Tag PhaseDraw : Type}
    (drawInst : core.ops.function.Fn Unit (Draw × Usize) (Draw × Usize))
    (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (center width score maxScore : I32)
    (terrain : polyfish.types.TerrainType) (draw : Draw) (tagState : Tag) (valid : Draw → Prop)
    (tileCount : I32) (profile : polyfish.mapgen.placement.MapgenProfile)
    (phaseInput : Slice GenTile) (land : Slice Bool) (settlements : Slice I32)
    (phaseValid : PhaseDraw → Prop) (phaseOutput : Slice GenTile × Slice I32 × PhaseDraw)
    (capital : Fin settlements.length)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hcenter : on_board width center)
    (hmap : (map.length : Int) = width.val * width.val)
    (hscore : score.val ≤ I32.max - 4) (hmax : maxScore.val < I32.max)
    (hvalid : valid draw)
    (hdraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call () (state, len) ⦃ r => r.2.val < len.val ∧ valid r.1 ⦄)
    (htag : makeTag.call tagState () ⦃ _ => True ⦄)
    (hindex : center.val = (capital.val : Int))
    (hcapital : settlements.val[capital.val]'capital.isLt = 2#i32)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile phaseInput land settlements phaseValid phaseOutput) :
    fairness.inject drawInst makeTag map center width score maxScore terrain draw () tagState ⦃ result =>
      result.2.length = map.length ∧ valid result.1 ∧
      ∃ (initial remaining : alloc.vec.Vec I32) (chosen : List I32),
        remaining.val = [] ∧ PruningTrace profile width initial chosen remaining ∧
        recorded phaseInput finishedTile chosen phaseOutput.1 ∧
        recorded settlements (fun _ => 1#i32) chosen phaseOutput.2.1 ∧
        ∀ selected ∈ chosen, ∀ pos : Nat, (pos : Int) = selected.val →
          result.2.val[pos]? = map.val[pos]? ⦄ := by
  have hgeometry := square_indices_correct center 2#i32 width hw (by decide) hcenter
  have hexcludes := CapitalResourceSquares.excludes_selected_villages tileCount width 2#i32 center
    profile phaseInput land settlements phaseValid phaseOutput capital hw (by decide) hcenter hindex hcapital hphase
  obtain ⟨sites, hsites, initial, remaining, chosen, hempty, htrace, htiles, hsettlements, houtside⟩ :=
    WP.spec_exists (WP.spec_and hgeometry hexcludes)
  apply WP.spec_mono (inject_preserves_outside drawInst makeTag map center width score maxScore terrain
    draw tagState valid hw hcenter hmap hscore hmax hvalid hdraw htag)
  intro result ⟨hframe, hv⟩
  refine ⟨hframe.1, hv, initial, remaining, chosen, hempty, htrace, htiles, hsettlements, ?_⟩
  intro selected hselected pos hpos
  apply hframe.2 pos
  change Int.ofNat pos = selected.val at hpos
  rw [hpos]
  intro hin
  change _ = squareSites center.val 2 width.val at hsites
  rw [← hsites] at hin
  obtain ⟨index, hmem, hinEq⟩ := List.mem_map.mp hin
  have heq : index = selected := IScalar.eq_of_val_eq hinEq
  exact houtside selected hselected (heq ▸ hmem)

#print axioms preserves_selected_villages

end CapitalFairness
