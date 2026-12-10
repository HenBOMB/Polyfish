import CapitalResourceSquaresProof
import OuterVillageRng
import PrimaryTrimSquare

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng polyfish.mapgen PolyfishGeometry PolyfishRandom PolyfishVillagePruning VillageWrites

namespace PrimaryTrim

private def productionDraw : core.ops.function.FnMut DotNetRandom Usize Usize where
  FnOnceInst := {call_once := fun rng len => Prod.fst <$> OuterVillage.nextIndex rng len}
  call_mut := OuterVillage.nextIndex

theorem trim_seeded_preserves_selected {Match PhaseDraw : Type}
    (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (map : Slice GenTile) (center width tileCount : I32) (matcher : Match) (rng : DotNetRandom)
    (profile : polyfish.mapgen.placement.MapgenProfile) (phaseInput : Slice GenTile) (land : Slice Bool)
    (settlements : Slice I32) (phaseValid : PhaseDraw → Prop) (phaseOutput : Slice GenTile × Slice I32 × PhaseDraw)
    (capital : Fin settlements.length)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hcenter : on_board width center)
    (hmap : (map.length : Int) = width.val * width.val) (hvalid : Valid rng)
    (hmatch : ∀ tag, matchInst.call matcher tag ⦃ _ => True ⦄)
    (hindex : center.val = (capital.val : Int)) (hcapital : settlements.val[capital.val]'capital.isLt = 2#i32)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile phaseInput land settlements phaseValid phaseOutput) :
    trim_resources.trim_primary matchInst productionDraw map center width matcher rng ⦃ result =>
      result.1.length = map.length ∧ Valid result.2 ∧
      ∃ (initial remaining : alloc.vec.Vec I32) (chosen : List I32),
        remaining.val = [] ∧ PruningTrace profile width initial chosen remaining ∧
        recorded phaseInput finishedTile chosen phaseOutput.1 ∧
        recorded settlements (fun _ => 1#i32) chosen phaseOutput.2.1 ∧
        ∀ selected ∈ chosen, ∀ pos : Nat, (pos : Int) = selected.val →
          result.1.val[pos]? = map.val[pos]? ⦄ := by
  have hgeometry := square_indices_correct center 1#i32 width hw (by decide) hcenter
  have hexcludes := CapitalResourceSquares.excludes_selected_villages tileCount width 1#i32 center
    profile phaseInput land settlements phaseValid phaseOutput capital hw (by decide) hcenter hindex hcapital hphase
  obtain ⟨sites, hsites, initial, remaining, chosen, hempty, htrace, htiles, hsettlements, houtside⟩ :=
    WP.spec_exists (WP.spec_and hgeometry hexcludes)
  have hmatchTotal (pos : Nat) (_ : (pos : Int) ∈ squareSites center.val 1 width.val) (tile : GenTile)
      (_ : map.val[pos]? = some tile) : matchInst.call matcher tile.above ⦃ b => b = true → True ⦄ :=
    WP.spec_mono (hmatch tile.above) (fun _ _ _ => trivial)
  apply WP.spec_mono (trim_preserves matchInst productionDraw map center width matcher rng Valid (fun _ => True)
    hw hcenter hmap hvalid OuterVillage.nextIndex_valid hmatchTotal)
  intro result ⟨hframe, hv⟩
  refine ⟨hframe.1, hv, initial, remaining, chosen, hempty, htrace, htiles, hsettlements, ?_⟩
  intro selected hselected pos hpos
  apply hframe.2 pos
  rintro ⟨hin, _⟩
  rw [hpos] at hin
  change _ = squareSites center.val 1 width.val at hsites
  rw [← hsites] at hin
  obtain ⟨index, hmem, hinEq⟩ := List.mem_map.mp hin
  have heq : index = selected := IScalar.eq_of_val_eq hinEq
  exact houtside selected hselected (heq ▸ hmem)

#print axioms trim_seeded_preserves_selected

end PrimaryTrim
