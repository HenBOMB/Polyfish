import AsymmetricTailProof
import LateFeaturesOrder

open Aeneas Aeneas.Std Result
open polyfish.mapgen

namespace LateFeatures

theorem place_preserves_selected
    {Count Draw PhaseDraw RuinNeighbors StarfishNeighbors RuinTag StarfishTag LightTag : Type}
    (countInst : core.ops.function.Fn Count Unit I32)
    (drawInst : core.ops.function.FnMut Draw I32 I32)
    (ruinNeighborsInst : core.ops.function.Fn RuinNeighbors (Slice GenTile × Slice I32 × I32) Bool)
    (starfishNeighborsInst : core.ops.function.Fn StarfishNeighbors (Slice GenTile × I32) Bool)
    (ruinTagInst : core.ops.function.Fn RuinTag Unit String)
    (starfishTagInst : core.ops.function.Fn StarfishTag Unit String)
    (lightTagInst : core.ops.function.Fn LightTag Unit String)
    (map phaseInput : Slice GenTile) (land : Slice Bool) (phaseSettlements : Slice I32)
    (settings : late_features.Settings) (profile : placement.MapgenProfile)
    (count : Count) (starfishCount : I32) (draw : Draw) (valid : Draw → Prop) (phaseValid : PhaseDraw → Prop)
    (phaseOutput : Slice GenTile × Slice I32 × PhaseDraw)
    (ruinNeighbors : RuinNeighbors) (starfishNeighbors : StarfishNeighbors)
    (ruinTag : RuinTag) (starfishTag : StarfishTag) (lightTag : LightTag) (lightValue : String)
    (hw : 0 < settings.width.val ∧ settings.width.val ≤ 30)
    (htiles : settings.tile_count.val = settings.width.val * settings.width.val)
    (hmap : (map.length : Int) = settings.tile_count.val)
    (hphaseMap : (phaseInput.length : Int) = settings.width.val * settings.width.val)
    (hphaseSettlements : (phaseSettlements.length : Int) = settings.width.val * settings.width.val)
    (hphase : BoardVillagePlacement.phaseResult settings.tile_count settings.width profile phaseInput land
      phaseSettlements phaseValid phaseOutput)
    (hcarried : ∀ pos, AsymmetricTail.newlyMarked phaseSettlements phaseOutput.2.1 pos →
      map.val[pos]? = phaseOutput.1.val[pos]?)
    (hwater : settings.max_water_ruins = 0#i32) (hcount : countInst.call count () = ok starfishCount)
    (hvalid : valid draw)
    (hdraw : ∀ rng, valid rng → drawInst.call_mut rng settings.tile_count ⦃ r =>
      (0 ≤ r.1.val ∧ r.1.val < settings.tile_count.val) ∧ valid r.2 ⦄)
    (hruinNeighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < settings.tile_count.val →
        ruinNeighborsInst.call ruinNeighbors (current, phaseOutput.2.1, index) ⦃ _ => True ⦄)
    (hstarfishNeighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < settings.tile_count.val → starfishNeighborsInst.call starfishNeighbors (current, index) ⦃ _ => True ⦄)
    (hruinTag : ruinTagInst.call ruinTag () ⦃ _ => True ⦄)
    (hstarfishTag : starfishTagInst.call starfishTag () ⦃ _ => True ⦄)
    (hlightTag : 114 ≤ settings.version.val → lightTagInst.call lightTag () = .ok lightValue) :
    late_features.place countInst drawInst ruinNeighborsInst starfishNeighborsInst ruinTagInst
      starfishTagInst lightTagInst map phaseOutput.2.1 settings count draw ruinNeighbors starfishNeighbors
      ruinTag starfishTag lightTag ⦃ result =>
        result.1.length = map.length ∧ valid result.2 ∧
        ∀ pos, AsymmetricTail.newlyMarked phaseSettlements phaseOutput.2.1 pos →
          result.1.val[pos]? = phaseOutput.1.val[pos]? ⦄ := by
  rw [place_exact]
  simp only [hwater, hcount, bind_ok]
  exact AsymmetricTail.late_writers_preserve_selected drawInst ruinNeighborsInst starfishNeighborsInst
    ruinTagInst starfishTagInst lightTagInst map phaseInput land phaseSettlements settings.width
    settings.version settings.tile_count settings.ruin_count starfishCount profile draw valid phaseValid
    phaseOutput ruinNeighbors starfishNeighbors ruinTag starfishTag lightTag lightValue hw htiles hmap
    hphaseMap hphaseSettlements hphase hcarried hvalid hdraw hruinNeighbors hstarfishNeighbors
    hruinTag hstarfishTag hlightTag

#print axioms place_preserves_selected

end LateFeatures
