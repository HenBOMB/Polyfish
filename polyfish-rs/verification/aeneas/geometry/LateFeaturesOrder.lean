import VillagePruning

open Aeneas Aeneas.Std Result
open polyfish.mapgen

namespace LateFeatures

theorem place_exact {Count Draw RuinNeighbors StarfishNeighbors RuinTag StarfishTag LightTag : Type}
    (countInst : core.ops.function.Fn Count Unit I32)
    (drawInst : core.ops.function.FnMut Draw I32 I32)
    (ruinNeighborsInst : core.ops.function.Fn RuinNeighbors (Slice GenTile × Slice I32 × I32) Bool)
    (starfishNeighborsInst : core.ops.function.Fn StarfishNeighbors (Slice GenTile × I32) Bool)
    (ruinTagInst : core.ops.function.Fn RuinTag Unit String)
    (starfishTagInst : core.ops.function.Fn StarfishTag Unit String)
    (lightTagInst : core.ops.function.Fn LightTag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (settings : late_features.Settings)
    (count : Count) (draw : Draw) (ruinNeighbors : RuinNeighbors) (starfishNeighbors : StarfishNeighbors)
    (ruinTag : RuinTag) (starfishTag : StarfishTag) (lightTag : LightTag) :
    late_features.place countInst drawInst ruinNeighborsInst starfishNeighborsInst ruinTagInst
        starfishTagInst lightTagInst map settlements settings count draw ruinNeighbors starfishNeighbors
        ruinTag starfishTag lightTag = (do
      let (afterRuins, ruinDraw) ← ruins.place drawInst ruinNeighborsInst ruinTagInst map settlements
        settings.tile_count settings.ruin_count settings.max_water_ruins draw ruinNeighbors ruinTag
      let starfishCount ← countInst.call count ()
      let (afterStarfish, finalDraw) ← starfish.place drawInst starfishNeighborsInst starfishTagInst
        afterRuins settings.tile_count starfishCount ruinDraw starfishNeighbors starfishTag
      let afterLights ← lighthouses.place lightTagInst afterStarfish settings.width settings.version lightTag
      ok (afterLights, finalDraw)) := by
  rfl

#print axioms place_exact

end LateFeatures
