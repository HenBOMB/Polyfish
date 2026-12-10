import BoardVillagePlacementProof
import OuterVillageRng

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng polyfish.mapgen polyfish.mapgen.placement PolyfishRandom

namespace BoardVillagePlacement

private def productionDraw : core.ops.function.FnMut DotNetRandom Usize Usize where
  FnOnceInst := {call_once := fun rng len => Prod.fst <$> OuterVillage.nextIndex rng len}
  call_mut := OuterVillage.nextIndex

theorem place_post_terrain_seeded {Tag : Type} (tagInst : core.ops.function.Fn Tag Unit String)
    (tileCount width : I32) (profile : MapgenProfile)
    (map : Slice GenTile) (land : Slice Bool) (settlements : Slice I32) (rng : DotNetRandom)
    (tagState : Tag)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (map.length : Int) = tileCount.val) (hland : (land.length : Int) = tileCount.val)
    (hsettlements : (settlements.length : Int) = tileCount.val) (hvalid : Valid rng)
    (htag : tagInst.call tagState () = .ok "village") :
    village_writes.place_post_terrain productionDraw tagInst tileCount width profile map land settlements rng tagState
      ⦃ phaseResult tileCount width profile map land settlements Valid ⦄ :=
  place_post_terrain_exact productionDraw tagInst tileCount width profile map land settlements rng tagState
    Valid hw htiles hmap hland hsettlements hvalid OuterVillage.nextIndex_valid htag

#print axioms place_post_terrain_seeded

end BoardVillagePlacement
