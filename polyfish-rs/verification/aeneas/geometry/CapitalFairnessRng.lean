import CapitalFairnessProof
import OuterVillageRng

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng polyfish.mapgen PolyfishGeometry PolyfishRandom

namespace CapitalFairness

private def productionDraw : core.ops.function.FnMut DotNetRandom Usize Usize where
  FnOnceInst := {call_once := fun rng len => Prod.fst <$> OuterVillage.nextIndex rng len}
  call_mut := OuterVillage.nextIndex

theorem inject_seeded {Tag : Type} (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (center width score maxScore : I32)
    (terrain : polyfish.types.TerrainType) (rng : DotNetRandom) (tagState : Tag)
    (hw : 0 < width.val ∧ width.val ≤ 30)
    (hcenter : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hscore : score.val ≤ I32.max - 4) (hmax : maxScore.val < I32.max)
    (hvalid : Valid rng) (htag : makeTag.call tagState () ⦃ _ => True ⦄) :
    fairness.inject productionDraw makeTag map center width score maxScore terrain rng tagState ⦃ result =>
      outsideFrame map result.1 (squareSites center.val 2 width.val) ∧ Valid result.2 ⦄ :=
  inject_preserves_outside productionDraw makeTag map center width score maxScore terrain
    rng tagState Valid hw hcenter hmap hscore hmax hvalid OuterVillage.nextIndex_valid htag

#print axioms inject_seeded

end CapitalFairness
