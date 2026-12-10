import RuinPassProof
import CertifiedRange

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng polyfish.mapgen PolyfishRandom

namespace RuinPass

private def productionDraw : core.ops.function.FnMut DotNetRandom I32 I32 where
  FnOnceInst := {call_once := fun rng count => Prod.fst <$> CapturedFloatRange.nextRange rng 0#i32 count}
  call_mut := fun rng count => CapturedFloatRange.nextRange rng 0#i32 count

theorem place_seeded_preserves_settled_tiles {Neighbors Tag : Type}
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × Slice I32 × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (tileCount ruinCount waterLimit : I32)
    (rng : DotNetRandom) (neighbors : Neighbors) (tagState : Tag)
    (hcount : 0 < tileCount.val) (hmap : (map.length : Int) = tileCount.val)
    (hsettlements : (settlements.length : Int) = tileCount.val) (hvalid : Valid rng)
    (hneighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < tileCount.val → neighborsInst.call neighbors (current, settlements, index) ⦃ _ => True ⦄)
    (htag : tagInst.call tagState () ⦃ _ => True ⦄) :
    ruins.place productionDraw neighborsInst tagInst map settlements tileCount ruinCount
      waterLimit rng neighbors tagState ⦃ result =>
      preservesSettledTiles map result.1 settlements ∧ Valid result.2 ⦄ := by
  refine place_preserves_settled_tiles productionDraw neighborsInst tagInst map settlements tileCount
    ruinCount waterLimit rng neighbors tagState Valid hmap hsettlements hvalid ?_ hneighbors htag
  intro current hcurrent
  have hzero : (0#i32 : I32).val = 0 := by decide
  apply WP.spec_mono (PolyfishBinary64.nextRange_positive current hcurrent 0#i32 tileCount (hzero.symm ▸ hcount))
  intro result h
  exact ⟨⟨hzero ▸ h.1, h.2.1⟩, h.2.2⟩

#print axioms place_seeded_preserves_settled_tiles

end RuinPass
