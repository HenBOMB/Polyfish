import CertifiedRange
import StarfishProof

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng polyfish.mapgen PolyfishRandom

namespace Starfish

private def productionDraw : core.ops.function.FnMut DotNetRandom I32 I32 where
  FnOnceInst := {call_once := fun rng count => Prod.fst <$> CapturedFloatRange.nextRange rng 0#i32 count}
  call_mut := fun rng count => CapturedFloatRange.nextRange rng 0#i32 count

theorem place_seeded_preserves_tagged {Neighbors Tag : Type}
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String) (map : Slice GenTile) (tileCount starfishCount : I32)
    (rng : DotNetRandom) (neighbors : Neighbors) (tagState : Tag)
    (hcount : 0 < tileCount.val) (hmap : (map.length : Int) = tileCount.val) (hvalid : Valid rng)
    (hneighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < tileCount.val → neighborsInst.call neighbors (current, index) ⦃ _ => True ⦄)
    (htag : tagInst.call tagState () ⦃ _ => True ⦄) :
    starfish.place productionDraw neighborsInst tagInst map tileCount starfishCount rng neighbors tagState ⦃ result =>
      frame map result.1 ∧ Valid result.2 ⦄ := by
  refine place_preserves_tagged productionDraw neighborsInst tagInst map tileCount starfishCount
    rng neighbors tagState Valid hmap hvalid ?_ hneighbors htag
  intro current hv
  have hzero : (0#i32 : I32).val = 0 := by decide
  apply WP.spec_mono (PolyfishBinary64.nextRange_positive current hv 0#i32 tileCount (hzero.symm ▸ hcount))
  intro result h
  exact ⟨⟨hzero ▸ h.1, h.2.1⟩, h.2.2⟩

#print axioms place_seeded_preserves_tagged

end Starfish
