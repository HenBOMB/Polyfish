import CapitalFairnessProof
import OuterVillageRng

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng polyfish.mapgen PolyfishGeometry PolyfishRandom

namespace CapitalFairness

private def drawIndex (input : DotNetRandom × Usize) : Result (DotNetRandom × Usize) := do
  let (pick, state) ← OuterVillage.nextIndex input.1 input.2
  ok (state, pick)

def productionDraw : core.ops.function.Fn Unit (DotNetRandom × Usize) (DotNetRandom × Usize) where
  FnMutInst := {
    FnOnceInst := {call_once := fun _ => drawIndex}
    call_mut := fun _ input => do
      let output ← drawIndex input
      ok (output, ()) }
  call := fun _ => drawIndex

theorem productionDraw_valid (rng : DotNetRandom) (len : Usize)
    (hvalid : Valid rng) (hpos : 0 < len.val) (hsize : len.val ≤ 900) :
    productionDraw.call () (rng, len) ⦃ r => r.2.val < len.val ∧ Valid r.1 ⦄ := by
  unfold productionDraw drawIndex
  apply WP.spec_bind (OuterVillage.nextIndex_valid rng len hvalid hpos hsize)
  rintro ⟨pick, next⟩ hnext
  exact (WP.spec_ok _).mpr hnext

theorem inject_seeded {Tag : Type} (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (center width score maxScore : I32)
    (terrain : polyfish.types.TerrainType) (rng : DotNetRandom) (tagState : Tag)
    (hw : 0 < width.val ∧ width.val ≤ 30)
    (hcenter : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hscore : score.val ≤ I32.max - 4) (hmax : maxScore.val < I32.max)
    (hvalid : Valid rng) (htag : makeTag.call tagState () ⦃ _ => True ⦄) :
    fairness.inject productionDraw makeTag map center width score maxScore terrain rng () tagState ⦃ result =>
      outsideFrame map result.2 (squareSites center.val 2 width.val) ∧ Valid result.1 ⦄ :=
  inject_preserves_outside productionDraw makeTag map center width score maxScore terrain
    rng tagState Valid hw hcenter hmap hscore hmax hvalid productionDraw_valid htag

#print axioms productionDraw_valid
#print axioms inject_seeded

end CapitalFairness
