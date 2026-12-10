import CertifiedRange
import ModeledCapitalSampling

open Aeneas Aeneas.Std Result
open polyfish polyfish.dotnet_rng PolyfishRandom
open CapitalContract CapitalBinding CapitalPremises
open PolyfishBinary64

namespace CapturedFloatRange

def drawClassify (rng : DotNetRandom) (kind : Fin 6) (players : Std.Usize)
    (qx qy : Fin (side (playerBucket players))) : Result (Option Std.I32 × DotNetRandom) := do
  let w := width kind
  let s := side (playerBucket players)
  let xr ← mapgen.capital_axis_range (i32 qx.val) (i32 (w / s)) (i32 w)
  let yr ← mapgen.capital_axis_range (i32 qy.val) (i32 (w / s)) (i32 w)
  let (x, next) ← nextRange rng xr.start xr.end
  let (y, final) ← nextRange next yr.start yr.end
  let quadrant ← ModeledCapitalSampling.flattenClassify kind players x.val.toNat y.val.toNat
  ok (quadrant, final)

theorem drawClassify_recovers_quadrant (rng : DotNetRandom) (valid : Valid rng)
    (kind : Fin 6) (players : Std.Usize) (qx qy : Fin (side (playerBucket players))) :
    drawClassify rng kind players qx qy ⦃ result =>
      result.1 = some (i32 (qy.val * side (playerBucket players) + qx.val)) ∧ Valid result.2 ⦄ := by
  obtain ⟨xr, xResult, xStart, xEnd, xStartLo, xSpan, _, _⟩ :=
    extracted_axis_premises kind players qx
  obtain ⟨yr, yResult, yStart, yEnd, yStartLo, ySpan, _, _⟩ :=
    extracted_axis_premises kind players qy
  simp only [drawClassify, xResult, yResult, bind_ok]
  apply WP.spec_bind (nextRange_positive rng valid xr.start xr.end (by omega))
  rintro ⟨x, next⟩ ⟨xl, xh, nextValid⟩
  apply WP.spec_bind (nextRange_positive next nextValid yr.start yr.end (by omega))
  rintro ⟨y, final⟩ ⟨yl, yh, finalValid⟩
  change xr.start.val ≤ x.val at xl
  change x.val < xr.end.val at xh
  change yr.start.val ≤ y.val at yl
  change y.val < yr.end.val at yh
  have fx : fits (width kind) (side (playerBucket players)) qx.val x.val.toNat := by
    rw [xStart] at xl
    rw [xEnd] at xh
    unfold fits
    omega
  have fy : fits (width kind) (side (playerBucket players)) qy.val y.val.toNat := by
    rw [yStart] at yl
    rw [yEnd] at yh
    unfold fits
    omega
  have actual := sampled_checked_construction kind players qx qy x.val.toNat y.val.toNat fx fy
  change ModeledCapitalSampling.flattenClassify kind players x.val.toNat y.val.toNat = _ at actual
  simp [actual, finalValid, bind_ok]

theorem from_seed_recovers_quadrant (seed : I32) (kind : Fin 6)
    (players : Usize) (qx qy : Fin (side (playerBucket players))) :
    (do let rng ← DotNetRandom.new seed; drawClassify rng kind players qx qy) ⦃ result =>
      result.1 = some (i32 (qy.val * side (playerBucket players) + qx.val)) ∧ Valid result.2 ⦄ := by
  apply WP.spec_bind (new_valid seed)
  intro rng valid
  exact drawClassify_recovers_quadrant rng valid kind players qx qy

#print axioms drawClassify_recovers_quadrant
#print axioms from_seed_recovers_quadrant

end CapturedFloatRange
