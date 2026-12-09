import RangeArithmetic
import CapitalPremises
import RngSampleProof
import RngConstructorProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.dotnet_rng PolyfishRandom
open CapitalContract CapitalBinding CapitalPremises

namespace ModeledCapitalSampling

def draw (rng : DotNetRandom) (lo hi : Nat) : Result (Nat × DotNetRandom) := do
  let (raw, next) ← rng.internal_sample
  ok (lo + RangeArithmetic.scaledOffset raw.val.toNat (hi - lo), next)

theorem draw_spec (rng : DotNetRandom) (valid : Valid rng) (lo hi : Nat) (h : lo < hi) :
    draw rng lo hi ⦃ result => lo ≤ result.1 ∧ result.1 < hi ∧ Valid result.2 ⦄ := by
  unfold draw
  apply WP.spec_bind (internal_sample_bounds rng valid)
  rintro ⟨raw, next⟩ ⟨h0, hmax, hNext⟩
  change 0 ≤ raw.val at h0
  change raw.val < 2147483647 at hmax
  change Valid next at hNext
  have within := RangeArithmetic.scaledOffset_lt_span raw.val.toNat (hi - lo)
    (by unfold RangeArithmetic.mbig; omega) (by omega)
  exact (WP.spec_ok _).mpr ⟨by omega, by omega, hNext⟩

def flattenClassify (kind : Fin 6) (players : Std.Usize) (x y : Nat) : Result (Option Std.I32) := do
  let row ← i32 y * i32 (width kind)
  let idx ← row + i32 x
  mapgen.capital_spawn_quadrant idx (i32 (width kind)) players

def DrawContract (sample : DotNetRandom → Nat → Nat → Result (Nat × DotNetRandom)) : Prop :=
  ∀ (rng : DotNetRandom) (lo hi : Nat), Valid rng → lo < hi →
    sample rng lo hi ⦃ result => lo ≤ result.1 ∧ result.1 < hi ∧ Valid result.2 ⦄

def drawClassify (sample : DotNetRandom → Nat → Nat → Result (Nat × DotNetRandom))
    (rng : DotNetRandom) (kind : Fin 6) (players : Std.Usize)
    (qx qy : Fin (side (playerBucket players))) : Result (Option Std.I32 × DotNetRandom) := do
  let w := width kind
  let s := side (playerBucket players)
  let xr ← mapgen.capital_axis_range (i32 qx.val) (i32 (w / s)) (i32 w)
  let yr ← mapgen.capital_axis_range (i32 qy.val) (i32 (w / s)) (i32 w)
  let (x, next) ← sample rng xr.start.val.toNat xr.end.val.toNat
  let (y, final) ← sample next yr.start.val.toNat yr.end.val.toNat
  let quadrant ← flattenClassify kind players x y
  ok (quadrant, final)

theorem drawClassify_recovers_quadrant
    (sample : DotNetRandom → Nat → Nat → Result (Nat × DotNetRandom))
    (sampleSpec : DrawContract sample) (rng : DotNetRandom) (valid : Valid rng)
    (kind : Fin 6) (players : Std.Usize) (qx qy : Fin (side (playerBucket players))) :
    drawClassify sample rng kind players qx qy ⦃ result =>
      result.1 = some (i32 (qy.val * side (playerBucket players) + qx.val)) ∧ Valid result.2 ⦄ := by
  obtain ⟨xr, xResult, xStart, xEnd, xStartLo, xSpan, _, _⟩ :=
    extracted_axis_premises kind players qx
  obtain ⟨yr, yResult, yStart, yEnd, yStartLo, ySpan, _, _⟩ :=
    extracted_axis_premises kind players qy
  simp only [drawClassify, xResult, yResult, bind_ok]
  apply WP.spec_bind (sampleSpec rng xr.start.val.toNat xr.end.val.toNat valid (by omega))
  rintro ⟨x, next⟩ ⟨xl, xh, nextValid⟩
  apply WP.spec_bind (sampleSpec next yr.start.val.toNat yr.end.val.toNat nextValid (by omega))
  rintro ⟨y, final⟩ ⟨yl, yh, finalValid⟩
  have fx : fits (width kind) (side (playerBucket players)) qx.val x := by
    rw [xStart] at xl
    rw [xEnd] at xh
    simpa [fits] using And.intro xl xh
  have fy : fits (width kind) (side (playerBucket players)) qy.val y := by
    rw [yStart] at yl
    rw [yEnd] at yh
    simpa [fits] using And.intro yl yh
  have actual := sampled_checked_construction kind players qx qy x y fx fy
  change flattenClassify kind players x y = _ at actual
  simp [actual, finalValid, bind_ok]

theorem seededDrawClassify_recovers_quadrant (seed : Std.I32) (kind : Fin 6)
    (players : Std.Usize) (qx qy : Fin (side (playerBucket players))) :
    (do let rng ← DotNetRandom.new seed; drawClassify draw rng kind players qx qy) ⦃ result =>
      result.1 = some (i32 (qy.val * side (playerBucket players) + qx.val)) ∧ Valid result.2 ⦄ := by
  apply WP.spec_bind (new_valid seed)
  intro rng valid
  exact drawClassify_recovers_quadrant draw
    (fun r lo hi hv hh => draw_spec r hv lo hi hh) rng valid kind players qx qy

#print axioms ModeledCapitalSampling.draw_spec
#print axioms ModeledCapitalSampling.drawClassify_recovers_quadrant
#print axioms ModeledCapitalSampling.seededDrawClassify_recovers_quadrant

end ModeledCapitalSampling
