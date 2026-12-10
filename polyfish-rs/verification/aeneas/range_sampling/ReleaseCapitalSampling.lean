import CertifiedRange
import CapitalPremises

open Aeneas Aeneas.Std Result
open polyfish polyfish.dotnet_rng PolyfishRandom
open CapitalContract CapitalBinding CapitalAxisBinding CapitalPremises
open CapturedFloatRange PolyfishBinary64

namespace ReleaseCapitalSampling

theorem captured_release_range_mode : rangeWraps = true := rfl

private theorem wrap_mul_nat (x y : Nat) (hx : x < 2147483648) (hy : y < 2147483648)
    (hxy : x * y < 2147483648) : I32.wrapping_mul (i32 x) (i32 y) = i32 (x * y) := by
  apply IScalar.eq_of_val_eq
  rw [I32.wrapping_mul_val_eq, i32_val x hx, i32_val y hy, i32_val _ hxy, ← Int.natCast_mul]
  apply Int.bmod_eq_of_le
  · change -(2147483648 : Int) ≤ ↑(x * y)
    omega
  · change (↑(x * y) : Int) < 2147483648
    omega

private theorem wrap_add_nat (x y : Nat) (hxy : x + y < 2147483648) :
    I32.wrapping_add (i32 x) (i32 y) = i32 (x + y) := by
  apply IScalar.eq_of_val_eq
  rw [I32.wrapping_add_val_eq, i32_val x (by omega), i32_val y (by omega),
    i32_val _ hxy, ← Int.natCast_add]
  apply Int.bmod_eq_of_le
  · change -(2147483648 : Int) ≤ ↑(x + y)
    omega
  · change (↑(x + y) : Int) < 2147483648
    omega

theorem sampled_wrapping_construction (kind : Fin 6) (players : Usize)
    (qx qy : Fin (side (playerBucket players))) (x y : Nat)
    (hx : fits (width kind) (side (playerBucket players)) qx.val x)
    (hy : fits (width kind) (side (playerBucket players)) qy.val y) :
    let w := width kind
    let s := side (playerBucket players)
    let chosen := I32.wrapping_add (I32.wrapping_mul (i32 y) (i32 w)) (i32 x)
    chosen.val = (y * w + x : Nat) ∧ y * w + x < w * w ∧
      mapgen.capital_spawn_quadrant chosen (i32 w) players =
        ok (some (i32 (qy.val * s + qx.val))) := by
  have ⟨_, xHi, _, yHi, fitsBoard, classified⟩ :=
    sampled_window_roundtrip kind players qx qy x y hx hy
  have wBound := (width_bounds kind).2
  have areaBound := Nat.mul_le_mul wBound wBound
  have indexFits : y * width kind + x < 2147483648 := by omega
  dsimp only
  rw [wrap_mul_nat y (width kind) (by omega) (by omega) (by omega),
    wrap_add_nat _ x indexFits, i32_val _ indexFits]
  exact ⟨rfl, fitsBoard, classified⟩

def drawClassify (rng : DotNetRandom) (kind : Fin 6) (players : Usize)
    (qx qy : Fin (side (playerBucket players))) : Result (Option I32 × DotNetRandom) := do
  let w := width kind
  let s := side (playerBucket players)
  let xr ← mapgen.capital_axis_range (i32 qx.val) (i32 (w / s)) (i32 w)
  let yr ← mapgen.capital_axis_range (i32 qy.val) (i32 (w / s)) (i32 w)
  let (x, next) ← nextRange rng xr.start xr.end
  let (y, final) ← nextRange next yr.start yr.end
  let chosen := I32.wrapping_add (I32.wrapping_mul y (i32 w)) x
  let quadrant ← mapgen.capital_spawn_quadrant chosen (i32 w) players
  ok (quadrant, final)

theorem drawClassify_recovers_quadrant (rng : DotNetRandom) (valid : Valid rng)
    (kind : Fin 6) (players : Usize) (qx qy : Fin (side (playerBucket players))) :
    drawClassify rng kind players qx qy ⦃ result =>
      result.1 = some (i32 (qy.val * side (playerBucket players) + qx.val)) ∧ Valid result.2 ⦄ := by
  obtain ⟨xr, xResult, xStart, xEnd, xStartLo, xSpan, _, xEndHi⟩ :=
    extracted_axis_premises kind players qx
  obtain ⟨yr, yResult, yStart, yEnd, yStartLo, ySpan, _, yEndHi⟩ :=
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
  have wBound := (width_bounds kind).2
  have xEq : i32 x.val.toNat = x := by
    apply IScalar.eq_of_val_eq
    rw [i32_val _ (by omega), Int.toNat_of_nonneg (by omega)]
  have yEq : i32 y.val.toNat = y := by
    apply IScalar.eq_of_val_eq
    rw [i32_val _ (by omega), Int.toNat_of_nonneg (by omega)]
  obtain ⟨_, _, classified⟩ := sampled_wrapping_construction kind players qx qy _ _ fx fy
  rw [xEq, yEq] at classified
  simp [classified, finalValid, bind_ok]

theorem from_seed_recovers_quadrant (seed : I32) (kind : Fin 6)
    (players : Usize) (qx qy : Fin (side (playerBucket players))) :
    (do let rng ← DotNetRandom.new seed; drawClassify rng kind players qx qy) ⦃ result =>
      result.1 = some (i32 (qy.val * side (playerBucket players) + qx.val)) ∧ Valid result.2 ⦄ := by
  apply WP.spec_bind (new_valid seed)
  intro rng valid
  exact drawClassify_recovers_quadrant rng valid kind players qx qy

#print axioms captured_release_range_mode
#print axioms sampled_wrapping_construction
#print axioms drawClassify_recovers_quadrant
#print axioms from_seed_recovers_quadrant

end ReleaseCapitalSampling
