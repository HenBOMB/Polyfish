import CapturedFloatRange
import RngSampleProof

set_option backward.do.legacy true

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng PolyfishRandom

namespace PolyfishNextFloat

def narrow (value : Float.Model) : Float32.Model :=
  let rounded := match value.unpack with
    | .finite sign mantissa exponent _ =>
        Float.Model.UnpackedFloat.round .binary32 sign mantissa exponent
    | special => special
  Float32.Model.pack rounded

def nextFloatModel (rng : DotNetRandom) : Result (Float32.Model × DotNetRandom) := do
  let (value, updated) ← CapturedFloatRange.sample rng
  ok (narrow value.toModel, updated)

theorem nextFloat_valid (rng : DotNetRandom) (valid : Valid rng) :
    nextFloatModel rng ⦃ r => Valid r.2 ⦄ := by
  unfold nextFloatModel CapturedFloatRange.sample
  have bounds := internal_sample_bounds rng valid
  generalize hs : rng.internal_sample = result at bounds ⊢
  cases result using Result.cases with
  | ret outcome =>
    rcases outcome with ⟨raw, updated⟩
    simpa [bind_ok, WP.spec_ok] using ((WP.spec_ok (raw, updated)).mp bounds).2.2
  | vis effect k => simp at bounds
  | div => simp at bounds

theorem exact_state_projection (rng : DotNetRandom) :
    (do let (_, updated) ← nextFloatModel rng; ok updated) =
    (do let (_, updated) ← rng.internal_sample; ok updated) := by
  unfold nextFloatModel CapturedFloatRange.sample
  simp only [bind_tc_eq, Aeneas.Std.bind_assoc]
  apply congrArg (Aeneas.Std.bind rng.internal_sample)
  funext ⟨raw, updated⟩
  let value := CapturedFloatRange.signedToF64 raw *
    (Float.ofBits 0x3ff0000000000000 / CapturedFloatRange.signedToF64 MBIG)
  change Aeneas.Std.bind (ok (value, updated)) (fun first =>
    Aeneas.Std.bind (ok (narrow first.1.toModel, first.2)) (fun second => ok second.2)) = ok updated
  simp only [bind_ok]

theorem maximum_integer_sample_rounds_to_one :
    (narrow (Float.Model.mul (Float.Model.ofNat 2147483646)
      (Float.Model.div (Float.Model.ofNat 1) (Float.Model.ofNat 2147483647)))).toBits =
      0x3f800000 := by decide

#print axioms nextFloat_valid
#print axioms exact_state_projection
#print axioms maximum_integer_sample_rounds_to_one

end PolyfishNextFloat
