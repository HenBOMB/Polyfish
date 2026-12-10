import CapturedFloatProof
import FloatPositiveRange
import NextFloatProof
import ResourceRollProof

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng PolyfishRandom PolyfishBinary64
open Float.Model Float.Model.UnpackedFloat

set_option backward.do.legacy true

namespace ResourceSample

private theorem unpack_sign_pack_components {spec : Format} {sign exponent mantissa} :
    unpackSign (packComponents spec sign exponent mantissa) = sign.toBitVec := by
  ext i hi
  have : i = 0 := by omega
  subst i
  have h : ¬ spec.mantissaBitsWithoutImplicit + spec.exponentBits <
      spec.mantissaBitsWithoutImplicit := by omega
  simp [unpackSign, packComponents, BitVec.getElem_append, Nat.add_comm, h]

private theorem unpack_positive_binary32 (m : Nat) (e : Int)
    (hmlo : 2^23 ≤ m) (hmhi : m < 2^24) (helo : -54 ≤ e) (hehi : e ≤ -20) :
    (Float32.Model.pack (.finite .positive m e (by omega))).unpack =
      .finite .positive m e (by omega) := by
  have hlog : m.log2 = 23 := (Nat.log2_eq_iff (by omega)).2 ⟨hmlo, hmhi⟩
  let bias := (e + 127 + 23).toNat
  have biasLow : 1 ≤ bias := by dsimp [bias]; omega
  have biasHigh : bias < 255 := by dsimp [bias]; omega
  have pack_eq : pack .binary32 (.finite .positive m e (by omega)) =
      packComponents .binary32 .positive (BitVec.ofNat 8 bias) (BitVec.ofNat 23 m) := by
    change (if 256 ≤ bias + 1 then packedInfinity .binary32 .positive else
      if m.log2 + 1 = 24 then
        packComponents .binary32 .positive (BitVec.ofNat 8 bias) (BitVec.ofNat 23 m)
      else packComponents .binary32 .positive 0 (BitVec.ofNat 23 m)) = _
    rw [ite_eq_right (by omega), hlog, ite_eq_left (by decide : 23 + 1 = 24)]
  have expVal : (BitVec.ofNat 8 bias).toNat = bias := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt]
    omega
  have nonInf : BitVec.ofNat 8 bias ≠ -1#8 := by
    intro h
    have := congrArg BitVec.toNat h
    rw [expVal] at this
    change bias = 255 at this
    omega
  have nonZero : BitVec.ofNat 8 bias ≠ 0#8 := by
    intro h
    have := congrArg BitVec.toNat h
    rw [expVal] at this
    change bias = 0 at this
    omega
  have mantVal : (1#1 ++ BitVec.ofNat 23 m).toNat = m := by
    rw [BitVec.toNat_append_eq_mul_add]
    simp only [BitVec.toNat_ofNat, Nat.reducePow]
    omega
  change UnpackedFloat.unpack .binary32 (pack .binary32 (.finite .positive m e (by omega))) = _
  rw [pack_eq]
  simp only [UnpackedFloat.unpack, unpackMantissa_packComponents, unpackExponent_packComponents,
    unpack_sign_pack_components]
  rw [ite_eq_right nonInf, ite_eq_right nonZero]
  have e_eq : (bias : Int) - 150 = e := by dsimp [bias]; omega
  exact UnpackedFloat.finite.injEq .. |>.mpr ⟨rfl, mantVal, by rw [expVal]; exact e_eq⟩

private theorem targetExponent32 (m : Nat) (e : Int)
    (bound : -149 ≤ (m.log2 : Int) + e - 23) :
    Format.binary32.targetExponent (totalExponent m e) = (m.log2 : Int) + e - 23 := by
  change max (↑m.log2 + 1 + e - 24) (-149) = _
  omega

private theorem round_positive_binary32 (m : Nat) (e : Int)
    (hmlo : 2^52 ≤ m) (hmhi : m < 2^53) (helo : -83 ≤ e) (hehi : e ≤ -50) :
    ∃ (rounded : Nat) (exp : Int) (hpositive : 0 < rounded),
      round .binary32 .positive m e = .finite .positive rounded exp hpositive ∧
        2^23 ≤ rounded ∧ rounded < 2^24 ∧ -54 ≤ exp ∧ exp ≤ -20 := by
  have hlog : m.log2 = 52 := (Nat.log2_eq_iff (by omega)).2 ⟨hmlo, hmhi⟩
  have htarget : Format.binary32.targetExponent (totalExponent m e) = e + 29 := by
    rw [targetExponent32 m e (by rw [hlog]; omega), hlog]
    omega
  have hdecrease : decreaseExponent m e (e + 29) = (m, e) := by
    unfold decreaseExponent
    simp
  let em := (shiftToExponent m e .exact (e + 29)).1
  let q := em.roundedMantissa
  have hshift29 : (e + 29 - e).toNat = 29 := by omega
  have hexp : (shiftToExponent m e .exact (e + 29)).2 = e + 29 := by
    simp [shiftToExponent]
  have hbase : em.mantissa = m / 2^29 := by
    unfold em
    rw [shift_to_exponent_mantissa, hshift29]
  have hround := rounded_mantissa_bounds em
  rw [hbase] at hround
  change m / 2^29 ≤ q ∧ q ≤ m / 2^29 + 1 at hround
  have hlo : 2^23 ≤ q := by omega
  have hhi : q ≤ 2^24 := by omega
  let finish (pair : ExtendedMantissa × Int) : UnpackedFloat :=
    if h : pair.1.mantissa = 0 then .zero .positive
    else .finite .positive pair.1.mantissa pair.2 (Nat.pos_of_ne_zero h)
  have hform : round .binary32 .positive m e = finish (shiftToExponent q (e + 29) .exact
      (Format.binary32.targetExponent (totalExponent q (e + 29)))) := by
    simp only [round, htarget, hdecrease, roundWithAccuracy, shiftToTargetExponent, hexp, finish, q, em]
  rw [hform]
  by_cases hcarry : q = 2^24
  · have hqlog : q.log2 = 24 := by rw [hcarry]; decide
    have hqtarget : Format.binary32.targetExponent (totalExponent q (e + 29)) = e + 30 := by
      rw [targetExponent32 q (e + 29) (by rw [hqlog]; omega), hqlog]
      omega
    rw [hqtarget]
    have hamount : (e + 30 - (e + 29)).toNat = 1 := by omega
    have hmantissa : (shiftToExponent q (e + 29) .exact (e + 30)).1.mantissa = 2^23 := by
      rw [shift_to_exponent_mantissa, hamount, hcarry]
      decide
    have hexponent : (shiftToExponent q (e + 29) .exact (e + 30)).2 = e + 30 := by
      simp [shiftToExponent]
      omega
    refine ⟨2^23, e + 30, by decide, ?_, by decide, by decide, by omega, by omega⟩
    simp only [finish, hmantissa, hexponent, dite_eq_right (by decide : 2^23 ≠ 0)]
  · have hqlog : q.log2 = 23 := (Nat.log2_eq_iff (by omega)).2 ⟨hlo, by omega⟩
    have hqtarget : Format.binary32.targetExponent (totalExponent q (e + 29)) = e + 29 := by
      rw [targetExponent32 q (e + 29) (by rw [hqlog]; omega), hqlog]
      omega
    rw [hqtarget]
    have hmantissa : (shiftToExponent q (e + 29) .exact (e + 29)).1.mantissa = q := by
      simp [shift_to_exponent_mantissa]
    have hexponent : (shiftToExponent q (e + 29) .exact (e + 29)).2 = e + 29 := by
      simp [shiftToExponent]
    refine ⟨q, e + 29, by omega, ?_, hlo, by omega, by omega, by omega⟩
    simp only [finish, hmantissa, hexponent, dite_eq_right (by omega : q ≠ 0)]

theorem next_float_nonnegative_finite (rng : DotNetRandom) (valid : Valid rng) :
    PolyfishNextFloat.nextFloatModel rng ⦃ r => ResourceRoll.NonnegativeFinite r.1 ∧ Valid r.2 ⦄ := by
  unfold PolyfishNextFloat.nextFloatModel
  rw [CapturedFloatRange.sample_generated_normal_form, Aeneas.Std.bind_assoc]
  apply WP.spec_bind (internal_sample_bounds rng valid)
  rintro ⟨raw, updated⟩ ⟨rawLo, rawHi, stillValid⟩
  change 0 ≤ raw.val at rawLo
  change raw.val < 2147483647 at rawHi
  change Valid updated at stillValid
  change (do
    let (value, next) ← ok (CapturedFloatRange.signedToF64 raw * CapturedFloatRange.reciprocal, updated)
    ok (PolyfishNextFloat.narrow value.toModel, next)) ⦃ _ ⦄
  rw [Aeneas.Std.bind_ok]
  apply (WP.spec_ok _).mpr
  refine ⟨?_, stillValid⟩
  change ResourceRoll.NonnegativeFinite (PolyfishNextFloat.narrow
    (CapturedFloatRange.signedToF64 raw * CapturedFloatRange.reciprocal).toModel)
  have castExact : (CapturedFloatRange.signedToF64 raw).toModel = Float.Model.ofNat raw.val.toNat := by
    change Float.Model.ofInt raw.val = Float.Model.ofNat raw.val.toNat
    unfold Float.Model.ofInt Float.Model.ofNat Float.Model.UnpackedFloat.ofNat
    rw [Int.toNat_of_nonneg rawLo]
  have model : (CapturedFloatRange.signedToF64 raw * CapturedFloatRange.reciprocal).toModel =
      Float.Model.mul (Float.Model.ofNat raw.val.toNat) Binary64Reference.reciprocal := by
    change Float.Model.mul (CapturedFloatRange.signedToF64 raw).toModel
      CapturedFloatRange.reciprocal.toModel = _
    rw [castExact]
    unfold CapturedFloatRange.reciprocal MBIG
    rfl
  rw [model]
  have unpack := sample_product_unpack raw.val.toNat (by omega)
  unfold PolyfishNextFloat.narrow
  rcases unpack with zero | ⟨m, e, positive, finite, mlo, mhi, elo, ehi⟩
  · rw [zero]
    exact trivial
  · rw [finite]
    dsimp only
    obtain ⟨rounded, exp, hp, result, roundlo, roundhi, explo, exphi⟩ :=
      round_positive_binary32 m e mlo mhi elo ehi
    rw [result]
    unfold ResourceRoll.NonnegativeFinite
    rw [unpack_positive_binary32 rounded exp roundlo roundhi explo exphi]
    exact trivial

#print axioms next_float_nonnegative_finite

end ResourceSample
