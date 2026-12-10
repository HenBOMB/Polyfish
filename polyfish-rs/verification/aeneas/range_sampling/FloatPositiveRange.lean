import FloatRoundBounds
import Binary64Reference

open Float.Model
open Float.Model.UnpackedFloat

namespace PolyfishBinary64

set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

private abbrev K : Nat := 2^52
private abbrev D : Nat := 2^200
private def units (m : Nat) (e : Int) : Nat := m * 2^(e+200).toNat

private theorem units_ofNat (n : Nat) (s : Nat) (hs : s ≤ 200) :
    units (n * 2^s) (-(s : Int)) = n * D := by
  have h : (-(s : Int) + 200).toNat = 200 - s := by omega
  unfold units
  rw [h, Nat.mul_assoc, ← Nat.pow_add, show s + (200-s) = 200 by omega]

private theorem boundedMul (a b : Float.Model) (am bm : Nat) (ae be : Int)
    (ap : 0 < am) (aq : 0 < bm)
    (aBits : a.unpack = .finite .positive am ae ap)
    (bBits : b.unpack = .finite .positive bm be aq)
    (aMin : K ≤ am) (aMax : am < 2^53)
    (bMin : K ≤ bm) (bMax : bm < 2^53)
    (aE : -200 ≤ ae) (bE : -200 ≤ be)
    (eLo : -200 ≤ ae + be) (eHi : ae + be ≤ 900) :
    ∃ (m : Nat) (e : Int) (hm : 0 < m),
      (Float.Model.mul a b).unpack = .finite .positive m e hm ∧
      K ≤ m ∧ m < 2^53 ∧ ae + be + 52 ≤ e ∧ e ≤ ae + be + 54 ∧
      units m e * K * D ≤ units am ae * units bm be * (K+1) := by
  let n := am * bm
  let p := ae + be
  have lo : 2^104 ≤ n := calc
    _ = K*K := by decide
    _ ≤ n := Nat.mul_le_mul aMin bMin
  have hi : n < 2^106 := calc
    n < 2^53 * bm := Nat.mul_lt_mul_of_pos_right aMax aq
    _ < 2^53 * 2^53 := Nat.mul_lt_mul_of_pos_left bMax (by decide)
    _ = 2^106 := by decide
  have npos : n ≠ 0 := by omega
  have ll := (Nat.log2_eq_iff npos).1 (show n.log2 = n.log2 from rfl)
  have lmin : 104 ≤ n.log2 := by
    by_cases h : 104 ≤ n.log2
    · exact h
    exfalso
    have := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : n.log2+1 ≤ 104)
    omega
  have lmax : n.log2 ≤ 105 := by
    by_cases h : n.log2 ≤ 105
    · exact h
    exfalso
    have := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 106 ≤ n.log2)
    omega
  obtain ⟨m, e, hm, rounded, mlo, mhi, exp, _, bound⟩ :=
    normal_round_result n p (by omega) (by unfold p; omega)
  have elo : ae + be + 52 ≤ e := by dsimp [p] at exp; omega
  have ehi : e ≤ ae + be + 54 := by dsimp [p] at exp; omega
  have hx : (Float.Model.mul a b).unpack = .finite .positive m e hm := by
    unfold Float.Model.mul
    rw [aBits, bBits]
    change (Float.Model.pack (roundWithAccuracy .binary64 .positive n p .exact)).unpack = _
    rw [rounded]
    exact unpack_pack_positive_normal m e mlo mhi (by omega) (by omega)
  refine ⟨m, e, hm, hx, mlo, mhi, elo, ehi, ?_⟩
  have hquantum : n / K * K ≤ n := Nat.div_mul_le_self ..
  have qbound : (m * 2^(e-p).toNat) * K ≤ n * (K+1) := by
    have scaled := Nat.mul_le_mul_right K bound
    rw [Nat.add_mul] at scaled
    have rt : n * (K+1) = n*K + n := by rw [Nat.mul_add, Nat.mul_one]
    rw [rt]
    exact Nat.le_trans scaled (Nat.add_le_add_left hquantum (n*K))
  have ex₁ : (e-p).toNat + (p+200).toNat = (e+200).toNat := by dsimp [p]; omega
  have ex₂ : (p+200).toNat + 200 = (ae+200).toNat + (be+200).toNat := by dsimp [p]; omega
  have hunits : units m e * K * D =
      ((m * 2^(e-p).toNat) * K) * (2^(p+200).toNat * D) := by
    unfold units
    rw [← ex₁, Nat.pow_add]
    ac_rfl
  rw [hunits]
  calc
    _ ≤ (n * (K+1)) * (2^(p+200).toNat * D) := Nat.mul_le_mul_right _ qbound
    _ = units am ae * units bm be * (K+1) := by
      unfold units n
      change (am * bm * (K+1)) * (2^(p+200).toNat * 2^200) = _
      rw [← Nat.pow_add, ex₂, Nat.pow_add]
      ac_rfl

private theorem ofNat_normal_units (n : Nat) (positive : 0 < n) (bound : n < 2^32) :
    ∃ (m : Nat) (e : Int) (hm : 0 < m),
      (Float.Model.ofNat n).unpack = .finite .positive m e hm ∧
      K ≤ m ∧ m < 2^53 ∧ -52 ≤ e ∧ e ≤ -21 ∧ units m e = n*D := by
  have nz : n ≠ 0 := by omega
  have hlog : n.log2 < 32 := (Nat.log2_lt nz).2 bound
  let s := 52 - n.log2
  let m := n*2^s
  let e : Int := -(s : Int)
  have hs : s ≤ 52 := by dsimp [s]; omega
  have sum : n.log2 + s = 52 := by dsimp [s]; omega
  have ll := (Nat.log2_eq_iff nz).1 (show n.log2 = n.log2 from rfl)
  have hlo : K ≤ m := calc
    K = 2^(n.log2+s) := congrArg (2 ^ ·) sum.symm
    _ = 2^n.log2 * 2^s := Nat.pow_add ..
    _ ≤ m := Nat.mul_le_mul_right _ ll.1
  have hhi : m < 2^53 := calc
    m < 2^(n.log2+1) * 2^s := Nat.mul_lt_mul_of_pos_right ll.2 (Nat.two_pow_pos _)
    _ = 2^(n.log2+1+s) := (Nat.pow_add ..).symm
    _ = 2^53 := congrArg (2 ^ ·) (by omega)
  exact ⟨m, e, Nat.mul_pos positive (Nat.two_pow_pos _),
    unpack_ofNat_positive_exact n positive (by omega), hlo, hhi,
    by dsimp [e]; omega, by dsimp [e]; omega, units_ofNat n s (by omega)⟩

private theorem truncation_bound (a : Float.Model) (m : Nat) (e : Int) (hm : 0 < m) (span : Nat)
    (bits : a.unpack = .finite .positive m e hm) (elo : -200 ≤ e) (ehi : e ≤ 0)
    (bound : units m e < span*D) (width : span < 2^32) :
    0 ≤ a.toInt64.toInt ∧ a.toInt64.toInt < (span : Int) := by
  let den := 2^(-e).toNat
  have sum : (-e).toNat + (e+200).toNat = 200 := by omega
  have scale : den * 2^(e+200).toNat = D := by unfold den; rw [← Nat.pow_add, sum]
  have hi : m / den < span := by
    apply (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)).2
    apply Nat.lt_of_mul_lt_mul_right (a := 2^(e+200).toNat)
    rwa [Nat.mul_assoc, scale]
  have exactTrunc : roundToInt .positive m e = (m / den : Nat) := by
    unfold roundToInt
    have noShift : decreaseExponent m e 0 = (m,e) := by
      have h : e.toNat = 0 := by omega
      simp [decreaseExponent, h]
    rw [noShift]
    change (↑(shiftToExponent m e .exact 0).1.mantissa : Int) = _
    rw [shift_to_exponent_mantissa]
    simp [den]
  have val : a.toInt64.toInt = (m / den : Nat) := by
    rw [Float.Model.toInt64, bits]
    simp only [UnpackedFloat.toInt64, UnpackedFloat.toInt, exactTrunc]
    apply Int64.toInt_ofIntClamp
    · change -9223372036854775808 ≤ ((m / den : Nat) : Int)
      exact Int.le_trans (by decide : (-9223372036854775808 : Int) ≤ 0) (Int.natCast_nonneg _)
    · change ((m / den : Nat) : Int) ≤ 9223372036854775807
      omega
  rw [val]
  exact ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hi⟩

theorem sample_product_unpack (raw : Nat) (rawBound : raw < 2147483647) :
    let value := Float.Model.mul (Float.Model.ofNat raw) Binary64Reference.reciprocal
    value.unpack = .zero .positive ∨
      ∃ (m : Nat) (e : Int) (hm : 0 < m), value.unpack = .finite .positive m e hm ∧
        2^52 ≤ m ∧ m < 2^53 ∧ -83 ≤ e ∧ e ≤ -50 := by
  dsimp only
  by_cases zero : raw = 0
  · subst raw
    exact Or.inl (by cbv)
  · obtain ⟨am, ae, ap, aBits, aMin, aMax, aELo, aEHi, _⟩ :=
      ofNat_normal_units raw (by omega) (by omega)
    obtain ⟨m, e, hm, bits, mMin, mMax, eLo, eHi, _⟩ :=
      boundedMul (Float.Model.ofNat raw) Binary64Reference.reciprocal am 4503599629467648 ae (-83)
        ap (by decide) aBits Binary64Reference.reciprocal_unpacked aMin aMax (by decide) (by decide)
        (by omega) (by omega) (by omega) (by omega)
    exact Or.inr ⟨m, e, hm, bits, mMin, mMax, by omega, by omega⟩

theorem offset_bounds (raw span : Nat) (rawBound : raw < 2147483647)
    (spanPos : 0 < span) (spanBound : span < 2^32) :
    0 ≤ Binary64Reference.offset raw span ∧
    Binary64Reference.offset raw span < (span : Int) := by
  obtain ⟨bm, be, bp, bBits, bMin, bMax, bELo, bEHi, bUnits⟩ :=
    ofNat_normal_units span spanPos spanBound
  have rBits := Binary64Reference.reciprocal_unpacked
  by_cases zero : raw = 0
  · subst raw
    unfold Binary64Reference.offset
    have zeroBits : (Float.Model.ofNat 0).unpack = .zero .positive := by cbv
    have zeroMul : Float.Model.mul (Float.Model.ofNat 0) Binary64Reference.reciprocal =
        Float.Model.ofNat 0 := by
      unfold Float.Model.mul
      rw [zeroBits, rBits]
      rfl
    rw [zeroMul]
    have zeroMul : Float.Model.mul (Float.Model.ofNat 0) (Float.Model.ofNat span) =
        Float.Model.ofNat 0 := by
      unfold Float.Model.mul
      rw [zeroBits, bBits]
      rfl
    rw [zeroMul]
    change 0 ≤ (0 : Int) ∧ (0 : Int) < (span : Int)
    omega
  · obtain ⟨am, ae, ap, aBits, aMin, aMax, aELo, aEHi, aUnits⟩ :=
      ofNat_normal_units raw (by omega) (by omega)
    let c := 4503599629467648
    let cr := units c (-83)
    let f := Float.Model.mul (Float.Model.ofNat raw) Binary64Reference.reciprocal
    obtain ⟨fm, fe, fp, fBits, fMin, fMax, fELo, fEHi, fBound⟩ :=
      boundedMul (Float.Model.ofNat raw) Binary64Reference.reciprocal am c ae (-83)
        ap (by decide) aBits rBits aMin aMax (by decide) (by decide)
        (by omega) (by omega) (by omega) (by omega)
    change f.unpack = .finite .positive fm fe fp at fBits
    obtain ⟨m, e, hp, mBits, mMin, mMax, mELo, mEHi, mBound⟩ :=
      boundedMul f (Float.Model.ofNat span) fm bm fe be fp bp fBits bBits fMin fMax bMin bMax
        (by omega) (by omega) (by omega) (by omega)
    rw [aUnits] at fBound
    have first : units fm fe * K ≤ raw * cr * (K+1) := by
      apply Nat.le_of_mul_le_mul_right (c := D) _ (by decide)
      calc
        _ ≤ raw * D * cr * (K+1) := fBound
        _ = _ := by ac_rfl
    rw [bUnits] at mBound
    have second : units m e * K ≤ units fm fe * span * (K+1) := by
      apply Nat.le_of_mul_le_mul_right (c := D) _ (by decide)
      calc
        _ ≤ units fm fe * (span * D) * (K+1) := mBound
        _ = _ := by ac_rfl
    have gap : (2147483646 : Nat) * cr * (K+1)^2 < D * K^2 := by decide
    have bound : units m e < span * D := by
      apply Nat.lt_of_mul_lt_mul_right (a := K^2)
      calc
        units m e * K^2 = (units m e * K) * K := by simp [Nat.pow_succ, Nat.mul_assoc]
        _ ≤ (units fm fe * span * (K+1))*K := Nat.mul_le_mul_right K second
        _ = (units fm fe * K) * (span * (K+1)) := by ac_rfl
        _ ≤ (raw * cr * (K+1)) * (span * (K+1)) := Nat.mul_le_mul_right _ first
        _ = raw * (cr * (K+1)^2) * span := by
          rw [show (K+1)^2 = (K+1)*(K+1) by decide]
          ac_rfl
        _ ≤ 2147483646 * (cr * (K+1)^2) * span :=
          Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))
        _ = (2147483646 * cr * (K+1)^2) * span := by ac_rfl
        _ < (D * K^2) * span := Nat.mul_lt_mul_of_pos_right gap spanPos
        _ = (span * D) * K^2 := by ac_rfl
    unfold Binary64Reference.offset
    exact truncation_bound _ m e hp span mBits (by omega) (by omega) bound spanBound

#print axioms offset_bounds
#print axioms sample_product_unpack

end PolyfishBinary64
