import Lean

namespace PolyfishBinary64

open Float.Model
open Float.Model.UnpackedFloat

set_option maxHeartbeats 4000000

private theorem unpack_sign_pack_components {spec : Format} {sign exponent mantissa} :
    unpackSign (packComponents spec sign exponent mantissa) = sign.toBitVec := by
  ext i hi
  have : i = 0 := by omega
  subst i
  have h : ¬ spec.mantissaBitsWithoutImplicit + spec.exponentBits <
      spec.mantissaBitsWithoutImplicit := by omega
  simp [unpackSign, packComponents, BitVec.getElem_append, Nat.add_comm, h]

theorem unpack_pack_positive_normal (m : Nat) (e : Int)
    (hmlo : 2^52 ≤ m) (hmhi : m < 2^53) (helo : -1074 ≤ e) (hehi : e ≤ 971) :
    (Float.Model.pack (.finite .positive m e (by omega))).unpack =
      .finite .positive m e (by omega) := by
  have hlog : m.log2 = 52 := (Nat.log2_eq_iff (by omega)).2 ⟨hmlo, hmhi⟩
  let bias := (e + 1023 + 52).toNat
  have biasLow : 1 ≤ bias := by dsimp [bias]; omega
  have biasHigh : bias < 2047 := by dsimp [bias]; omega
  have pack_eq : pack .binary64 (.finite .positive m e (by omega)) =
      packComponents .binary64 .positive (BitVec.ofNat 11 bias) (BitVec.ofNat 52 m) := by
    change (if 2048 ≤ bias + 1 then packedInfinity .binary64 .positive else
      if m.log2 + 1 = 53 then
        packComponents .binary64 .positive (BitVec.ofNat 11 bias) (BitVec.ofNat 52 m)
      else packComponents .binary64 .positive 0 (BitVec.ofNat 52 m)) = _
    rw [ite_eq_right (by omega), hlog, ite_eq_left (by decide : 52 + 1 = 53)]
  have expVal : (BitVec.ofNat 11 bias).toNat = bias := by
    simp [Nat.mod_eq_of_lt (by omega : bias < 2^11)]
  have nonInf : BitVec.ofNat 11 bias ≠ -1#11 := by
    intro h
    have := congrArg BitVec.toNat h
    rw [expVal] at this
    change bias = 2047 at this
    omega
  have nonZero : BitVec.ofNat 11 bias ≠ 0#11 := by
    intro h
    have := congrArg BitVec.toNat h
    rw [expVal] at this
    change bias = 0 at this
    omega
  have mantVal : (1#1 ++ BitVec.ofNat 52 m).toNat = m := by
    rw [BitVec.toNat_append_eq_mul_add]
    simp only [BitVec.toNat_ofNat, Nat.reducePow]
    omega
  change UnpackedFloat.unpack .binary64 (UnpackedFloat.pack .binary64 (.finite .positive m e (by omega))) = _
  rw [pack_eq]
  simp only [UnpackedFloat.unpack, unpackMantissa_packComponents, unpackExponent_packComponents,
    unpack_sign_pack_components]
  rw [ite_eq_right nonInf, ite_eq_right nonZero]
  have e_eq : (bias : Int) - 1075 = e := by dsimp [bias]; omega
  exact UnpackedFloat.finite.injEq .. |>.mpr ⟨rfl, mantVal, by rw [expVal]; exact e_eq⟩

theorem shifted_mantissa (em : ExtendedMantissa) (k : Nat) :
    (em >>> k).mantissa = em.mantissa / 2^k := by
  induction k with
  | zero => simp [HShiftRight.hShiftRight, Nat.repeat]
  | succ k ih =>
    change (em >>> k).mantissa / 2 = _
    rw [ih, Nat.div_div_eq_div_mul, Nat.pow_succ]

theorem rounded_mantissa_bounds (em : ExtendedMantissa) :
    em.mantissa ≤ em.roundedMantissa ∧ em.roundedMantissa ≤ em.mantissa + 1 := by
  rcases em with ⟨m, round, sticky⟩
  cases round <;> cases sticky <;>
    simp [ExtendedMantissa.roundedMantissa, ExtendedMantissa.accuracy, Accuracy.roundToNearestEven] <;> omega

private theorem target_exponent_normal (mantissa : Nat) (exponent : Int)
    (bound : -1074 ≤ (mantissa.log2 : Int) + exponent - 52) :
    Format.binary64.targetExponent (totalExponent mantissa exponent) =
      (mantissa.log2 : Int) + exponent - 52 := by
  change max (↑mantissa.log2 + 1 + exponent - 53) (-1074) = _
  omega

theorem shift_to_exponent_mantissa (m : Nat) (e t : Int) :
    (shiftToExponent m e .exact t).1.mantissa = m / 2^(t - e).toNat := by
  unfold shiftToExponent
  rw [shifted_mantissa]
  rfl

private def positiveOrZero (m : Nat) (e : Int) : UnpackedFloat :=
  if h : m = 0 then .zero .positive else .finite .positive m e (Nat.pos_of_ne_zero h)

theorem first_rounded_bounds (m : Nat) (e : Int)
    (hlo : 52 ≤ m.log2) (he : -1074 ≤ e) :
    let k := m.log2 - 52
    let q := (shiftToTargetExponent .binary64 m e .exact).1.roundedMantissa
    m / 2^k ≤ q ∧ q ≤ m / 2^k + 1 := by
  dsimp only
  unfold shiftToTargetExponent
  rw [target_exponent_normal m e (by omega)]
  have eq : ((m.log2 : Int) + e - 52 - e).toNat = m.log2 - 52 := by omega
  have limits := rounded_mantissa_bounds (shiftToExponent m e .exact (↑m.log2 + e - 52)).1
  rw [shift_to_exponent_mantissa, eq] at limits
  exact limits

theorem normal_round_result (n : Nat) (e : Int) (hlog : 52 ≤ n.log2) (he : -1074 ≤ e) :
    let k := n.log2 - 52
    ∃ (m : Nat) (p : Int) (hm : 0 < m),
      roundWithAccuracy .binary64 .positive n e .exact = .finite .positive m p hm ∧
      2^52 ≤ m ∧ m < 2^53 ∧ (p = e + k ∨ p = e + k + 1) ∧
      n / 2^k * 2^k ≤ m * 2^(p-e).toNat ∧ m * 2^(p-e).toNat ≤ n + n / 2^52 := by
  dsimp only
  let k := n.log2 - 52
  let stage := shiftToTargetExponent .binary64 n e .exact
  let q := stage.1.roundedMantissa
  have nz : n ≠ 0 := by
    intro h
    subst n
    simp at hlog
  have ilog := (Nat.log2_eq_iff nz).1 (show n.log2 = n.log2 from rfl)
  have poweq : 52 + k = n.log2 := by dsimp [k]; omega
  have scalePos : 0 < 2^k := Nat.two_pow_pos _
  have floorlo : 2^52 ≤ n / 2^k := by
    apply (Nat.le_div_iff_mul_le scalePos).2
    rw [← Nat.pow_add, poweq]
    exact ilog.1
  have floorhi : n / 2^k < 2^53 := by
    apply (Nat.div_lt_iff_lt_mul scalePos).2
    rw [← Nat.pow_add]
    rw [show 53 + k = n.log2 + 1 by omega]
    exact ilog.2
  have qb := first_rounded_bounds n e hlog he
  change n / 2^k ≤ q ∧ q ≤ n / 2^k + 1 at qb
  have qlo : 2^52 ≤ q := by omega
  have qhi : q ≤ 2^53 := by omega
  have stageExp : stage.2 = e + k := by
    unfold stage shiftToTargetExponent
    rw [target_exponent_normal n e (by omega)]
    simp only [shiftToExponent]
    have : ((n.log2 : Int) + e - 52 - e).toNat = k := by dsimp [k]; omega
    rw [this]
  have realLo := Nat.mul_le_mul_right (2^k) qb.1
  have realHi : q * 2^k ≤ n + n / 2^52 := by
    have u := Nat.mul_le_mul_right (2^k) qb.2
    rw [Nat.add_mul, Nat.one_mul] at u
    have base := Nat.div_mul_le_self n (2^k)
    have error : 2^k ≤ n / 2^52 := by
      apply (Nat.le_div_iff_mul_le (by decide : 0 < 2^52)).2
      rw [Nat.mul_comm, ← Nat.pow_add, poweq]
      exact ilog.1
    omega
  have secondShift (x : Nat) (hlo : (52 : Int) ≤ x.log2) :
      (shiftToTargetExponent .binary64 x (e+k) .exact).2 =
        e + k + (x.log2 - 52 : Nat) := by
    unfold shiftToTargetExponent
    rw [target_exponent_normal x (e+k) (by omega)]
    simp only [shiftToExponent]
    have : ((x.log2 : Int) + (e + k) - 52 - (e + k)).toNat = x.log2 - 52 := by omega
    rw [this]
  have secondMantissa (x : Nat) (hlo : (52 : Int) ≤ x.log2) :
      (shiftToTargetExponent .binary64 x (e+k) .exact).1.mantissa =
        x / 2^(x.log2 - 52) := by
    unfold shiftToTargetExponent
    rw [target_exponent_normal x (e+k) (by omega), shift_to_exponent_mantissa]
    have : ((x.log2 : Int) + (e + k) - 52 - (e + k)).toNat = x.log2 - 52 := by omega
    rw [this]
  let final := shiftToTargetExponent .binary64 q stage.2 .exact
  have reduction : roundWithAccuracy .binary64 .positive n e .exact =
      positiveOrZero final.1.mantissa final.2 := rfl
  rw [reduction]
  unfold final
  rw [stageExp]
  by_cases carry : q = 2^53
  · have lq : q.log2 = 53 := by rw [carry]; decide
    rw [secondMantissa q (by omega), secondShift q (by omega), lq]
    have mant : q / 2^(53-52) = 2^52 := by rw [carry]
    rw [mant]
    refine ⟨2^52, e + k + 1, by decide, ?_, by decide, by decide, Or.inr rfl, ?_, ?_⟩
    · simp [positiveOrZero]
    all_goals
      have exponent : (e + k + 1 - e).toNat = k + 1 := by omega
      have scale : 2^52 * 2^(k+1) = q * 2^k := by
        calc
          _ = (2^52 * 2) * 2^k := by rw [Nat.pow_succ 2 k]; ac_rfl
          _ = q * 2^k := by rw [carry]
      rw [exponent, scale]
      assumption
  · have lq : q.log2 = 52 := (Nat.log2_eq_iff (by omega)).2 ⟨qlo, by omega⟩
    rw [secondMantissa q (by omega), secondShift q (by omega), lq]
    simp only [Nat.sub_self, Nat.pow_zero, Nat.div_one, Int.natCast_zero, Int.add_zero]
    refine ⟨q, e + k, by omega, ?_, qlo, by omega, Or.inl rfl, ?_, ?_⟩
    · simp [positiveOrZero, Nat.ne_of_gt (show 0 < q by omega)]
    all_goals
      have exponent : (e + k - e).toNat = k := by omega
      rw [exponent]
      assumption

theorem unpack_ofNat_positive_exact (n : Nat) (hn : 0 < n) (hlarge : n.log2 ≤ 52) :
    let s := 52 - n.log2
    (Float.Model.ofNat n).unpack =
      .finite .positive (n * 2^s) (-(s : Int)) (Nat.mul_pos hn (Nat.two_pow_pos s)) := by
  dsimp only
  let s := 52 - n.log2
  let m := n * 2^s
  let e : Int := -(s : Int)
  have hs : s ≤ 52 := by dsimp [s]; omega
  have sum : n.log2 + s = 52 := by dsimp [s]; omega
  have logarithm := (Nat.log2_eq_iff (by omega : n ≠ 0)).1 (show n.log2 = n.log2 from rfl)
  have hlo : 2^52 ≤ m := by
    calc
      2^52 = 2^(n.log2+s) := congrArg (2 ^ ·) sum.symm
      _ = 2^n.log2 * 2^s := Nat.pow_add ..
      _ ≤ m := Nat.mul_le_mul_right _ logarithm.1
  have hhi : m < 2^53 := by
    have sum' : n.log2 + 1 + s = 53 := by omega
    calc
      m < 2^(n.log2+1) * 2^s := Nat.mul_lt_mul_of_pos_right logarithm.2 (Nat.two_pow_pos _)
      _ = 2^(n.log2 + 1 + s) := (Nat.pow_add ..).symm
      _ = 2^53 := congrArg (2 ^ ·) sum'
  have hm : 0 < m := by omega
  have hlog : m.log2 = 52 := (Nat.log2_eq_iff (by omega)).2 ⟨hlo, hhi⟩
  have step1 : Format.binary64.targetExponent (totalExponent n 0) = e := by
    rw [target_exponent_normal n 0 (by omega)]
    dsimp [e]
    omega
  have step2 : Format.binary64.targetExponent (totalExponent m e) = e := by
    rw [target_exponent_normal m e (by dsimp [e]; omega), hlog]
    omega
  have shifted : decreaseExponent n 0 e = (m, e) := by
    have toNat : (0 - e).toNat = s := by dsimp [e]; omega
    unfold decreaseExponent
    rw [toNat]
    change (n <<< s, 0 - (s : Int)) = _
    rw [Nat.shiftLeft_eq]
    simp [m, e]
  have hround : UnpackedFloat.round .binary64 .positive n 0 = .finite .positive m e hm := by
    unfold UnpackedFloat.round
    rw [step1]
    change (match decreaseExponent n 0 e with
      | (mantissa, exponent) => roundWithAccuracy .binary64 .positive mantissa exponent .exact) = _
    rw [shifted]
    change roundWithAccuracy .binary64 .positive m e .exact = _
    have noShift : shiftToTargetExponent .binary64 m e .exact = (⟨m, false, false⟩, e) := by
      unfold shiftToTargetExponent
      rw [step2]
      simp [shiftToExponent, ExtendedMantissa.ofMantissaAndAccuracy, HShiftRight.hShiftRight,
        Nat.repeat]
    unfold roundWithAccuracy
    rw [noShift]
    simp [ExtendedMantissa.roundedMantissa, ExtendedMantissa.accuracy,
      Accuracy.roundToNearestEven, noShift, Nat.ne_of_gt hm]
  have hunpacked : UnpackedFloat.ofNat .binary64 n = .finite .positive m e hm := by
    unfold UnpackedFloat.ofNat UnpackedFloat.ofInt normalize
    have hcompare : compare (n : Int) 0 = .gt := by simp [Int.compare_eq_gt, hn]
    simpa [hcompare] using hround
  change (Float.Model.pack (UnpackedFloat.ofNat .binary64 n)).unpack = _
  rw [hunpacked]
  exact unpack_pack_positive_normal m e hlo hhi (by dsimp [e]; omega) (by dsimp [e]; omega)

end PolyfishBinary64

#print axioms PolyfishBinary64.unpack_pack_positive_normal
#print axioms PolyfishBinary64.shifted_mantissa
#print axioms PolyfishBinary64.rounded_mantissa_bounds
#print axioms PolyfishBinary64.first_rounded_bounds
#print axioms PolyfishBinary64.normal_round_result
#print axioms PolyfishBinary64.unpack_ofNat_positive_exact
