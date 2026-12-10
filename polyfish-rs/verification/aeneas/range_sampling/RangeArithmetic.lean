import Lean

namespace RangeArithmetic

def mbig : Nat := 2147483647
def reciprocalNumerator : Nat := 2147483649
def denominator : Nat := 4611686018427387904

private def roundBit (mantissa residue quantum : Nat) : Nat :=
  if 2 * residue < quantum then 0
  else if quantum < 2 * residue then 1
  else mantissa % 2

/-- Round a nonnegative integer significand to 53 bits, ties to even. -/
def roundSignificand (n : Nat) : Nat :=
  if n < 2^53 then n else
    let unit := 2 ^ (n.log2 - 52)
    let truncated := n / unit
    (truncated + roundBit truncated (n % unit) unit) * unit

private theorem bit_le_one (mantissa residue quantum : Nat) : roundBit mantissa residue quantum ≤ 1 := by
  unfold roundBit
  split <;> try omega
  split <;> omega

private theorem round_le_relative (n : Nat) : roundSignificand n ≤ n + n / 2^52 := by
  unfold roundSignificand
  split
  · omega
  · rename_i h
    have nz : n ≠ 0 := by omega
    have large : 52 ≤ n.log2 := by
      by_cases small : n.log2 < 52
      · have tooSmall := (Nat.log2_lt nz).mp small
        omega
      · omega
    let unit := 2 ^ (n.log2 - 52)
    have unitPos : 0 < unit := Nat.two_pow_pos _
    have unit_le : unit ≤ n / 2^52 := by
      apply (Nat.le_div_iff_mul_le (by decide : 0 < 2^52)).mpr
      dsimp only [unit]
      rw [← Nat.pow_add, Nat.sub_add_cancel large]
      exact ((Nat.log2_eq_iff nz).mp rfl).1
    have floor_le : n / unit * unit ≤ n := by
      rw [Nat.mul_comm]
      exact Nat.mul_div_le n unit
    have bit_le := bit_le_one (n / unit) (n % unit) unit
    change (n / unit + roundBit (n / unit) (n % unit) unit) * unit ≤ _
    rw [Nat.add_mul]
    have bump := Nat.mul_le_mul_right unit bit_le
    rw [Nat.one_mul] at bump
    omega

def firstProduct (sample : Nat) : Nat := roundSignificand (sample * reciprocalNumerator)
def scaledOffset (sample span : Nat) : Nat := roundSignificand (firstProduct sample * span) / denominator

private theorem firstProduct_gap (sample : Nat) (hs : sample < mbig) :
    firstProduct sample ≤ denominator - 2048 := by
  have sampleBound : sample ≤ 2147483646 := by simp [mbig] at hs; omega
  have upper := Nat.mul_le_mul_right reciprocalNumerator sampleBound
  have raw : sample * reciprocalNumerator ≤ 4611686016279904254 := upper
  have round := round_le_relative (sample * reciprocalNumerator)
  have ratio : sample * reciprocalNumerator / 2^52 ≤ 1024 :=
    Nat.div_le_div_right (show sample * reciprocalNumerator ≤ 4611686018427387904 by omega)
  change roundSignificand (sample * reciprocalNumerator) ≤ 4611686018427385856
  omega

theorem scaledOffset_lt_span (sample span : Nat) (hs : sample < mbig) (hspan : 0 < span) :
    scaledOffset sample span < span := by
  unfold scaledOffset
  apply Nat.div_lt_of_lt_mul
  have initial := Nat.mul_le_mul_right span (firstProduct_gap sample hs)
  have exactBound : firstProduct sample * span ≤ span * denominator := by
    rw [Nat.mul_comm span denominator]
    calc
      _ ≤ (denominator - 2048) * span := initial
      _ ≤ denominator * span := Nat.mul_le_mul_right span (Nat.sub_le _ _)
  have round := round_le_relative (firstProduct sample * span)
  have errorBound : firstProduct sample * span / 2^52 ≤ span * 1024 := by
    calc
      _ ≤ span * denominator / 2^52 := Nat.div_le_div_right exactBound
      _ = span * 1024 := by
        change span * (1024 * 2^52) / 2^52 = span * 1024
        rw [← Nat.mul_assoc, Nat.mul_div_cancel _ (by decide)]
  have gap : (denominator - 2048) * span + span * 1024 < span * denominator := by
    rw [Nat.mul_comm (denominator - 2048) span, ← Nat.mul_add]
    exact Nat.mul_lt_mul_of_pos_left (by decide) hspan
  rw [Nat.mul_comm denominator span]
  omega

theorem widths_fit_i64 (start finish : Int)
    (hs : -2147483648 ≤ start) (hf : finish ≤ 2147483647) (hOrder : start < finish) :
    0 < finish - start ∧ finish - start ≤ 4294967295 := by omega

theorem offset_postcondition (start finish offset : Int)
    (hs : -2147483648 ≤ start) (hf : finish ≤ 2147483647)
    (h0 : 0 ≤ offset) (hLimit : offset < finish - start) :
    start ≤ start + offset ∧ start + offset < finish ∧
      -2147483648 ≤ start + offset ∧ start + offset ≤ 2147483647 := by omega

theorem modeled_next_range (sample : Nat) (start finish : Int) (hsample : sample < mbig)
    (hs : -2147483648 ≤ start) (hf : finish ≤ 2147483647) (hOrder : start < finish) :
    let offset : Int := scaledOffset sample (finish - start).toNat
    start ≤ start + offset ∧ start + offset < finish ∧
      -2147483648 ≤ start + offset ∧ start + offset ≤ 2147483647 := by
  have widthPositive : 0 < finish - start := by omega
  have spanPositive : 0 < (finish - start).toNat := by omega
  have within := scaledOffset_lt_span sample (finish - start).toNat hsample spanPositive
  exact offset_postcondition _ _ _ hs hf (by omega) (by omega)

#print axioms scaledOffset_lt_span
#print axioms widths_fit_i64
#print axioms offset_postcondition
#print axioms modeled_next_range

end RangeArithmetic
