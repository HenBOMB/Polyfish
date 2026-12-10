module
prelude
public import Expected
import Anneal.MirSymExec
import Init.Data.Nat.Lemmas
import Init.Omega
import Init.RCases

namespace Proof

open Trusted.MirAst Trusted.MirSemantics
open Anneal.MirSymExec Anneal.MirTotal Anneal.MirWp

private def indexVar : SymScalar := .var 0 .i32 true
private def countVar : SymScalar := .var 1 .i32 true
private def argumentsTemplate : List SymVal := [.scalar indexVar, .scalar countVar]

private def returnTemplate : SymVal :=
  .scalar (.binOp .sub (.binOp .sub countVar (.lit (Spec.signed32 (BitVec.ofNat 128 1)))) indexVar)

private theorem runSubtractions :
    symRunSteps Captured.body_0 32 (symEntry Captured.body_0 argumentsTemplate) =
      .ret returnTemplate := rfl

private def environment (index count : BitVec 128) : SymEnv
  | 0 => .scalar (Spec.signed32 index)
  | _ => .scalar (Spec.signed32 count)

private theorem evaluatedArguments (index count : BitVec 128)
    (validIndex : truncateBits .i32 index = index)
    (validCount : truncateBits .i32 count = count) :
    argumentsTemplate.map (SymVal.eval (environment index count)) =
      [.scalar (Spec.signed32 index), .scalar (Spec.signed32 count)] := by
  simp only [argumentsTemplate, List.map_cons, List.map_nil, SymVal.eval, SymScalar.eval,
    indexVar, countVar, environment, Spec.signed32, truncateBitsComp_eq, validIndex, validCount]

private theorem bitsValue {n : Nat} (bound : n ≤ 900) :
    (BitVec.ofNat 128 n).toNat = n := by
  change n % (2 ^ 128) = n
  exact Nat.mod_eq_of_lt (by omega)

private theorem truncated {n : Nat} (bound : n ≤ 900) :
    truncateBits .i32 (BitVec.ofNat 128 n) = BitVec.ofNat 128 n := by
  apply truncateBits_of_toNat_lt
  rw [bitsValue bound]
  change n < 4294967296
  omega

private theorem decoded {n : Nat} (bound : n ≤ 900) :
    decodeScalar ⟨.i32, true, BitVec.ofNat 128 n⟩ = Int.ofNat n := by
  have fits : (BitVec.ofNat 128 n).toNat < intWidthHalfModulus .i32 := by
    rw [bitsValue bound]
    change n < 2147483648
    omega
  rw [decodeScalar_signed_of_lt_half fits, bitsValue bound]

private theorem scalarSub {a b : Nat} (ordered : b ≤ a) (bounded : a ≤ 900) :
    evalBinOpComp .sub (.scalar ⟨.i32, true, BitVec.ofNat 128 a⟩)
      (.scalar ⟨.i32, true, BitVec.ofNat 128 b⟩) =
        .ok (.scalar ⟨.i32, true, BitVec.ofNat 128 (a - b)⟩) := by
  rw [evalBinOpComp_eq]
  dsimp only [evalBinOp]
  rw [ite_bool_false (b := BinOp.sub.isShift) rfl,
    ite_bool_false (b := !(IntWidth.beq .i32 .i32 && (true == true))) rfl]
  rw [decoded bounded, decoded (by omega : b ≤ 900)]
  dsimp only [evalArithOp]
  simp only [truncateScalar_signed_eq, Bool.false_and, Bool.and_false,
    BinOp.isUnchecked, BinOp.isOverflowing, ite_eq_right (by decide : ¬ false = true)]
  have subtract : Int.ofNat a - Int.ofNat b = Int.ofNat (a - b) := (Int.ofNat_sub ordered).symm
  rw [subtract]
  have encoded : truncateBits .i32 (bvOfInt 128 (Int.ofNat (a - b))) =
      BitVec.ofNat 128 (a - b) := by
    apply bitVec_eq_of_toNat_eq
    rw [truncateBits_bvOfInt_ofNat_toNat, bitsValue (by omega : a - b ≤ 900)]
    change (a - b) % 4294967296 = a - b
    exact Nat.mod_eq_of_lt (by omega)
  rw [encoded] <;> rfl

private theorem evaluatedResult {index count : Nat} (inBounds : index < count)
    (countBound : count ≤ 900) :
    returnTemplate.eval (environment (BitVec.ofNat 128 index) (BitVec.ofNat 128 count)) =
      Spec.value (count - 1 - index) := by
  simp only [returnTemplate, SymVal.eval, SymScalar.eval, countVar, indexVar,
    environment, Spec.signed32, truncateBitsComp_eq, truncated countBound,
    truncated (by omega : index ≤ 900), truncated (by decide : 1 ≤ 900)]
  rw [scalarSub (a := count) (b := 1) (by omega) countBound]
  dsimp only
  rw [scalarSub (a := count - 1) (b := index) (by omega) (by omega)] <;> rfl

private theorem returnsIndex {count index : Nat} (inBounds : index < count)
    (countBound : count ≤ 900) : Spec.returns Captured.program count index (count - 1 - index) := by
  have idxBits := truncated (by omega : index ≤ 900)
  have countBits := truncated countBound
  have argsEq := evaluatedArguments _ _ idxBits countBits
  have valid : ValidEntryArgs Captured.body_0 [Spec.value index, Spec.value count] := by
    change checkArgsMatch _ [.int .i32 true, .int .i32 true] = true
    exact checkArgsMatch_cons_iff.mpr ⟨_, _, rfl, checkVal_int_iff.mpr ⟨_, rfl, idxBits⟩,
      checkArgsMatch_cons_iff.mpr ⟨_, _, rfl, checkVal_int_iff.mpr ⟨_, rfl, countBits⟩, rfl⟩⟩
  have validSymbolic := argsEq.symm ▸ valid
  have execution := symRunSteps_entry_behavior (p := Captured.program) (defId := 0)
    rfl rfl (environment _ _) validSymbolic runSubtractions
  rw [argsEq, evaluatedResult inBounds countBound] at execution
  exact ⟨execution.2.2.1, execution.2.2.2.1⟩

private theorem correctness : Spec.tileRotation Captured.program := by
  intro width _ widthBound index inBounds
  let opposite := width * width - 1 - index
  have countBound : width * width ≤ 900 := Nat.mul_le_mul widthBound widthBound
  have oppositeBounds : opposite < width * width := by dsimp [opposite]; omega
  have sum : width * width - 1 - index = width * width - (index + 1) := by omega
  have cancel : width * width - 1 - opposite = index := by dsimp [opposite]; omega
  refine ⟨opposite, oppositeBounds, ?_, ?_, ?_, returnsIndex inBounds countBound, ?_⟩
  · change (width * width - 1 - index) % width = _
    rw [sum, Nat.mul_sub_mod inBounds]
    omega
  · change (width * width - 1 - index) / width = _
    rw [sum, Nat.mul_sub_div index width width inBounds]
    omega
  · change (width * width - 1 - index = index ↔ _)
    omega
  · simpa only [cancel] using returnsIndex oppositeBounds countBound

private theorem covered (args : List Val) (valid : ValidEntryArgs Captured.body_0 args)
    (_ : Captured.body_0.isUnsafe = true → True) :
    ∃ env : SymEnv, argumentsTemplate.map (SymVal.eval env) = args := by
  change checkArgsMatch args [.int .i32 true, .int .i32 true] = true at valid
  obtain ⟨index, rest, rfl, validIndex, valid⟩ := checkArgsMatch_cons_iff.mp valid
  obtain ⟨count, rest, rfl, validCount, empty⟩ := checkArgsMatch_cons_iff.mp valid
  have restEmpty := checkArgsMatch_nil_iff.mp empty
  subst rest
  obtain ⟨index, rfl, indexFits⟩ := checkVal_int_iff.mp validIndex
  obtain ⟨count, rfl, countFits⟩ := checkVal_int_iff.mp validCount
  exact ⟨environment index count, evaluatedArguments _ _ indexFits countFits⟩

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, correctness⟩
  intro id body found
  cases id with
  | zero =>
    have same : Captured.body_0 = body := Option.some.inj found
    subst body
    exact symRun_bodyVerified found rfl (symRunSteps_ret_symRun runSubtractions) covered
  | succ id => cases found

end Proof
