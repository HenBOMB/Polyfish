module
prelude
public import Expected
import Anneal.MirSymExecCall
import Init.Data.List.Lemmas
import Init.Omega

namespace Proof

open Trusted.MirAst Trusted.MirSemantics
open Anneal.MirSymExec Anneal.MirSymExecCall Anneal.MirTotal Anneal.MirWp

private def distanceVar : SymScalar := .var 0 .i32 true

private def argumentTemplate (relaxed capital : Bool) : List SymVal :=
  [.scalar distanceVar, .conc (.bool relaxed), .conc (.bool capital)]

private def spacing (relaxed capital : Bool) : Int :=
  if relaxed && !capital then 2 else 3

private def spacingBits (relaxed capital : Bool) : BitVec 128 :=
  BitVec.ofNat 128 (spacing relaxed capital).toNat

private def environment (distance : BitVec 128) : SymEnv :=
  fun _ => .scalar (Spec.signed32 distance)

private def resultTemplate (relaxed capital : Bool) : SymVal :=
  .bool (.cmp .lt distanceVar (.lit (Spec.signed32 (spacingBits relaxed capital))))

-- Each flag pair selects a concrete call path while the distance stays symbolic.
set_option maxHeartbeats 1500000 in
private theorem runComparison (relaxed capital : Bool) :
    symProgRunSteps (entryProgForBody Captured.program 0) 48
      (symProgEntry 0 Captured.body_0 (argumentTemplate relaxed capital)) =
      .ret (resultTemplate relaxed capital) [] := by
  cases relaxed <;> cases capital <;> rfl

private theorem evaluatedArguments (distance : BitVec 128) (relaxed capital : Bool)
    (bitsValid : truncateBits .i32 distance = distance) :
    (argumentTemplate relaxed capital).map (SymVal.eval (environment distance)) =
      Spec.arguments distance relaxed capital := by
  simp only [argumentTemplate, List.map_cons, List.map_nil, SymVal.eval, distanceVar,
    SymScalar.eval, environment, Spec.arguments, Spec.signed32, truncateBitsComp_eq, bitsValid]

private theorem evaluatedResult (distance : BitVec 128) (relaxed capital : Bool)
    (bitsValid : truncateBits .i32 distance = distance) :
    (resultTemplate relaxed capital).eval (environment distance) =
      .bool (decide (decodeScalar (Spec.signed32 distance) < spacing relaxed capital)) := by
  dsimp only [resultTemplate, SymVal.eval, SymBool.eval, distanceVar, SymScalar.eval,
    environment, Spec.signed32]
  simp only [evalBinOpComp_eq, truncateBitsComp_eq, bitsValid] <;>
    cases relaxed <;> cases capital <;> rfl

private theorem comparisonReturns (distance : BitVec 128) (relaxed capital : Bool)
    (bitsValid : truncateBits .i32 distance = distance)
    (valid : ValidEntryArgs Captured.body_0 (Spec.arguments distance relaxed capital)) :
    let entry := entryProgForBody Captured.program 0
    let query : Query := { args := Spec.arguments distance relaxed capital }
    let answer := decide (decodeScalar (Spec.signed32 distance) < spacing relaxed capital)
    WellFormed entry query ∧ Behavior entry query (.returned ⟨.bool answer, ⟨[]⟩⟩) ∧
      ¬ Diverges entry query := by
  have argsEq := evaluatedArguments distance relaxed capital bitsValid
  have valueEq := evaluatedResult distance relaxed capital bitsValid
  have validSymbolic := argsEq.symm ▸ valid
  have result := symProgRunSteps_entry_behavior rfl rfl (environment distance)
    validSymbolic (runComparison relaxed capital) rfl
  rw [argsEq, valueEq] at result
  exact ⟨result.1, result.2.1, result.2.2.1⟩

private theorem validInputs (distance : BitVec 128) (relaxed capital : Bool)
    (bitsValid : truncateBits .i32 distance = distance) :
    ValidEntryArgs Captured.body_0 (Spec.arguments distance relaxed capital) := by
  change checkArgsMatch _ [.int .i32 true, .bool, .bool] = true
  exact checkArgsMatch_cons_iff.mpr ⟨_, _, rfl, checkVal_int_iff.mpr ⟨distance, rfl, bitsValid⟩,
    checkArgsMatch_cons_iff.mpr ⟨_, _, rfl, checkVal_bool_iff.mpr ⟨relaxed, rfl⟩,
      checkArgsMatch_cons_iff.mpr ⟨_, _, rfl, checkVal_bool_iff.mpr ⟨capital, rfl⟩, rfl⟩⟩⟩

private theorem spacingContract (distance : Int) (relaxed capital : Bool) :
    distance < spacing relaxed capital ↔ Spec.blocked distance relaxed capital := by
  cases relaxed <;> cases capital <;> simp [spacing, Spec.blocked] <;> omega

private theorem correctness : Spec.villageSpacing Captured.program := by
  intro distance relaxed capital bitsValid
  let answer := decide (decodeScalar (Spec.signed32 distance) < spacing relaxed capital)
  have comparison := comparisonReturns distance relaxed capital bitsValid
    (validInputs distance relaxed capital bitsValid)
  have correct : answer = true ↔ Spec.blocked (decodeScalar (Spec.signed32 distance)) relaxed capital := by
    simpa only [answer, decide_eq_true_eq] using spacingContract
      (decodeScalar (Spec.signed32 distance)) relaxed capital
  exact ⟨answer, correct, comparison.2⟩

private theorem safeComparison (args : List Val)
    (valid : ValidEntryArgs Captured.body_0 args) :
    WellFormed (entryProgForBody Captured.program 0) { args := args } := by
  change checkArgsMatch args [.int .i32 true, .bool, .bool] = true at valid
  obtain ⟨distance, rest, rfl, distanceValid, restValid⟩ := checkArgsMatch_cons_iff.mp valid
  obtain ⟨relaxed, rest, rfl, relaxedValid, restValid⟩ := checkArgsMatch_cons_iff.mp restValid
  obtain ⟨capital, rest, rfl, capitalValid, empty⟩ := checkArgsMatch_cons_iff.mp restValid
  have restEmpty := checkArgsMatch_nil_iff.mp empty
  subst rest
  obtain ⟨bits, rfl, bitsValid⟩ := checkVal_int_iff.mp distanceValid
  obtain ⟨relaxed, rfl⟩ := checkVal_bool_iff.mp relaxedValid
  obtain ⟨capital, rfl⟩ := checkVal_bool_iff.mp capitalValid
  exact (comparisonReturns bits relaxed capital bitsValid (validInputs bits relaxed capital bitsValid)).1

private theorem safeSpacing (args : List Val)
    (valid : ValidEntryArgs Captured.body_1 args) : Safe Captured.body_1 args := by
  change checkArgsMatch args [.bool, .bool] = true at valid
  obtain ⟨relaxed, rest, rfl, relaxedValid, restValid⟩ := checkArgsMatch_cons_iff.mp valid
  obtain ⟨capital, rest, rfl, capitalValid, empty⟩ := checkArgsMatch_cons_iff.mp restValid
  have restEmpty := checkArgsMatch_nil_iff.mp empty
  subst rest
  obtain ⟨relaxed, rfl⟩ := checkVal_bool_iff.mp relaxedValid
  obtain ⟨capital, rfl⟩ := checkVal_bool_iff.mp capitalValid
  have run : Runs Captured.body_1 24 [.bool relaxed, .bool capital]
      (.scalar (Spec.signed32 (spacingBits relaxed capital))) := by
    cases relaxed <;> cases capital <;> rfl
  exact (run_initial_success run).1

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, correctness⟩
  intro id body found
  cases id with
  | zero =>
    have same : Captured.body_0 = body := Option.some.inj found
    subst body
    exact ⟨found, rfl, fun args valid _ => safeComparison args valid⟩
  | succ id =>
    cases id with
    | zero =>
      have same : Captured.body_1 = body := Option.some.inj found
      subst body
      exact bodyVerified_of_safe found rfl (fun args valid _ => safeSpacing args valid)
    | succ id => cases found

end Proof
