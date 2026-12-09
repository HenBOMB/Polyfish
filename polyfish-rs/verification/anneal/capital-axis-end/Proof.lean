module
prelude
public import Expected
import CapitalAxisRun
import Anneal.MirWp.MarkerCrate
import Init.Data.List.Lemmas
import Init.Omega

namespace Proof

open Trusted.MirAst Trusted.MirSemantics
open Anneal.MirSymExec Anneal.MirTotal Anneal.MirWp

private def argumentsTemplate : List SymVal :=
  [.scalar (.var 0 .i32 true), .scalar (.var 1 .i32 true), .scalar (.var 2 .i32 true), .scalar (.var 3 .i32 true)]

private def quadrant : SymScalar := .var 0 .i32 true
private def quadrantSize : SymScalar := .var 1 .i32 true
private def boardWidth : SymScalar := .var 2 .i32 true
private def number (n : Nat) : SymScalar := .lit (Spec.scalar (BitVec.ofNat 128 n))

private def start : SymScalar := .var 3 .i32 true
private def earliestEnd : SymScalar := .binOp .add start (number 1)
private def insetEnd : SymScalar :=
  .binOp .sub (.binOp .mul (.binOp .add quadrant (number 1)) quadrantSize) (number 2)
private def latestEnd : SymScalar := .binOp .sub boardWidth (number 2)
private def insetLater : SymBool := .cmp .gt insetEnd earliestEnd

private noncomputable def paths : List (SymBool × SymVal) :=
  let insetEarly := SymBool.cmp .lt insetEnd latestEnd
  let earliestEarly := SymBool.cmp .lt earliestEnd latestEnd
  [ (symAndCond insetLater insetEarly, .scalar insetEnd)
  , (symAndCond insetLater (.not insetEarly), .scalar latestEnd)
  , (symAndCond (.not insetLater) earliestEarly, .scalar earliestEnd)
  , (symAndCond (.not insetLater) (.not earliestEarly), .scalar latestEnd) ]

private def slot (value : SymScalar) : SymSlot := .immediate (some (.scalar value))

private def afterFirstClamp (lower : SymScalar) : SymState :=
  { block := 3, stmt := 0
    slots := [.immediate none, slot quadrant, slot quadrantSize, slot boardWidth, slot start,
      slot insetEnd, .dead, .dead, .dead, .dead, slot earliestEnd, .dead, slot lower,
      .immediate none, .dead, .dead, .dead, .dead, .dead, .dead, .dead] }

private def firstClampStates : SymWorkState :=
  ([], [(.not insetLater, afterFirstClamp earliestEnd), (insetLater, afterFirstClamp insetEnd)])

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
private theorem firstClamp :
    CapitalAxisRun.advance Captured.body_0 31 ([], [(.lit true, symEntry Captured.body_0 argumentsTemplate)]) =
      some firstClampStates := rfl

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
private theorem runPaths :
    symRunPaths Captured.body_0 64 (.lit true) (symEntry Captured.body_0 argumentsTemplate) =
      some paths := by
  unfold symRunPaths
  change symRunPathsAux Captured.body_0 (31 + 33)
    ([], [(.lit true, symEntry Captured.body_0 argumentsTemplate)]) = some paths
  rw [CapitalAxisRun.advance_agrees, firstClamp]
  change symRunPathsAux Captured.body_0 33 firstClampStates = some paths
  rw [← CapitalAxisRun.run_eq]
  rfl

private theorem cover (args : List Val) (valid : ValidEntryArgs Captured.body_0 args)
    (_ : Captured.body_0.isUnsafe = true → True) :
    ∃ env : SymEnv, argumentsTemplate.map (SymVal.eval env) = args := by
  change checkArgsMatch args [.int .i32 true, .int .i32 true, .int .i32 true, .int .i32 true] = true at valid
  obtain ⟨v0, rest, rfl, hv0, valid⟩ := checkArgsMatch_cons_iff.mp valid
  obtain ⟨v1, rest, rfl, hv1, valid⟩ := checkArgsMatch_cons_iff.mp valid
  obtain ⟨v2, rest, rfl, hv2, valid⟩ := checkArgsMatch_cons_iff.mp valid
  obtain ⟨v3, rest, rfl, hv3, valid⟩ := checkArgsMatch_cons_iff.mp valid
  have restEmpty := checkArgsMatch_nil_iff.mp valid
  subst rest
  obtain ⟨b0, rfl, hb0⟩ := checkVal_int_iff.mp hv0
  obtain ⟨b1, rfl, hb1⟩ := checkVal_int_iff.mp hv1
  obtain ⟨b2, rfl, hb2⟩ := checkVal_int_iff.mp hv2
  obtain ⟨b3, rfl, hb3⟩ := checkVal_int_iff.mp hv3
  refine ⟨fun i => match i with | 0 => .scalar (Spec.scalar b0) | 1 => .scalar (Spec.scalar b1) | 2 => .scalar (Spec.scalar b2) | _ => .scalar (Spec.scalar b3), ?_⟩
  simp [argumentsTemplate, SymVal.eval, SymScalar.eval, Spec.scalar, truncateBitsComp_eq, hb0, hb1, hb2, hb3]

private def environment (width side region : Nat) : SymEnv
  | 0 => Spec.value region
  | 1 => Spec.value (width / side)
  | 2 => Spec.value width
  | _ => Spec.value (Spec.start width side region)

private def matching (result : Val) (expected : Nat) : Bool :=
  match result with
  | .scalar ⟨.i32, true, bits⟩ => decide (bits = BitVec.ofNat 128 expected)
  | _ => false

private theorem matching_sound {result : Val} {expected : Nat}
    (matched : matching result expected = true) : result = Spec.value expected := by
  cases result <;> try simp [matching] at matched
  case scalar value =>
    obtain ⟨width, signed, bits⟩ := value
    cases width <;> cases signed <;> simp [Spec.value, Spec.scalar] at matched ⊢
    exact matched

private noncomputable def pathsMatch (env : SymEnv) (expected : Nat) : Bool :=
  paths.all (fun path => if path.1.eval env then matching (path.2.eval env) expected else true)

set_option maxHeartbeats 2000000 in
private theorem supported (width side region : Nat)
    (widthAllowed : width ∈ Spec.boardWidths) (sideAllowed : side ∈ Spec.gridSides)
    (regionAllowed : region < side) :
    let env := environment width side region
    ValidEntryArgs Captured.body_0 (Spec.arguments width side region) ∧
      argumentsTemplate.map (SymVal.eval env) = Spec.arguments width side region ∧
      pathsMatch env (Spec.finish width side region) = true ∧
      Spec.start width side region < Spec.finish width side region ∧ Spec.finish width side region ≤ width - 2 ∧
      (region + 1 < side → Spec.finish width side region ≤ Spec.start width side (region + 1)) := by
  simp only [Spec.boardWidths, List.mem_cons, List.not_mem_nil, or_false] at widthAllowed
  simp only [Spec.gridSides, List.mem_cons, List.not_mem_nil, or_false] at sideAllowed
  have regionCases : region = 0 ∨ region = 1 ∨ region = 2 ∨ region = 3 := by
    rcases sideAllowed with rfl | rfl | rfl <;> omega
  rcases widthAllowed with rfl | rfl | rfl | rfl | rfl | rfl <;>
    rcases sideAllowed with rfl | rfl | rfl <;>
    rcases regionCases with rfl | rfl | rfl | rfl <;>
    first | (exfalso; omega) | exact ⟨rfl, rfl, rfl, by decide, by decide, by decide⟩

private theorem correctness : Spec.capitalAxisEnd Captured.program := by
  intro width widthAllowed side sideAllowed region regionAllowed
  obtain ⟨valid, argsEq, checked, nonempty, margin, disjoint⟩ :=
    supported width side region widthAllowed sideAllowed regionAllowed
  let env := environment width side region
  obtain ⟨result, member, feasible, execution⟩ := symRunPaths_sound rfl runPaths env rfl
  have node := List.all_eq_true.mp checked result member
  rw [ite_eq_left feasible] at node
  have valueEq := matching_sound node
  rw [symEntry_toState, argsEq, valueEq] at execution
  have total := MarkerCrate.total_of_executes (p := Captured.program) (defId := 0)
    rfl rfl valid execution
  exact ⟨total.2.2, total.2.1, nonempty, margin, disjoint⟩

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, correctness⟩
  intro id body found
  cases id with
  | zero =>
    have same : Captured.body_0 = body := Option.some.inj found
    subst body
    exact bodyVerified_of_symRunPaths found rfl runPaths cover
  | succ id => cases found

end Proof
