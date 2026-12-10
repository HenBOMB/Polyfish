module
prelude
public import Expected
import Anneal.MirSymExec
import Anneal.MirWp.MarkerCrate
import Init.Data.List.Lemmas
import Init.Omega

namespace Proof

open Trusted.MirAst Trusted.MirSemantics
open Anneal.MirSymExec Anneal.MirTotal Anneal.MirWp

private def players : SymScalar := .var 0 .isize false
private def belowFive : SymBool := .cmp .lt players (.lit (Spec.playerCount 5))
private def belowTen : SymBool := .cmp .lt players (.lit (Spec.playerCount 10))

private noncomputable def paths : List (SymBool × SymVal) :=
  [ (symAndCond (.not belowFive) belowTen, .conc (Spec.quadrantCount 3))
  , (symAndCond (.not belowFive) (.not belowTen), .conc (Spec.quadrantCount 4))
  , (belowFive, .conc (Spec.quadrantCount 2)) ]

set_option maxHeartbeats 1500000 in
private theorem runPaths :
    symRunPaths Captured.body_0 32 (.lit true) (symEntry Captured.body_0 [.scalar players]) =
      some paths := rfl

private def environment (bits : BitVec 128) : SymEnv :=
  fun _ => .scalar (Spec.playerCount bits)

private theorem evaluatedArguments (bits : BitVec 128)
    (bitsValid : truncateBits .isize bits = bits) :
    ([.scalar players] : List SymVal).map (SymVal.eval (environment bits)) =
      Spec.arguments bits := by
  simp only [List.map_cons, List.map_nil, SymVal.eval, players, SymScalar.eval,
    environment, Spec.arguments, Spec.playerCount, truncateBitsComp_eq, bitsValid]

private theorem evaluatedConditions (bits : BitVec 128)
    (bitsValid : truncateBits .isize bits = bits) :
    let count := decodeScalar (Spec.playerCount bits)
    belowFive.eval (environment bits) = decide (count < 5) ∧
      belowTen.eval (environment bits) = decide (count < 10) := by
  dsimp only [belowFive, belowTen, SymBool.eval, players, SymScalar.eval,
    environment, Spec.playerCount]
  simp only [truncateBitsComp_eq, bitsValid, evalBinOpComp_eq]
  exact ⟨rfl, rfl⟩

private theorem pathResult (bits : BitVec 128)
    (bitsValid : truncateBits .isize bits = bits) (result : SymBool × SymVal)
    (member : result ∈ paths) (feasible : result.1.eval (environment bits) = true) :
    ∃ side : Int, result.2.eval (environment bits) = Spec.quadrantCount side ∧
      Spec.validSide (decodeScalar (Spec.playerCount bits)) side := by
  obtain ⟨five, ten⟩ := evaluatedConditions bits bitsValid
  simp only [paths, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with h | h | h <;> subst result
  · refine ⟨3, rfl, Or.inr (Or.inl ⟨?_, ?_, rfl⟩)⟩ <;>
      change (symAndCond (.not belowFive) belowTen).eval (environment bits) = true at feasible
    all_goals
      rw [symAndCond_eval _ _ rfl rfl (environment bits)] at feasible
      simp only [SymBool.eval, Bool.and_eq_true, Bool.not_eq_true', five, ten,
        decide_eq_false_iff_not, decide_eq_true_eq] at feasible
      omega
  · refine ⟨4, rfl, Or.inr (Or.inr ⟨?_, rfl⟩)⟩
    change (symAndCond (.not belowFive) (.not belowTen)).eval (environment bits) = true at feasible
    rw [symAndCond_eval _ _ rfl rfl (environment bits)] at feasible
    simp only [SymBool.eval, Bool.and_eq_true, Bool.not_eq_true', ten,
      decide_eq_false_iff_not] at feasible
    omega
  · refine ⟨2, rfl, Or.inl ⟨?_, rfl⟩⟩
    change belowFive.eval (environment bits) = true at feasible
    rw [five, decide_eq_true_eq] at feasible
    omega

private theorem correctness : Spec.capitalQuadrants Captured.program := by
  intro bits bitsValid
  have argsEq := evaluatedArguments bits bitsValid
  have valid : ValidEntryArgs Captured.body_0 (Spec.arguments bits) := by
    change checkArgsMatch _ [.int .isize false] = true
    exact checkArgsMatch_cons_iff.mpr ⟨_, _, rfl, checkVal_int_iff.mpr ⟨bits, rfl, bitsValid⟩, rfl⟩
  obtain ⟨result, member, feasible, execution⟩ := symRunPaths_sound rfl runPaths (environment bits) rfl
  obtain ⟨side, value, property⟩ := pathResult bits bitsValid result member feasible
  rw [symEntry_toState, argsEq, value] at execution
  have total := MarkerCrate.total_of_executes (p := Captured.program) (defId := 0)
    rfl rfl valid execution
  exact ⟨side, property, total.2.2, total.2.1⟩

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, correctness⟩
  intro id body found
  cases id with
  | zero =>
    have same : Captured.body_0 = body := Option.some.inj found
    subst body
    refine bodyVerified_of_symRunPaths found rfl runPaths (fun args valid _ => ?_)
    change checkArgsMatch args [.int .isize false] = true at valid
    obtain ⟨count, rest, rfl, countValid, empty⟩ := checkArgsMatch_cons_iff.mp valid
    have restEmpty := checkArgsMatch_nil_iff.mp empty
    subst rest
    obtain ⟨bits, rfl, bitsValid⟩ := checkVal_int_iff.mp countValid
    exact ⟨environment bits, evaluatedArguments bits bitsValid⟩
  | succ id => cases found

end Proof
