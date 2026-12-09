module
prelude
public import Expected
import Anneal.MirSymExec
import Init.Data.List.Lemmas

namespace Proof

open Trusted.MirAst Trusted.MirSemantics
open Anneal.MirSymExec Anneal.MirTotal Anneal.MirWp

private def sx : SymScalar := .var 0 .i32 true
private def sy : SymScalar := .var 1 .i32 true
private def side : SymScalar := .var 2 .i32 true
private def zero : SymScalar := .lit (Spec.signed32 0)
private def xNonnegative : SymBool := .cmp .ge sx zero
private def xBelow : SymBool := .cmp .lt sx side
private def yNonnegative : SymBool := .cmp .ge sy zero
private def yBelow : SymBool := .cmp .lt sy side

private noncomputable def paths : List (SymBool × SymVal) :=
  [ (symAndCond (symAndCond xNonnegative xBelow) yNonnegative, .bool yBelow)
  , (symAndCond (symAndCond xNonnegative xBelow) (.not yNonnegative), .conc (.bool false))
  , (symAndCond xNonnegative (.not xBelow), .conc (.bool false))
  , (.not xNonnegative, .conc (.bool false)) ]

set_option maxHeartbeats 3000000 in
private theorem runPaths :
    symRunPaths Captured.body_0 40 (.lit true)
      (symEntry Captured.body_0 [.scalar sx, .scalar sy, .scalar side]) =
      some paths := rfl

private def environment (x y size : BitVec 128) : SymEnv
  | 0 => .scalar (Spec.signed32 x)
  | 1 => .scalar (Spec.signed32 y)
  | _ => .scalar (Spec.signed32 size)

private theorem checks (x y size : BitVec 128)
    (hx : truncateBits .i32 x = x) (hy : truncateBits .i32 y = y)
    (hs : truncateBits .i32 size = size) :
    let env := environment x y size
    let xi := decodeScalar (Spec.signed32 x)
    let yi := decodeScalar (Spec.signed32 y)
    let si := decodeScalar (Spec.signed32 size)
    xNonnegative.eval env = decide (0 ≤ xi) ∧ xBelow.eval env = decide (xi < si) ∧
      yNonnegative.eval env = decide (0 ≤ yi) ∧ yBelow.eval env = decide (yi < si) := by
  dsimp only [xNonnegative, xBelow, yNonnegative, yBelow, SymBool.eval,
    sx, sy, side, zero, SymScalar.eval, environment, Spec.signed32]
  simp only [truncateBitsComp_eq, hx, hy, hs, evalBinOpComp_eq]
  exact ⟨rfl, rfl, rfl, rfl⟩

private theorem pathResult (x y size : BitVec 128)
    (hx : truncateBits .i32 x = x) (hy : truncateBits .i32 y = y)
    (hs : truncateBits .i32 size = size) (result : SymBool × SymVal)
    (member : result ∈ paths) (feasible : result.1.eval (environment x y size) = true) :
    ∃ accepted : Bool, result.2.eval (environment x y size) = .bool accepted ∧
      (accepted = true ↔ Spec.inside (decodeScalar (Spec.signed32 x))
        (decodeScalar (Spec.signed32 y)) (decodeScalar (Spec.signed32 size))) := by
  let env := environment x y size
  have evalAnd (a b : SymBool) (ha : a.wf = true) (hb : b.wf = true) :=
    symAndCond_eval a b ha hb env
  obtain ⟨hx0, hxs, hy0, hys⟩ := checks x y size hx hy hs
  simp only [paths, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with h | h | h | h <;> subst result
  · refine ⟨yBelow.eval env, rfl, ?_⟩
    change (symAndCond (symAndCond xNonnegative xBelow) yNonnegative).eval env = true at feasible
    rw [evalAnd _ _ rfl rfl, evalAnd _ _ rfl rfl, hx0, hxs, hy0] at feasible
    simp only [Bool.and_eq_true, decide_eq_true_eq] at feasible
    simp [env, hys, Spec.inside, feasible.1.1, feasible.1.2, feasible.2]
  · refine ⟨false, rfl, ?_⟩
    change (symAndCond (symAndCond xNonnegative xBelow) (.not yNonnegative)).eval env = true at feasible
    rw [evalAnd _ _ rfl rfl, evalAnd _ _ rfl rfl] at feasible
    simp only [SymBool.eval, Bool.and_eq_true, Bool.not_eq_true'] at feasible
    have outside := feasible.2
    rw [hy0, decide_eq_false_iff_not] at outside
    simp [Spec.inside, outside]
  · refine ⟨false, rfl, ?_⟩
    change (symAndCond xNonnegative (.not xBelow)).eval env = true at feasible
    rw [evalAnd _ _ rfl rfl] at feasible
    simp only [SymBool.eval, Bool.and_eq_true, Bool.not_eq_true'] at feasible
    have outside := feasible.2
    rw [hxs, decide_eq_false_iff_not] at outside
    simp [Spec.inside, outside]
  · refine ⟨false, rfl, ?_⟩
    change (SymBool.not xNonnegative).eval env = true at feasible
    simp only [SymBool.eval, Bool.not_eq_true'] at feasible
    rw [hx0, decide_eq_false_iff_not] at feasible
    simp [Spec.inside, feasible]

private theorem decodeArguments (x y size : BitVec 128)
    (hx : truncateBits .i32 x = x) (hy : truncateBits .i32 y = y)
    (hs : truncateBits .i32 size = size) :
    ([.scalar sx, .scalar sy, .scalar side] : List SymVal).map
      (SymVal.eval (environment x y size)) = Spec.arguments x y size := by
  simp only [List.map_cons, List.map_nil, SymVal.eval, sx, sy, side, SymScalar.eval,
    environment, Spec.arguments, Spec.signed32, truncateBitsComp_eq, hx, hy, hs]

private theorem correctness : Spec.mapBounds Captured.program := by
  intro x y size hx hy hs
  let env := environment x y size
  have argsEq := decodeArguments x y size hx hy hs
  have valid : ValidEntryArgs Captured.body_0 (Spec.arguments x y size) := by
    rw [← argsEq]
    change checkArgsMatch _ [.int .i32 true, .int .i32 true, .int .i32 true] = true
    simp only [List.map_cons, List.map_nil]
    rw [checkArgsMatch_cons_iff]
    refine ⟨_, _, rfl, checkVal_of_symValCheckTy rfl env, ?_⟩
    rw [checkArgsMatch_cons_iff]
    refine ⟨_, _, rfl, checkVal_of_symValCheckTy rfl env, ?_⟩
    rw [checkArgsMatch_cons_iff]
    exact ⟨_, _, rfl, checkVal_of_symValCheckTy rfl env, rfl⟩
  obtain ⟨result, member, feasible, execution⟩ := symRunPaths_sound rfl runPaths env rfl
  obtain ⟨accepted, value, property⟩ := pathResult x y size hx hy hs result member feasible
  rw [symEntry_toState, argsEq, value] at execution
  exact ⟨accepted, property, behavior_of_returns rfl rfl valid (executes_returns execution)⟩

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, correctness⟩
  intro id body found
  cases id with
  | zero =>
    have same : Captured.body_0 = body := Option.some.inj found
    subst body
    refine bodyVerified_of_symRunPaths found rfl runPaths (fun args valid _ => ?_)
    change checkArgsMatch args [.int .i32 true, .int .i32 true, .int .i32 true] = true at valid
    obtain ⟨x, rest, rfl, hx, hrest⟩ := checkArgsMatch_cons_iff.mp valid
    obtain ⟨y, rest, rfl, hy, hrest⟩ := checkArgsMatch_cons_iff.mp hrest
    obtain ⟨size, rest, rfl, hs, hnil⟩ := checkArgsMatch_cons_iff.mp hrest
    have empty := checkArgsMatch_nil_iff.mp hnil
    obtain ⟨x, rfl, tx⟩ := checkVal_int_iff.mp hx
    obtain ⟨y, rfl, ty⟩ := checkVal_int_iff.mp hy
    obtain ⟨size, rfl, ts⟩ := checkVal_int_iff.mp hs
    subst rest
    exact ⟨environment x y size, decodeArguments x y size tx ty ts⟩
  | succ id => cases found

end Proof
