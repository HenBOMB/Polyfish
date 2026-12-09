module
prelude
public import Anneal.MirSymExec

@[expose] public section

namespace CapitalAxisRun

open Trusted.MirAst Trusted.MirSemantics Anneal.MirSymExec

-- As in symRunSteps, forcing shares reduced local slots between transitions.
def forceActive {α : Type} (active : List (SymBool × SymState))
    (k : List (SymBool × SymState) → α) : α :=
  forceListWith (fun (pc, state) next tail =>
    forceSymState state (fun forced => next (pc, forced) tail)) active k

private theorem forceActive_eq {α : Type} (active : List (SymBool × SymState))
    (k : List (SymBool × SymState) → α) :
    forceActive active k = k active := by
  unfold forceActive
  apply forceListWith_eq _ active k
  intro item next tail
  cases item with
  | mk pc state => exact forceSymState_eq state _

noncomputable def advance (body : Body) (fuel : Nat) (state : SymWorkState) :
    Option SymWorkState :=
  @Nat.rec (fun _ => SymWorkState → Option SymWorkState)
    some
    (fun _ rest current =>
      if current.2.isEmpty then some current
      else match symStepAll body current.1 current.2 with
      | none => none
      | some (done, active) => forceActive active (fun shared => rest (done, shared)))
    fuel state

theorem advance_agrees (body : Body) (steps suffix : Nat) (state : SymWorkState) :
    symRunPathsAux body (steps + suffix) state =
      match advance body steps state with
      | none => none
      | some next => symRunPathsAux body suffix next := by
  induction steps generalizing state with
  | zero => rw [Nat.zero_add]; rfl
  | succ steps ih =>
    rw [Nat.succ_add]
    change (if state.2.isEmpty then some state.1 else
        match symStepAll body state.1 state.2 with
        | none => none
        | some next => symRunPathsAux body (steps + suffix) next) =
      match (if state.2.isEmpty then some state else
        match symStepAll body state.1 state.2 with
        | none => none
        | some (done, active) => forceActive active (fun shared => advance body steps (done, shared))) with
      | none => none
      | some next => symRunPathsAux body suffix next
    cases empty : state.2.isEmpty with
    | true =>
      have terminal : symRunPathsAux body suffix state = some state.1 := by
        cases suffix with
        | zero =>
          change (if state.2.isEmpty then some state.1 else none) = some state.1
          exact ite_eq_left empty
        | succ suffix =>
          change (if state.2.isEmpty then some state.1 else
            match symStepAll body state.1 state.2 with
            | none => none
            | some next => symRunPathsAux body suffix next) = some state.1
          exact ite_eq_left empty
      exact terminal.symm
    | false =>
      simp only [ite_eq_right (by decide : ¬ false = true)]
      cases symStepAll body state.1 state.2 with
      | none => rfl
      | some next =>
        cases next with
        | mk done active =>
          change symRunPathsAux body (steps + suffix) (done, active) =
            (match forceActive active (fun shared => advance body steps (done, shared)) with
            | none => none
            | some next => symRunPathsAux body suffix next)
          rw [forceActive_eq]
          exact ih (done, active)

noncomputable def run (body : Body) (fuel : Nat) (state : SymWorkState) :
    Option (List (SymBool × SymVal)) :=
  match advance body fuel state with
  | none => none
  | some next => if next.2.isEmpty then some next.1 else none

theorem run_eq (body : Body) (fuel : Nat) (state : SymWorkState) :
    run body fuel state = symRunPathsAux body fuel state := by
  have agreement := advance_agrees body fuel 0 state
  rw [Nat.add_zero] at agreement
  exact agreement.symm

end CapitalAxisRun

end
