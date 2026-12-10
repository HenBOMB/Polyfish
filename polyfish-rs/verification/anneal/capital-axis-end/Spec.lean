module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def boardWidths : List Nat := [11, 14, 16, 18, 20, 30]
def gridSides : List Nat := [2, 3, 4]

def scalar (bits : BitVec 128) : ScalarVal := ⟨.i32, true, bits⟩

def value (coordinate : Nat) : Val := .scalar (scalar (BitVec.ofNat 128 coordinate))

def start (width side region : Nat) : Nat :=
  min (region * (width / side) + 2) (width - 3)

def finish (width side region : Nat) : Nat :=
  min (max ((region + 1) * (width / side) - 2) (start width side region + 1)) (width - 2)

def arguments (width side region : Nat) : List Val :=
  [value region, value (width / side), value width, value (start width side region)]

noncomputable def capitalAxisEnd (program : Program) : Prop :=
  ∀ width, width ∈ boardWidths → ∀ side, side ∈ gridSides → ∀ region, region < side →
    let entry := entryProgForBody program program.entryDefId
    let query : Query := { args := arguments width side region }
    Behavior entry query (.returned ⟨value (finish width side region), ⟨[]⟩⟩) ∧
      ¬ Diverges entry query ∧
      start width side region < finish width side region ∧ finish width side region ≤ width - 2 ∧
      (region + 1 < side → finish width side region ≤ start width side (region + 1))

noncomputable def specs : Specs :=
  { safety := fun _ _ => True
    property := capitalAxisEnd }

end Spec

end
