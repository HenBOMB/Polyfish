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



def arguments (width side region : Nat) : List Val :=
  [value region, value (width / side), value width]

noncomputable def capitalAxisStart (program : Program) : Prop :=
  ∀ width, width ∈ boardWidths → ∀ side, side ∈ gridSides → ∀ region, region < side →
    let entry := entryProgForBody program program.entryDefId
    let query : Query := { args := arguments width side region }
    Behavior entry query (.returned ⟨value (start width side region), ⟨[]⟩⟩) ∧
      ¬ Diverges entry query ∧
      2 ≤ start width side region

noncomputable def specs : Specs :=
  { safety := fun _ _ => True
    property := capitalAxisStart }

end Spec

end
