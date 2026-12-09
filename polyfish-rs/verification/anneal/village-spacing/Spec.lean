module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def signed32 (bits : BitVec 128) : ScalarVal :=
  ⟨.i32, true, bits⟩

def arguments (distance : BitVec 128) (relaxed capital : Bool) : List Val :=
  [.scalar (signed32 distance), .bool relaxed, .bool capital]

def blocked (distance : Int) (relaxed capital : Bool) : Prop :=
  distance < 2 ∨ (distance = 2 ∧ (capital = true ∨ relaxed = false))

noncomputable def villageSpacing (program : Program) : Prop :=
  ∀ distance : BitVec 128, ∀ relaxed capital : Bool,
    truncateBits .i32 distance = distance →
    ∃ answer : Bool,
      (answer = true ↔ blocked (decodeScalar (signed32 distance)) relaxed capital) ∧
      let entry := entryProgForBody program program.entryDefId
      let query : Query := { args := arguments distance relaxed capital }
      Behavior entry query (.returned ⟨.bool answer, ⟨[]⟩⟩) ∧ ¬ Diverges entry query

noncomputable def specs : Specs :=
  { safety := fun _ _ => True
    property := villageSpacing }

end Spec

end
