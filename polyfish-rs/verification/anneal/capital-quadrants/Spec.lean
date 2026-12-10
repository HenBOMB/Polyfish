module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def playerCount (bits : BitVec 128) : ScalarVal :=
  ⟨.isize, false, bits⟩

def arguments (bits : BitVec 128) : List Val :=
  [.scalar (playerCount bits)]

def quadrantCount (side : Int) : Val :=
  .scalar ⟨.i32, true, BitVec.ofNat 128 side.toNat⟩

def validSide (players side : Int) : Prop :=
  (players ≤ 4 ∧ side = 2) ∨
  (5 ≤ players ∧ players ≤ 9 ∧ side = 3) ∨
  (10 ≤ players ∧ side = 4)

noncomputable def capitalQuadrants (program : Program) : Prop :=
  ∀ bits : BitVec 128, truncateBits .isize bits = bits →
    ∃ side : Int, validSide (decodeScalar (playerCount bits)) side ∧
      let entry := entryProgForBody program program.entryDefId
      let query : Query := { args := arguments bits }
      Behavior entry query (.returned ⟨quadrantCount side, ⟨[]⟩⟩) ∧ ¬ Diverges entry query

noncomputable def specs : Specs :=
  { safety := fun _ _ => True
    property := capitalQuadrants }

end Spec

end
