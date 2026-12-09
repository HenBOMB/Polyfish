module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def signed32 (bits : BitVec 128) : ScalarVal :=
  ⟨.i32, true, bits⟩

def arguments (x y size : BitVec 128) : List Val :=
  [.scalar (signed32 x), .scalar (signed32 y), .scalar (signed32 size)]

def inside (x y size : Int) : Prop :=
  (0 ≤ x ∧ 0 ≤ y) ∧ (x < size ∧ y < size)

noncomputable def mapBounds (program : Program) : Prop :=
  ∀ x y size : BitVec 128,
    truncateBits .i32 x = x →
    truncateBits .i32 y = y →
    truncateBits .i32 size = size →
    ∃ accepted : Bool,
      (accepted = true ↔ inside
        (decodeScalar (signed32 x)) (decodeScalar (signed32 y))
        (decodeScalar (signed32 size))) ∧
      Behavior (entryProgForBody program 0) { args := arguments x y size }
        (.returned ⟨.bool accepted, ⟨[]⟩⟩)

noncomputable def specs : Specs :=
  { safety := fun _ _ => True
    property := mapBounds }

end Spec

end
