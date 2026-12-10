module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def signed32 (bits : BitVec 128) : ScalarVal := ⟨.i32, true, bits⟩

def value (n : Nat) : Val := .scalar (signed32 (BitVec.ofNat 128 n))

noncomputable def returns (program : Program) (count index destination : Nat) : Prop :=
  let entry := entryProgForBody program program.entryDefId
  let query : Query := { args := [value index, value count] }
  Behavior entry query (.returned ⟨value destination, ⟨[]⟩⟩) ∧ ¬ Diverges entry query

noncomputable def tileRotation (program : Program) : Prop :=
  ∀ width : Nat, 0 < width → width ≤ 30 → ∀ index : Nat, index < width * width →
    ∃ opposite : Nat,
      opposite < width * width ∧
      opposite % width = width - 1 - index % width ∧
      opposite / width = width - 1 - index / width ∧
      (opposite = index ↔ 2 * index + 1 = width * width) ∧
      returns program (width * width) index opposite ∧
      returns program (width * width) opposite index

noncomputable def specs : Specs :=
  { safety := fun _ _ => True
    property := tileRotation }

end Spec

end
