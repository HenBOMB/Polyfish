import StructureTag

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen

namespace StructureTagProof

def expectedType (tag : Str) : Option types.StructureType :=
  if tag = toStr "village" ∨ tag = toStr "capital" then some .Village
  else if tag = toStr "lighthouse" then some .Lighthouse
  else if tag = toStr "ruin" then some .Ruin
  else none

def defaultStructure (kind : types.StructureType) : states.StructureState :=
  { structure_type := kind, level := 0#i32, founded := 0#i32 }

theorem from_tag_exact (tag : Str) :
    structure_tag.from_tag tag = ok ((expectedType tag).map defaultStructure) := by
  have zero : core.default.DefaultI32.default = 0#i32 := by decide
  simp only [structure_tag.from_tag, Str.Insts.CoreCmpPartialEqStr.eq, bind_ok, decide_eq_true_eq,
    expectedType, ite_or, states.StructureState.Insts.CoreDefaultDefault.default,
    types.StructureType.Insts.CoreDefaultDefault.default, zero, apply_ite (Option.map defaultStructure),
    apply_ite (ok : Option states.StructureState → Result (Option states.StructureState)),
    Option.map_some, Option.map_none, defaultStructure]

theorem village_constructor :
    structure_tag.from_tag (toStr "village") = ok (some (defaultStructure .Village)) := by
  rw [from_tag_exact]
  simp [expectedType]

#print axioms from_tag_exact
#print axioms village_constructor

end StructureTagProof
