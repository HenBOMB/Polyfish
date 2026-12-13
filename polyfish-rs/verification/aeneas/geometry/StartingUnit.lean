import HealthBits
import Init.Data.Float.Model

open Aeneas Aeneas.Std Result
open polyfish polyfish.states polyfish.types

namespace StartingUnit
noncomputable section

private def expected (tribe : TribeType) : UnitType :=
  match tribe with
  | .AiMo => .MindBender
  | .Aquarion => .Amphibian
  | .Cymanti => .Shaman
  | .Hoodrick => .Archer
  | .Oumaji => .Rider
  | .Polaris => .Mooni
  | .Quetzali => .Defender
  | .Vengir => .Swordsman
  | _ => .Warrior

abbrev effects := std.collections.hash.set.HashSetTRandomStateGlobal.new UnitEffect
abbrev start := mapgen.final_structure_frame.starting_unit

def correct (tribe : TribeType) (pid : I32) (home : coords.Coords) (u : UnitState) : Prop :=
  u.owner = pid ∧ u.unit_type = expected tribe ∧
  u.coords = home ∧ u.prev_coords = home ∧ u.home_coords = some home ∧
  (Float32.Model.ofBits (UInt32.ofNat u.health.val)).toBits = (Float32.Model.ofNat 10).toBits

theorem starts_iff (tribe : TribeType) (pid : I32) (home : coords.Coords) :
    (∃ u, start tribe pid home = ok u ∧ correct tribe pid home u) ↔
      (∃ s, effects = ok s) := by
  have health : (Float32.Model.ofBits 0x41200000).toBits =
      (Float32.Model.ofNat 10).toBits := by decide +kernel
  simp only [start, mapgen.final_structure_frame.starting_unit,
    UnitState.Insts.CoreDefaultDefault.default, coords.Coords.Insts.CoreDefaultDefault.default,
    coords.Coords.invalid, bind_ok, Aeneas.Std.bind_assoc, effects]
  generalize std.collections.hash.set.HashSetTRandomStateGlobal.new UnitEffect = e
  cases e using Result.cases <;> cases tribe <;> simp [correct, expected, health]

#print axioms starts_iff
end
end StartingUnit
