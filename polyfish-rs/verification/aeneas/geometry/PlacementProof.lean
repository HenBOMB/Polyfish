import PlacementModel

namespace PolyfishPlacement

open Aeneas Aeneas.Std
open polyfish.mapgen.placement polyfish.types

def widths : List I32 := [11#iscalar, 14#iscalar, 16#iscalar, 18#iscalar, 20#iscalar, 30#iscalar]

def allowedProfile (profile : MapgenProfile) (width : I32) (mapType : MapType)
    (players : Usize) (symmetric : Bool) : Prop :=
  profile = .Legacy ∨
    (width ∈ widths ∧ mapType = .Drylands ∧ players = 2#usize ∧ symmetric = false)

private theorem legacyFlag (profile : MapgenProfile) :
    MapgenProfile.is_legacy profile = .ok (match profile with | .Legacy => true | _ => false) := by
  cases profile <;>
    simp [MapgenProfile.is_legacy, MapgenProfile.Insts.CoreCmpPartialEqMapgenProfile.eq,
      MapgenProfile.read_discriminant, IScalar.ofInt_val_eq]

private theorem drylandsFlag (mapType : MapType) :
    MapType.Insts.CoreCmpPartialEqMapType.eq mapType .Drylands =
      .ok (match mapType with | .Drylands => true | _ => false) := by
  cases mapType <;> rfl

set_option linter.auxLemma false in
private theorem widthFlag (width : I32) :
    MapgenProfile.supports.match_1 (fun _ => Result Bool) width (fun _ => .ok true)
      (fun _ => .ok true) (fun _ => .ok true) (fun _ => .ok true) (fun _ => .ok true)
      (fun _ => .ok true) (fun _ => .ok false) = .ok (decide (width ∈ widths)) := by
  split <;> simp_all [widths, IScalar.eq_equiv]

theorem profile_supports (profile : MapgenProfile) (width : I32) (mapType : MapType)
    (players : Usize) (symmetric : Bool) :
    ∃ allowed : Bool,
      _root_.polyfish.mapgen.placement.MapgenProfile.supports profile width mapType players symmetric = .ok allowed ∧
      (allowed = true ↔ allowedProfile profile width mapType players symmetric) := by
  classical
  refine ⟨decide (allowedProfile profile width mapType players symmetric), ?_, by simp⟩
  by_cases widthSupported : width ∈ widths <;>
    by_cases twoPlayers : players = 2#usize <;> cases profile <;> cases mapType <;>
    cases symmetric <;>
    simp [MapgenProfile.supports, legacyFlag, drylandsFlag, widthFlag, widthSupported,
      twoPlayers, allowedProfile]

theorem village_terrain_eligible (terrain : TerrainType) :
    ∃ allowed : Bool,
      _root_.polyfish.mapgen.placement.village_terrain_allows terrain = .ok allowed ∧
      (allowed = true ↔ terrain = .Field ∨ terrain = .Forest) := by
  cases terrain <;> simp [village_terrain_allows]

end PolyfishPlacement

#print axioms PolyfishPlacement.profile_supports
#print axioms PolyfishPlacement.village_terrain_eligible
