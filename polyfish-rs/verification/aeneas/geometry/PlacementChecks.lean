import PlacementModel

open Aeneas Aeneas.Std
open polyfish.mapgen.placement polyfish.types

theorem solo_drylands_rejected :
    MapgenProfile.supports .DenseDrylands (11#32#iscalar) .Drylands 1#usize false = Result.ok false := by
  simp [MapgenProfile.supports, MapgenProfile.is_legacy,
    MapgenProfile.Insts.CoreCmpPartialEqMapgenProfile.eq, MapgenProfile.read_discriminant,
    MapType.Insts.CoreCmpPartialEqMapType.eq, MapType.read_discriminant, IScalar.ofInt_val_eq]

theorem mountain_rejected :
    village_terrain_allows .Mountain = Result.ok false := by rfl

#print axioms solo_drylands_rejected
#print axioms mountain_rejected
