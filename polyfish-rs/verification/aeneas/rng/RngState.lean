import Rng

open Aeneas Aeneas.Std
open polyfish.dotnet_rng

namespace PolyfishRandom

def Valid (rng : DotNetRandom) : Prop :=
  rng.inext.val < 56 ∧ rng.inextp.val < 56 ∧ ∀ x ∈ rng.seed_array.val, 0 ≤ x.val

end PolyfishRandom
