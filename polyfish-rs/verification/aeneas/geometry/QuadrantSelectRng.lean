import CertifiedRange
import QuadrantSelectProof

open Aeneas Aeneas.Std Result polyfish.dotnet_rng PolyfishRandom
open polyfish.mapgen.quadrant_capitals CapitalContract CapitalBinding CapturedFloatRange
open QuadrantSelectProof

namespace QuadrantSelectRng

def rangeDraw : DrawInst DotNetRandom where
  FnOnceInst := { call_once := fun rng bounds => Prod.fst <$> nextRange rng bounds.1 bounds.2 }
  call_mut := fun rng bounds => nextRange rng bounds.1 bounds.2

theorem select_seeded (kind : Fin 6) (seed : I32) :
    (do let rng ← DotNetRandom.new seed; select rangeDraw (i32 (width kind)) 2#usize rng)
      ⦃ selectorResult kind Valid ⦄ := by
  apply WP.spec_bind (new_valid seed)
  intro rng hvalid
  have contract : drawContract rangeDraw Valid := by
    intro state lo hi valid ordered
    exact PolyfishBinary64.nextRange_positive state valid lo hi ordered
  exact select_two rangeDraw Valid contract kind rng hvalid

#print axioms select_seeded

end QuadrantSelectRng
