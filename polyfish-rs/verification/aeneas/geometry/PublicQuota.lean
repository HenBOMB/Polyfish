import QuotaProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.states polyfish.types polyfish.mapgen polyfish.mapgen.placement
namespace QuotaProof

set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

def allowed (profile : MapgenProfile) (kind : MapType) (count : Nat) (symmetric : Bool) : Bool :=
  match profile, kind with
  | .Legacy, _ => true
  | _, .Drylands => decide (count = 2) && !symmetric
  | _, _ => false

theorem routing (size : MapSize) (profile : MapgenProfile) (kind : MapType)
    (count : Usize) (sym : Bool) :
    ∃ w, size.get_size = ok w ∧
      profile.supports w kind count sym = ok (allowed profile kind count.val sym) := by
  have dry : MapType.Insts.CoreCmpPartialEqMapType.eq kind .Drylands =
      ok (match kind with | .Drylands => true | _ => false) := by cases kind <;> rfl
  have two : (if count = 2#usize then ok (!sym) else ok false) = ok (decide (count.val = 2) && !sym) := by
    simp [UScalar.eq_equiv]
    split <;> simp_all
  cases size <;> refine ⟨_, rfl, ?_⟩ <;> cases profile <;>
    simp [MapgenProfile.supports, MapgenProfile.is_legacy,
      MapgenProfile.Insts.CoreCmpPartialEqMapgenProfile.eq, MapgenProfile.read_discriminant,
      dry, allowed]
  all_goals split <;> first
    | contradiction
    | (rw [bind_ok]; simp only [ite_true]; cases kind <;> first | rfl | exact two)

def simulatorProfile (cfg : MapGenSettings) : MapgenProfile :=
  if allowed .DenseDrylands cfg.map_type cfg.tribes.val.length cfg.symmetric
    then .DenseDrylands else .Legacy

end QuotaProof
