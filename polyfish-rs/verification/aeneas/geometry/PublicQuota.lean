import ValidatorProof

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

private theorem routing (size : MapSize) (profile : MapgenProfile) (kind : MapType)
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

def PreparedFor (cfg : MapGenSettings) (p : MapgenProfile) :=
  DraftReady cfg p ∧ RecoveryReady cfg p

def simulatorProfile (cfg : MapGenSettings) : MapgenProfile :=
  if allowed .DenseDrylands cfg.map_type cfg.tribes.val.length cfg.symmetric
    then .DenseDrylands else .Legacy

theorem generate_prepared (cfg : MapGenSettings) (count : cfg.tribes.val.length ≤ 6)
    (h : PreparedFor cfg .Legacy) :
    mapgen.generate cfg ⦃ s => Quotas cfg s ⦄ := by
  simp only [mapgen.generate, count_ok cfg count, bind_ok]
  exact generate_from_preparation cfg .Legacy count h.1 h.2

theorem simulator_prepared (cfg : MapGenSettings) (count : cfg.tribes.val.length ≤ 6)
    (h : PreparedFor cfg (simulatorProfile cfg)) :
    generate_for_simulator cfg ⦃ s => Quotas cfg s ⦄ := by
  obtain ⟨w, width, supports⟩ := routing cfg.size .DenseDrylands cfg.map_type cfg.tribes.len cfg.symmetric
  simp only [generate_for_simulator, count_ok cfg count, width, bind_ok, supports,
    alloc.vec.Vec.len_val, alloc.vec.Vec.length]
  unfold simulatorProfile at h
  split
  next active =>
    rw [ite_eq_left active] at h
    exact generate_from_preparation cfg .DenseDrylands count h.1 h.2
  next inactive =>
    rw [ite_eq_right inactive] at h
    exact generate_prepared cfg count h

theorem profile_prepared (cfg : MapGenSettings) (p : MapgenProfile)
    (count : cfg.tribes.val.length ≤ 6)
    (enabled : allowed p cfg.map_type cfg.tribes.val.length cfg.symmetric = true)
    (h : PreparedFor cfg p) :
    generate_with_profile cfg p ⦃ out => ∃ s, out = .Ok s ∧ Quotas cfg s ⦄ := by
  obtain ⟨w, width, supports⟩ := routing cfg.size p cfg.map_type cfg.tribes.len cfg.symmetric
  simp only [generate_with_profile, count_ok cfg count, bind_ok, core.result.Result.Insts.CoreOpsTry.branch,
    width, supports, alloc.vec.Vec.len_val, alloc.vec.Vec.length, enabled, ite_true]
  apply WP.spec_bind (generate_from_preparation cfg p count h.1 h.2)
  exact fun s hs => (WP.spec_ok _).mpr ⟨s, rfl, hs⟩

#print axioms generate_prepared
#print axioms simulator_prepared
#print axioms profile_prepared

end QuotaProof
