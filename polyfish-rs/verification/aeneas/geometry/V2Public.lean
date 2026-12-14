import V2Contract

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.states polyfish.mapgen.placement
open BoardConstruction QuotaProof

namespace V2

/-- One real result shared by all entry points, including the assembly and readback invariants. -/
def Generated (cfg : MapGenSettings) (profile : MapgenProfile) (b : GameState) : Prop :=
  v2.generate cfg profile = ok (some b) ∧ Finished cfg b ∧
  ∃ caps : Capitals,
    caps.val.length = cfg.tribes.val.length ∧ Complete cfg caps b ∧
    NoExtras caps b.settings.size b ∧ Regions cfg b.settings.size caps ∧
    (∀ i j (hi : i < caps.val.length) (hj : j < caps.val.length),
      caps.val[i].idx = caps.val[j].idx → i = j) ∧
    (cfg.map_type = .Continents → 2 ≤ cfg.tribes.val.length →
      ContinentsTopology b b.settings.size caps)

private theorem accepted_total (cfg : MapGenSettings) (p : MapgenProfile)
    (count : cfg.tribes.val.length ≤ 6)
    (mode : allowed p cfg.map_type cfg.tribes.val.length cfg.symmetric = true) :
    ∃ b, accepted cfg p = ok b ∧ Generated cfg p b := by
  obtain ⟨b, run, done⟩ := generate_total cfg p count mode
  refine ⟨b, by simp only [accepted, run, bind_ok], run, done, ?_⟩
  obtain ⟨caps, _, len, _, regions, unique, complete, extras, geo, _⟩ := done
  exact ⟨caps, len, complete, extras, regions, unique, geo⟩

theorem generate_verified (cfg : MapGenSettings) (count : cfg.tribes.val.length ≤ 6) :
    ∃ b, mapgen.generate cfg = ok b ∧ Generated cfg .Legacy b := by
  simp only [mapgen.generate, count_ok cfg count, bind_ok]
  exact accepted_total cfg .Legacy count rfl

theorem simulator_verified (cfg : MapGenSettings) (count : cfg.tribes.val.length ≤ 6) :
    ∃ b, generate_for_simulator cfg = ok b ∧ Generated cfg (simulatorProfile cfg) b := by
  obtain ⟨w, width, supports⟩ := routing cfg.size .DenseDrylands cfg.map_type cfg.tribes.len cfg.symmetric
  simp only [generate_for_simulator, count_ok cfg count, width, bind_ok, supports,
    alloc.vec.Vec.len_val, alloc.vec.Vec.length, simulatorProfile]
  split
  next active => exact accepted_total cfg .DenseDrylands count active
  next => exact generate_verified cfg count

theorem profile_verified (cfg : MapGenSettings) (p : MapgenProfile)
    (count : cfg.tribes.val.length ≤ 6)
    (mode : p = .Legacy ∨ (cfg.map_type = .Drylands ∧ cfg.tribes.val.length = 2 ∧ cfg.symmetric = false)) :
    ∃ b, generate_with_profile cfg p = ok (.Ok b) ∧ Generated cfg p b := by
  have enabled : allowed p cfg.map_type cfg.tribes.val.length cfg.symmetric = true := by
    rcases mode with rfl | ⟨dry, two, asym⟩
    · rfl
    · cases p <;> simp [allowed, dry, two, asym]
  obtain ⟨w, width, supports⟩ := routing cfg.size p cfg.map_type cfg.tribes.len cfg.symmetric
  obtain ⟨b, run, post⟩ := accepted_total cfg p count enabled
  refine ⟨b, ?_, post⟩
  simp only [generate_with_profile, count_ok cfg count, bind_ok, core.result.Result.Insts.CoreOpsTry.branch,
    width, supports, alloc.vec.Vec.len_val, alloc.vec.Vec.length, enabled, ite_true, run]

-- Keep the public domain and result independent of the helper theorem signatures.
section
variable (cfg : MapGenSettings) (p : MapgenProfile) (n : cfg.tribes.val.length ≤ 6)

private def Starts (cfg : MapGenSettings) (b : GameState) :=
  Quotas cfg b ∧ ∃ caps : Capitals, caps.val.length = cfg.tribes.val.length ∧
    Complete cfg caps b ∧ NoExtras caps b.settings.size b ∧ Regions cfg b.settings.size caps ∧
    (∀ i j (hi : i < caps.val.length) (hj : j < caps.val.length),
      caps.val[i].idx = caps.val[j].idx → i = j) ∧
    (cfg.map_type = .Continents → 2 ≤ cfg.tribes.val.length →
      ContinentsTopology b b.settings.size caps)

private theorem starts {cfg : MapGenSettings} {p : MapgenProfile} {b : GameState}
    (h : Generated cfg p b) : Starts cfg b := by
  obtain ⟨_, _, caps, n, done, rest⟩ := h
  exact ⟨done.1, caps, n, done, rest⟩

include n
example : ∃ b, mapgen.generate cfg = ok b ∧ Starts cfg b := by
  obtain ⟨b, run, h⟩ := generate_verified cfg n
  exact ⟨b, run, starts h⟩

example : ∃ b, generate_for_simulator cfg = ok b ∧ Starts cfg b := by
  obtain ⟨b, run, h⟩ := simulator_verified cfg n
  exact ⟨b, run, starts h⟩

example (mode : p = .Legacy ∨
    (cfg.map_type = .Drylands ∧ cfg.tribes.val.length = 2 ∧ cfg.symmetric = false)) :
    ∃ b, generate_with_profile cfg p = ok (.Ok b) ∧ Starts cfg b := by
  obtain ⟨b, run, h⟩ := profile_verified cfg p n mode
  exact ⟨b, run, starts h⟩
end

end V2

#print axioms V2.generate_verified
#print axioms V2.simulator_verified
#print axioms V2.profile_verified
