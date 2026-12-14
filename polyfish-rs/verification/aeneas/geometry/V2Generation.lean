import V2Valid
import V2Plan
import V2Terrain
import V2Distribution
import RngConstructorProof
import PublicQuota

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types polyfish.states
open polyfish.mapgen.quota.reserve LayoutWrites BoardConstruction QuotaProof PolyfishGeometry

namespace V2
set_option maxHeartbeats 3000000
set_option maxRecDepth 4000

open polyfish.dotnet_rng PolyfishRandom

def Geography (cfg : MapGenSettings) (caps : Capitals) (b : GameState) :=
  cfg.map_type = .Continents → 2 ≤ cfg.tribes.val.length →
    ContinentsTopology b b.settings.size caps

private theorem geography_of_rows {p : Plan} {b : GameState} {cfg : MapGenSettings}
    {cells : List Cell} {f : Fields} (chosen : Chosen p cfg)
    (sites : Regions cfg p.width p.capitals.deref) (paint : Drawn p f cells)
    (len : p.capitals.deref.val.length = cfg.tribes.val.length)
    (read : Readback cells p.width b) (width : b.settings.size = p.width) :
    Geography cfg p.capitals.deref b := by
  intro kind two
  rw [width]
  have hp := chosen.bounds
  have terrain : ContinentTerrain b p.width := by
    apply continent_terrain_of_readback hp.wide (paint.1.trans hp.area) read
    intro k cell inside hit
    have hk : Key p k := by simpa only [Key, on_board, hp.area] using inside
    obtain ⟨plot, out, ground, _⟩ := (paint.2 k cell hk hit).readback
    have rule := output_total p hp f k hk
    rw [out, WP.spec_ok] at rule
    refine ⟨?_, (paint.2 k cell hk hit).clear⟩
    rw [ground]
    exact rule.1 (chosen.kind.trans kind)
  apply continents_separated hp.wide (by rw [len]; exact ⟨two,chosen.count⟩) terrain
  obtain ⟨frame, axes, placed⟩ := sites
  refine ⟨frame, axes.continents kind, ?_, placed⟩
  intro i hi
  have inset := axes.inset i (by rwa [len] at hi)
  exact ⟨inset.1, inset.2.1⟩

def Finished (cfg : MapGenSettings) (b : GameState) :=
  ∃ (caps : Capitals) (cells : List Cell), caps.val.length = cfg.tribes.val.length ∧
    (cells.length : Int) = b.settings.size.val * b.settings.size.val ∧
    Regions cfg b.settings.size caps ∧
    (∀ i j (hi : i < caps.val.length) (hj : j < caps.val.length),
      caps.val[i].idx = caps.val[j].idx → i = j) ∧
    Complete cfg caps b ∧ NoExtras caps b.settings.size b ∧ Geography cfg caps b ∧ Readback cells b.settings.size b

theorem finish_total {cfg : MapGenSettings} {p : v2.Plan}
    (chosen : Chosen p cfg) (sites : Regions cfg p.width p.capitals.deref)
    (f : Fields) (profile : placement.MapgenProfile) :
    p.finish f cfg profile ⦃ state => Finished cfg state ⦄ := by
  have hp := chosen.bounds
  have size := hp.size
  have fit : 0 ≤ p.area.val ∧ p.area.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
  have count : ((IScalar.hcast .Usize p.area).val : Int) = p.area.val := by
    simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize p.area fit
  simp only [v2.Plan.finish, bind_ok, lift]
  apply WP.spec_bind (new_exact (IScalar.hcast .Usize p.area) (by omega))
  intro l empty
  apply WP.spec_bind (paint_total p hp f l empty)
  rintro layout ⟨cells, encoded, paint⟩
  have valid := layout_valid chosen paint
  apply WP.spec_mono (assemble_total valid encoded profile p.symmetric)
  rintro state ⟨done, extras, read⟩
  have width := Result.ok_injective (done.1.1.symm.trans chosen.width)
  refine ⟨p.capitals.deref, cells, valid.len, ?_, ?_, BoardConstruction.distinct valid, done, ?_, geography_of_rows chosen sites paint valid.len read width, ?_⟩
  · rw [width]; exact valid.area
  · rwa [width]
  · rwa [width]
  · rwa [width]

theorem generate_total (cfg : MapGenSettings) (profile : placement.MapgenProfile)
    (count : cfg.tribes.val.length ≤ 6)
    (mode : allowed profile cfg.map_type cfg.tribes.val.length cfg.symmetric = true) :
    ∃ state, v2.generate cfg profile = ok (some state) ∧ Finished cfg state := by
  obtain ⟨w, width, hw⟩ := width_size cfg.size
  obtain ⟨w', size, accepts⟩ := routing cfg.size profile cfg.map_type cfg.tribes.len cfg.symmetric
  have same := Result.ok_injective (size.symm.trans width)
  subst w'
  have supported : profile.supports w cfg.map_type cfg.tribes.len cfg.symmetric = ok true := by
    rw [accepts]; exact congrArg Result.ok mode
  have safe : ¬cfg.tribes.len > 6#usize := by
    simp [UScalar.lt_equiv, gt_iff_lt, count]
  obtain ⟨rng, init, hr⟩ := returns (new_valid (IScalar.cast .I32 cfg.seed))
  obtain ⟨⟨draw, next⟩, roll, _, _, valid⟩ := returns (internal_sample_bounds rng hr)
  obtain ⟨plan, select, chosen, _, sites⟩ := returns (choose_total cfg w draw width hw count)
  have hp := chosen.bounds
  obtain ⟨⟨ground, r⟩, biomes, hr⟩ := returns (biomes_total plan hp next valid)
  obtain ⟨⟨villages, r⟩, settle, hr⟩ := returns (villages_total plan hp ground profile r hr)
  obtain ⟨⟨resources, r⟩, scatter, hr⟩ := returns (resources_total plan hp villages r hr)
  obtain ⟨⟨adjusted, r⟩, balance, hr⟩ := returns (balance_total plan hp (chosen.homes.trans_le count) resources r hr)
  obtain ⟨⟨world, _⟩, ruins, _⟩ := returns (ruins_total plan hp adjusted r hr)
  obtain ⟨state, finish, post⟩ := returns (finish_total chosen sites world profile)
  refine ⟨state, ?_, post⟩
  simp only [v2.generate, width, bind_ok, Aeneas.Std.uncurry, ite_true, safe, ite_false,
    supported, start_board.rng_seed, init, roll, select, biomes, settle, scatter, balance,
    ruins, finish]

end V2
#print axioms V2.finish_total
#print axioms V2.generate_total
