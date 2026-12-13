import TinyStart
import TinyTerrain
import TinyDistribution
import RngConstructorProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types polyfish.states
open polyfish.mapgen.quota.reserve LayoutWrites BoardConstruction QuotaProof PolyfishGeometry

namespace Tiny
set_option maxHeartbeats 3000000
set_option maxRecDepth 4000

open polyfish.dotnet_rng PolyfishRandom

def Finished (cfg : MapGenSettings) (b : GameState) :=
  ∃ (caps : Capitals) (cells : List Cell), caps.val.length = 2 ∧ cells.length = 121 ∧
    (∀ i j (hi : i < caps.val.length) (hj : j < caps.val.length),
      caps.val[i].idx = caps.val[j].idx → i = j) ∧
    Complete cfg caps b ∧ NoExtras caps 11#i32 b ∧ Readback cells 11#i32 b

theorem finish_total {cfg : MapGenSettings} {a b : TribeType} {p : v2.Plan}
    (size : cfg.size = .Tiny) (roster : cfg.tribes.val = [a, b])
    (chosen : Chosen p a b) (f : Fields) (profile : placement.MapgenProfile) :
    p.finish f cfg profile ⦃ state => Finished cfg state ⦄ := by
  simp only [v2.Plan.finish, area, bind_ok, lift, WIDTH]
  have count : ((IScalar.hcast .Usize 121#i32).val : Int) = 121 := by
    refine Eq.trans (b := (121#i32).val) ?_ (by decide)
    simpa only [lift, WP.spec_ok] using
      IScalar.hcast_inBounds_spec .Usize 121#i32 (by scalar_tac)
  apply WP.spec_bind (new_exact (IScalar.hcast .Usize 121#i32) (by omega))
  intro l empty
  apply WP.spec_bind (paint_total p f l empty)
  rintro layout ⟨cells, encoded, paint⟩
  apply WP.spec_bind (coords_total _ chosen.left.1.1)
  intro x hx
  apply WP.spec_bind (coords_total _ chosen.right.1.1)
  intro y hy
  have valid := layout_valid size roster chosen paint hx hy
  apply WP.spec_mono (assemble_total valid encoded profile p.symmetric)
  intro state done
  exact ⟨pair x y, cells, rfl, paint.1, BoardConstruction.distinct valid, done⟩

theorem tiny_duel_total (cfg : MapGenSettings) (profile : placement.MapgenProfile)
    (size : cfg.size = .Tiny) (dry : cfg.map_type = .Drylands)
    (count : cfg.tribes.val.length = 2) (mode : cfg.symmetric = true → profile = .Legacy) :
    ∃ state, v2.tiny_duel cfg profile = ok (some state) ∧ Finished cfg state := by
  obtain ⟨a, b, roster⟩ : ∃ a b, cfg.tribes.val = [a, b] := by
    generalize cfg.tribes.val = xs at *
    match xs with
    | [a, b] => exact ⟨a, b, rfl⟩
    | [] | [_] | _::_::_::_ => simp at count
  have len : cfg.tribes.len = 2#usize := by
    apply UScalar.eq_of_val_eq
    simpa [alloc.vec.Vec.len_val] using count
  have first : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice TribeType)
      cfg.tribes 0#usize = ok a := by
    change cfg.tribes.index_usize 0#usize = ok a
    simp [alloc.vec.Vec.index_usize, roster]
  have second : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice TribeType)
      cfg.tribes 1#usize = ok b := by
    change cfg.tribes.index_usize 1#usize = ok b
    simp [alloc.vec.Vec.index_usize, roster]
  have original : { cfg with size := .Tiny, map_type := .Drylands } = cfg := by
    rw [← size, ← dry]
  obtain ⟨rng, init, hr⟩ := returns (new_valid (IScalar.cast .I32 cfg.seed))
  obtain ⟨⟨draw, next⟩, roll, lo, _, valid⟩ := returns (internal_sample_bounds rng hr)
  obtain ⟨plan, select, chosen⟩ :=
    returns (choose_total a b cfg.symmetric cfg.version draw lo)
  obtain ⟨⟨ground, r⟩, biomes, hr⟩ := returns (biomes_total plan next valid)
  obtain ⟨⟨villages, r⟩, settle, hr⟩ := returns (villages_total plan ground profile r hr)
  obtain ⟨⟨resources, r⟩, scatter, hr⟩ := returns (resources_total plan villages r hr)
  obtain ⟨⟨adjusted, r⟩, balance, hr⟩ := returns (balance_total plan resources r hr)
  obtain ⟨⟨world, _⟩, ruins, _⟩ := returns (ruins_total plan adjusted r hr)
  obtain ⟨state, finish, post⟩ := returns (finish_total size roster chosen world profile)
  refine ⟨state, ?_, post⟩
  simp only [v2.tiny_duel, size, dry, bind_ok, Aeneas.Std.uncurry, ite_true, len,
    bne_self_eq_false, Bool.false_eq_true, ite_false, start_board.rng_seed, init, first, second,
    roll, select, biomes, settle, scatter, balance, ruins, original, finish]
  split
  · next sym => simp only [mode sym, bind_ok, ite_true]
  · rfl

end Tiny
#print axioms Tiny.finish_total
#print axioms Tiny.tiny_duel_total
