import V2Frame
open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types polyfish.states
open polyfish.mapgen.quota.reserve QuotaProof PolyfishGeometry ReservedLattice

namespace V2
set_option maxHeartbeats 4000000
set_option maxRecDepth 4000

def Need (t : TribeType) (r : ResourceType) (g : TerrainType) (n : I32) :=
  required t ≠ none → required t = some (g, r) ∧ n ≥ 1#i32 ∧ (t ≠ .Zebasi → n ≥ 2#i32)

abbrev Near (w c k : I32) := on_board w k ∧ k.val ∈ squareSites c.val 1 w.val

abbrev Fits (w : I32) (s : Start) :=
  Near w s.capital s.capital ∧ Near w s.capital s.first ∧ Near w s.capital s.second ∧
  s.capital ≠ s.first ∧ s.capital ≠ s.second ∧ s.first ≠ s.second ∧
  distance s.capital.val s.first.val w.val = 1 ∧ distance s.capital.val s.second.val w.val = 1

private theorem sites_exact (t : TribeType) :
    ∃ r g n, Need t r g n ∧ ∀ c a b,
      for_sites c a b t = ok {capital := c, first := a, second := b,
                               resource := r, terrain := g, count := n} := by
  cases t <;> refine ⟨_, _, _, ?_, fun c a b => rfl⟩ <;>
    simp [Need, required]


private theorem inside (w c k : I32) (pos delta : Point)
    (hw : 11 ≤ w.val ∧ w.val ≤ 30)
    (hp : Inset w.val pos) (hc : c.val = index w.val pos)
    (dx : -1 ≤ delta.1 ∧ delta.1 ≤ 1) (dy : -1 ≤ delta.2 ∧ delta.2 ≤ 1)
    (hk : k.val = c.val + (delta.2 * w.val + delta.1)) :
    Near w c k ∧ (delta.1 ≠ 0 → distance c.val k.val w.val = 1) := by
  let q : Point := (pos.1 + delta.1, pos.2 + delta.2)
  have iq : interior w.val q := by simp only [q, interior]; unfold Inset at hp; omega
  have eq : k.val = index w.val q := by
    rw [hk, hc]
    simp only [index, q, Int.add_mul]
    omega
  have d := decode_index w.val pos (by omega) (by unfold Inset at hp; omega)
  have dk := decode_index w.val q (by omega) (by unfold interior at iq; omega)
  have cx : c.val % w.val = pos.1 := by rw [hc]; exact congrArg Prod.fst d
  have cy : c.val / w.val = pos.2 := by rw [hc]; exact congrArg Prod.snd d
  constructor
  · constructor
    · unfold on_board
      rw [eq]
      exact index_in_bounds _ _ iq
    · rw [mem_squareSites _ _ _ _ (by decide), cx, cy, eq]
      refine ⟨q.2, q.1, ?_, ?_, ?_, ?_, ?_, ?_, rfl⟩ <;>
        unfold interior at iq <;> simp only [q] at * <;> omega
  · intro ne
    have kx : k.val % w.val = q.1 := by rw [eq]; exact congrArg Prod.fst dk
    have ky : k.val / w.val = q.2 := by rw [eq]; exact congrArg Prod.snd dk
    rw [distance, cx, cy, kx, ky]
    simp only [q, max_def, abs_eq_max_neg]
    split_ifs <;> omega

private theorem fits_sites (w : I32) (s : Start) (pos : Point)
    (hw : 11 ≤ w.val ∧ w.val ≤ 30) (hp : Inset w.val pos)
    (hc : s.capital.val = index w.val pos)
    (offset : (s.first.val = s.capital.val - 1 ∧ s.second.val = s.capital.val + 1) ∨
      (s.first.val = s.capital.val + 1 ∧ s.second.val = s.capital.val - 1) ∨
      (s.first.val = s.capital.val - w.val - 1 ∧ s.second.val = s.capital.val - w.val + 1)) :
    Fits w s := by
  have center := inside w s.capital s.capital pos (0,0) hw hp hc (by decide) (by decide) (by simp)
  have pair : ∃ x y : Int, (x = -1 ∨ x = 1) ∧ (y = -1 ∨ y = 0) ∧
      s.first.val = s.capital.val + (y * w.val + x) ∧
      s.second.val = s.capital.val + (y * w.val + -x) := by
    rcases offset with h | h | h
    · exact ⟨-1, 0, by simp, by simp, by simp; omega, by simp; omega⟩
    · exact ⟨1, 0, by simp, by simp, by simp; omega, by simp; omega⟩
    · exact ⟨-1, -1, by simp, by simp, by simp; omega, by simp; omega⟩
  obtain ⟨x,y,hx,hy,first,second⟩ := pair
  have a := inside w s.capital s.first pos (x,y) hw hp hc (by dsimp; omega) (by dsimp; omega) first
  have b := inside w s.capital s.second pos (-x,y) hw hp hc (by dsimp; omega) (by dsimp; omega) second
  refine ⟨center.1, a.1, b.1, ?_, ?_, ?_, a.2 (by dsimp; omega), b.2 (by dsimp; omega)⟩ <;>
    intro eq <;> have := congrArg IScalar.val eq <;> omega

theorem make_home (w : I32) (hw : 11 ≤ w.val ∧ w.val ≤ 30)
    (t : TribeType) (c : I32) (reflect : Bool) (previous : ResourceType) (pos : Point)
    (hp : Inset w.val pos) (hc : c.val = index w.val pos) :
    v2.Home.new t c w reflect previous ⦃ h => h.start.capital = c ∧ Fits w h.start ∧
      Need t h.start.resource h.start.terrain h.start.count ⦄ := by
  have c0 := index_in_bounds w.val pos (by unfold Inset at hp; unfold interior; omega)
  have top : w.val * w.val ≤ 900 := by nlinarith
  have one : (1#i32).val = 1 := by decide
  have above := sub32 (a := c) (b := w) (by omega)
  obtain ⟨r,g,n,need,sites⟩ := sites_exact t
  cases reflect <;> simp only [v2.Home.new, lift, bind_ok, sites, Bool.false_eq_true, ite_false,
    ite_true, ResourceType.Insts.CoreCmpPartialEqResourceType.eq]
  all_goals try split
  all_goals
    rw [WP.spec_ok]
    refine ⟨rfl, fits_sites w _ pos hw hp hc ?_, need⟩
    dsimp only
    simp [above, sub32 (a := c) (b := 1#i32) (by omega),
      add32 (a := c) (b := 1#i32) (by omega),
      sub32 (a := I32.wrapping_sub c w) (b := 1#i32) (by omega),
      add32 (a := I32.wrapping_sub c w) (b := 1#i32) (by omega), one]
end V2
#print axioms V2.make_home
