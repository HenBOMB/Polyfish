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
    ∃ r g n, Need t r g n ∧ g ≠ .Ocean ∧ ∀ c a b,
      for_sites c a b t = ok {capital := c, first := a, second := b,
                               resource := r, terrain := g, count := n} := by
  cases t <;> refine ⟨_, _, _, ?_, by simp, fun c a b => rfl⟩ <;>
    simp [Need, required]


private theorem inside (w c k : I32) (pos delta : Point)
    (hw : 11 ≤ w.val ∧ w.val ≤ 30)
    (hp : Inset w.val pos) (hc : c.val = index w.val pos)
    (dx : -1 ≤ delta.1 ∧ delta.1 ≤ 1) (dy : -1 ≤ delta.2 ∧ delta.2 ≤ 1)
    (hk : k.val = c.val + (delta.2 * w.val + delta.1)) :
    Near w c k ∧ (delta.1 ≠ 0 ∨ delta.2 ≠ 0 → distance c.val k.val w.val = 1) ∧
    k.val / w.val = pos.2 + delta.2 := by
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
  · refine ⟨?_, by rw [eq]; exact congrArg Prod.snd dk⟩
    intro ne
    have kx : k.val % w.val = q.1 := by rw [eq]; exact congrArg Prod.fst dk
    have ky : k.val / w.val = q.2 := by rw [eq]; exact congrArg Prod.snd dk
    rw [distance, cx, cy, kx, ky]
    simp only [q, max_def, abs_eq_max_neg]
    split_ifs <;> omega

def Shore (w : I32) (y : Int) :=
  y = (w.val + 2) / 4 - 1 ∨ y = w.val - (w.val + 2) / 4

def Compatible (w k : I32) (t : TerrainType) :=
  t ≠ .Ocean ∧ (t = .Water ↔
    k.val / w.val = (w.val + 2) / 4 ∨ k.val / w.val = w.val - (w.val + 2) / 4 - 1)

def Aligned (kind : MapType) (w : I32) (s : Start) :=
  kind = .Continents → Compatible w s.capital .Field ∧ Compatible w s.first s.terrain ∧
    Compatible w s.second s.terrain

private def Line (kind : MapType) (w : I32) (y : Int) (fish : Bool) (shift step : Int) :=
  ((step = 1 ∧ (shift = 0 ∨ shift = w.val ∨ shift = -w.val)) ∨
    (step = w.val ∧ -1 ≤ shift ∧ shift ≤ 1)) ∧
  (kind = .Continents → step = 1 ∧
    (if fish then shift = (if y * 2 < w.val then w.val else -w.val)
     else shift = 0 ∨ shift = (if y * 2 < w.val then -w.val else w.val)))

private theorem line_total (kind : MapType) (w : I32) (pos : coords.Coords) (fish extra : Bool)
    (hw : 11 ≤ w.val ∧ w.val ≤ 30) (hy : 2 ≤ pos.y.val ∧ pos.y.val ≤ w.val - 3) :
    v2.Home.line kind pos w fish extra ⦃ z => Line kind w pos.y.val fish z.1.val z.2.val ⦄ := by
  have two : (2#i32).val = 2 := by decide
  have zero : (0#i32).val = 0 := by decide
  have neg := sub32 (a := 0#i32) (b := w) (by omega)
  have twice := mul32 (a := pos.y) (b := 2#i32) (by rw [two]; omega)
  have doubleNeg := sub32 (a := 0#i32) (b := I32.wrapping_sub 0#i32 w) (by omega)
  have div : (w / 3#i32) ⦃ _ => True ⦄ :=
    WP.spec_mono (I32.div_spec (x := w) (y := 3#i32) (by decide) (by intro h; exact (show (3#i32).val ≠ -1 by decide) h.2)) (fun _ _ => trivial)
  have neg1 : (I32.wrapping_sub 0#i32 1#i32).val = -1 := by decide
  have neg2 : (I32.wrapping_sub 0#i32 (-1)#i32).val = 1 := by decide
  have one : (1#i32).val = 1 := by decide
  have mone : ((-1)#i32).val = -1 := by decide
  unfold v2.Home.line
  simp only [lift, bind_ok, IScalar.lt_equiv, twice, two]
  split <;> cases kind <;> simp only [bind_ok]
  all_goals try (apply WP.spec_bind div; intro third _; split)
  all_goals
    try simp only [bind_ok]
    split_ifs <;> simp only [WP.spec_ok, Line, doubleNeg, neg, neg1, neg2, zero, one,
      mone, reduceCtorEq, false_implies, true_implies, and_true, true_and, or_true, true_or,
      zero_sub, neg_neg] <;> (try split_ifs) <;> simp

private theorem fits_sites (w : I32) (s : Start) (pos : Point)
    (hw : 11 ≤ w.val ∧ w.val ≤ 30) (hp : Inset w.val pos)
    (hc : s.capital.val = index w.val pos) (kind : MapType)
    (shore : kind = .Continents → Shore w pos.2)
    (fish : Bool) (water : s.terrain = .Water ↔ fish = true) (shallow : s.terrain ≠ .Ocean)
    (shift step gap : Int) (line : Line kind w pos.2 fish shift step)
    (flip : gap = step ∨ gap = -step)
    (first : s.first.val = s.capital.val + shift - gap)
    (second : s.second.val = s.capital.val + shift + gap) :
    Fits w s ∧ Aligned kind w s := by
  have center := inside w s.capital s.capital pos (0,0) hw hp hc (by decide) (by decide) (by simp)
  have pair : ∃ x y z : Int, -1 ≤ x ∧ x ≤ 1 ∧ -1 ≤ y ∧ y ≤ 1 ∧ -1 ≤ z ∧ z ≤ 1 ∧
      (x ≠ 0 ∨ y ≠ 0) ∧ (x ≠ 0 ∨ z ≠ 0) ∧
      s.first.val = s.capital.val + (y * w.val + x) ∧
      s.second.val = s.capital.val + (z * w.val + (if step = 1 then -x else x)) ∧
      (step = 1 → y = z ∧ shift = y * w.val) := by
    rcases line.1 with ⟨rfl, h⟩ | ⟨rfl, h⟩
    · rcases h with rfl | rfl | rfl
      · exact ⟨-gap,0,0, by simp; omega⟩
      · exact ⟨-gap,1,1, by simp; omega⟩
      · exact ⟨-gap,-1,-1, by simp; omega⟩
    · have nw : w.val ≠ 1 := by omega
      rcases flip with rfl | rfl
      · exact ⟨shift,-1,1, by simp [nw]; omega⟩
      · exact ⟨shift,1,-1, by simp [nw]; omega⟩
  obtain ⟨x,y,z,lx,ux,ly,uy,lz,uz,a,b,fst,snd,both⟩ := pair
  let x' := if step = 1 then -x else x
  have hx' : -1 ≤ x' ∧ x' ≤ 1 := by unfold x'; split <;> omega
  have one := inside w s.capital s.first pos (x,y) hw hp hc ⟨lx,ux⟩ ⟨ly,uy⟩ fst
  have two := inside w s.capital s.second pos (x',z) hw hp hc hx' ⟨lz,uz⟩ snd
  constructor
  · have limits := line.1
    have nz : x' ≠ 0 ∨ z ≠ 0 := by unfold x'; split <;> omega
    refine ⟨center.1, one.1, two.1, ?_, ?_, ?_, one.2.1 a, two.2.1 nz⟩ <;>
      intro eq <;> have := congrArg IScalar.val eq <;> omega
  · intro cont
    obtain ⟨step1, shape⟩ := line.2 cont
    obtain ⟨rfl, mul⟩ := both step1
    have side := shore cont
    unfold Shore at side
    have cy : s.capital.val / w.val = pos.2 := by simpa using center.2.2
    have fy : s.first.val / w.val = pos.2 + y := one.2.2
    have sy : s.second.val / w.val = pos.2 + y := two.2.2
    refine ⟨⟨by simp, ?_⟩, ⟨shallow, ?_⟩, ⟨shallow, ?_⟩⟩
    · simp only [cy, reduceCtorEq, false_iff]
      omega
    all_goals
      simp only [water, fy, sy]
      have : y = -1 ∨ y = 0 ∨ y = 1 := by omega
      rcases this with rfl | rfl | rfl <;> simp only [neg_mul, one_mul, zero_mul] at mul <;>
        cases fish <;> simp at shape ⊢ <;> split_ifs at shape <;> omega

private theorem locate (w c : I32) (hw : 11 ≤ w.val) (hc : 0 ≤ c.val) :
    coords.Coords.from_index c w ⦃ q => q.y.val = c.val / w.val ⦄ := by
  unfold coords.Coords.from_index
  apply WP.spec_bind (I32.rem_spec c (y := w) (by omega))
  intro x _
  apply WP.spec_bind (I32.div_spec (x := c) (y := w) (by omega) (by omega))
  intro y hy
  rw [Int.tdiv_eq_ediv_of_nonneg hc] at hy
  exact (WP.spec_ok _).2 hy

theorem make_home (w : I32) (hw : 11 ≤ w.val ∧ w.val ≤ 30)
    (t : TribeType) (c : I32) (reflect : Bool) (previous : ResourceType) (pos : Point)
    (hp : Inset w.val pos) (hc : c.val = index w.val pos)
    (kind : MapType) (shore : kind = .Continents → Shore w pos.2) :
    v2.Home.new t c w reflect previous kind ⦃ h => h.start.capital = c ∧ Fits w h.start ∧
      Need t h.start.resource h.start.terrain h.start.count ∧ Aligned kind w h.start ⦄ := by
  have c0 := index_in_bounds w.val pos (by unfold Inset at hp; unfold interior; omega)
  have top : w.val * w.val ≤ 900 := by nlinarith
  obtain ⟨r,g,n,need,shallow,sites⟩ := sites_exact t
  simp only [v2.Home.new, lift, bind_ok, sites, ResourceType.Insts.CoreCmpPartialEqResourceType.eq]
  apply WP.spec_bind (locate w c hw.1 (by omega))
  intro q hq
  have y : q.y.val = pos.2 := by
    rw [hq,hc]
    exact congrArg Prod.snd (decode_index w.val pos (by omega) (by unfold Inset at hp; omega))
  refine WP.spec_bind (Pₘ := fun z : TerrainType × Bool => z.1 = g ∧ (g = .Water ↔ z.2 = true)) ?_ ?_
  · cases g <;> simp [WP.spec_ok]
  rintro ⟨tt, fish⟩ ⟨ground, water⟩
  change tt = g at ground
  subst tt
  apply WP.spec_bind (line_total kind w q fish _ hw (by unfold Inset at hp; omega))
  rintro ⟨shift, step⟩ line
  rw [y] at line
  change Line kind w pos.2 fish shift.val step.val at line
  have lim := line.1
  have add := add32 (a := c) (b := shift) (by omega)
  have zero : (0#i32).val = 0 := by decide
  have neg := sub32 (a := 0#i32) (b := step) (by omega)
  refine WP.spec_bind (Pₘ := fun gap : I32 => gap.val = step.val ∨ gap.val = -step.val) ?_ ?_
  · split <;> rw [WP.spec_ok] <;> omega
  intro gap flip
  rw [WP.spec_ok]
  let chosen : Start :=
    { capital := c
      first := I32.wrapping_sub (I32.wrapping_add c shift) gap
      second := I32.wrapping_add (I32.wrapping_add c shift) gap
      terrain := g
      resource := r
      count := n }
  have pair := fits_sites w chosen pos hw hp hc kind shore fish water shallow _ _ _ line flip
    (by dsimp only [chosen]; rw [sub32 (by omega), add])
    (by dsimp only [chosen]; rw [add32 (by omega), add])
  exact ⟨rfl, pair.1, need, pair.2⟩

end V2
#print axioms V2.make_home
