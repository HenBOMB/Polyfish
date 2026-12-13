import V2Core
import V2Frame

open Aeneas Aeneas.Std Result
open polyfish polyfish.types polyfish.mapgen polyfish.mapgen.v2

namespace V2

set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
set_option linter.unusedSimpArgs false

private theorem result_ok {α} {r : Result α} (h : r ⦃ _ => True ⦄) : ∃ a, r = ok a := by
  cases r <;> simp_all [WP.spec_ok, WP.spec_div]

private theorem ok_ite {α} (p : Prop) [Decidable p] (a b : α) :
    (if p then ok a else ok b) = ok (if p then a else b) := by
  split <;> rfl

private theorem ite_done {α} (p : Prop) [Decidable p] {a b : Result α}
    (ha : a ⦃ _ => True ⦄) (hb : b ⦃ _ => True ⦄) :
    (if p then a else b) ⦃ _ => True ⦄ := by
  by_cases h : p <;> simp only [h, ite_true, ite_false] <;> assumption

private theorem div_total' (a b : I32) (pos : 0 < b.val) : (a / b) ⦃ _ => True ⦄ :=
  WP.spec_mono (I32.div_spec (x := a) (y := b) (by omega) (by omega)) (by simp)

private theorem rem_total' (a b : I32) (pos : 0 < b.val) : (a % b) ⦃ _ => True ⦄ :=
  WP.spec_mono (I32.rem_spec a (by omega : b.val ≠ 0)) (by simp)

private noncomputable def quotient (a b : I32) (pos : 0 < b.val) :=
  Classical.choose (result_ok (div_total' a b pos))

private noncomputable def remainder (a b : I32) (pos : 0 < b.val) :=
  Classical.choose (result_ok (rem_total' a b pos))

private theorem div_ok (a b : I32) (pos : 0 < b.val) : a / b = ok (quotient a b pos) :=
  Classical.choose_spec (result_ok (div_total' a b pos))

private theorem rem_ok (a b : I32) (pos : 0 < b.val) : a % b = ok (remainder a b pos) :=
  Classical.choose_spec (result_ok (rem_total' a b pos))

private theorem abs_ok (k : I32) : water_shapes.absolute k =
    ok (if k < 0#i32 then I32.wrapping_sub 0#i32 k else k) := by
  unfold water_shapes.absolute
  rw [ok_ite]

private theorem inset_ok (w : I32) : water_shapes.pangea_inset w =
    ok (if w = 11#i32 then 2#i32 else if w = 14#i32 then 3#i32 else 4#i32) := by
  simp only [water_shapes.pangea_inset, ok_ite]

private theorem pangea_width_ok (w : I32) : ∃ s, water_shapes.pangea_width w = ok s := by
  unfold water_shapes.pangea_width
  split <;> exact ⟨_, rfl⟩

macro "normalize_mask" : tactic =>
  `(tactic| simp (config := { maxSteps := 1000000 }) (disch := decide) only
      [lift, bind_ok, ok_ite, div_ok, rem_ok, abs_ok, inset_ok, WP.spec_ok])

private theorem lakes_done (w high : I32) (sym : Bool) (x y : I32) :
    water_shapes.lakes w high sym x y ⦃ _ => True ⦄ := by
  unfold water_shapes.lakes
  normalize_mask

private theorem sea_offshore_done (w : I32) (n : Usize) (sym : Bool) (x y : I32) :
    water_shapes.offshore w n sym x y ⦃ _ => True ⦄ := by
  unfold water_shapes.offshore
  normalize_mask
  split <;> normalize_mask

private theorem mainland_offshore_done (w : I32) (sym : Bool) (x y : I32) :
    geography.offshore w sym x y ⦃ _ => True ⦄ := by
  unfold geography.offshore
  normalize_mask
  split <;> normalize_mask

private theorem arch_center_done (w middle : I32) (n : Usize) (sym : Bool) (x : I32) :
    water_shapes.arch_center w middle n sym x ⦃ _ => True ⦄ := by
  unfold water_shapes.arch_center
  normalize_mask

private theorem world_duel_done (w high : I32) (sym : Bool) (x y : I32) :
    water_shapes.world_duel w high sym x y ⦃ _ => True ⦄ := by
  unfold water_shapes.world_duel
  apply ite_done
  · normalize_mask
  · refine WP.spec_bind (Pₘ := fun _ => True) ?_ ?_
    · split <;> exact (WP.spec_ok _).mpr trivial
    · intro reach _
      refine WP.spec_bind (Pₘ := fun _ => True) ?_ ?_
      · split <;> exact (WP.spec_ok _).mpr trivial
      · intro central _
        normalize_mask

private noncomputable def answer {α} {r : Result α} (h : r ⦃ _ => True ⦄) :=
  Classical.choose (result_ok h)

private theorem answer_ok {α} {r : Result α} (h : r ⦃ _ => True ⦄) : r = ok (answer h) :=
  Classical.choose_spec (result_ok h)

private noncomputable def arch_center_answer (w middle : I32) (n : Usize) (sym : Bool) (x : I32) :=
  answer (arch_center_done w middle n sym x)

private theorem arch_center_ok (w middle : I32) (n : Usize) (sym : Bool) (x : I32) :
    water_shapes.arch_center w middle n sym x = ok (arch_center_answer w middle n sym x) :=
  answer_ok _

private theorem archipelago_done (w high middle : I32) (n : Usize) (sym : Bool) (x y : I32) :
    water_shapes.archipelago w high middle n sym x y ⦃ _ => True ⦄ := by
  unfold water_shapes.archipelago
  simp only [arch_center_ok]
  normalize_mask

private theorem water_world_done (w high middle : I32) (n : Usize) (sym : Bool) (x y : I32) :
    water_shapes.water_world w high middle n sym x y ⦃ _ => True ⦄ := by
  unfold water_shapes.water_world
  apply ite_done
  · exact world_duel_done w high sym x y
  · by_cases h : w = 30#i32 <;> simp only [h, ite_true, ite_false] <;> normalize_mask

private theorem land_done (kind : MapType) (w high middle : I32)
    (n : Usize) (sym : Bool) (x y : I32) :
    water_shapes.land kind w high middle n sym x y ⦃ _ => True ⦄ := by
  obtain ⟨_, hWidth⟩ := pangea_width_ok w
  obtain ⟨_, hOffshore⟩ := result_ok (sea_offshore_done w n sym x y)
  obtain ⟨_, hLakes⟩ := result_ok (lakes_done w high sym x y)
  obtain ⟨_, hArch⟩ := result_ok (archipelago_done w high middle n sym x y)
  obtain ⟨_, hWorld⟩ := result_ok (water_world_done w high middle n sym x y)
  have hNone : MapType.Insts.CoreCmpPartialEqMapType.eq .None .Pangea = ok false := rfl
  have hPangea : MapType.Insts.CoreCmpPartialEqMapType.eq .Pangea .Pangea = ok true := rfl
  cases kind <;> simp only [water_shapes.land, hWidth, hOffshore, hLakes, hArch, hWorld,
    hNone, hPangea] <;> normalize_mask

private theorem settlement_done (kind : MapType) (w high middle : I32)
    (n : Usize) (sym : Bool) (x y : I32) :
    water_shapes.settlement kind w high middle n sym x y ⦃ _ => True ⦄ := by
  obtain ⟨_, hOffshore⟩ := result_ok (sea_offshore_done w n sym x y)
  obtain ⟨_, hArch⟩ := result_ok (land_done .Archipelago w high middle n sym x y)
  obtain ⟨_, hWorld⟩ := result_ok (land_done .WaterWorld w high middle n sym x y)
  have corner : water_shapes.corner_row w high sym y ⦃ _ => True ⦄ := by
    unfold water_shapes.corner_row
    normalize_mask
  obtain ⟨_, hCorner⟩ := result_ok corner
  have eAW : MapType.Insts.CoreCmpPartialEqMapType.eq .Archipelago .WaterWorld = ok false := rfl
  have eWW : MapType.Insts.CoreCmpPartialEqMapType.eq .WaterWorld .WaterWorld = ok true := rfl
  cases kind <;> simp only [water_shapes.settlement, hOffshore, hArch, hWorld, hCorner,
    eAW, eWW, bind_ok, Bool.false_eq_true, eq_self, ite_true, ite_false]
  all_goals normalize_mask

private theorem plan_land_done (p : Plan) (f : Frame) (x y : I32) :
    geography.Plan.land p f x y ⦃ _ => True ⦄ := by
  obtain ⟨_, hOffshore⟩ := result_ok (mainland_offshore_done p.width p.symmetric x y)
  cases h : p.kind <;> simp only [geography.Plan.land, h, hOffshore]
  case Drylands => exact (WP.spec_ok _).mpr trivial
  case Continents => normalize_mask
  all_goals exact land_done _ p.width f.x1 f.middle p.homes.len p.symmetric x y

private abbrev AxesReturn :=
  ∀ (w : I32) (crowd sym : Bool) (kind : MapType), Frame.axes w crowd sym kind ⦃ _ => True ⦄

private theorem seeded_using (axes : AxesReturn) (p : Plan) (c : coords.Coords) :
    geography.Plan.seeded_site p c ⦃ _ => True ⦄ := by
  obtain ⟨_, hOffshore⟩ := result_ok (mainland_offshore_done p.width p.symmetric c.x c.y)
  cases h : p.kind <;> simp only [geography.Plan.seeded_site, h, hOffshore]
  case Drylands => exact (WP.spec_ok _).mpr trivial
  case Continents => normalize_mask
  all_goals
    apply WP.spec_bind (axes p.width _ p.symmetric _)
    intro f _
    exact settlement_done _ p.width f.x1 f.middle p.homes.len p.symmetric c.x c.y

private theorem coords_done (k w : I32) (hw : 0 < w.val) :
    coords.Coords.from_index k w ⦃ _ => True ⦄ := by
  unfold coords.Coords.from_index
  apply WP.spec_bind (rem_total' k w hw)
  intro _ _
  apply WP.spec_bind (div_total' k w hw)
  intro _ _
  exact (WP.spec_ok _).mpr trivial

private theorem surface_using (axes : AxesReturn) (p : Plan) (hp : Bounds p)
    (k : I32) (t : TerrainType) : geography.Plan.surface p k t ⦃ _ => True ⦄ := by
  have hw : 0 < p.width.val := by have := hp.wide.1; omega
  unfold geography.Plan.surface
  refine WP.spec_bind (Pₘ := fun _ => True) ?_ ?_
  · cases p.kind <;> exact (WP.spec_ok _).mpr trivial
  rintro ⟨mt, b⟩ _
  simp only [Aeneas.Std.uncurry]
  apply ite_done
  · exact (WP.spec_ok _).mpr trivial
  apply WP.spec_bind (coords_done k p.width hw)
  intro c _
  apply WP.spec_bind (axes _ _ _ _)
  intro f _
  let q := { p with kind := mt }
  obtain ⟨_, h0⟩ := result_ok (plan_land_done q f c.x c.y)
  obtain ⟨_, h1⟩ := result_ok (plan_land_done q f (I32.wrapping_sub c.x 1#i32) c.y)
  obtain ⟨_, h2⟩ := result_ok (plan_land_done q f (I32.wrapping_add c.x 1#i32) c.y)
  obtain ⟨_, h3⟩ := result_ok (plan_land_done q f c.x (I32.wrapping_sub c.y 1#i32))
  obtain ⟨_, h4⟩ := result_ok (plan_land_done q f c.x (I32.wrapping_add c.y 1#i32))
  obtain ⟨_, hs⟩ := result_ok (seeded_using axes q c)
  unfold q at *
  simp only [lift, bind_ok, h0, h1, h2, h3, h4, hs, ok_ite, WP.spec_ok]

theorem seeded_total (p : Plan) (c : coords.Coords) :
    geography.Plan.seeded_site p c ⦃ _ => True ⦄ :=
  seeded_using axes_return p c

theorem surface_total (p : Plan) (hp : Bounds p) (k : I32) (_hk : Key p k) (t : TerrainType) :
    geography.Plan.surface p k t ⦃ _ => True ⦄ :=
  surface_using axes_return p hp k t

end V2

#print axioms V2.seeded_total
#print axioms V2.surface_total
