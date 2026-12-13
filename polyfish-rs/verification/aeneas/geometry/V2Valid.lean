import V2Starts

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types polyfish.states
open polyfish.mapgen.quota.reserve LayoutWrites BoardConstruction QuotaProof PolyfishGeometry

namespace V2
set_option maxHeartbeats 3000000
set_option maxRecDepth 4000

variable {p : v2.Plan} {f : Fields} {cells : List Cell}

def Visible (p : v2.Plan) (f : Fields) (h : v2.Home) :=
  ∀ k plot, k.val ∈ squareSites h.start.capital.val 1 p.width.val →
    h.reserved k = ok (some plot) → p.read f k = ok plot

private theorem direct_hit (p : Plan) (k : I32) (plot : Plot)
    (seat : Nat) (hseat : seat < p.homes.val.length)
    (hit : p.homes.val[seat].reserved k = ok (some plot))
    (before : ∀ i (hi : i < p.homes.val.length), i < seat → p.homes.val[i].reserved k = ok none) :
    p.direct k = ok (some plot) := by
  have run : p.direct k ⦃ out => out = some plot ⦄ := by
    unfold Plan.direct Plan.direct_loop
    refine loop.spec_decr_nat (fun i : Usize => seat + 1 - i.val)
      (fun i => i.val ≤ seat) _ _ _ ?_ ?_
    · intro i hi
      have fit : i.val < p.homes.val.length := by omega
      have test : i < p.homes.len := by
        simpa only [UScalar.lt_equiv, alloc.vec.Vec.len_val] using fit
      simp only [Plan.direct_loop.body, test, ite_true, alloc.vec.Vec.index_slice_index]
      apply WP.spec_bind (alloc.vec.Vec.index_usize_spec p.homes i fit)
      rintro home rfl
      by_cases hfound : i.val = seat
      · subst seat
        simp only [hit, bind_ok, WP.spec_ok]
      · have earlier : i.val < seat := by omega
        simp only [before _ fit earlier, lift, bind_ok, WP.spec_ok]
        have inc : (Usize.wrapping_add i 1#usize).val = i.val + 1 := by
          rw [Usize.wrapping_add_val_eq]
          change (i.val + 1) % _ = i.val + 1
          apply Nat.mod_eq_of_lt
          have bound := p.homes.len.hSize
          change p.homes.val.length < _ at bound
          omega
        change (Usize.wrapping_add i 1#usize).val ≤ seat ∧
          seat + 1 - (Usize.wrapping_add i 1#usize).val < seat + 1 - i.val
        omega
    · exact Nat.zero_le _
  obtain ⟨_, read, rfl⟩ := QuotaProof.returns run
  exact read

private theorem visible {cfg : MapGenSettings} (h : Chosen p cfg) (f : Fields)
    (i : Nat) (hi : i < p.homes.val.length) :
    Visible p f p.homes.val[i] := by
  have it : i < cfg.tribes.val.length := by rwa [← h.homes]
  have ic : i < p.capitals.val.length := by rwa [h.caps]
  have own := h.seat i hi ic it
  intro k plot near hit
  have miss (j : Nat) (hj : j < p.homes.val.length) (earlier : j < i) :
      p.homes.val[j].reserved k = ok none := by
    have jt : j < cfg.tribes.val.length := by rwa [← h.homes]
    have jc : j < p.capitals.val.length := by rwa [h.caps]
    have other := h.seat j hj jc jt
    have outside : k.val ∉ squareSites p.homes.val[j].start.capital.val 1 p.width.val := by
      intro inside
      have same := h.apart j jc i ic k.val
        (by rwa [other.pos.1]) (by rwa [own.pos.1])
      omega
    have hc : k ≠ p.homes.val[j].start.capital :=
      fun e => outside (e.symm ▸ other.fits.1.2)
    have ha : k ≠ p.homes.val[j].start.first :=
      fun e => outside (e.symm ▸ other.fits.2.1.2)
    have hb : k ≠ p.homes.val[j].start.second :=
      fun e => outside (e.symm ▸ other.fits.2.2.1.2)
    simp only [v2.Home.reserved, hc, ha, hb, ite_false]
  simp only [v2.Plan.read, v2.Plan.reserved, direct_hit p k plot i hi hit miss, bind_ok]

private theorem lookup (paint : Drawn p f cells) (hp : Bounds p) {k : I32} (bounds : on_board p.width k)
    {plot : Plot} (read : p.read f k = ok plot)
    (safe : p.kind = .Continents → Compatible p.width k plot.ground) :
    ∃ c, cells[k.val.toNat]? = some c ∧ Canonical p.width k c.tile.coords ∧
      c.tile.terrain_type = plot.ground ∧ contents plot.feature = ok (c.building, c.item) := by
  have hk : Key p k := by simpa only [Key, on_board, hp.area] using bounds
  have lt : k.val.toNat < cells.length := by
    obtain ⟨_, _⟩ := hk
    have size := paint.1
    omega
  have get := List.getElem?_eq_getElem lt
  have row := paint.2 k _ hk get
  obtain ⟨other, eq, ground, features⟩ := row.readback
  have checked := output_total p hp f k hk
  rw [eq, WP.spec_ok] at checked
  have equal := checked.2 plot read safe
  subst other
  exact ⟨_, get, row.pos, ground, features⟩

private theorem unique_coords {w k : I32} {x y : coords.Coords}
    (hx : Canonical w k x) (hy : Canonical w k y) : x = y := by
  have i := hx.1.trans hy.1.symm
  have a := IScalar.eq_of_val_eq (hx.2.1.trans hy.2.1.symm)
  have b := IScalar.eq_of_val_eq (hx.2.2.trans hy.2.2.symm)
  cases x; cases y
  simp_all only

theorem reservation (paint : Drawn p f cells) (hp : Bounds p) (h : v2.Home) (fits : Fits p.width h.start)
    (showing : Visible p f h) (aligned : Aligned p.kind p.width h.start) (t : TribeType)
    (needed : Need t h.start.resource h.start.terrain h.start.count)
    (caps : Capitals) (i : Nat) (cap : coords.Coords) (coord : Canonical p.width h.start.capital cap)
    (home : ∀ k, Near p.width h.start.capital k → BoardConstruction.Home p.width caps i cap k) :
    Reserved cells p.width caps i cap t := by
  obtain ⟨center, first, second, na, nb, ab, da, db⟩ := fits
  refine ⟨coord.1.symm ▸ home _ center, ?_, ?_⟩
  · have r := showing h.start.capital ⟨.Field, h.tribe, .Village⟩ center.2 (by simp [v2.Home.reserved])
    obtain ⟨c, get, pos, field, data⟩ := lookup paint hp center.1 r (fun e => (aligned e).1)
    simp only [contents, StructureState.Insts.CoreDefaultDefault.default,
      StructureType.Insts.CoreDefaultDefault.default, bind_ok, Result.ok.injEq, Prod.mk.injEq] at data
    rw [coord.1]
    exact ⟨c, _, get, unique_coords pos coord, field, data.1.symm, rfl⟩
  · intro req
    obtain ⟨quota, one, two⟩ := needed req
    have item : ∀ k, Near p.width h.start.capital k → h.start.capital ≠ k →
        distance h.start.capital.val k.val p.width.val = 1 →
        h.reserved k = ok (some ⟨h.start.terrain, h.tribe, .Resource h.start.resource⟩) →
        (p.kind = .Continents → Compatible p.width k h.start.terrain) →
        Resource cells p.width caps i cap t k := by
      intro k near ne dist hit safe
      obtain ⟨c, get, _, ground, data⟩ := lookup paint hp near.1 (showing k _ near.2 hit) safe
      simp only [contents, Result.ok.injEq, Prod.mk.injEq] at data
      refine ⟨home k near, by rwa [coord.1], by rw [coord.1]; exact dist,
        c, ⟨h.start.resource⟩, get, data.2.symm, data.1.symm, ?_⟩
      rw [ground]
      exact quota
    refine ⟨_, item _ first na da ?_ (fun e => (aligned e).2.1), ?_⟩
    · simp [v2.Home.reserved, Ne.symm na, one]
    · intro notZebasi
      refine ⟨_, ab, item _ second nb db ?_ (fun e => (aligned e).2.2)⟩
      simp [v2.Home.reserved, Ne.symm nb, Ne.symm ab, two notZebasi]

theorem layout_valid {cfg : MapGenSettings} (chosen : Chosen p cfg) (paint : Drawn p f cells) :
    BoardConstruction.Valid cfg p.width cells p.capitals.deref := by
  have capsView : p.capitals.deref.val = p.capitals.val := by simp [alloc.vec.Vec.deref]
  have capAt (i : Nat) (hi : i < p.capitals.deref.val.length) (hv : i < p.capitals.val.length) :
      p.capitals.deref.val[i] = p.capitals.val[i] := by
    apply Option.some.inj
    rw [← List.getElem?_eq_getElem hi, ← List.getElem?_eq_getElem hv, capsView]
  have apart (i : Nat) (hi : i < p.capitals.deref.val.length) (j : Nat)
      (hj : j < p.capitals.deref.val.length) (k : Int)
      (within : k ∈ squareSites p.capitals.deref.val[i].idx.val 1 p.width.val)
      (inside : k ∈ squareSites p.capitals.deref.val[j].idx.val 1 p.width.val) : i = j := by
    have iv : i < p.capitals.val.length := by rwa [capsView] at hi
    have jv : j < p.capitals.val.length := by rwa [capsView] at hj
    exact chosen.apart i iv j jv k (by rwa [capAt i hi iv] at within)
      (by rwa [capAt j hj jv] at inside)
  refine ⟨chosen.width, chosen.count, by simpa only [capsView] using chosen.caps, paint.1.trans chosen.bounds.area,
    ?_, ?_, apart, ?_⟩
  · intro cell mem
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mem
    have size := paint.1
    have room := chosen.bounds.size.2
    have bound : -2^(IScalarTy.I32.numBits - 1) ≤ (i : Int) ∧ (i : Int) < 2^(IScalarTy.I32.numBits - 1) := by
      change (-2147483648 : Int) ≤ ↑i ∧ (i : Int) < 2147483648
      omega
    let k := I32.ofIntCore (i : Int) bound
    have value : k.val = (i : Int) := I32.ofInt_val_eq bound
    have hk : Key p k := by unfold Key; omega
    have e : k.val.toNat = i := by omega
    exact (paint.2 k _ hk (by rw [e]; exact List.getElem?_eq_getElem hi)).neutral
  · intro k cell hk get
    have key : Key p k := by simpa only [Key, on_board, chosen.bounds.area] using hk
    exact (paint.2 k cell key get).pos
  · intro i hi hc
    have ih : i < p.homes.val.length := by rwa [chosen.homes]
    have iv : i < p.capitals.val.length := by rwa [capsView] at hc
    have seat := chosen.seat i ih iv hi
    rw [capAt i hc iv]
    refine reservation paint chosen.bounds p.homes.val[i] seat.fits (visible chosen f i ih) seat.aligned
      cfg.tribes.val[i] seat.need p.capitals.deref i p.capitals.val[i] seat.pos ?_
    intro k loc
    have hit : k.val ∈ squareSites p.capitals.val[i].idx.val 1 p.width.val := by
      rw [seat.pos.1]
      exact loc.2
    exact ⟨loc.1, hit, fun j hj => apart i hc j hj k.val (by rwa [capAt i hc iv])⟩

end V2
#print axioms V2.reservation
#print axioms V2.layout_valid
