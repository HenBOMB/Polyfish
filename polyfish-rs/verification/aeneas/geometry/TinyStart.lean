import TinyPlan
import TinyLayout

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types polyfish.states
open polyfish.mapgen.quota.reserve LayoutWrites BoardConstruction QuotaProof PolyfishGeometry

namespace Tiny
set_option maxHeartbeats 3000000
set_option maxRecDepth 4000

variable {p : v2.Plan} {f : Fields} {cells : List Cell} {a b : TribeType}

def Visible (p : v2.Plan) (f : Fields) (h : v2.Home) :=
  ∀ k plot, k.val ∈ squareSites h.start.capital.val 1 11 →
    h.reserved k = ok (some plot) → p.read f k = ok plot

private theorem visible (h : Chosen p a b) (f : Fields) :
    Visible p f p.first ∧ Visible p f p.second := by
  constructor
  · intro k plot _ hit
    simp only [v2.Plan.read, v2.Plan.reserved, v2.Plan.direct, hit, bind_ok]
  · intro k plot hk hit
    have outside : k.val ∉ squareSites p.first.start.capital.val 1 11 :=
      fun inside => h.apart k.val inside hk
    have hc : k ≠ p.first.start.capital := fun e => outside (e.symm ▸ h.left.1.2)
    have ha : k ≠ p.first.start.first := fun e => outside (e.symm ▸ h.left.2.1.2)
    have hb : k ≠ p.first.start.second := fun e => outside (e.symm ▸ h.left.2.2.1.2)
    have miss : p.first.reserved k = ok none := by
      simp only [v2.Home.reserved, hc, ha, hb, ite_false]
    simp only [v2.Plan.read, v2.Plan.reserved, v2.Plan.direct, miss, hit, bind_ok]

private theorem lookup (paint : Drawn p f cells) {k : I32} (bounds : on_board 11#i32 k)
    {plot : Plot} (read : p.read f k = ok plot) :
    ∃ c, cells[k.val.toNat]? = some c ∧ Canonical 11#i32 k c.tile.coords ∧
      c.tile.terrain_type = plot.ground ∧ contents plot.feature = ok (c.building, c.item) := by
  have hk : Key k := bounds
  have lt : k.val.toNat < cells.length := by rw [paint.1]; unfold Key at hk; omega
  have get := List.getElem?_eq_getElem lt
  have row := paint.2 k _ hk get
  obtain ⟨other, eq, ground, features⟩ := row.readback
  rw [read, Result.ok.injEq] at eq
  cases eq
  exact ⟨_, get, row.pos, ground, features⟩

private theorem unique_coords {k : I32} {x y : coords.Coords}
    (hx : Canonical 11#i32 k x) (hy : Canonical 11#i32 k y) : x = y := by
  have i := hx.1.trans hy.1.symm
  have a := IScalar.eq_of_val_eq (hx.2.1.trans hy.2.1.symm)
  have b := IScalar.eq_of_val_eq (hx.2.2.trans hy.2.2.symm)
  cases x; cases y
  simp_all only

theorem reservation (paint : Drawn p f cells) (h : v2.Home) (fits : Fits h.start)
    (showing : Visible p f h) (t : TribeType)
    (needed : Need t h.start.resource h.start.terrain h.start.count)
    (caps : Capitals) (i : Nat) (cap : coords.Coords) (coord : Canonical 11#i32 h.start.capital cap)
    (home : ∀ k, Near h.start.capital k → BoardConstruction.Home 11#i32 caps i cap k) :
    Reserved cells 11#i32 caps i cap t := by
  obtain ⟨center, first, second, na, nb, ab, da, db⟩ := fits
  refine ⟨coord.1.symm ▸ home _ center, ?_, ?_⟩
  · have r := showing h.start.capital ⟨.Field, h.tribe, .Village⟩ center.2 (by simp [v2.Home.reserved])
    obtain ⟨c, get, pos, field, data⟩ := lookup paint center.1 r
    simp only [contents, StructureState.Insts.CoreDefaultDefault.default,
      StructureType.Insts.CoreDefaultDefault.default, bind_ok, Result.ok.injEq, Prod.mk.injEq] at data
    rw [coord.1]
    exact ⟨c, _, get, unique_coords pos coord, field, data.1.symm, rfl⟩
  · intro req
    obtain ⟨quota, one, two⟩ := needed req
    have item : ∀ k, Near h.start.capital k → h.start.capital ≠ k →
        distance h.start.capital.val k.val 11 = 1 →
        h.reserved k = ok (some ⟨h.start.terrain, h.tribe, .Resource h.start.resource⟩) →
        Resource cells 11#i32 caps i cap t k := by
      intro k near ne dist hit
      obtain ⟨c, get, _, ground, data⟩ := lookup paint near.1 (showing k _ near.2 hit)
      simp only [contents, Result.ok.injEq, Prod.mk.injEq] at data
      refine ⟨home k near, by rwa [coord.1], by rw [coord.1]; exact dist,
        c, ⟨h.start.resource⟩, get, data.2.symm, data.1.symm, ?_⟩
      rw [ground]
      exact quota
    refine ⟨_, item _ first na da ?_, ?_⟩
    · simp [v2.Home.reserved, Ne.symm na, one]
    · intro notZebasi
      refine ⟨_, ab, item _ second nb db ?_⟩
      simp [v2.Home.reserved, Ne.symm nb, Ne.symm ab, two notZebasi]

abbrev pair (x y : coords.Coords) : Capitals := Array.to_slice (Array.make 2#usize [x, y])

theorem layout_valid {cfg : MapGenSettings} (size : cfg.size = .Tiny)
    (roster : cfg.tribes.val = [a, b]) (chosen : Chosen p a b) (paint : Drawn p f cells)
    {x y : coords.Coords} (hx : Canonical 11#i32 p.first.start.capital x)
    (hy : Canonical 11#i32 p.second.start.capital y) :
    BoardConstruction.Valid cfg 11#i32 cells (pair x y) := by
  have two : cfg.tribes.val.length = 2 := by rw [roster]; rfl
  have apart : ∀ i (hi : i < (pair x y).val.length) j (hj : j < (pair x y).val.length) k,
      k ∈ squareSites (pair x y).val[i].idx.val 1 11 →
      k ∈ squareSites (pair x y).val[j].idx.val 1 11 → i = j := by
    intro i hi j hj k l r
    change i < 2 at hi
    change j < 2 at hj
    rcases (show i = 0 ∨ i = 1 by omega) with rfl | rfl <;>
      rcases (show j = 0 ∨ j = 1 by omega) with rfl | rfl
    · rfl
    · change k ∈ squareSites x.idx.val 1 11 at l
      change k ∈ squareSites y.idx.val 1 11 at r
      rw [hx.1] at l
      rw [hy.1] at r
      exact (chosen.apart k l r).elim
    · change k ∈ squareSites y.idx.val 1 11 at l
      change k ∈ squareSites x.idx.val 1 11 at r
      rw [hy.1] at l
      rw [hx.1] at r
      exact (chosen.apart k r l).elim
    · rfl
  refine ⟨by rw [size]; rfl, by omega, two.symm, ?_, ?_, ?_, apart, ?_⟩
  · rw [paint.1]; rfl
  · intro cell mem
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mem
    have lt : i < 121 := by rwa [paint.1] at hi
    have bound : -2^(IScalarTy.I32.numBits - 1) ≤ (i : Int) ∧ (i : Int) < 2^(IScalarTy.I32.numBits - 1) := by
      change (-2147483648 : Int) ≤ ↑i ∧ (i : Int) < 2147483648
      omega
    let k := I32.ofIntCore (i : Int) bound
    have value : k.val = (i : Int) := I32.ofInt_val_eq bound
    have hk : Key k := by unfold Key; omega
    have e : k.val.toNat = i := by omega
    exact (paint.2 k _ hk (by rw [e]; exact List.getElem?_eq_getElem hi)).neutral
  · intro k cell hk get
    exact (paint.2 k cell hk get).pos
  · intro i hi hc
    have small : i < 2 := hi.trans_eq two
    have seat : cfg.tribes.val[i] = [a, b][i] := by
      apply Option.some.inj
      rw [← List.getElem?_eq_getElem hi, ← List.getElem?_eq_getElem (show i < [a,b].length from small), roster]
    rw [seat]
    obtain ⟨left, right⟩ := visible chosen f
    rcases (show i = 0 ∨ i = 1 by omega) with rfl | rfl
    · refine reservation paint p.first chosen.left left a chosen.needA _ 0 x hx ?_
      intro k loc
      have hit : k.val ∈ squareSites x.idx.val 1 11 := by rw [hx.1]; exact loc.2
      exact ⟨loc.1, hit, fun j hj => apart 0 hc j hj k.val hit⟩
    · refine reservation paint p.second chosen.right right b chosen.needB _ 1 y hy ?_
      intro k loc
      have hit : k.val ∈ squareSites y.idx.val 1 11 := by rw [hy.1]; exact loc.2
      exact ⟨loc.1, hit, fun j hj => apart 1 hc j hj k.val hit⟩

end Tiny
#print axioms Tiny.reservation
#print axioms Tiny.layout_valid
