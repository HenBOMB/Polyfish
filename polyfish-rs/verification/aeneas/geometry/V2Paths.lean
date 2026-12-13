import V2Frame
import BoardConstruction

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types polyfish.states
open ReservedLattice QuotaProof LayoutWrites

namespace V2

def bankDepth (w : I32) : Int := (w.val + 2) / 4

def LandAt (b : GameState) (w : I32) (p : Point) : Prop :=
  (0 ≤ p.1 ∧ p.1 < w.val ∧ 0 ≤ p.2 ∧ p.2 < w.val) ∧
  ∃ k tile, k.val = index w.val p ∧ board_tiles.BoardTiles.get b.tiles k = ok (some tile) ∧
    tile.is_water_terrain = ok false

def Adjacent (p q : Point) : Prop := p ≠ q ∧ radiusOne p q

inductive LandPath (b : GameState) (w : I32) : Point → Point → Prop where
  | stay {p} : LandAt b w p → LandPath b w p p
  | step {p q r} : LandPath b w p q → Adjacent q r → LandAt b w r → LandPath b w p r

structure ContinentTerrain (b : GameState) (w : I32) : Prop where
  bank : ∀ x y, 1 ≤ x → x ≤ w.val - 2 →
    ((0 ≤ y ∧ y < bankDepth w) ∨ (w.val - bankDepth w ≤ y ∧ y < w.val)) → LandAt b w (x, y)
  channel : ∀ x, 0 ≤ x → x < w.val →
    ¬LandAt b w (x, bankDepth w) ∧ ¬LandAt b w (x, w.val - bankDepth w - 1)

def BankRule (w k : I32) (t : TerrainType) : Prop :=
  let p := point w.val k.val
  let h := bankDepth w
  (1 ≤ p.1 → p.1 ≤ w.val - 2 →
    ((0 ≤ p.2 ∧ p.2 < h) ∨ (w.val - h ≤ p.2 ∧ p.2 < w.val)) → t ≠ .Water ∧ t ≠ .Ocean) ∧
  (p.2 = h ∨ p.2 = w.val - h - 1 → t = .Water ∨ t = .Ocean)

private theorem empty_fx (e : types.TileEffect) : tile_sets.TileEffects.contains 0#u8 e = ok false := by
  have zero (v : U8) : 0#u8 &&& v = 0#u8 := by
    apply UScalar.eq_of_val_eq
    simp
  simp [tile_sets.TileEffects.contains, tile_sets.TileEffects.bit, lift, bind_ok, zero]

private theorem dry_tile (tile : TileState) (empty : tile.effects = 0#u8) :
    tile.is_water_terrain = ok false ↔
    tile.terrain_type ≠ .Water ∧ tile.terrain_type ≠ .Ocean := by
  cases h : tile.terrain_type <;>
    simp [TileState.is_water_terrain, h, Aeneas.Std.uncurry, TileState.is_flooded,
      TileState.has_effect, TileState.is_algae, empty, empty_fx]

theorem continent_terrain_of_readback {b : GameState} {w : I32} {cells : List Cell}
    (hw : 11 ≤ w.val ∧ w.val ≤ 30) (area : (cells.length : Int) = w.val * w.val)
    (readback : BoardConstruction.Readback cells w b)
    (cellsRule : ∀ k cell, on_board w k → cells[k.val.toNat]? = some cell →
      BankRule w k cell.tile.terrain_type ∧ cell.tile.effects = 0#u8) : ContinentTerrain b w := by
  have width : 0 ≤ w.val := by omega
  have square : w.val * w.val ≤ 900 := by nlinarith
  have atPoint (x y : Int) (hx : 0 ≤ x ∧ x < w.val) (hy : 0 ≤ y ∧ y < w.val) :
      ∃ k tile, k.val = index w.val (x, y) ∧ point w.val k.val = (x, y) ∧
        board_tiles.BoardTiles.get b.tiles k = ok (some tile) ∧ BankRule w k tile.terrain_type ∧ tile.effects = 0#u8 := by
    let j := index w.val (x, y)
    have nonneg : 0 ≤ j := Int.add_nonneg (Int.mul_nonneg hy.1 width) hx.1
    have below : j < w.val * w.val := by
      have next := Int.mul_le_mul_of_nonneg_right (show y + 1 ≤ w.val by omega) width
      rw [Int.add_mul, Int.one_mul] at next
      change y * w.val + x < _
      omega
    have bounded : -2^(IScalarTy.I32.numBits - 1) ≤ j ∧ j < 2^(IScalarTy.I32.numBits - 1) := by
      change (-2147483648 : Int) ≤ j ∧ j < 2147483648
      omega
    let k := I32.ofIntCore j bounded
    have value : k.val = j := I32.ofInt_val_eq bounded
    have on : on_board w k := by simp only [on_board, value]; omega
    have fit : k.val.toNat < cells.length := by omega
    have hit := List.getElem?_eq_getElem fit
    obtain ⟨tile, found, terrain, effects⟩ := (readback k _ on hit).2.2
    obtain ⟨rule, clear⟩ := cellsRule k _ on hit
    refine ⟨k, tile, value, ?_, found, terrain.symm ▸ rule, effects.trans clear⟩
    rw [value]
    exact decode_index w.val (x, y) (by omega) hx
  constructor
  · intro x y left right band
    have hy : 0 ≤ y ∧ y < w.val := by unfold bankDepth at band; omega
    obtain ⟨k, tile, value, coords, found, rule, empty⟩ := atPoint x y ⟨by omega, by omega⟩ hy
    rw [BankRule, coords] at rule
    exact ⟨⟨by omega, by omega, hy.1, hy.2⟩, k, tile, value, found, (dry_tile tile empty).mpr (rule.1 left right band)⟩
  · intro x xlo xhi
    have barrier (y : Int) (row : y = bankDepth w ∨ y = w.val - bankDepth w - 1) :
        ¬LandAt b w (x, y) := by
      have hy : 0 ≤ y ∧ y < w.val := by unfold bankDepth at row; omega
      obtain ⟨k, tile, value, coords, found, rule, empty⟩ := atPoint x y ⟨xlo, xhi⟩ hy
      rw [BankRule, coords] at rule
      rintro ⟨_, j, other, hv, lookup, dry⟩
      have sameKey : j = k := IScalar.eq_of_val_eq (hv.trans value.symm)
      subst j
      have sameTile : other = tile := by simpa using lookup.symm.trans found
      rw [sameTile, dry_tile tile empty] at dry
      exact (rule.2 row).elim dry.1 dry.2
    exact ⟨barrier _ (Or.inl rfl), barrier _ (Or.inr rfl)⟩

def ContinentRows (f : Frame) (w : I32) : Prop :=
  (f.y0.val = bankDepth w - 1 ∧ f.y1.val = w.val - bankDepth w) ∨
  (f.y1.val = bankDepth w - 1 ∧ f.y0.val = w.val - bankDepth w)

def ContinentRegions (w : I32) (caps : BoardConstruction.Capitals) : Prop :=
  ∃ f, ContinentRows f w ∧
    (∀ i, i < caps.val.length → 2 ≤ (place f i).1 ∧ (place f i).1 ≤ w.val - 3) ∧
    ∀ i (hi : i < caps.val.length), caps.val[i].idx.val = index w.val (place f i)

def capitalPoint (w : I32) (caps : BoardConstruction.Capitals) (i : Fin caps.val.length) : Point :=
  point w.val caps.val[i.val].idx.val

def northBank (w : I32) (p : Point) : Bool := decide (p.2 < bankDepth w)

def continentSeats (w : I32) (caps : BoardConstruction.Capitals) (north : Bool) :
    List (Fin caps.val.length) :=
  (List.finRange caps.val.length).filter (fun i => northBank w (capitalPoint w caps i) == north)

structure ContinentsTopology (b : GameState) (w : I32) (caps : BoardConstruction.Capitals) : Prop where
  connected : ∀ i j, LandPath b w (capitalPoint w caps i) (capitalPoint w caps j) ↔
    northBank w (capitalPoint w caps i) = northBank w (capitalPoint w caps j)
  occupied : (∃ i, northBank w (capitalPoint w caps i) = true) ∧
    (∃ i, northBank w (capitalPoint w caps i) = false)
  balanced : (continentSeats w caps true).length ≤ (continentSeats w caps false).length + 1 ∧
    (continentSeats w caps false).length ≤ (continentSeats w caps true).length + 1
  duel : caps.val.length = 2 → ∀ i j, i ≠ j → ¬LandPath b w (capitalPoint w caps i) (capitalPoint w caps j)

private theorem end_land {b w p q} (h : LandPath b w p q) : LandAt b w q := by
  cases h with
  | stay land => exact land
  | step _ _ land => exact land

theorem path_side_iff {b w p q} (h : LandPath b w p q) {y : Int}
    (water : ∀ x, 0 ≤ x → x < w.val → ¬LandAt b w (x, y)) : p.2 < y ↔ q.2 < y := by
  induction h with
  | stay _ => rfl
  | @step q r path adj land ih =>
    have avoid (a : Point) (ha : LandAt b w a) : a.2 ≠ y := by
      obtain ⟨x, z⟩ := a
      obtain ⟨left, right, _, _⟩ := ha.1
      intro eq
      change z = y at eq
      subst z
      exact water x left right ha
    have lq := avoid q (end_land path)
    have lr := avoid r land
    have close := adj.2
    unfold radiusOne at close
    rw [ih]
    omega

private theorem path_row {b w} {y : Int} {lo hi : Int}
    (allLand : ∀ x, lo ≤ x → x ≤ hi → LandAt b w (x, y))
    {a z : Int} (ha : lo ≤ a ∧ a ≤ hi) (hz : lo ≤ z ∧ z ≤ hi) :
    LandPath b w (a, y) (z, y) := by
  have forward (n : Nat) (hn : a + n ≤ hi) : LandPath b w (a, y) (a + n, y) := by
    induction n with
    | zero => simpa using LandPath.stay (allLand a ha.1 ha.2)
    | succ n ih =>
      refine LandPath.step (ih (by omega)) ?_ (allLand _ (by omega) hn)
      simp [Adjacent, radiusOne, Prod.mk.injEq]
      omega
  have backward (n : Nat) (hn : lo ≤ a - n) : LandPath b w (a, y) (a - n, y) := by
    induction n with
    | zero => simpa using LandPath.stay (allLand a ha.1 ha.2)
    | succ n ih =>
      refine LandPath.step (ih (by omega)) ?_ (allLand _ hn (by omega))
      simp [Adjacent, radiusOne, Prod.mk.injEq]
      omega
  by_cases order : a ≤ z
  · have eq : a + (↑(z - a).toNat : Int) = z := by omega
    have fit : a + (↑(z - a).toNat : Int) ≤ hi := by omega
    simpa only [eq] using forward (z - a).toNat fit
  · have eq : a - (↑(a - z).toNat : Int) = z := by omega
    have fit : lo ≤ a - (↑(a - z).toNat : Int) := by omega
    simpa only [eq] using backward (a - z).toNat fit

private def firstRow (i : Nat) : Bool := decide (i = 0 ∨ i = 3 ∨ i = 4)

private theorem place_row (f : Frame) {i : Nat} (hi : i < 6) :
    (place f i).2 = if firstRow i then f.y0.val else f.y1.val := by
  rcases six hi with rfl|rfl|rfl|rfl|rfl|rfl <;> simp [place, firstRow]

private theorem seat_balance (n : Nat) (hn : 2 ≤ n ∧ n ≤ 6) (front : Bool) :
    let north := fun i : Fin n => if front then firstRow i.val else !firstRow i.val
    let top := ((List.finRange n).filter (fun i => north i == true)).length
    let bottom := ((List.finRange n).filter (fun i => north i == false)).length
    top ≤ bottom + 1 ∧ bottom ≤ top + 1 := by
  have cases_n : n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 5 ∨ n = 6 := by omega
  rcases cases_n with rfl | rfl | rfl | rfl | rfl <;> cases front <;> decide

theorem continents_separated {b : GameState} {w : I32} {caps : BoardConstruction.Capitals}
    (hw : 11 ≤ w.val ∧ w.val ≤ 30) (hn : 2 ≤ caps.val.length ∧ caps.val.length ≤ 6)
    (terrain : ContinentTerrain b w) (regions : ContinentRegions w caps) : ContinentsTopology b w caps := by
  obtain ⟨f, rows, inset, placed⟩ := regions
  have depth : 1 ≤ bankDepth w ∧ bankDepth w < w.val - bankDepth w := by
    unfold bankDepth
    omega
  have atPlace (i : Fin caps.val.length) : capitalPoint w caps i = place f i.val := by
    rw [capitalPoint, placed]
    have x := inset i.val i.isLt
    exact decode_index w.val _ (by omega) ⟨by omega, by omega⟩
  have xBounds (i : Fin caps.val.length) :
      1 ≤ (capitalPoint w caps i).1 ∧ (capitalPoint w caps i).1 ≤ w.val - 2 := by
    rw [atPlace]
    have x := inset i.val i.isLt
    omega
  have yRows (i : Fin caps.val.length) :
      (capitalPoint w caps i).2 = bankDepth w - 1 ∨ (capitalPoint w caps i).2 = w.val - bankDepth w := by
    rw [atPlace, place_row f (i.isLt.trans_le hn.2)]
    rcases rows with l | r <;> split <;> omega
  have bySide (i : Fin caps.val.length) : (capitalPoint w caps i).2 =
      if northBank w (capitalPoint w caps i) then bankDepth w - 1 else w.val - bankDepth w := by
    unfold northBank
    simp only [decide_eq_true_eq]
    split <;> have y := yRows i <;> omega
  let front := northBank w (0, f.y0.val)
  have northRow (i : Fin caps.val.length) : northBank w (capitalPoint w caps i) =
      if front then firstRow i.val else !firstRow i.val := by
    rw [atPlace, northBank, place_row f (i.isLt.trans_le hn.2)]
    unfold front northBank
    have lower : bankDepth w - 1 < bankDepth w := by omega
    have upper : bankDepth w ≤ w.val - bankDepth w := by omega
    rcases rows with ⟨a, d⟩ | ⟨a, d⟩ <;> rw [a, d] <;>
      cases firstRow i.val <;> simp [lower, upper]
  have connect (i j : Fin caps.val.length) :
      LandPath b w (capitalPoint w caps i) (capitalPoint w caps j) ↔
      northBank w (capitalPoint w caps i) = northBank w (capitalPoint w caps j) := by
    constructor
    · intro path
      have sides := path_side_iff path (fun x hx hw' => (terrain.channel x hx hw').1)
      simp only [northBank, propext sides]
    · intro same
      have yi := bySide i
      have yj := bySide j
      rw [← same] at yj
      let y := (capitalPoint w caps i).2
      have eq : (capitalPoint w caps j).2 = y := yj.trans yi.symm
      have band : (0 ≤ y ∧ y < bankDepth w) ∨ (w.val - bankDepth w ≤ y ∧ y < w.val) := by
        have yr := yRows i
        dsimp [y]
        omega
      have walk := path_row (fun x hl hr => terrain.bank x y hl hr band) (xBounds i) (xBounds j)
      change LandPath b w ((capitalPoint w caps i).1, (capitalPoint w caps i).2)
        ((capitalPoint w caps j).1, (capitalPoint w caps j).2)
      rw [eq]
      exact walk
  let zero : Fin caps.val.length := ⟨0, by omega⟩
  let one : Fin caps.val.length := ⟨1, by omega⟩
  have z := northRow zero
  have o := northRow one
  change _ = (if front then true else false) at z
  change _ = (if front then false else true) at o
  refine ⟨connect, ?_, ?_, ?_⟩
  · cases h : front with
    | true => exact ⟨⟨zero, by simpa [h] using z⟩, ⟨one, by simpa [h] using o⟩⟩
    | false => exact ⟨⟨one, by simpa [h] using o⟩, ⟨zero, by simpa [h] using z⟩⟩
  · unfold continentSeats
    have count (side : Bool) :
        (List.finRange caps.val.length).filter (fun i => northBank w (capitalPoint w caps i) == side) =
        (List.finRange caps.val.length).filter (fun i => (if front then firstRow i.val else !firstRow i.val) == side) :=
      List.filter_congr (fun i _ => by rw [northRow])
    rw [count true, count false]
    exact seat_balance _ hn front
  · intro two i j ne path
    have hb : ∀ a : Fin caps.val.length, a = zero ∨ a = one := by
      intro a
      have lt := a.isLt
      have az : a.val = 0 ∨ a.val = 1 := by omega
      exact az.imp Fin.ext Fin.ext
    have opposite : northBank w (capitalPoint w caps zero) ≠ northBank w (capitalPoint w caps one) := by
      rw [z, o]
      cases front <;> decide
    rcases hb i with rfl | rfl <;> rcases hb j with rfl | rfl
    · exact ne rfl
    · exact opposite ((connect _ _).mp path)
    · exact opposite ((connect _ _).mp path).symm
    · exact ne rfl

end V2

#print axioms V2.continents_separated
#print axioms V2.continent_terrain_of_readback
