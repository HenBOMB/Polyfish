import QuotaProof
import GeometryUniversal
import ReservedLattice

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types polyfish.states
open polyfish.mapgen.quota.reserve QuotaProof PolyfishGeometry ReservedLattice

namespace V2
set_option maxHeartbeats 4000000
set_option maxRecDepth 4000

def Rows (f : Frame) (w : Int) (crowd sym : Bool) : Prop :=
  let high := if sym then w - 3 else if crowd then 2 + 2 * (w / 3) else 2 + w / 2
  ((f.x0.val = 2 ∧ f.x1.val = high) ∨ (f.x0.val = high ∧ f.x1.val = 2)) ∧
  ((f.y0.val = 2 ∧ f.y1.val = high) ∨ (f.y0.val = high ∧ f.y1.val = 2)) ∧
  f.middle.val = 2 + w / 3

def SupportedWidth (w : Int) : Prop :=
  w = 11 ∨ w = 14 ∨ w = 16 ∨ w = 18 ∨ w = 20 ∨ w = 30

theorem width_supported {size : MapSize} {w : I32} (width : size.get_size = ok w) : SupportedWidth w.val := by
  cases size <;> simp [MapSize.get_size] at width <;> rw [← width] <;> unfold SupportedWidth <;> decide

structure AxisValues where
  left : Int
  right : Int
  middle : Int
  up : Int
  down : Int

def axisValues (w : Int) (crowd sym : Bool) (kind : MapType) : AxisValues :=
  match kind with
  | .Drylands =>
    let high := if sym then w - 3 else if crowd then 2 + 2 * (w / 3) else 2 + w / 2
    ⟨2, high, 2 + w / 3, 2, high⟩
  | .Continents =>
    let depth := (w + 2) / 4
    ⟨2, w - 3, w / 2, depth - 1, w - depth⟩
  | .Pangea | .None =>
    let (x, y) := if w = 11 then (2, 2) else if w = 14 then (2, 3)
      else if w = 16 ∨ w = 18 then (2, 4) else if w = 20 then (3, 4) else (6, 4)
    ⟨x, w - 1 - x, w / 2, y, w - 1 - y⟩
  | .Lakes | .Archipelago | .WaterWorld =>
    let high := if crowd then 2 + 2 * (w / 3) else if w = 11 ∧ sym = false then 7 else w - 3
    ⟨2, high, 2 + w / 3, 2, high⟩

def OrderedAxes (f : Frame) (w : Int) (crowd sym : Bool) (kind : MapType) : Prop :=
  let a := axisValues w crowd sym kind
  f.x0.val = a.left ∧ f.x1.val = a.right ∧ f.middle.val = a.middle ∧
  f.y0.val = a.up ∧ f.y1.val = a.down

def KindRows (f : Frame) (w : Int) (crowd sym : Bool) (kind : MapType) : Prop :=
  let a := axisValues w crowd sym kind
  ((f.x0.val = a.left ∧ f.x1.val = a.right) ∨ (f.x0.val = a.right ∧ f.x1.val = a.left)) ∧
  ((f.y0.val = a.up ∧ f.y1.val = a.down) ∨ (f.y0.val = a.down ∧ f.y1.val = a.up)) ∧
  f.middle.val = a.middle

def place (f : Frame) : Nat → Point
  | 0 => (f.x0.val, f.y0.val)
  | 1 => (f.x1.val, f.y1.val)
  | 2 => (f.x0.val, f.y1.val)
  | 3 => (f.x1.val, f.y0.val)
  | 4 => (f.middle.val, f.y0.val)
  | _ => (f.middle.val, f.y1.val)

def Inset (w : Int) (p : Point) :=
  2 ≤ p.1 ∧ p.1 ≤ w - 3 ∧ 2 ≤ p.2 ∧ p.2 ≤ w - 3

structure FrameOK (f : Frame) (w : Int) (n : Nat) (sym : Bool) (kind : MapType) : Prop where
  rows : KindRows f w (decide (5 ≤ n)) sym kind
  inset : ∀ i, i < n → Inset w (place f i)
  apart : ∀ i, i < n → ∀ j, j < n → ∀ pos,
    radiusOne (place f i) pos → radiusOne (place f j) pos → i = j

theorem FrameOK.axes {f w n sym kind} (h : FrameOK f w n sym kind) (dry : kind = .Drylands) :
    Rows f w (decide (5 ≤ n)) sym := by
  subst kind
  exact h.rows

theorem FrameOK.continents {f w n sym kind} (h : FrameOK f w n sym kind) (kindEq : kind = .Continents) :
    (f.y0.val = (w + 2) / 4 - 1 ∧ f.y1.val = w - (w + 2) / 4) ∨
    (f.y1.val = (w + 2) / 4 - 1 ∧ f.y0.val = w - (w + 2) / 4) := by
  subst kind
  exact h.rows.2.1.imp id And.symm

theorem add32 {a b : I32} (h : -2147483648 ≤ a.val + b.val ∧ a.val + b.val < 2147483648) :
    (I32.wrapping_add a b).val = a.val + b.val := by
  rw [I32.wrapping_add_val_eq]
  apply Int.bmod_eq_of_le <;> omega

theorem sub32 {a b : I32} (h : -2147483648 ≤ a.val - b.val ∧ a.val - b.val < 2147483648) :
    (I32.wrapping_sub a b).val = a.val - b.val := by
  rw [I32.wrapping_sub_val_eq]
  apply Int.bmod_eq_of_le <;> omega

theorem mul32 {a b : I32} (h : -2147483648 ≤ a.val * b.val ∧ a.val * b.val < 2147483648) :
    (I32.wrapping_mul a b).val = a.val * b.val := by
  rw [I32.wrapping_mul_val_eq]
  apply Int.bmod_eq_of_le <;> omega

theorem six {i : Nat} (h : i < 6) : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 := by omega

private def AxisBounds (w : Int) (crowd : Bool) (a : AxisValues) : Prop :=
  2 ≤ a.left ∧ a.left + 3 ≤ a.right ∧ a.right ≤ w - 3 ∧
  2 ≤ a.up ∧ a.up + 3 ≤ a.down ∧ a.down ≤ w - 3 ∧
  (crowd = true → a.left + 3 ≤ a.middle ∧ a.middle + 3 ≤ a.right)

private theorem axis_bounds (w : Int) (valid : SupportedWidth w) (crowd sym : Bool) (kind : MapType) :
    AxisBounds w crowd (axisValues w crowd sym kind) := by
  rcases valid with rfl | rfl | rfl | rfl | rfl | rfl <;>
    cases crowd <;> cases sym <;> cases kind <;> unfold AxisBounds <;> decide

private theorem valid_axes (f : Frame) (w : Int) (n : Nat) (sym : Bool) (kind : MapType)
    (valid : SupportedWidth w) (hn : n ≤ 6)
    (axes : KindRows f w (decide (5 ≤ n)) sym kind) : FrameOK f w n sym kind := by
  obtain ⟨xl, xgap, xr, yu, ygap, yd, mid⟩ := axis_bounds w valid (decide (5 ≤ n)) sym kind
  have xs := axes.1
  have ys := axes.2.1
  have hm := axes.2.2
  refine ⟨axes, ?_, ?_⟩
  · intro i hi
    simp only [decide_eq_true_eq] at mid
    rcases six (hi.trans_le hn) with rfl|rfl|rfl|rfl|rfl|rfl <;>
      simp only [Inset, place] <;> omega
  · intro i hi j hj pos x y
    have bx : f.x0.val + 3 ≤ f.x1.val ∨ f.x1.val + 3 ≤ f.x0.val := by omega
    have by' : f.y0.val + 3 ≤ f.y1.val ∨ f.y1.val + 3 ≤ f.y0.val := by omega
    have bm : 5 ≤ n →
        (f.middle.val + 3 ≤ f.x0.val ∨ f.x0.val + 3 ≤ f.middle.val) ∧
        (f.middle.val + 3 ≤ f.x1.val ∨ f.x1.val + 3 ≤ f.middle.val) := by
      intro big
      have hm' := mid (decide_eq_true big)
      omega
    clear axes xs ys hm mid xl xgap xr yu ygap yd
    rcases six (hi.trans_le hn) with rfl|rfl|rfl|rfl|rfl|rfl <;>
      rcases six (hj.trans_le hn) with rfl|rfl|rfl|rfl|rfl|rfl <;>
      simp only [radiusOne, place] at x y <;> omega

private theorem divided (w b : I32) (hw : 0 ≤ w.val) (hb : 0 < b.val) :
    (w / b) ⦃ t => t.val = w.val / b.val ⦄ := by
  simpa only [Int.tdiv_eq_ediv_of_nonneg hw] using
    I32.div_spec (x := w) (y := b) (by omega) (by omega)

private theorem two : (2#i32).val = 2 := by decide
private theorem three : (3#i32).val = 3 := by decide
private theorem one : (1#i32).val = 1 := by decide
private theorem four : (4#i32).val = 4 := by decide

private theorem sub_const (w b : I32) (hw : 0 ≤ w.val ∧ w.val ≤ 30) (hb : 0 ≤ b.val ∧ b.val ≤ 30) :
    (I32.wrapping_sub w b).val = w.val - b.val := sub32 (by omega)

private theorem sub_corner (w x : I32) (hw : 11 ≤ w.val ∧ w.val ≤ 30) (hx : 0 ≤ x.val ∧ x.val ≤ 30) :
    ((I32.wrapping_sub w 1#i32).wrapping_sub x).val = w.val - 1 - x.val := by
  have far := sub_const w 1#i32 ⟨by omega, hw.2⟩ (by decide)
  rw [sub_const _ x (by rw [far, one]; omega) hx, far, one]

private theorem axes_dry (w : I32) (crowd sym : Bool) (hw : 11 ≤ w.val ∧ w.val ≤ 30) :
    Frame.dry w crowd sym ⦃ f => OrderedAxes f w.val crowd sym .Drylands ⦄ := by
  unfold Frame.dry
  apply WP.spec_bind (divided w 3#i32 (by omega) (by decide))
  intro third ht
  rw [three] at ht
  have middle := add32 (a := 2#i32) (b := third) (by rw [two]; omega)
  have high := sub_const w 3#i32 ⟨by omega, hw.2⟩ (by decide)
  have mul := mul32 (a := 2#i32) (b := third) (by rw [two]; omega)
  have crowdedHigh := add32 (a := 2#i32) (b := I32.wrapping_mul 2#i32 third) (by rw [mul, two]; omega)
  cases sym <;> cases crowd <;>
    simp only [lift, bind_ok, Bool.false_eq_true, ite_true, ite_false,
      WP.spec_ok, OrderedAxes, axisValues, high, crowdedHigh, mul, middle, two, three, ht, and_self]
  apply WP.spec_bind (divided w 2#i32 (by omega) (by decide))
  intro half hh
  rw [two] at hh
  rw [WP.spec_ok]
  have ordinary := add32 (a := 2#i32) (b := half) (by rw [two]; omega)
  simp [middle, ordinary, hh, ht]

private theorem axes_other (w : I32) (crowd sym : Bool) (kind : MapType) (hw : 11 ≤ w.val ∧ w.val ≤ 30)
    (which : kind = .Lakes ∨ kind = .Archipelago ∨ kind = .WaterWorld) :
    Frame.axes w crowd sym kind ⦃ f => OrderedAxes f w.val crowd sym kind ⦄ := by
  have high := sub_const w 3#i32 ⟨by omega, hw.2⟩ (by decide)
  have width11 : (11#i32).val = 11 := by decide
  have seven : (7#i32).val = 7 := by decide
  have highSpec : (if crowd then do
      let i ← w / 3#i32
      ok (I32.wrapping_add 2#i32 (I32.wrapping_mul 2#i32 i))
      else if w = 11#i32 then if sym then ok (I32.wrapping_sub w 3#i32) else ok 7#i32
        else ok (I32.wrapping_sub w 3#i32)) ⦃ t =>
        t.val = if crowd then 2 + 2 * (w.val / 3) else if w.val = 11 ∧ sym = false then 7 else w.val - 3 ⦄ := by
    cases crowd <;> simp only [Bool.false_eq_true, ite_true, ite_false]
    · simp only [IScalar.eq_equiv, width11]
      split <;> cases sym <;> simp_all [WP.spec_ok]
    · apply WP.spec_bind (divided w 3#i32 (by omega) (by decide))
      intro third ht
      rw [three] at ht
      have mul := mul32 (a := 2#i32) (b := third) (by rw [two]; omega)
      rw [WP.spec_ok, add32 (by rw [mul, two]; omega), mul, two, ht]
  rcases which with rfl | rfl | rfl <;> simp only [Frame.axes, lift, bind_ok]
  all_goals
    apply WP.spec_bind highSpec
    intro far hf
    apply WP.spec_bind (divided w 3#i32 (by omega) (by decide))
    intro third ht
    rw [three] at ht
    rw [WP.spec_ok]
    have middle := add32 (a := 2#i32) (b := third) (by rw [two]; omega)
    simp [OrderedAxes, axisValues, middle, ht, hf]

private theorem axes_continents (w : I32) (crowd sym : Bool) (hw : 11 ≤ w.val ∧ w.val ≤ 30) :
    Frame.axes w crowd sym .Continents ⦃ f => OrderedAxes f w.val crowd sym .Continents ⦄ := by
  simp only [Frame.axes, lift, bind_ok]
  have added := add32 (a := w) (b := 2#i32) (by rw [two]; omega)
  rw [two] at added
  apply WP.spec_bind (divided _ 4#i32 (by rw [added]; omega) (by decide))
  intro depth hd
  rw [added, four] at hd
  apply WP.spec_bind (divided w 2#i32 (by omega) (by decide))
  intro half hh
  rw [two] at hh
  rw [WP.spec_ok]
  have far := sub_const w 3#i32 ⟨by omega, hw.2⟩ (by decide)
  have near := sub_const depth 1#i32 (by omega) (by decide)
  have other := sub_const w depth ⟨by omega, hw.2⟩ (by omega)
  simp [OrderedAxes, axisValues, far, near, other, hh, hd]

private theorem axes_round (w : I32) (crowd sym : Bool) (kind : MapType) (hw : 11 ≤ w.val ∧ w.val ≤ 30)
    (which : kind = .None ∨ kind = .Pangea) :
    Frame.axes w crowd sym kind ⦃ f => OrderedAxes f w.val crowd sym kind ⦄ := by
  rcases which with rfl | rfl <;> simp only [Frame.axes, lift, bind_ok]
  all_goals split <;> simp only [bind_ok, Aeneas.Std.uncurry]
  all_goals
    apply WP.spec_bind (divided _ 2#i32 (by omega) (by decide))
    intro half hh
    rw [two] at hh
    simp only [WP.spec_ok, OrderedAxes, axisValues]
    simp (disch := decide) only [sub_corner _ _ hw, hh]
    first
    | decide
    | rename_i n11 n14 n16 n18 n20
      have n11' : w.val ≠ 11 := fun eq => n11 (IScalar.eq_of_val_eq eq)
      have n14' : w.val ≠ 14 := fun eq => n14 (IScalar.eq_of_val_eq eq)
      have n16' : w.val ≠ 16 := fun eq => n16 (IScalar.eq_of_val_eq eq)
      have n18' : w.val ≠ 18 := fun eq => n18 (IScalar.eq_of_val_eq eq)
      have n20' : w.val ≠ 20 := fun eq => n20 (IScalar.eq_of_val_eq eq)
      simp [n11', n14', n16', n18', n20']

theorem axes_total (w : I32) (crowd sym : Bool) (kind : MapType) (valid : SupportedWidth w.val) :
    Frame.axes w crowd sym kind ⦃ f => OrderedAxes f w.val crowd sym kind ⦄ := by
  have hw : 11 ≤ w.val ∧ w.val ≤ 30 := by unfold SupportedWidth at valid; omega
  cases kind with
  | Drylands => exact axes_dry w crowd sym hw
  | Continents => exact axes_continents w crowd sym hw
  | None => exact axes_round w crowd sym _ hw (by simp)
  | Pangea => exact axes_round w crowd sym _ hw (by simp)
  | Lakes => exact axes_other w crowd sym _ hw (by simp)
  | Archipelago => exact axes_other w crowd sym _ hw (by simp)
  | WaterWorld => exact axes_other w crowd sym _ hw (by simp)

private theorem safe_div (w b : I32) (hb : 0 < b.val) : (w / b) ⦃ _ => True ⦄ :=
  WP.spec_mono (I32.div_spec (x := w) (y := b) (by omega) (by omega)) (by simp)

private theorem safe_ok {α : Type} (x : α) : (ok x) ⦃ _ => True ⦄ := (WP.spec_ok _).mpr trivial

theorem axes_return (w : I32) (crowd sym : Bool) (kind : MapType) : Frame.axes w crowd sym kind ⦃ _ => True ⦄ := by
  cases kind <;> simp only [Frame.axes, Frame.dry]
  case None | Pangea =>
    split <;> simp only [bind_ok, lift, Aeneas.Std.uncurry] <;>
      apply WP.spec_bind (safe_div _ _ (by decide)) <;> intros <;> exact safe_ok _
  case Continents =>
    simp only [lift, bind_ok]
    apply WP.spec_bind (safe_div _ _ (by decide))
    intro _ _
    apply WP.spec_bind (safe_div _ _ (by decide))
    intro _ _
    exact safe_ok _
  case Drylands =>
    simp only [lift, bind_ok]
    apply WP.spec_bind (safe_div _ _ (by decide))
    intro _ _
    cases sym <;> cases crowd <;> simp only [Bool.false_eq_true, ite_false, ite_true] <;>
      first | exact safe_ok _ | (apply WP.spec_bind (safe_div _ _ (by decide)); intros; exact safe_ok _)
  case Lakes | Archipelago | WaterWorld =>
    simp only [lift, bind_ok]
    apply WP.spec_bind (Pₘ := fun _ => True)
    · split
      · apply WP.spec_bind (safe_div _ _ (by decide))
        intro _ _
        exact safe_ok _
      · split
        · split <;> exact safe_ok _
        · exact safe_ok _
    · intro _ _
      apply WP.spec_bind (safe_div _ _ (by decide))
      intro _ _
      exact safe_ok _

theorem frame_total (w draw : I32) (n : Nat) (sym : Bool) (kind : MapType)
    (_hw : 11 ≤ w.val ∧ w.val ≠ 12 ∧ w.val ≤ 30) (hn : n ≤ 6) (_hs : sym = true → n = 2)
    (valid : SupportedWidth w.val) :
    Frame.new w (decide (5 ≤ n)) sym draw kind ⦃ f => FrameOK f w.val n sym kind ⦄ := by
  unfold Frame.new
  apply WP.spec_bind (axes_total w _ sym kind valid)
  rintro f ⟨left, right, mid, up, down⟩
  apply WP.spec_bind (I32.rem_spec draw (y := 2#i32) (by decide))
  intro r _
  split <;> simp only [bind_ok, Aeneas.Std.uncurry]
  all_goals
    apply WP.spec_bind (I32.rem_spec draw (y := 4#i32) (by decide))
    intro t _
    split <;> rw [WP.spec_ok] <;> apply valid_axes _ _ _ _ _ valid hn <;>
      simp only [KindRows, left, right, mid, up, down, and_self, true_or, or_true]

private theorem wrap_point (w x y : I32) (hw : 11 ≤ w.val ∧ w.val ≤ 30)
    (h : Inset w.val (x.val,y.val)) :
    (I32.wrapping_add (I32.wrapping_mul y w) x).val = y.val * w.val + x.val := by
  simp only [Inset] at h
  have lim : 0 ≤ y.val * w.val ∧ y.val * w.val ≤ 900 := by
    constructor <;> nlinarith
  have mul := mul32 (a := y) (b := w) (by omega)
  rw [add32 (by rw [mul]; omega), mul]

theorem site_total (w : I32) (f : Frame) (i : Usize) (hw : 11 ≤ w.val ∧ w.val ≤ 30)
    (inset : Inset w.val (place f i.val)) :
    f.site w i ⦃ c => c.val = index w.val (place f i.val) ⦄ := by
  unfold Frame.site
  generalize i.val = n at *
  split <;> simp only [Aeneas.Std.uncurry, lift, bind_ok, WP.spec_ok]
  all_goals
    simp only [place, index] at inset ⊢
    exact wrap_point _ _ _ hw inset
end V2

#print axioms V2.frame_total
#print axioms V2.site_total
#print axioms V2.axes_return
