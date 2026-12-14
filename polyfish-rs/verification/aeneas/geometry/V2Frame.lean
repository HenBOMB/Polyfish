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

def place (f : Frame) : Nat → Point
  | 0 => (f.x0.val, f.y0.val)
  | 1 => (f.x1.val, f.y1.val)
  | 2 => (f.x0.val, f.y1.val)
  | 3 => (f.x1.val, f.y0.val)
  | 4 => (f.middle.val, f.y0.val)
  | _ => (f.middle.val, f.y1.val)

def Inset (w : Int) (p : Point) :=
  2 ≤ p.1 ∧ p.1 ≤ w - 3 ∧ 2 ≤ p.2 ∧ p.2 ≤ w - 3

structure FrameOK (f : Frame) (w : Int) (n : Nat) (sym : Bool) : Prop where
  axes : Rows f w (decide (5 ≤ n)) sym
  inset : ∀ i, i < n → Inset w (place f i)
  apart : ∀ i, i < n → ∀ j, j < n → ∀ pos,
    radiusOne (place f i) pos → radiusOne (place f j) pos → i = j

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

private theorem valid_axes (f : Frame) (w : Int) (n : Nat) (sym : Bool)
    (hw : 11 ≤ w ∧ w ≠ 12 ∧ w ≤ 30) (hn : n ≤ 6) (_hs : sym = true → n = 2)
    (axes : Rows f w (decide (5 ≤ n)) sym) : FrameOK f w n sym := by
  refine ⟨axes, ?_, ?_⟩
  · intro i hi
    simp only [Rows, decide_eq_true_eq] at axes
    rcases six (hi.trans_le hn) with rfl|rfl|rfl|rfl|rfl|rfl <;>
      simp only [Inset, place] <;> split_ifs at axes <;> omega
  · intro i hi j hj pos x y
    have bx : f.x0.val + 3 ≤ f.x1.val ∨ f.x1.val + 3 ≤ f.x0.val := by
      simp only [Rows, decide_eq_true_eq] at axes
      split_ifs at axes <;> omega
    have by' : f.y0.val + 3 ≤ f.y1.val ∨ f.y1.val + 3 ≤ f.y0.val := by
      simp only [Rows, decide_eq_true_eq] at axes
      split_ifs at axes <;> omega
    have mid : 5 ≤ n →
        (f.middle.val + 3 ≤ f.x0.val ∨ f.x0.val + 3 ≤ f.middle.val) ∧
        (f.middle.val + 3 ≤ f.x1.val ∨ f.x1.val + 3 ≤ f.middle.val) := by
      intro big
      simp only [Rows, decide_eq_true_eq] at axes
      split_ifs at axes <;> omega
    clear axes
    rcases six (hi.trans_le hn) with rfl|rfl|rfl|rfl|rfl|rfl <;>
      rcases six (hj.trans_le hn) with rfl|rfl|rfl|rfl|rfl|rfl <;>
      simp only [radiusOne, place] at x y <;> omega

private theorem divided (w b : I32) (hw : 0 ≤ w.val) (hb : 0 < b.val) :
    (w / b) ⦃ t => t.val = w.val / b.val ⦄ := by
  simpa only [Int.tdiv_eq_ediv_of_nonneg hw] using
    I32.div_spec (x := w) (y := b) (by omega) (by omega)

theorem frame_total (w draw : I32) (n : Nat) (sym : Bool)
    (hw : 11 ≤ w.val ∧ w.val ≠ 12 ∧ w.val ≤ 30) (hn : n ≤ 6) (hs : sym = true → n = 2) :
    Frame.new w (decide (5 ≤ n)) sym draw ⦃ f => FrameOK f w.val n sym ⦄ := by
  have two : (2#i32).val = 2 := by decide
  have three : (3#i32).val = 3 := by decide
  unfold Frame.new
  apply WP.spec_bind (divided w 3#i32 (by omega) (by decide))
  intro third ht
  rw [three] at ht
  simp only [lift, bind_ok]
  have mid := add32 (a := 2#i32) (b := third) (by omega)
  let high := if sym then w.val - 3 else if 5 ≤ n then 2 + 2 * (w.val / 3) else 2 + w.val / 2
  have hi : (if sym then ok (I32.wrapping_sub w 3#i32) else
      if decide (5 ≤ n) then ok (I32.wrapping_add 2#i32 (I32.wrapping_mul 2#i32 third))
      else do let half ← w / 2#i32; ok (I32.wrapping_add 2#i32 half)) ⦃ x => x.val = high ⦄ := by
    simp only [high, decide_eq_true_eq]
    split
    · rw [WP.spec_ok, sub32 (by omega), three]
    · split
      · have mul := mul32 (a := 2#i32) (b := third) (by rw [two]; omega)
        rw [WP.spec_ok, add32 (by rw [mul, two]; omega), mul, two, ht]
      · apply WP.spec_bind (divided w 2#i32 (by omega) (by decide))
        intro half hh
        rw [two] at hh
        rw [WP.spec_ok, add32 (by omega), two, hh]
  apply WP.spec_bind hi
  intro other ho
  apply WP.spec_bind (I32.rem_spec draw (y := 2#i32) (by decide))
  intro r _
  split <;> simp only [bind_ok, Aeneas.Std.uncurry]
  all_goals
    apply WP.spec_bind (I32.rem_spec draw (y := 4#i32) (by decide))
    intro t _
    split <;> rw [WP.spec_ok] <;> apply valid_axes _ _ _ _ hw hn hs <;>
      simp only [Rows, mid, two, ht, ho, high, decide_eq_true_eq, and_self, true_or, or_true]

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
