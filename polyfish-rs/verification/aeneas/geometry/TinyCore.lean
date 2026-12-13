import RngSampleProof

open Aeneas Aeneas.Std Result polyfish polyfish.types polyfish.mapgen polyfish.mapgen.v2
open polyfish.dotnet_rng

namespace Tiny

abbrev Fields := Std.Array Plot 121#usize

def Key (k : I32) := 0 ≤ k.val ∧ k.val < 121

def Good (o : Order) :=
  0 ≤ o.offset.val ∧ o.offset.val < 121 ∧ 1 ≤ o.stride.val ∧ o.stride.val ≤ 10

theorem area : AREA = ok 121#i32 := by
  unfold AREA WIDTH
  rfl

theorem lastKey : LAST = ok 120#i32 := by
  simp only [LAST, area, bind_ok]
  rfl

private theorem add_exact (a b : I32) (h : -2147483648 ≤ a.val + b.val ∧
    a.val + b.val < 2147483648) : (I32.wrapping_add a b).val = a.val + b.val := by
  rw [I32.wrapping_add_val_eq]
  change (a.val + b.val).bmod 4294967296 = _
  apply Int.bmod_eq_of_le <;> omega

private theorem sub_exact (a b : I32) (h : -2147483648 ≤ a.val - b.val ∧
    a.val - b.val < 2147483648) : (I32.wrapping_sub a b).val = a.val - b.val := by
  rw [I32.wrapping_sub_val_eq]
  change (a.val - b.val).bmod 4294967296 = _
  apply Int.bmod_eq_of_le <;> omega

private theorem mul_exact (a b : I32) (h : -2147483648 ≤ a.val * b.val ∧
    a.val * b.val < 2147483648) : (I32.wrapping_mul a b).val = a.val * b.val := by
  rw [I32.wrapping_mul_val_eq]
  change (a.val * b.val).bmod 4294967296 = _
  apply Int.bmod_eq_of_le <;> omega

theorem succ_key (i : I32) (hi : Key i) :
    (I32.wrapping_add i 1#i32).val = i.val + 1 := by
  obtain ⟨lo, up⟩ := hi
  apply add_exact
  change -2147483648 ≤ i.val + 1 ∧ i.val + 1 < 2147483648
  omega

theorem mirror_key (k : I32) (h : Key k) : (I32.wrapping_sub 120#i32 k).val = 120 - k.val := by
  obtain ⟨lo, up⟩ := h
  apply sub_exact
  change -2147483648 ≤ 120 - k.val ∧ 120 - k.val < 2147483648
  omega

theorem slot_total (p : Plan) (k : I32) (h : Key k) : p.slot k ⦃ z => Key z ⦄ := by
  cases hs : p.symmetric
  · simpa only [Plan.slot, hs, Bool.false_eq_true, ite_false, WP.spec_ok] using h
  · simp only [Plan.slot, hs, ite_true, lastKey, bind_ok]
    apply WP.spec_bind (I32.div_spec (x := 120#i32) (y := 2#i32) (by decide) (by change ¬ (_ ∧ (2 : Int) = -1); omega))
    intro _ _
    split
    · rw [WP.spec_ok, Key, mirror_key k h]
      obtain ⟨_, _⟩ := h
      omega
    · exact (WP.spec_ok _).mpr h

theorem home_total (home : Home) (k : I32) : home.reserved k ⦃ _ => True ⦄ := by
  unfold Home.reserved
  repeat' first | split | simp only [WP.spec_ok]

theorem direct_total (p : Plan) (k : I32) : p.direct k ⦃ _ => True ⦄ := by
  unfold Plan.direct
  apply WP.spec_bind (home_total p.first k)
  intro out _
  cases out with
  | none => exact home_total p.second k
  | some plot => exact (WP.spec_ok _).mpr trivial

theorem opposite_total (p : Plan) (tribe : TribeType) : p.opposite tribe ⦃ _ => True ⦄ := by
  simp only [Plan.opposite, TribeType.Insts.CoreCmpPartialEqTribeType.eq, bind_ok]
  split <;> exact (WP.spec_ok _).mpr trivial

theorem reserved_total (p : Plan) (k : I32) : p.reserved k ⦃ _ => True ⦄ := by
  unfold Plan.reserved
  apply WP.spec_bind (direct_total p k)
  intro out _
  cases out with
  | some plot => exact (WP.spec_ok _).mpr trivial
  | none =>
    cases hs : p.symmetric
    · simp only [Bool.false_eq_true, ite_false, WP.spec_ok]
    · simp only [ite_true, lastKey, bind_ok, lift]
      apply WP.spec_bind (direct_total p (I32.wrapping_sub 120#i32 k))
      intro reflected _
      cases reflected with
      | none => exact (WP.spec_ok _).mpr trivial
      | some plot =>
        apply WP.spec_bind (opposite_total p plot.climate)
        intro _ _
        exact (WP.spec_ok _).mpr trivial

theorem index_lt (i : I32) (hi : Key i) : (IScalar.hcast .Usize i).val < (121#usize).val := by
  obtain ⟨lo, up⟩ := hi
  have fits : i.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
  have h : ((IScalar.hcast .Usize i).val : Int) = i.val := by
    simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize i ⟨lo, fits⟩
  change (IScalar.hcast .Usize i).val < 121
  omega

theorem read_total (p : Plan) (f : Fields) (k : I32) (h : Key k) :
    p.read f k ⦃ _ => True ⦄ := by
  unfold Plan.read
  apply WP.spec_bind (reserved_total p k)
  intro reserved _
  cases reserved with
  | some plot => exact (WP.spec_ok _).mpr trivial
  | none =>
    apply WP.spec_bind (slot_total p k h)
    intro slot hs
    simp only [lift, bind_ok]
    have bound : (IScalar.hcast .Usize slot).val < f.length := by
      simpa only [Array.length_eq] using index_lt slot hs
    apply WP.spec_bind (Array.index_usize_spec f (IScalar.hcast .Usize slot) bound)
    intro plot _
    split
    · apply WP.spec_bind (opposite_total p plot.climate)
      intro _ _
      exact (WP.spec_ok _).mpr trivial
    · exact (WP.spec_ok _).mpr trivial

theorem rem_bounds (a b : I32) (ha : 0 ≤ a.val) (hb : 0 < b.val) :
    (a % b) ⦃ i => 0 ≤ i.val ∧ i.val < b.val ⦄ := by
  have hnz : b.val ≠ 0 := by omega
  apply WP.spec_mono (I32.rem_spec a hnz)
  intro z hz
  rw [Int.tmod_eq_emod_of_nonneg ha] at hz
  exact ⟨hz ▸ Int.emod_nonneg _ hnz, hz ▸ Int.emod_lt_of_pos _ hb⟩

theorem draw_total (r : DotNetRandom) (h : PolyfishRandom.Valid r) :
    Order.draw r ⦃ z => Good z.1 ∧ PolyfishRandom.Valid z.2 ⦄ := by
  unfold Order.draw
  apply WP.spec_bind (PolyfishRandom.internal_sample_bounds r h)
  rintro ⟨value, next⟩ ⟨hnonneg, _, hnext⟩
  simp only [area, bind_ok]
  apply WP.spec_bind (rem_bounds value 121#i32 hnonneg (by decide))
  intro offset ho
  apply WP.spec_bind (PolyfishRandom.internal_sample_bounds next hnext)
  rintro ⟨value, next⟩ ⟨hnonneg, _, hnext⟩
  have d : I32.wrapping_sub WIDTH 1#i32 = 10#i32 := by unfold WIDTH; rfl
  simp only [lift, bind_ok, d]
  apply WP.spec_bind (rem_bounds value 10#i32 hnonneg (by decide))
  intro stride hs
  change 0 ≤ stride.val ∧ stride.val < 10 at hs
  have hstride : Key stride := ⟨hs.1, by omega⟩
  rw [WP.spec_ok]
  refine ⟨⟨ho.1, ho.2, ?_, ?_⟩, hnext⟩ <;> rw [succ_key stride hstride] <;> omega

theorem at_total (o : Order) (i : I32) (ho : Good o) (hi : Key i) :
    o.at i ⦃ k => Key k ⦄ := by
  obtain ⟨offsetLo, offsetHi, strideLo, strideHi⟩ := ho
  obtain ⟨stepLo, stepHi⟩ := hi
  have mulLo : 0 ≤ i.val * o.stride.val := by positivity
  have mulHi : i.val * o.stride.val ≤ 1200 := by nlinarith
  have hm := mul_exact i o.stride (by omega)
  have ha := add_exact o.offset (I32.wrapping_mul i o.stride) (by omega)
  have nonneg : 0 ≤ (I32.wrapping_add o.offset (I32.wrapping_mul i o.stride)).val := by omega
  simp only [Order.at, lift, bind_ok, area]
  exact rem_bounds _ 121#i32 nonneg (by decide)

#print axioms area
#print axioms lastKey
#print axioms slot_total
#print axioms reserved_total
#print axioms read_total
#print axioms draw_total
#print axioms at_total
#print axioms index_lt
#print axioms succ_key

end Tiny
