import RngSampleProof

open Aeneas Aeneas.Std Result ControlFlow polyfish polyfish.types polyfish.mapgen polyfish.mapgen.v2
open polyfish.dotnet_rng

namespace V2

abbrev Fields := Std.Array Plot 900#usize

structure Bounds (p : Plan) : Prop where
  wide : 11 ≤ p.width.val ∧ p.width.val ≤ 30
  size : 121 ≤ p.area.val ∧ p.area.val ≤ 900
  area : p.area.val = p.width.val * p.width.val
  last : p.last.val = p.area.val - 1

def Key (p : Plan) (k : I32) := 0 ≤ k.val ∧ k.val < p.area.val

def Good (p : Plan) (o : Order) :=
  0 ≤ o.offset.val ∧ o.offset.val < p.area.val ∧ 1 ≤ o.stride.val ∧ o.stride.val ≤ 30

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

theorem succ_key (p : Plan) (hp : Bounds p) (i : I32) (hi : Key p i) :
    (I32.wrapping_add i 1#i32).val = i.val + 1 := by
  obtain ⟨lo, up⟩ := hi
  have area := hp.size.2
  apply add_exact
  change -2147483648 ≤ i.val + 1 ∧ i.val + 1 < 2147483648
  omega

theorem mirror_key (p : Plan) (hp : Bounds p) (k : I32) (h : Key p k) :
    (I32.wrapping_sub p.last k).val = p.last.val - k.val := by
  obtain ⟨lo, up⟩ := h
  have area := hp.size.2
  have last := hp.last
  exact sub_exact p.last k (by omega)

theorem slot_total (p : Plan) (hp : Bounds p) (k : I32) (h : Key p k) :
    p.slot k ⦃ z => Key p z ⦄ := by
  cases hs : p.symmetric
  · simpa only [Plan.slot, hs, Bool.false_eq_true, ite_false, WP.spec_ok] using h
  · simp only [Plan.slot, hs, ite_true]
    apply WP.spec_bind (I32.div_spec (x := p.last) (y := 2#i32) (by decide)
      (by change ¬ (_ ∧ (2 : Int) = -1); omega))
    intro _ _
    split
    · rw [WP.spec_ok, Key, mirror_key p hp k h, hp.last]
      obtain ⟨_, _⟩ := h
      omega
    · exact (WP.spec_ok _).mpr h

theorem home_total (home : Home) (k : I32) : home.reserved k ⦃ _ => True ⦄ := by
  unfold Home.reserved
  repeat' first | split | simp only [WP.spec_ok]

theorem direct_total (p : Plan) (k : I32) : p.direct k ⦃ _ => True ⦄ := by
  unfold Plan.direct Plan.direct_loop
  let size := p.homes.val.length
  refine loop.spec_decr_nat (fun i : Usize => size - i.val)
    (fun i => i.val ≤ size) _ _ _ ?_ ?_
  · intro i h
    unfold Plan.direct_loop.body
    by_cases next : i.val < size
    · have slot : i < p.homes.len := by simpa only [UScalar.lt_equiv, alloc.vec.Vec.len_val] using next
      simp only [slot, ite_true, alloc.vec.Vec.index_slice_index]
      apply WP.spec_bind (alloc.vec.Vec.index_usize_spec p.homes i next)
      intro home _
      apply WP.spec_bind (home_total home k)
      intro out _
      cases out with
      | some plot => exact (WP.spec_ok _).mpr trivial
      | none =>
        simp only [lift, bind_ok, WP.spec_ok]
        have inc : (Usize.wrapping_add i 1#usize).val = i.val + 1 := by
          rw [Usize.wrapping_add_val_eq]
          change (i.val + 1) % _ = i.val + 1
          apply Nat.mod_eq_of_lt
          have bound := p.homes.len.hSize
          change size < _ at bound
          omega
        change (Usize.wrapping_add i 1#usize).val ≤ size ∧ size - (Usize.wrapping_add i 1#usize).val < size - i.val
        omega
    · have stop : ¬ i < p.homes.len := by simpa only [UScalar.lt_equiv, alloc.vec.Vec.len_val] using next
      simp only [stop, ite_false, WP.spec_ok]
  · exact Nat.zero_le _

theorem opposite_total (p : Plan) (tribe : TribeType) : p.opposite tribe ⦃ _ => True ⦄ := by
  unfold Plan.opposite
  by_cases h : p.homes.len = 2#usize
  · have test : ¬ (p.homes.len != 2#usize) = true := fun ht => bne_iff_ne.mp ht h
    have two : p.homes.length = 2 := congrArg UScalar.val h
    simp only [test, alloc.vec.Vec.index_slice_index]
    have h0 : (0#usize).val < p.homes.length := by change 0 < p.homes.length; omega
    have h1 : (1#usize).val < p.homes.length := by change 1 < p.homes.length; omega
    apply WP.spec_bind (alloc.vec.Vec.index_usize_spec p.homes 0#usize h0)
    intro home _
    simp only [TribeType.Insts.CoreCmpPartialEqTribeType.eq, bind_ok]
    split
    · apply WP.spec_bind (alloc.vec.Vec.index_usize_spec p.homes 1#usize h1)
      intro _ _
      exact (WP.spec_ok _).mpr trivial
    · exact (WP.spec_ok _).mpr trivial
  · simp only [bne_iff_ne.mpr h, ite_true, WP.spec_ok]

theorem reserved_total (p : Plan) (k : I32) : p.reserved k ⦃ _ => True ⦄ := by
  unfold Plan.reserved
  apply WP.spec_bind (direct_total p k)
  intro out _
  cases out with
  | some plot => exact (WP.spec_ok _).mpr trivial
  | none =>
    cases hs : p.symmetric
    · simp only [Bool.false_eq_true, ite_false, WP.spec_ok]
    · simp only [ite_true, bind_ok, lift]
      apply WP.spec_bind (direct_total p (I32.wrapping_sub p.last k))
      intro reflected _
      cases reflected with
      | none => exact (WP.spec_ok _).mpr trivial
      | some plot =>
        apply WP.spec_bind (opposite_total p plot.climate)
        intro _ _
        exact (WP.spec_ok _).mpr trivial

theorem index_lt (p : Plan) (hp : Bounds p) (i : I32) (hi : Key p i) :
    (IScalar.hcast .Usize i).val < (900#usize).val := by
  obtain ⟨lo, up⟩ := hi
  have area := hp.size.2
  have fits : i.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
  have h : ((IScalar.hcast .Usize i).val : Int) = i.val := by
    simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize i ⟨lo, fits⟩
  change (IScalar.hcast .Usize i).val < 900
  omega

theorem read_total (p : Plan) (hp : Bounds p) (f : Fields) (k : I32) (h : Key p k) :
    p.read f k ⦃ _ => True ⦄ := by
  unfold Plan.read
  apply WP.spec_bind (reserved_total p k)
  intro reserved _
  cases reserved with
  | some plot => exact (WP.spec_ok _).mpr trivial
  | none =>
    apply WP.spec_bind (slot_total p hp k h)
    intro slot hs
    simp only [lift, bind_ok]
    have bound : (IScalar.hcast .Usize slot).val < f.length := by
      simpa only [Array.length_eq] using index_lt p hp slot hs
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

theorem draw_total (p : Plan) (hp : Bounds p) (r : DotNetRandom) (h : PolyfishRandom.Valid r) :
    Order.draw r p ⦃ z => Good p z.1 ∧ PolyfishRandom.Valid z.2 ⦄ := by
  obtain ⟨wideLo, wideHi⟩ := hp.wide
  have areaLo := hp.size.1
  unfold Order.draw
  apply WP.spec_bind (PolyfishRandom.internal_sample_bounds r h)
  rintro ⟨value, next⟩ ⟨hnonneg, _, hnext⟩
  apply WP.spec_bind (rem_bounds value p.area hnonneg (by omega))
  intro offset ho
  apply WP.spec_bind (PolyfishRandom.internal_sample_bounds next hnext)
  rintro ⟨value, next⟩ ⟨hnonneg, _, hnext⟩
  apply WP.spec_bind (rem_bounds value 2#i32 hnonneg (by decide))
  intro stride _
  have hsub : (I32.wrapping_sub p.width 1#i32).val = p.width.val - 1 := by
    have h : (1#i32 : I32).val = 1 := rfl
    simpa only [h] using sub_exact p.width 1#i32 (by rw [h]; omega)
  split <;> simp only [lift, bind_ok, WP.spec_ok]
  · exact ⟨⟨ho.1, ho.2, by change (1 : Int) ≤ 1; decide, by change (1 : Int) ≤ 30; decide⟩, hnext⟩
  · exact ⟨⟨ho.1, ho.2, by simpa only [hsub] using (show 1 ≤ p.width.val - 1 by omega),
      by simpa only [hsub] using (show p.width.val - 1 ≤ 30 by omega)⟩, hnext⟩

theorem at_total (p : Plan) (hp : Bounds p) (o : Order) (i : I32) (ho : Good p o) (hi : Key p i) :
    o.at i p.area ⦃ k => Key p k ⦄ := by
  obtain ⟨offsetLo, offsetHi, strideLo, strideHi⟩ := ho
  obtain ⟨stepLo, stepHi⟩ := hi
  obtain ⟨areaLo, areaHi⟩ := hp.size
  have mulLo : 0 ≤ i.val * o.stride.val := by positivity
  have mulHi : i.val * o.stride.val ≤ 27000 := by
    calc
      _ ≤ i.val * 30 := Int.mul_le_mul_of_nonneg_left strideHi stepLo
      _ ≤ _ := by omega
  have hm := mul_exact i o.stride (by omega)
  have ha := add_exact o.offset (I32.wrapping_mul i o.stride) (by omega)
  have nonneg : 0 ≤ (I32.wrapping_add o.offset (I32.wrapping_mul i o.stride)).val := by omega
  simp only [Order.at, lift, bind_ok]
  exact rem_bounds _ p.area nonneg (by omega)

#print axioms slot_total
#print axioms reserved_total
#print axioms read_total
#print axioms draw_total
#print axioms at_total
#print axioms index_lt
#print axioms succ_key

end V2
