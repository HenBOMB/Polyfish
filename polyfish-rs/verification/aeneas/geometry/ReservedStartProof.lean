import ReservedLattice
import ReservedStart

open Aeneas Aeneas.Std Result

namespace ReservedLattice

private theorem mul_exact (a b : I32)
    (lo : -2147483648 ≤ a.val * b.val) (hi : a.val * b.val < 2147483648) :
    (I32.wrapping_mul a b).val = a.val * b.val := by
  rw [I32.wrapping_mul_val_eq]
  apply Int.bmod_eq_of_le <;> omega

private theorem add_exact (a b : I32)
    (lo : -2147483648 ≤ a.val + b.val) (hi : a.val + b.val < 2147483648) :
    (I32.wrapping_add a b).val = a.val + b.val := by
  rw [I32.wrapping_add_val_eq]
  apply Int.bmod_eq_of_le <;> omega

private theorem sub_exact (a b : I32)
    (lo : -2147483648 ≤ a.val - b.val) (hi : a.val - b.val < 2147483648) :
    (I32.wrapping_sub a b).val = a.val - b.val := by
  rw [I32.wrapping_sub_val_eq]
  apply Int.bmod_eq_of_le <;> omega

theorem reserved_start_captured_exact (width seat : I32)
    (hwidth : 11 ≤ width.val ∧ width.val ≤ 30) (hseat : 0 ≤ seat.val ∧ seat.val < 6) :
    polyfish.mapgen.capital_resources.reserved_start width seat ⦃ r =>
      (r.1.val, r.2.1.val, r.2.2.val) = reservedStart width.val seat.val ⦄ := by
  have h1 : (1#i32 : I32).val = 1 := by decide
  have h2 : (2#i32 : I32).val = 2 := by decide
  have h3 : (3#i32 : I32).val = 3 := by decide
  unfold polyfish.mapgen.capital_resources.reserved_start
  have rem : (seat % 3#i32) ⦃ r => r.val = seat.val % 3 ⦄ := by
    simpa only [Int.tmod_eq_emod_of_nonneg hseat.1, h3] using
      I32.rem_spec seat (y := 3#i32) (by decide)
  have div : (seat / 3#i32) ⦃ r => r.val = seat.val / 3 ⦄ := by
    simpa only [Int.tdiv_eq_ediv_of_nonneg hseat.1, h3] using
      I32.div_spec (x := seat) (y := 3#i32) (by decide) (by scalar_tac)
  apply WP.spec_bind rem
  intro r hr
  simp only [lift, bind_ok]
  apply WP.spec_bind div
  intro q hq
  simp only [WP.spec_ok]
  change r.val = seat.val % 3 at hr
  change q.val = seat.val / 3 at hq
  have hrmul : (I32.wrapping_mul 3#i32 r).val = 3 * r.val := by
    simpa only [h3] using mul_exact 3#i32 r (by rw [h3]; omega) (by rw [h3]; omega)
  have hqmul : (I32.wrapping_mul 3#i32 q).val = 3 * q.val := by
    simpa only [h3] using mul_exact 3#i32 q (by rw [h3]; omega) (by rw [h3]; omega)
  let x := I32.wrapping_add 2#i32 (I32.wrapping_mul 3#i32 r)
  let y := I32.wrapping_add 2#i32 (I32.wrapping_mul 3#i32 q)
  have hx : x.val = 2 + 3 * r.val := by
    unfold x
    rw [add_exact, hrmul, h2] <;> omega
  have hy : y.val = 2 + 3 * q.val := by
    unfold y
    rw [add_exact, hqmul, h2] <;> omega
  let base := I32.wrapping_mul y width
  let center := I32.wrapping_add base x
  have hlo : 0 ≤ y.val * width.val := Int.mul_nonneg (by omega) (by omega)
  have hhi : y.val * width.val ≤ 5 * 30 := by
    have hrow : y.val * width.val ≤ 5 * width.val :=
      Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
    exact hrow.trans (Int.mul_le_mul_of_nonneg_left hwidth.2 (by decide))
  have hbase : base.val = y.val * width.val := by
    apply mul_exact <;> omega
  have hc : center.val = y.val * width.val + x.val := by
    unfold center
    rw [add_exact, hbase] <;> omega
  change (center.val, (I32.wrapping_sub center 1#i32).val, (I32.wrapping_add center 1#i32).val) =
    reservedStart width.val seat.val
  have hwest := sub_exact center 1#i32 (by rw [hc, h1]; omega) (by rw [hc, h1]; omega)
  have heast := add_exact center 1#i32 (by rw [hc, h1]; omega) (by rw [hc, h1]; omega)
  rw [hwest, heast, h1, hc, hx, hy, hr, hq]
  rfl

theorem reserved_start_captured_layout (width seat : I32) (players : Int)
    (hwidth : 11 ≤ width.val ∧ width.val ≤ 30) (hplayers : players ≤ 6)
    (hseat : 0 ≤ seat.val ∧ seat.val < players) :
    polyfish.mapgen.capital_resources.reserved_start width seat ⦃ r =>
      let (center, west, east) := (r.1.val, r.2.1.val, r.2.2.val)
      (∀ site, site = center ∨ site = west ∨ site = east →
        0 ≤ site ∧ site < width.val * width.val ∧ ownedSquare width.val seat.val site ∧
        (∀ other, 0 ≤ other → other < players → other ≠ seat.val →
          ¬ ownedSquare width.val other site)) ∧
      west ≠ center ∧ east ≠ center ∧ west ≠ east ⦄ := by
  apply WP.spec_mono (reserved_start_captured_exact width seat hwidth (by omega))
  intro r hr
  rw [hr]
  exact reserved_start_layout width.val players seat.val hwidth.1 hplayers hseat

#print axioms reserved_start_captured_exact
#print axioms reserved_start_captured_layout

end ReservedLattice
