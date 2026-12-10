import CapitalBinding

open Aeneas Aeneas.Std polyfish CapitalContract CapitalBinding CapitalAxisBinding

namespace CapitalPremises

private theorem spans_le_eleven :
    ∀ (kind : Fin 6) (bucket : Fin 3) (q : Fin (side bucket)),
      axisStop (width kind) (side bucket) q.val - axisStart (width kind) (side bucket) q.val ≤ 11 := by
  decide

theorem selected_quadrant_axes (bucket : Fin 3) (chosen : Nat)
    (h : chosen < side bucket * side bucket) :
    chosen % side bucket < side bucket ∧ chosen / side bucket < side bucket :=
  ⟨Nat.mod_lt _ (by have := side_bounds bucket; omega), Nat.div_lt_of_lt_mul h⟩

theorem extracted_axis_premises (kind : Fin 6) (players : Std.Usize)
    (q : Fin (side (playerBucket players))) :
    let w := width kind
    let s := side (playerBucket players)
    ∃ window : core.ops.range.Range Std.I32,
      mapgen.capital_axis_range (i32 q.val) (i32 (w / s)) (i32 w) = Result.ok window ∧
      window.start.val = (axisStart w s q.val : Int) ∧
      window.end.val = (axisStop w s q.val : Int) ∧
      2 ≤ window.start.val ∧ 0 < window.end.val - window.start.val ∧
      window.end.val - window.start.val ≤ 11 ∧ window.end.val ≤ (w : Int) - 2 := by
  dsimp only
  let w := width kind
  let s := side (playerBucket players)
  let lo := axisStart w s q.val
  let hi := axisStop w s q.val
  have hw := width_bounds kind
  have interior := windowsInterior kind (playerBucket players) q
  change 2 ≤ lo ∧ lo < hi ∧ hi ≤ w - 2 at interior
  have len := spans_le_eleven kind (playerBucket players) q
  change hi - lo ≤ 11 at len
  have qSmall : q.val < 4 := Nat.lt_of_lt_of_le q.isLt (side_bounds (playerBucket players)).2
  refine ⟨⟨i32 lo, i32 hi⟩, ?_, ?_⟩
  · exact axisRange_eq kind (playerBucket players) ⟨q.val, qSmall⟩
  change (i32 lo).val = (lo : Int) ∧ (i32 hi).val = (hi : Int) ∧ _
  have loSmall : lo < 2147483648 := by dsimp only [w] at interior; omega
  have hiSmall : hi < 2147483648 := by dsimp only [w] at interior; omega
  rw [i32_val lo loSmall, i32_val hi hiSmall]
  omega

#print axioms CapitalPremises.selected_quadrant_axes
#print axioms CapitalPremises.extracted_axis_premises

end CapitalPremises
