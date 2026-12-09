import Lean

namespace CapitalContract

private def widths : Vector Nat 6 := ⟨#[11, 14, 16, 18, 20, 30], rfl⟩
def width (kind : Fin 6) : Nat := widths[kind.val]
def side (bucket : Fin 3) : Nat := bucket.val + 2

def axisStart (w s q : Nat) : Nat := min (q * (w / s) + 2) (w - 3)
def axisStop (w s q : Nat) : Nat :=
  min (max ((q + 1) * (w / s) - 2) (axisStart w s q + 1)) (w - 2)

def fits (w s q c : Nat) : Prop := axisStart w s q ≤ c ∧ c < axisStop w s q

def decodeAxis (w s c : Nat) : Option Nat :=
  (List.range s).find? fun q => decide (axisStart w s q ≤ c ∧ c < axisStop w s q)

def decode (w s idx : Nat) : Option Nat := do
  let qy ← decodeAxis w s (idx / w)
  let qx ← decodeAxis w s (idx % w)
  pure (qy * s + qx)

theorem windowsInterior : ∀ (kind : Fin 6) (bucket : Fin 3) (q : Fin (side bucket)),
    let w := width kind
    let s := side bucket
    2 ≤ axisStart w s q.val ∧ axisStart w s q.val < axisStop w s q.val ∧
      axisStop w s q.val ≤ w - 2 := by decide

theorem windowsOrdered : ∀ (kind : Fin 6) (bucket : Fin 3) (left right : Fin (side bucket)),
    left.val < right.val → axisStop (width kind) (side bucket) left.val ≤
      axisStart (width kind) (side bucket) right.val := by decide

theorem decodeAxis_fits (kind : Fin 6) (bucket : Fin 3) (q : Fin (side bucket)) (c : Nat)
    (inside : fits (width kind) (side bucket) q.val c) :
    decodeAxis (width kind) (side bucket) c = some q.val := by
  apply List.find?_range_eq_some.mpr
  refine ⟨by simpa [fits] using inside, List.mem_range.mpr q.isLt, ?_⟩
  intro j hj
  have jBound : j < side bucket := Nat.lt_trans hj q.isLt
  have hOrder := windowsOrdered kind bucket ⟨j, jBound⟩ q hj
  change axisStop (width kind) (side bucket) j ≤ axisStart (width kind) (side bucket) q.val at hOrder
  have hOutside : ¬ c < axisStop (width kind) (side bucket) j := by
    have hStart := inside.1
    omega
  simp [hOutside]

theorem flatten_decode (kind : Fin 6) (bucket : Fin 3) (qx qy : Fin (side bucket)) (x y : Nat)
    (hx : fits (width kind) (side bucket) qx.val x)
    (hy : fits (width kind) (side bucket) qy.val y) :
    let w := width kind
    let s := side bucket
    let idx := y * w + x
    2 ≤ x ∧ x + 2 < w ∧ 2 ≤ y ∧ y + 2 < w ∧ idx < w * w ∧
      decode w s idx = some (qy.val * s + qx.val) := by
  dsimp
  have hxWindow := windowsInterior kind bucket qx
  have hyWindow := windowsInterior kind bucket qy
  have hxLo := hx.1
  have hxHi := hx.2
  have hyLo := hy.1
  have hyHi := hy.2
  have hX : x < width kind := by omega
  have hY : y + 1 ≤ width kind := by omega
  have hWidth : 0 < width kind := by omega
  have hFlat : y * width kind + x < width kind * width kind := by
    calc
      _ < y * width kind + width kind := Nat.add_lt_add_left hX _
      _ = (y + 1) * width kind := by rw [Nat.add_mul, Nat.one_mul]
      _ ≤ width kind * width kind := Nat.mul_le_mul_right _ hY
  have row : (y * width kind + x) / width kind = y := by
    rw [Nat.mul_comm y, Nat.mul_add_div hWidth, Nat.div_eq_of_lt hX, Nat.add_zero]
  have column : (y * width kind + x) % width kind = x := Nat.mul_add_mod_of_lt hX
  refine ⟨by omega, by omega, by omega, by omega, hFlat, ?_⟩
  simp [decode, row, column, decodeAxis_fits kind bucket qx x hx, decodeAxis_fits kind bucket qy y hy]

#print axioms windowsInterior
#print axioms windowsOrdered
#print axioms flatten_decode

end CapitalContract
