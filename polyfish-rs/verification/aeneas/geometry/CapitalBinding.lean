import CapitalModel
import CapitalContract
import Mathlib.Tactic.FinCases

open Aeneas Aeneas.Std
open polyfish
open CapitalContract

set_option maxHeartbeats 5000000
set_option maxRecDepth 8192

def CapitalBinding.i32 (n : Nat) : Std.I32 := ⟨BitVec.ofNat 32 n⟩

open CapitalBinding

@[simp] private theorem i32_zero : i32 0 = 0#i32 := by cbv

private theorem margin_value : mapgen.capital_geometry.MARGIN = 2#i32 := by
  unfold mapgen.capital_geometry.MARGIN
  rfl

attribute [local cbv_eval] bind_ok bind_tc_ok margin_value
attribute [local cbv_opaque] Aeneas.Std.bind Result.ok

namespace CapitalAxisBinding

theorem i32_val (n : Nat) (h : n < 2147483648) : (i32 n).val = (n : Int) := by
  have range : -2^(IScalarTy.I32.numBits - 1) ≤ (n : Int) ∧
      (n : Int) < 2^(IScalarTy.I32.numBits - 1) := by
    change (-2147483648 : Int) ≤ ↑n ∧ (n : Int) < 2147483648
    omega
  change (I32.ofIntCore (n : Int) range).val = (n : Int)
  exact I32.ofInt_val_eq range

theorem width_bounds (kind : Fin 6) : 11 ≤ width kind ∧ width kind ≤ 30 := by
  fin_cases kind <;> decide

theorem side_bounds (bucket : Fin 3) : 2 ≤ side bucket ∧ side bucket ≤ 4 := by
  fin_cases bucket <;> decide

theorem axisRange_eq (kind : Fin 6) (bucket : Fin 3) (q : Fin 4) :
    let w := width kind
    let s := side bucket
    mapgen.capital_axis_range (i32 q.val) (i32 (w / s)) (i32 w) =
      Result.ok ⟨i32 (axisStart w s q.val), i32 (axisStop w s q.val)⟩ := by
  fin_cases kind <;> fin_cases bucket <;> fin_cases q <;> cbv

end CapitalAxisBinding

namespace CapitalBinding

open CapitalAxisBinding

private def testWindow (w s q c : Nat) : Bool :=
  decide (axisStart w s q ≤ c ∧ c < axisStop w s q)

private def scanFrom (w s q c : Nat) : Option Nat :=
  (List.range' q (s - q)).find? fun region => testWindow w s region c

private theorem scanFrom_succ {w s q c : Nat} (h : q < s) :
    scanFrom w s q c = if testWindow w s q c then some q else scanFrom w s (q + 1) c := by
  unfold scanFrom
  have size_eq : s - q = (s - (q + 1)) + 1 := by omega
  rw [size_eq, List.range'_succ, List.find?_cons]
  cases testWindow w s q c <;> rfl

private theorem addOne_eq (q : Nat) (hq : q < 4) :
    i32 q + 1#i32 = Result.ok (i32 (q + 1)) := by
  have hcases : q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3 := by omega
  rcases hcases with rfl | rfl | rfl | rfl <;> cbv

private theorem wrapAddOne_eq (q : Nat) (hq : q < 4) :
    I32.wrapping_add (i32 q) 1#i32 = i32 (q + 1) := by
  have hcases : q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3 := by omega
  rcases hcases with rfl | rfl | rfl | rfl <;> cbv

set_option linter.unusedSimpArgs false in
private theorem loopBody_eq (kind : Fin 6) (bucket : Fin 3) (q c : Nat)
    (hc : c < width kind) (hq : q < side bucket) :
    let w := width kind
    let s := side bucket
    mapgen.capital_axis_for_coordinate_loop.body (i32 c) (i32 s) (i32 (w / s)) (i32 w) (i32 q) =
      Result.ok (if testWindow w s q c then ControlFlow.done (some (i32 q))
                 else ControlFlow.cont (i32 (q + 1))) := by
  dsimp only
  have hb := side_bounds bucket
  have hw := width_bounds kind
  have qSmall : q < 4 := by omega
  have stepLt : i32 q < i32 (side bucket) := by
    apply (IScalar.lt_equiv _ _).mpr
    rw [i32_val q (by omega), i32_val (side bucket) (by omega)]
    omega
  have windowBound := windowsInterior kind bucket ⟨q, hq⟩
  change 2 ≤ axisStart (width kind) (side bucket) q ∧
    axisStart (width kind) (side bucket) q < axisStop (width kind) (side bucket) q ∧
    axisStop (width kind) (side bucket) q ≤ width kind - 2 at windowBound
  have loEquiv : i32 (axisStart (width kind) (side bucket) q) ≤ i32 c ↔
      axisStart (width kind) (side bucket) q ≤ c := by
    rw [IScalar.le_equiv, i32_val _ (by omega), i32_val c (by omega)]
    omega
  have hiEquiv : i32 c < i32 (axisStop (width kind) (side bucket) q) ↔
      c < axisStop (width kind) (side bucket) q := by
    rw [IScalar.lt_equiv, i32_val c (by omega), i32_val _ (by omega)]
    omega
  have endpoints := axisRange_eq kind bucket ⟨q, qSmall⟩
  dsimp only at endpoints
  simp only [mapgen.capital_axis_for_coordinate_loop.body, ite_eq_left stepLt, endpoints, bind_ok]
  simp only [loEquiv, hiEquiv]
  by_cases lo : axisStart (width kind) (side bucket) q ≤ c <;>
    by_cases hi : c < axisStop (width kind) (side bucket) q <;>
    simp [lo, hi, testWindow, addOne_eq q qSmall, wrapAddOne_eq q qSmall, lift, bind_ok]

private theorem axisLoop_eq (kind : Fin 6) (bucket : Fin 3) (c q : Nat)
    (hc : c < width kind) (hq : q ≤ side bucket) :
    let w := width kind
    let s := side bucket
    mapgen.capital_axis_for_coordinate_loop (i32 c) (i32 s) (i32 (w / s)) (i32 w) (i32 q) =
      Result.ok ((scanFrom w s q c).map i32) := by
  dsimp only
  unfold mapgen.capital_axis_for_coordinate_loop
  rw [Aeneas.Std.loop.eq_1]
  by_cases scan : q < side bucket
  · rw [loopBody_eq kind bucket q c hc scan, bind_ok, scanFrom_succ scan]
    cases ht : testWindow (width kind) (side bucket) q c
    · simp only [Bool.false_eq_true, ite_false]
      exact axisLoop_eq kind bucket c (q + 1) hc (by omega)
    · simp only [ite_true]
      rfl
  · have atEnd : q = side bucket := by omega
    subst q
    simp [mapgen.capital_axis_for_coordinate_loop.body, bind_ok, scanFrom]
termination_by side bucket - q
decreasing_by omega

theorem axisDecoder_eq (kind : Fin 6) (bucket : Fin 3) (c : Nat) (hc : c < width kind) :
    let w := width kind
    let s := side bucket
    mapgen.capital_axis_for_coordinate (i32 c) (i32 s) (i32 (w / s)) (i32 w) =
      Result.ok ((CapitalContract.decodeAxis w s c).map i32) := by
  simpa [mapgen.capital_axis_for_coordinate, scanFrom, testWindow, CapitalContract.decodeAxis,
    List.range_eq_range'] using axisLoop_eq kind bucket c 0 hc (Nat.zero_le _)

#print axioms CapitalBinding.axisDecoder_eq

def playerBucket (players : Std.Usize) : Fin 3 :=
  if players.val < 5 then 0 else if players.val < 10 then 1 else 2

private theorem quadrants_eq (players : Std.Usize) :
    mapgen.quadrants.quadrants_per_side players = Result.ok (i32 (side (playerBucket players))) := by
  have val5 : (5#usize).val = 5 := by apply Usize.ofNatCore_val_eq
  have val10 : (10#usize).val = 10 := by apply Usize.ofNatCore_val_eq
  simp only [mapgen.quadrants.quadrants_per_side, UScalar.lt_equiv, val5, val10, playerBucket]
  by_cases low : players.val < 5 <;> by_cases mid : players.val < 10 <;>
    simp only [low, mid, ite_true, ite_false] <;> cbv

private theorem eqOk_of_spec {α : Type} {result : Result α} {expected : α}
    (h : result ⦃ r => r = expected ⦄) : result = Result.ok expected := by
  cases result using Result.cases with
  | ret r => exact congrArg Result.ok ((WP.spec_ok r).mp h)
  | vis effect k => simp at h
  | div => simp at h

private theorem div_eq (x y : Nat) (hx : x < 2147483648) (hy0 : 0 < y) (hy : y < 2147483648) :
    i32 x / i32 y = Result.ok (i32 (x / y)) := by
  have hyNZ : (i32 y).val ≠ 0 := by rw [i32_val y hy]; omega
  have noOverflow : ¬((i32 x).val = I32.min ∧ (i32 y).val = -1) := by
    rw [i32_val y hy]; omega
  apply eqOk_of_spec
  apply WP.spec_mono (I32.div_spec (x := i32 x) (y := i32 y) hyNZ noOverflow)
  intro result h
  apply (IScalar.eq_equiv _ _).mpr
  rw [h, i32_val x hx, i32_val y hy, i32_val (x / y) (by exact Nat.lt_of_le_of_lt (Nat.div_le_self x y) hx)]
  rfl

private theorem rem_eq (x y : Nat) (hx : x < 2147483648) (hy0 : 0 < y) (hy : y < 2147483648) :
    i32 x % i32 y = Result.ok (i32 (x % y)) := by
  have hyNZ : (i32 y).val ≠ 0 := by rw [i32_val y hy]; omega
  apply eqOk_of_spec
  apply WP.spec_mono (I32.rem_spec (i32 x) (y := i32 y) hyNZ)
  intro result h
  apply (IScalar.eq_equiv _ _).mpr
  rw [h, i32_val x hx, i32_val y hy, i32_val (x % y) (Nat.lt_trans (Nat.mod_lt x hy0) hy)]
  rfl

private theorem indexBound (kind : Fin 6) (idx : Nat) (hi : idx < width kind * width kind) :
    idx < 2147483648 := by
  have maxArea := Nat.mul_le_mul (width_bounds kind).2 (width_bounds kind).2
  omega

private theorem coords_eq (kind : Fin 6) (idx : Nat) (hi : idx < width kind * width kind) :
    let w := width kind
    functions.idx_to_coords (i32 idx) (i32 w) = Result.ok (i32 (idx % w), i32 (idx / w)) := by
  dsimp only
  have hw := width_bounds kind
  have hi32 := indexBound kind idx hi
  simp only [functions.idx_to_coords, rem_eq idx (width kind) hi32 (by omega) (by omega),
    div_eq idx (width kind) hi32 (by omega) (by omega), bind_ok]

private theorem joined_eq (bucket : Fin 3) (qx qy : Fin 4) :
    Std.bind (i32 qy.val * i32 (side bucket)) (fun row => row + i32 qx.val) =
      Result.ok (i32 (qy.val * side bucket + qx.val)) := by
  fin_cases bucket <;> fin_cases qx <;> fin_cases qy <;> cbv

private theorem joined_wrap_eq (bucket : Fin 3) (qx qy : Fin 4) :
    I32.wrapping_add (I32.wrapping_mul (i32 qy.val) (i32 (side bucket))) (i32 qx.val) =
      i32 (qy.val * side bucket + qx.val) := by
  fin_cases bucket <;> fin_cases qx <;> fin_cases qy <;> cbv

private theorem decodedAxis_bound {w s c q : Nat}
    (h : CapitalContract.decodeAxis w s c = some q) : q < s :=
  List.mem_range.mp (List.mem_of_find?_eq_some h)

private theorem classifier_eq (kind : Fin 6) (players : Std.Usize) (idx : Nat)
    (hi : idx < width kind * width kind) :
    mapgen.capital_spawn_quadrant (i32 idx) (i32 (width kind)) players =
      Result.ok ((CapitalContract.decode (width kind) (side (playerBucket players)) idx).map i32) := by
  let bucket := playerBucket players
  let w := width kind
  let s := side bucket
  have hw := width_bounds kind
  have hs := side_bounds bucket
  change mapgen.capital_spawn_quadrant (i32 idx) (i32 w) players =
    Result.ok ((CapitalContract.decode w s idx).map i32)
  have span : i32 w / i32 s = Result.ok (i32 (w / s)) := by
    apply div_eq <;> dsimp only [w, s] <;> omega
  have hx : idx % w < w := Nat.mod_lt _ (by dsimp only [w]; omega)
  have hy : idx / w < w := Nat.div_lt_of_lt_mul hi
  have ax := axisDecoder_eq kind bucket (idx % w) hx
  have ay := axisDecoder_eq kind bucket (idx / w) hy
  dsimp only at ax ay
  change mapgen.capital_axis_for_coordinate (i32 (idx % w)) (i32 s) (i32 (w / s)) (i32 w) =
    Result.ok ((CapitalContract.decodeAxis w s (idx % w)).map i32) at ax
  change mapgen.capital_axis_for_coordinate (i32 (idx / w)) (i32 s) (i32 (w / s)) (i32 w) =
    Result.ok ((CapitalContract.decodeAxis w s (idx / w)).map i32) at ay
  have pair := coords_eq kind idx hi
  change functions.idx_to_coords (i32 idx) (i32 w) =
    Result.ok (i32 (idx % w), i32 (idx / w)) at pair
  simp only [mapgen.capital_spawn_quadrant, quadrants_eq, bind_ok, ← show s = side (playerBucket players) from rfl,
    span, pair, CapitalContract.decode]
  change (Std.bind (mapgen.capital_axis_for_coordinate (i32 (idx / w)) (i32 s) (i32 (w / s)) (i32 w)) _ :
    Result (Option I32)) = _
  rw [ay, bind_ok]
  cases dy : CapitalContract.decodeAxis w s (idx / w) with
  | none => rfl
  | some qy =>
    change (Std.bind (mapgen.capital_axis_for_coordinate (i32 (idx % w)) (i32 s) (i32 (w / s)) (i32 w)) _ :
      Result (Option I32)) = _
    rw [ax, bind_ok]
    cases dx : CapitalContract.decodeAxis w s (idx % w) with
    | none => rfl
    | some qx =>
      have bx : qx < 4 := Nat.lt_of_lt_of_le (decodedAxis_bound dx) hs.2
      have byBound : qy < 4 := Nat.lt_of_lt_of_le (decodedAxis_bound dy) hs.2
      first
      | change Std.bind (i32 qy * i32 s) (fun row => Std.bind (row + i32 qx) (fun quad => Result.ok (some quad))) =
          Result.ok (some (i32 (qy * s + qx)))
        have joined := joined_eq bucket ⟨qx, bx⟩ ⟨qy, byBound⟩
        change Std.bind (i32 qy * i32 s) (fun row => row + i32 qx) =
          Result.ok (i32 (qy * s + qx)) at joined
        rw [← Std.bind_assoc, joined, bind_ok]
      | have joined := joined_wrap_eq bucket ⟨qx, bx⟩ ⟨qy, byBound⟩
        simp only [Option.map_some, lift, bind_ok]
        change Result.ok (some (I32.wrapping_add (I32.wrapping_mul (i32 qy) (i32 s)) (i32 qx))) =
          Result.ok (some (i32 (qy * s + qx)))
        exact congrArg (fun q => Result.ok (some q)) joined

theorem classifier_returns (kind : Fin 6) (players : Std.Usize) (idx : Std.I32)
    (hNonNeg : 0 ≤ idx.val) (hBoard : idx.val.toNat < width kind * width kind) :
    mapgen.capital_spawn_quadrant idx (i32 (width kind)) players =
      Result.ok ((CapitalContract.decode (width kind) (side (playerBucket players)) idx.val.toNat).map i32) := by
  have inputFits : i32 idx.val.toNat = idx := by
    apply (IScalar.eq_equiv _ _).mpr
    rw [i32_val _ (indexBound kind _ hBoard), Int.toNat_of_nonneg hNonNeg]
  have h := classifier_eq kind players idx.val.toNat hBoard
  rwa [inputFits] at h

#print axioms CapitalBinding.classifier_returns

theorem sampled_window_roundtrip (kind : Fin 6) (players : Std.Usize)
    (qx qy : Fin (side (playerBucket players))) (x y : Nat)
    (hx : fits (width kind) (side (playerBucket players)) qx.val x)
    (hy : fits (width kind) (side (playerBucket players)) qy.val y) :
    let w := width kind
    let s := side (playerBucket players)
    let idx := y * w + x
    2 ≤ x ∧ x + 2 < w ∧ 2 ≤ y ∧ y + 2 < w ∧ idx < w * w ∧
      mapgen.capital_spawn_quadrant (i32 idx) (i32 w) players =
        Result.ok (some (i32 (qy.val * s + qx.val))) := by
  have h := CapitalContract.flatten_decode kind (playerBucket players) qx qy x y hx hy
  dsimp only at h ⊢
  obtain ⟨xLo, xHi, yLo, yHi, onBoard, decodeEq⟩ := h
  refine ⟨xLo, xHi, yLo, yHi, onBoard, ?_⟩
  rw [classifier_eq kind players _ onBoard, decodeEq]
  rfl

#print axioms CapitalBinding.sampled_window_roundtrip

private theorem mul_eq (x y : Nat) (hx : x < 2147483648) (hy : y < 2147483648)
    (hxy : x * y < 2147483648) : i32 x * i32 y = Result.ok (i32 (x * y)) := by
  have low : I32.min ≤ (i32 x).val * (i32 y).val := by
    rw [I32.min_eq, i32_val x hx, i32_val y hy, ← Int.natCast_mul]; omega
  have high : (i32 x).val * (i32 y).val ≤ I32.max := by
    rw [I32.max_eq, i32_val x hx, i32_val y hy, ← Int.natCast_mul]; omega
  apply eqOk_of_spec
  apply WP.spec_mono (I32.mul_bv_spec (x := i32 x) (y := i32 y) low high)
  intro result h
  apply (IScalar.eq_equiv _ _).mpr
  rw [h.1, i32_val x hx, i32_val y hy, i32_val (x * y) hxy, Int.natCast_mul]

private theorem add_eq (x y : Nat) (hxy : x + y < 2147483648) :
    i32 x + i32 y = Result.ok (i32 (x + y)) := by
  have hx : x < 2147483648 := by omega
  have hy : y < 2147483648 := by omega
  have low : I32.min ≤ (i32 x).val + (i32 y).val := by
    rw [I32.min_eq, i32_val x hx, i32_val y hy, ← Int.natCast_add]; omega
  have high : (i32 x).val + (i32 y).val ≤ I32.max := by
    rw [I32.max_eq, i32_val x hx, i32_val y hy, ← Int.natCast_add]; omega
  apply eqOk_of_spec
  apply WP.spec_mono (I32.add_bv_spec (x := i32 x) (y := i32 y) low high)
  intro result h
  apply (IScalar.eq_equiv _ _).mpr
  rw [h.1, i32_val x hx, i32_val y hy, i32_val (x + y) hxy, Int.natCast_add]

theorem sampled_checked_construction (kind : Fin 6) (players : Std.Usize)
    (qx qy : Fin (side (playerBucket players))) (x y : Nat)
    (hx : fits (width kind) (side (playerBucket players)) qx.val x)
    (hy : fits (width kind) (side (playerBucket players)) qy.val y) :
    let w := width kind
    let s := side (playerBucket players)
    (do
      let row ← i32 y * i32 w
      let idx ← row + i32 x
      mapgen.capital_spawn_quadrant idx (i32 w) players) =
        Result.ok (some (i32 (qy.val * s + qx.val))) := by
  have h := sampled_window_roundtrip kind players qx qy x y hx hy
  dsimp only at h ⊢
  have wBound := width_bounds kind
  have areaBound := indexBound kind _ h.2.2.2.2.1
  rw [mul_eq y (width kind) (by omega) (by omega) (by omega), bind_ok, add_eq _ x areaBound, bind_ok]
  exact h.2.2.2.2.2

#print axioms CapitalBinding.sampled_checked_construction

end CapitalBinding
