import CapitalPremises
import QuadrantScoreProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen.quadrant_capitals
open CapitalContract CapitalBinding CapitalAxisBinding CapitalPremises
open QuadrantScoreProof (Used indexInBoard unused)

namespace QuadrantSelectProof

abbrev Capitals := alloc.vec.Vec I32
abbrev DrawInst (S : Type) := core.ops.function.FnMut S (I32 × I32) I32

def drawContract {S : Type} (draw : DrawInst S) (valid : S → Prop) : Prop :=
  ∀ state lo hi, valid state → lo.val < hi.val →
    draw.call_mut state (lo, hi) ⦃ r => lo.val ≤ r.1.val ∧ r.1.val < hi.val ∧ valid r.2 ⦄

def capitalAt (boardWidth cap quad : I32) : Prop :=
  indexInBoard boardWidth.val cap.val ∧
  mapgen.capital_spawn_quadrant cap boardWidth 2#usize = ok (some quad)

def selectorResult {S : Type} (kind : Fin 6) (valid : S → Prop) (result : Capitals × S) : Prop :=
  valid result.2 ∧ ∃ first second firstQuad secondQuad : I32,
    result.1.val = [first, second] ∧ firstQuad ≠ secondQuad ∧
    capitalAt (i32 (width kind)) first firstQuad ∧ capitalAt (i32 (width kind)) second secondQuad

private theorem widthVals (kind : Fin 6) :
    (i32 (width kind)).val = (width kind : Int) ∧
    (i32 (width kind / 2)).val = (width kind : Int) / 2 := by
  have hw := (width_bounds kind).2
  constructor
  · exact i32_val _ (by omega)
  · rw [i32_val _ (by omega)]
    omega

private theorem sideTwo : side (playerBucket 2#usize) = 2 := by decide

private theorem i32_of_val (x : I32) (nonnegative : 0 ≤ x.val) : i32 x.val.toNat = x := by
  have small : x.val.toNat < 2147483648 := by scalar_tac
  apply IScalar.eq_of_val_eq
  rw [i32_val _ small, Int.toNat_of_nonneg nonnegative]

private theorem divWP (a b : I32) (ha : 0 ≤ a.val) (hb : 0 < b.val) :
    (a / b) ⦃ r => r.val = a.val / b.val ⦄ := by
  simpa only [Int.tdiv_eq_ediv_of_nonneg ha] using I32.div_spec (x := a) (y := b) (by omega) (by omega)

private theorem remWP (a b : I32) (ha : 0 ≤ a.val) (hb : 0 < b.val) :
    (a % b) ⦃ r => r.val = a.val % b.val ⦄ := by
  simpa only [Int.tmod_eq_emod_of_nonneg ha] using I32.rem_spec a (y := b) (by omega)

private theorem quadUsize (quad : I32) (bounds : 0 ≤ quad.val ∧ quad.val < 4) :
    lift (IScalar.hcast .Usize quad) ⦃ r => r.val = quad.val.toNat ⦄ := by
  have fits : quad.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
  have h : ((IScalar.hcast .Usize quad).val : Int) = quad.val := by
    simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize quad ⟨bounds.1, fits⟩
  exact (WP.spec_ok _).mpr (by omega)

private theorem wrapFlat (width x y : Nat) (hw : width ≤ 30) (hx : x < width) (hy : y < width) :
    I32.wrapping_add (I32.wrapping_mul (i32 y) (i32 width)) (i32 x) = i32 (y * width + x) := by
  have area := Nat.mul_le_mul hw hw
  have row : y * width ≤ 900 := by exact (Nat.mul_le_mul (by omega) hw : y * width ≤ 30 * 30)
  have hprod : (I32.wrapping_mul (i32 y) (i32 width)).val = (y * width : Nat) := by
    rw [I32.wrapping_mul_val_eq, i32_val _ (by omega), i32_val _ (by omega), ← Int.natCast_mul]
    apply Int.bmod_eq_of_le <;> omega
  apply IScalar.eq_of_val_eq
  rw [I32.wrapping_add_val_eq, hprod, i32_val _ (by omega), i32_val _ (by omega), Int.natCast_add]
  apply Int.bmod_eq_of_le <;> omega

private def drawCapital {S : Type} (draw : DrawInst S) (boardWidth span quad : I32) (state : S) : Result (I32 × S) := do
  let qx ← quad % 2#i32
  let qy ← quad / 2#i32
  let xRange ← mapgen.capital_axis_range qx span boardWidth
  let yRange ← mapgen.capital_axis_range qy span boardWidth
  let (x, afterX) ← draw.call_mut state (xRange.start, xRange.end)
  let (y, afterY) ← draw.call_mut afterX (yRange.start, yRange.end)
  let row ← lift (I32.wrapping_mul y boardWidth)
  ok (I32.wrapping_add row x, afterY)

private theorem drawCapital_exact {S : Type} (draw : DrawInst S) (valid : S → Prop)
    (contract : drawContract draw valid) (kind : Fin 6) (quad : I32) (state : S)
    (hquad : 0 ≤ quad.val ∧ quad.val < 4) (hstate : valid state) :
    drawCapital draw (i32 (width kind)) (i32 (width kind / 2)) quad state ⦃ r =>
      capitalAt (i32 (width kind)) r.1 quad ∧ valid r.2 ⦄ := by
  unfold drawCapital
  apply WP.spec_bind (remWP quad 2#i32 hquad.1 (by decide))
  intro qx hqx
  apply WP.spec_bind (divWP quad 2#i32 hquad.1 (by decide))
  intro qy hqy
  change qx.val = quad.val % 2 at hqx
  change qy.val = quad.val / 2 at hqy
  have hxlo : 0 ≤ qx.val := by omega
  have hylo : 0 ≤ qy.val := by omega
  let qx' : Fin (side (playerBucket 2#usize)) := ⟨qx.val.toNat, by rw [sideTwo]; omega⟩
  let qy' : Fin (side (playerBucket 2#usize)) := ⟨qy.val.toNat, by rw [sideTwo]; omega⟩
  obtain ⟨xr, hxr, hxStart, hxEnd, hxLow, hxSpan, _, hxStop⟩ := extracted_axis_premises kind 2#usize qx'
  obtain ⟨yr, hyr, hyStart, hyEnd, hyLow, hySpan, _, hyStop⟩ := extracted_axis_premises kind 2#usize qy'
  change mapgen.capital_axis_range (i32 qx.val.toNat) (i32 (width kind / side (playerBucket 2#usize))) _ = _ at hxr
  change mapgen.capital_axis_range (i32 qy.val.toNat) (i32 (width kind / side (playerBucket 2#usize))) _ = _ at hyr
  rw [sideTwo, i32_of_val qx hxlo] at hxr
  rw [sideTwo, i32_of_val qy hylo] at hyr
  simp only [hxr, hyr, bind_ok]
  apply WP.spec_bind (contract state xr.start xr.end hstate (by omega))
  rintro ⟨x, afterX⟩ ⟨hx, hxHi, hafterX⟩
  apply WP.spec_bind (contract afterX yr.start yr.end hafterX (by omega))
  rintro ⟨y, afterY⟩ ⟨hy, hyHi, hafterY⟩
  change xr.start.val ≤ x.val at hx
  change x.val < xr.end.val at hxHi
  change yr.start.val ≤ y.val at hy
  change y.val < yr.end.val at hyHi
  have fx : fits (width kind) (side (playerBucket 2#usize)) qx'.val x.val.toNat := by
    unfold fits
    rw [hxStart] at hx
    rw [hxEnd] at hxHi
    omega
  have fy : fits (width kind) (side (playerBucket 2#usize)) qy'.val y.val.toNat := by
    unfold fits
    rw [hyStart] at hy
    rw [hyEnd] at hyHi
    omega
  obtain ⟨_, hxBoard, _, hyBoard, hBoard, hclass⟩ := sampled_window_roundtrip kind 2#usize qx' qy' _ _ fx fy
  have hw := (width_bounds kind).2
  have hstore : I32.wrapping_add (I32.wrapping_mul y (i32 (width kind))) x =
      i32 (y.val.toNat * width kind + x.val.toNat) := by
    nth_rw 1 [← i32_of_val y (by omega), ← i32_of_val x (by omega)]
    exact wrapFlat _ _ _ hw (by omega) (by omega)
  have hquadId : i32 (qy'.val * side (playerBucket 2#usize) + qx'.val) = quad := by
    change i32 (qy.val.toNat * side (playerBucket 2#usize) + qx.val.toNat) = quad
    rw [sideTwo]
    apply IScalar.eq_of_val_eq
    rw [i32_val _ (by omega)]
    omega
  change (do let row ← lift (I32.wrapping_mul y (i32 (width kind))); ok (I32.wrapping_add row x, afterY)) ⦃ _ ⦄
  simp only [lift, bind_ok, WP.spec_ok, hstore]
  refine ⟨⟨?_, ?_⟩, hafterY⟩
  · unfold indexInBoard
    rw [(widthVals kind).1, i32_val _ (by
      have hcap := Nat.mul_le_mul hw hw
      omega)]
    exact ⟨by omega, by exact_mod_cast hBoard⟩
  · simpa only [hquadId] using hclass

private def markedOnce (used : Used) (quad : I32) : Prop :=
  used.val = (List.replicate 16 false).set quad.val.toNat true

private theorem otherAvailable (used : Used) (quad : I32) (marked : markedOnce used quad) :
    ∃ free : Nat, free < 4 ∧ used.val[free]? = some false := by
  let free := if quad.val.toNat = 0 then 1 else 0
  have less : free < 4 := by unfold free; split <;> omega
  have different : free ≠ quad.val.toNat := by unfold free; split <;> omega
  refine ⟨free, less, ?_⟩
  unfold markedOnce at marked
  rw [marked, List.getElem?_set_ne different.symm]
  exact List.getElem?_replicate_of_lt (by omega)

private def nextQuad {S : Type} (draw : DrawInst S) (boardWidth span : I32) (used : Used)
    (cells : Capitals) (state : S) : Result (S × I32) := do
  let available ← candidates boardWidth 2#i32 span used cells.deref
  let endIdx ← lift (UScalar.hcast .I32 available.len)
  let (rank, updated) ← draw.call_mut state (0#i32, endIdx)
  let position ← lift (IScalar.hcast .Usize rank)
  let choice ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice I32) available position
  ok (updated, choice)

private theorem nextQuad_exact {S : Type} (draw : DrawInst S) (valid : S → Prop)
    (contract : drawContract draw valid) (kind : Fin 6) (used : Used) (cells : Capitals) (state : S)
    (previous : I32) (hprev : 0 ≤ previous.val ∧ previous.val < 4) (hused : markedOnce used previous)
    (hcells : ∀ cell ∈ cells.val, indexInBoard (i32 (width kind)).val cell.val) (hstate : valid state) :
    nextQuad draw (i32 (width kind)) (i32 (width kind / 2)) used cells state ⦃ r =>
      valid r.1 ∧ 0 ≤ r.2.val ∧ r.2.val < 4 ∧ r.2 ≠ previous ⦄ := by
  have hw := width_bounds kind
  have hWidth : 2 ≤ (i32 (width kind)).val ∧ (i32 (width kind)).val ≤ 30 := by
    rw [(widthVals kind).1]
    omega
  have hspan : (i32 (width kind / 2)).val = (i32 (width kind)).val / 2 := by
    rw [(widthVals kind).1]
    exact (widthVals kind).2
  unfold nextQuad
  have hCells : ∀ cell ∈ cells.deref.val, indexInBoard (i32 (width kind)).val cell.val := by
    simpa only [alloc.vec.Vec.deref, Slice.from_val] using hcells
  apply WP.spec_bind (QuadrantScoreProof.candidates_nonempty _ _ used cells.deref hWidth hspan
    hCells (otherAvailable used previous hused))
  intro options hoptions
  have hlen : options.length ≤ 4 := by
    have hsub := hoptions.2.length_le
    have hrange := (List.filter_sublist (p := fun j => !(used.val[j]?.getD true)) (l := List.range 4)).length_le
    simp only [List.length_map, unused] at hsub
    simp only [List.length_range] at hrange
    change options.val.length ≤ 4
    omega
  have hpositive : 0 < options.val.length := List.length_pos_iff.mpr hoptions.1
  have hcast : options.len.val ≤ IScalar.max .I32 := by
    change (options.val.length : Int) ≤ IScalar.max .I32
    have : options.val.length ≤ 4 := hlen
    scalar_tac
  apply WP.spec_bind (UScalar.hcast_inBounds_spec .I32 options.len hcast)
  intro finish hfinish
  change finish.val = (options.val.length : Int) at hfinish
  apply WP.spec_bind (contract state 0#i32 finish hstate (by change 0 < finish.val; omega))
  rintro ⟨rank, updated⟩ ⟨hlo, hhi, hupdated⟩
  change 0 ≤ rank.val at hlo
  change rank.val < finish.val at hhi
  apply WP.spec_bind (quadUsize rank ⟨hlo, by change options.val.length ≤ 4 at hlen; omega⟩)
  intro slot hslot
  have hindex : slot.val < options.length := by change slot.val < options.val.length; omega
  simp only [alloc.vec.Vec.index_slice_index]
  apply WP.spec_bind (alloc.vec.Vec.index_usize_spec options slot hindex)
  intro chosen hchosen
  have hcontains : chosen ∈ options.val := by rw [hchosen]; exact List.getElem_mem _
  have hid : chosen.val ∈ unused used 4 := hoptions.2.subset (List.mem_map.mpr ⟨chosen, hcontains, rfl⟩)
  obtain ⟨idx, hidx, hiEq⟩ := List.mem_map.mp hid
  obtain ⟨hRange, hFree⟩ := List.mem_filter.mp hidx
  have hIdx := List.mem_range.mp hRange
  change (idx : Int) = chosen.val at hiEq
  have hbefore : previous.val.toNat < (List.replicate 16 false).length := by
    rw [List.length_replicate]
    have := hprev.2
    omega
  have hDifferent : chosen ≠ previous := by
    intro same
    have idxEq : idx = previous.val.toNat := by rw [same] at hiEq; omega
    unfold markedOnce at hused
    rw [idxEq, hused, List.getElem?_set_self hbefore] at hFree
    simp at hFree
  have hq : 0 ≤ chosen.val ∧ chosen.val < 4 := by omega
  exact (WP.spec_ok _).mpr ⟨hupdated, hq.1, hq.2, hDifferent⟩

private abbrev StepState (S : Type) := S × Used × Capitals

private def recordCapital {S : Type} (draw : DrawInst S) (boardWidth span quad : I32)
    (used : Used) (capitals : Capitals) (state : S) : Result (ControlFlow (StepState S) (Capitals × S)) := do
  let slot ← lift (IScalar.hcast .Usize quad)
  let nextUsed ← used.update slot true
  let (cap, updated) ← drawCapital draw boardWidth span quad state
  let next ← alloc.vec.Vec.push capitals cap
  ok (cont (updated, nextUsed, next))

private theorem recordCapital_exact {S : Type} (draw : DrawInst S) (valid : S → Prop)
    (contract : drawContract draw valid) (kind : Fin 6) (used : Used) (capitals : Capitals)
    (state : S) (quad : I32) (hquad : 0 ≤ quad.val ∧ quad.val < 4) (hstate : valid state)
    (hcapacity : capitals.val.length < Usize.max) :
    recordCapital draw (i32 (width kind)) (i32 (width kind / 2)) quad used capitals state ⦃ r =>
      match r with
      | done _ => False
      | cont (updated, nextUsed, next) =>
        valid updated ∧ nextUsed.val = used.val.set quad.val.toNat true ∧
          ∃ cap, next.val = capitals.val ++ [cap] ∧ capitalAt (i32 (width kind)) cap quad ⦄ := by
  unfold recordCapital
  apply WP.spec_bind (quadUsize quad hquad)
  intro slot hslot
  have hlen : used.val.length = 16 := used.property
  have hindex : slot.val < used.length := by change slot.val < used.val.length; omega
  apply WP.spec_bind (Array.update_spec used slot true hindex)
  intro marked hmarked
  apply WP.spec_bind (drawCapital_exact draw valid contract kind quad state hquad hstate)
  rintro ⟨cap, after⟩ ⟨hcap, hafter⟩
  apply WP.spec_bind (alloc.vec.Vec.push_spec capitals cap hcapacity)
  intro next hnext
  simp only [WP.spec_ok]
  refine ⟨hafter, ?_, cap, hnext, hcap⟩
  rw [hmarked, Array.set_val_eq, hslot]

private def phases {S : Type} (kind : Fin 6) (valid : S → Prop) (s : StepState S) : Prop :=
  let (state, used, caps) := s
  valid state ∧ (
    (caps.val = [] ∧ used.val = List.replicate 16 false) ∨
    (∃ cap quad : I32, caps.val = [cap] ∧ 0 ≤ quad.val ∧ quad.val < 4 ∧
      markedOnce used quad ∧ capitalAt (i32 (width kind)) cap quad) ∨
    selectorResult kind valid (caps, state))

private theorem stepFinish {S : Type} (kind : Fin 6) (valid : S → Prop) (state : StepState S)
    (h : phases kind valid state) (hcount : ¬ state.2.2.length < 2) :
    selectorResult kind valid (state.2.2, state.1) := by
  rcases state with ⟨draw, used, caps⟩
  rcases h with ⟨valid, ⟨hempty, _⟩ | ⟨cap, quad, hone, _⟩ | hresult⟩
  · exact False.elim (hcount (by change caps.val.length < 2; simp [hempty]))
  · exact False.elim (hcount (by change caps.val.length < 2; simp [hone]))
  · exact hresult

private theorem body_active {S : Type} (draw : DrawInst S) (kind : Fin 6) (state : S)
    (used : Used) (capitals : Capitals) (hactive : capitals.len < 2#usize) :
    select_loop.body draw (i32 (width kind)) 2#usize 2#i32 4#i32 (i32 (width kind / 2)) state used capitals = (do
      let isEmpty ← alloc.vec.Vec.is_empty capitals
      let (updated, selected) ← if isEmpty then do
          let (quad, updated) ← draw.call_mut state (0#i32, 4#i32)
          ok (updated, quad)
        else nextQuad draw (i32 (width kind)) (i32 (width kind / 2)) used capitals state
      recordCapital draw (i32 (width kind)) (i32 (width kind / 2)) selected used capitals updated) := by
  have hfour : ((IScalar.hcast .Usize 4#i32).val : Int) = 4 := by
    have cast := IScalar.hcast_inBounds_spec .Usize 4#i32 ⟨by decide, by scalar_tac⟩
    change (↑(IScalar.hcast .Usize 4#i32).val : Int) = (4#i32).val
    simpa only [lift, WP.spec_ok] using cast
  have hactive' : capitals.len < IScalar.hcast .Usize 4#i32 := by
    rw [UScalar.lt_equiv] at hactive ⊢
    have htwo : (2#usize).val = 2 := Usize.ofNatCore_val_eq _
    omega
  simp only [select_loop.body, hactive, ite_true, lift, bind_ok, hactive', nextQuad, recordCapital,
    drawCapital, Std.bind_assoc]
  congr 1
  funext empty
  congr 1
  funext selection
  rcases selection with ⟨after, quad⟩
  congr 1
  funext drawState selectedQuad
  congr 1
  funext nextUsed
  congr 1
  funext axisX
  congr 1
  funext axisY
  congr 1
  funext xRange
  rcases xRange with ⟨xLow, xHigh⟩
  congr 1
  funext yRange
  rcases yRange with ⟨yLow, yHigh⟩
  congr 1
  funext xSample
  rcases xSample with ⟨xCoord, xState⟩
  let sampleY := draw.call_mut xState (yLow, yHigh)
  let flatten := fun cy => I32.wrapping_add (I32.wrapping_mul cy (i32 (width kind))) xCoord
  let finish : I32 × S → Result (ControlFlow (StepState S) (Capitals × S)) :=
    fun (cap, updated) => Std.bind (alloc.vec.Vec.push capitals cap)
    (fun next => ok (cont (β := Capitals × S) (updated, nextUsed, next)))
  change Std.bind sampleY (fun (cy, updated) => finish (flatten cy, updated)) =
    Std.bind (Std.bind sampleY (fun (cy, updated) => ok (flatten cy, updated))) finish
  rw [Std.bind_assoc]
  congr 1
  funext sample
  rcases sample with ⟨cy, updated⟩
  change finish (flatten cy, updated) = Std.bind (ok (flatten cy, updated)) finish
  exact (bind_ok _ _).symm

private theorem selectedLoop {S : Type} (draw : DrawInst S) (valid : S → Prop)
    (contract : drawContract draw valid) (kind : Fin 6) (initial : S) (hvalid : valid initial) :
    select_loop draw (i32 (width kind)) 2#usize initial 2#i32 4#i32 (i32 (width kind / 2))
      (Array.repeat 16#usize false) (alloc.vec.Vec.new I32) ⦃ selectorResult kind valid ⦄ := by
  let countdown (s : StepState S) := 2 - s.2.2.val.length
  unfold select_loop
  refine loop.spec_decr_nat countdown (phases kind valid) _ _ _ ?_ ?_
  · intro step hstep
    rcases step with ⟨state, used, caps⟩
    dsimp only
    have hvalid : valid state := hstep.1
    by_cases hlt : caps.val.length < 2
    · have hactive : caps.len < 2#usize := by
        rw [UScalar.lt_equiv]
        exact hlt
      have hcap : caps.val.length < Usize.max := by
        have hmax : (4 : Nat) ≤ Usize.max := by scalar_tac
        omega
      rw [body_active draw kind state used caps hactive]
      rcases hstep.2 with ⟨hempty, hinitial⟩ | ⟨first, firstQuad, hfirst, hlo, hhi, hmarked, hpos⟩ | hfinished
      · have hb : alloc.vec.Vec.is_empty caps = ok true := by
          simp [alloc.vec.Vec.is_empty, show caps.length = 0 by change caps.val.length = 0; simp [hempty]]
        simp only [hb, bind_ok, ite_true, Std.bind_assoc]
        apply WP.spec_bind (contract state 0#i32 4#i32 hvalid (by decide))
        rintro ⟨quad, after⟩ ⟨qlo, qhi, hafter⟩
        change Std.bind (ok (after, quad)) (fun (updated, selected) =>
          recordCapital draw (i32 (width kind)) (i32 (width kind / 2)) selected used caps updated) ⦃ _ ⦄
        simp only [bind_ok]
        have hresult := recordCapital_exact draw valid contract kind used caps after quad ⟨qlo, qhi⟩ hafter hcap
        apply WP.spec_mono hresult
        intro r hr
        rcases r with ⟨updated, mask, next⟩ | r
        · obtain ⟨hv, hMask, cap, hNext, hAt⟩ := hr
          have hnext : next.val = [cap] := by simp [hNext, hempty]
          refine ⟨⟨hv, Or.inr (Or.inl ⟨cap, quad, hnext, qlo, qhi, ?_, hAt⟩)⟩, ?_⟩
          · unfold markedOnce
            rw [hMask, hinitial]
          · simp [countdown, hempty, hnext]
        · exact False.elim hr
      · have hb : alloc.vec.Vec.is_empty caps = ok false := by
          simp [alloc.vec.Vec.is_empty, show caps.length = 1 by change caps.val.length = 1; simp [hfirst]]
        simp only [hb, bind_ok, Bool.false_eq_true, ite_false]
        have hCells : ∀ cell ∈ caps.val, indexInBoard (i32 (width kind)).val cell.val := by
          intro cell hcell
          rw [hfirst, List.mem_singleton] at hcell
          simpa only [hcell] using hpos.1
        apply WP.spec_bind (nextQuad_exact draw valid contract kind used caps state firstQuad
          ⟨hlo, hhi⟩ hmarked hCells hvalid)
        rintro ⟨after, quad⟩ ⟨hafter, qlo, qhi, hdifferent⟩
        apply WP.spec_mono (recordCapital_exact draw valid contract kind used caps after quad ⟨qlo, qhi⟩ hafter hcap)
        intro r hr
        rcases r with ⟨updated, mask, next⟩ | r
        · obtain ⟨hv, _, cap, hnext, hAt⟩ := hr
          have hpair : next.val = [first, cap] := by simp [hnext, hfirst]
          refine ⟨⟨hv, Or.inr (Or.inr ⟨hv, first, cap, firstQuad, quad, hpair, Ne.symm hdifferent, hpos, hAt⟩)⟩, ?_⟩
          simp [countdown, hfirst, hpair]
        · exact False.elim hr
      · obtain ⟨_, first, second, _, _, hpair, _, _, _⟩ := hfinished
        simp [hpair] at hlt
    · have hinactive : ¬ caps.len < 2#usize := by
        rw [UScalar.lt_equiv]
        exact hlt
      simp only [select_loop.body, hinactive, ite_false, WP.spec_ok]
      exact stepFinish kind valid (state, used, caps) hstep hlt
  · simp [phases, alloc.vec.Vec.new, hvalid]

theorem select_two {S : Type} (draw : DrawInst S) (valid : S → Prop) (contract : drawContract draw valid)
    (kind : Fin 6) (initial : S) (hvalid : valid initial) :
    select draw (i32 (width kind)) 2#usize initial ⦃ selectorResult kind valid ⦄ := by
  have side : mapgen.quadrants.quadrants_per_side 2#usize = ok 2#i32 := by
    unfold mapgen.quadrants.quadrants_per_side
    have hsmall : (2#usize) < 5#usize := (UScalar.lt_equiv _ _).mpr (by decide)
    simp only [hsmall, ite_true]
  have count : I32.wrapping_mul 2#i32 2#i32 = 4#i32 := by decide
  unfold select
  simp only [side, bind_ok, lift, count]
  obtain ⟨span, hdiv, hspan⟩ := IScalar.div_spec (x := i32 (width kind)) (y := 2#i32)
    (by decide) (by intro h; exact (by decide : (2#i32).val ≠ -1) h.2)
  have hWidth := (widthVals kind).1
  have hnonnegative : 0 ≤ (i32 (width kind)).val := by rw [hWidth]; omega
  rw [Int.tdiv_eq_ediv_of_nonneg hnonnegative, hWidth] at hspan
  have classicalSpan : span = i32 (width kind / 2) := by
    apply IScalar.eq_of_val_eq
    rw [hspan, (widthVals kind).2]
    rfl
  rw [hdiv, classicalSpan, bind_ok]
  exact selectedLoop draw valid contract kind initial hvalid

#print axioms select_two

end QuadrantSelectProof
