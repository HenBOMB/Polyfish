import Geometry

open Aeneas Aeneas.Std

namespace PolyfishGeometry

private abbrev Range := core.ops.range.RangeInclusive I32
private abbrev Sites := alloc.vec.Vec I32
private abbrev next := core.ops.range.RangeInclusive.Insts.CoreIterTraitsIteratorIterator.next
  core.iter.range.StepI32

private def integerRange (start : Int) : Nat → List Int
  | 0 => []
  | n + 1 => start :: integerRange (start + 1) n

private def remaining (r : Range) : List Int :=
  if r.exhausted then [] else integerRange r.start.val (r.end.val - r.start.val + 1).toNat

private theorem next_exhausted (a b : I32) :
    next ⟨a, b, true⟩ = .ok (none, ⟨a, b, true⟩) := by
  simp [next, core.ops.range.RangeInclusive.Insts.CoreIterTraitsIteratorIterator.next,
    core.ops.range.RangeInclusive.is_empty, bind_ok]

private theorem cmp_le (a b : I32) :
    core.cmp.PartialOrdI32.le a b = .ok (decide (a.val ≤ b.val)) := by
  rfl

private theorem cmp_lt (a b : I32) :
    core.cmp.PartialOrdI32.lt a b = .ok (decide (a.val < b.val)) := by
  rfl

private theorem next_empty (a b : I32) (h : b.val < a.val) :
    next ⟨a, b, false⟩ = .ok (none, ⟨a, b, false⟩) := by
  unfold next core.ops.range.RangeInclusive.Insts.CoreIterTraitsIteratorIterator.next
    core.ops.range.RangeInclusive.is_empty
  simp [core.iter.range.IScalarStep, cmp_le, show ¬a.val ≤ b.val by omega,
    pure_tc_eq, bind_ok]

private theorem next_last (a b : I32) (h : a.val = b.val) :
    next ⟨a, b, false⟩ = .ok (some a, ⟨a, b, true⟩) := by
  unfold next core.ops.range.RangeInclusive.Insts.CoreIterTraitsIteratorIterator.next
    core.ops.range.RangeInclusive.is_empty
  simp [core.iter.range.IScalarStep, cmp_le, cmp_lt, h, pure_tc_eq, bind_ok,
    core.clone.CloneI32, liftFun1, core.clone.impls.CloneI32.clone]

private theorem next_forward (a b : I32) (h : a.val < b.val) :
    ∃ a' : I32, a'.val = a.val + 1 ∧ next ⟨a, b, false⟩ = .ok (some a, ⟨a', b, false⟩) := by
  have hb : a.val + 1 ≤ I32.max := by
    scalar_tac
  unfold next core.ops.range.RangeInclusive.Insts.CoreIterTraitsIteratorIterator.next
    core.ops.range.RangeInclusive.is_empty
  simp [core.iter.range.IScalarStep, core.iter.range.IScalarStep.forward_checked,
    cmp_le, cmp_lt, h, show a.val ≤ b.val by omega, pure_tc_eq, bind_ok, hb,
    IScalar.ofInt_val_eq]

private theorem next_remaining (r : Range) :
    (∃ r', next r = .ok (none, r') ∧ remaining r = []) ∨
    (∃ x r', next r = .ok (some x, r') ∧ remaining r = x.val :: remaining r') := by
  rcases r with ⟨a, b, e⟩
  cases e
  · rcases lt_trichotomy a.val b.val with (h | h | h)
    · obtain ⟨a', ha', hn⟩ := next_forward a b h
      right
      refine ⟨a, ⟨a', b, false⟩, hn, ?_⟩
      simp only [remaining, Bool.false_eq_true, ite_false, ha']
      have hlen : (b.val - a.val + 1).toNat =
        (b.val - (a.val + 1) + 1).toNat + 1 := by omega
      rw [hlen, integerRange]
    · right
      refine ⟨a, ⟨a, b, true⟩, next_last a b h, ?_⟩
      simp [remaining, h, integerRange]
    · left
      refine ⟨⟨a, b, false⟩, next_empty a b h, ?_⟩
      simp [remaining, integerRange, show (b.val - a.val + 1).toNat = 0 by omega]
  · exact Or.inl ⟨⟨a, b, true⟩, next_exhausted a b, rfl⟩

private def scanBody (update : I32 → Sites → Result Sites) (q : Range × Sites) :
    Result (ControlFlow (Range × Sites) Sites) := do
  let (option, iter) ← next q.1
  match option with
  | none => Result.ok (.done q.2)
  | some x =>
    let sites ← update x q.2
    Result.ok (.cont (iter, sites))

private def suffix (entry : Int → List Int) (r : Range) : List Int :=
  (remaining r).flatMap entry

private theorem scan_spec (update : I32 → Sites → Result Sites) (entry : Int → List Int)
    (hUpdate : ∀ x sites, sites.val.length + (entry x.val).length ≤ Usize.max →
      update x sites ⦃ sites' => sites'.val.map IScalar.val =
        sites.val.map IScalar.val ++ entry x.val ⦄)
    (r : Range) (sites : Sites) (hcap : sites.val.length + (suffix entry r).length ≤ Usize.max) :
    loop (scanBody update) (r, sites) ⦃ result =>
      result.val.map IScalar.val = sites.val.map IScalar.val ++ suffix entry r ⦄ := by
  let target := sites.val.map IScalar.val ++ suffix entry r
  let inv (q : Range × Sites) :=
    q.2.val.map IScalar.val ++ suffix entry q.1 = target ∧
      q.2.val.length + (suffix entry q.1).length ≤ Usize.max
  refine loop.spec_decr_nat (fun q => (remaining q.1).length) inv
    (fun result => result.val.map IScalar.val = target) (scanBody update) (r, sites) ?_ ⟨rfl, hcap⟩
  intro q hq
  obtain ⟨r', hn, hrem⟩ | ⟨x, r', hn, hrem⟩ := next_remaining q.1
  · have hs : suffix entry q.1 = [] := by simp [suffix, hrem]
    unfold scanBody
    rw [hn]
    simp only [bind_ok, uncurry, WP.spec_ok]
    simpa [inv, hs] using hq.1
  · have hs : suffix entry q.1 = entry x.val ++ suffix entry r' := by
      simp [suffix, hrem]
    have hb : q.2.val.length + (entry x.val).length ≤ Usize.max := by
      have hh := hq.2
      rw [hs, List.length_append] at hh
      omega
    unfold scanBody
    rw [hn]
    simp only [bind_ok, uncurry]
    apply WP.spec_bind (hUpdate x q.2 hb)
    intro sites' heq
    simp only [WP.spec_ok]
    constructor
    · constructor
      · change sites'.val.map IScalar.val ++ suffix entry r' = target
        rw [heq, List.append_assoc, ← hs]
        exact hq.1
      · have hlen := congrArg List.length heq
        simp only [List.length_map, List.length_append] at hlen
        change sites'.val.length + (suffix entry r').length ≤ Usize.max
        rw [hlen, Nat.add_assoc, ← List.length_append, ← hs]
        exact hq.2
    · simp [hrem]

private def inMap (size x : Int) : Prop := 0 ≤ x ∧ x < size
deriving Decidable

private def cell (size y x : Int) : List Int :=
  if inMap size x ∧ inMap size y then [y * size + x] else []

private abbrev addBy (wrap : Bool) (x y : I32) : Result I32 :=
  if wrap then Result.ok (I32.wrapping_add x y) else x + y

private abbrev subBy (wrap : Bool) (x y : I32) : Result I32 :=
  if wrap then Result.ok (I32.wrapping_sub x y) else x - y

private abbrev mulBy (wrap : Bool) (x y : I32) : Result I32 :=
  if wrap then Result.ok (I32.wrapping_mul x y) else x * y

private theorem add_spec (wrap : Bool) {x y : I32}
    (lo : I32.min ≤ x.val + y.val) (hi : x.val + y.val ≤ I32.max) :
    addBy wrap x y ⦃ z => z.val = x.val + y.val ⦄ := by
  cases wrap
  · exact I32.add_spec lo hi
  · simp only [addBy, ite_true, WP.spec_ok, I32.wrapping_add_val_eq]
    apply Int.bmod_eq_of_le <;> scalar_tac

private theorem sub_spec (wrap : Bool) {x y : I32}
    (lo : I32.min ≤ x.val - y.val) (hi : x.val - y.val ≤ I32.max) :
    subBy wrap x y ⦃ z => z.val = x.val - y.val ⦄ := by
  cases wrap
  · exact I32.sub_spec lo hi
  · simp only [subBy, ite_true, WP.spec_ok, I32.wrapping_sub_val_eq]
    apply Int.bmod_eq_of_le <;> scalar_tac

private theorem mul_spec (wrap : Bool) {x y : I32}
    (lo : I32.min ≤ x.val * y.val) (hi : x.val * y.val ≤ I32.max) :
    mulBy wrap x y ⦃ z => z.val = x.val * y.val ⦄ := by
  cases wrap
  · exact I32.mul_spec lo hi
  · simp only [mulBy, ite_true, WP.spec_ok, I32.wrapping_mul_val_eq]
    apply Int.bmod_eq_of_le <;> scalar_tac

private def addCell (wrap : Bool) (size y x : I32) (sites : Sites) : Result Sites := do
  if x ≥ 0#i32 then
    if x < size then
      if y ≥ 0#i32 then
        if y < size then
          let i ← mulBy wrap y size
          let j ← addBy wrap i x
          alloc.vec.Vec.push sites j
        else Result.ok sites
      else Result.ok sites
    else Result.ok sites
  else Result.ok sites

private theorem addCell_spec (wrap : Bool) (size y x : I32) (hs : 0 < size.val ∧ size.val ≤ 30)
    (sites : Sites) (hcap : sites.val.length + (cell size.val y.val x.val).length ≤ Usize.max) :
    addCell wrap size y x sites ⦃ sites' =>
      sites'.val.map IScalar.val = sites.val.map IScalar.val ++ cell size.val y.val x.val ⦄ := by
  by_cases hx : inMap size.val x.val
  · by_cases hy : inMap size.val y.val
    · have hy' := hy.2
      have hx' := hx.2
      have hx0 := hx.1
      have hprod : y.val * size.val ≤ 900 := calc
        y.val * size.val ≤ 30 * size.val := Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
        _ ≤ 900 := by omega
      have hnonneg : 0 ≤ y.val * size.val := Int.mul_nonneg hy.1 (by omega)
      have hmul := mul_spec wrap (x := y) (y := size)
        (show I32.min ≤ y.val * size.val by rw [I32.min_eq]; omega)
        (show y.val * size.val ≤ I32.max by rw [I32.max_eq]; omega)
      simp only [cell, hx, hy, and_self, ite_true, List.length_cons, List.length_nil] at hcap
      simp only [addCell, ge_iff_le, IScalar.le_equiv, IScalar.lt_equiv,
        show (0#i32 : I32).val = 0 by decide, hx.1, hx.2, hy.1, hy.2, ite_true]
      apply WP.spec_bind hmul
      intro i hi
      have hadd := add_spec wrap (x := i) (y := x)
        (show I32.min ≤ i.val + x.val by rw [I32.min_eq]; omega)
        (show i.val + x.val ≤ I32.max by rw [I32.max_eq]; omega)
      apply WP.spec_bind hadd
      intro j hj
      apply WP.spec_mono (alloc.vec.Vec.push_spec sites j (by omega))
      intro sites' heq
      simp [heq, cell, hx, hy, hj, hi]
    · rcases not_and_or.mp hy with (h | h) <;>
        simp [addCell, cell, inMap, ge_iff_le, IScalar.le_equiv, IScalar.lt_equiv,
          show (0#i32 : I32).val = 0 by decide, hx.1, hx.2, h, WP.spec_ok]
  · rcases not_and_or.mp hx with (h | h) <;>
      simp [addCell, cell, inMap, ge_iff_le, IScalar.le_equiv, IScalar.lt_equiv,
        show (0#i32 : I32).val = 0 by decide, h, WP.spec_ok]

private theorem inner_eq_scan (size y : I32) :
    ∃ wrap, (fun q : Range × Sites =>
      polyfish.functions.get_square_indices_loop0_loop0.body size y q.1 q.2) =
      scanBody (addCell wrap size y) := by
  suffices ∃ wrap, ∀ r sites, polyfish.functions.get_square_indices_loop0_loop0.body size y r sites =
      scanBody (addCell wrap size y) (r, sites) by
    obtain ⟨wrap, h⟩ := this
    exact ⟨wrap, funext fun q => h q.1 q.2⟩
  first
  | refine ⟨false, ?_⟩
    intro r sites
    unfold polyfish.functions.get_square_indices_loop0_loop0.body scanBody next
    apply congrArg (Aeneas.Std.bind (_))
    funext p
    rcases p with ⟨o, r'⟩
    cases o with
    | none => rfl
    | some x =>
      by_cases h0x : x ≥ 0#i32 <;> by_cases hsx : x < size <;>
      by_cases h0y : y ≥ 0#i32 <;> by_cases hsy : y < size <;>
      simp [addCell, addBy, mulBy, h0x, hsx, h0y, hsy, uncurry, bind_ok]
    done
  | refine ⟨true, ?_⟩
    intro r sites
    unfold polyfish.functions.get_square_indices_loop0_loop0.body scanBody next
    apply congrArg (Aeneas.Std.bind (_))
    funext p
    rcases p with ⟨o, r'⟩
    cases o with
    | none => rfl
    | some x =>
      by_cases h0x : x ≥ 0#i32 <;> by_cases hsx : x < size <;>
      by_cases h0y : y ≥ 0#i32 <;> by_cases hsy : y < size <;>
      simp [addCell, addBy, mulBy, lift, h0x, hsx, h0y, hsy, uncurry, bind_ok]

private theorem inner_spec (size y : I32) (hs : 0 < size.val ∧ size.val ≤ 30)
    (iter : Range) (sites : Sites)
    (hcap : sites.val.length + (suffix (cell size.val y.val) iter).length ≤ Usize.max) :
    polyfish.functions.get_square_indices_loop0_loop0 iter size sites y ⦃ result =>
      result.val.map IScalar.val = sites.val.map IScalar.val ++ suffix (cell size.val y.val) iter ⦄ := by
  unfold polyfish.functions.get_square_indices_loop0_loop0
  obtain ⟨wrap, hshape⟩ := inner_eq_scan size y
  have hbody : (fun ((r, v) : Range × Sites) =>
      polyfish.functions.get_square_indices_loop0_loop0.body size y r v) = scanBody (addCell wrap size y) := by
    funext p
    rcases p with ⟨r, v⟩
    exact congrFun hshape (r, v)
  rw [hbody]
  exact scan_spec (addCell wrap size y) (cell size.val y.val)
    (fun x v h => addCell_spec wrap size y x hs v h) iter sites hcap

private def row (cx radius size y : Int) : List Int :=
  (integerRange (cx - radius) (2 * radius + 1).toNat).flatMap (cell size y)

private def addRow (wrap : Bool) (radius size cx y : I32) (sites : Sites) : Result Sites := do
  let left ← subBy wrap cx radius
  let right ← addBy wrap cx radius
  let iter ← core.ops.range.RangeInclusive.new left right
  polyfish.functions.get_square_indices_loop0_loop0 iter size sites y

private theorem addRow_spec (wrap : Bool) (radius size cx y : I32)
    (hs : 0 < size.val ∧ size.val ≤ 30)
    (hc : 0 ≤ cx.val ∧ cx.val < size.val) (hr : 0 ≤ radius.val ∧ radius.val ≤ 30)
    (sites : Sites) (hcap : sites.val.length +
      (row cx.val radius.val size.val y.val).length ≤ Usize.max) :
    addRow wrap radius size cx y sites ⦃ sites' =>
      sites'.val.map IScalar.val = sites.val.map IScalar.val ++ row cx.val radius.val size.val y.val ⦄ := by
  let hsub := sub_spec wrap (x := cx) (y := radius)
    (by rw [I32.min_eq]; omega) (by rw [I32.max_eq]; omega)
  let hadd := add_spec wrap (x := cx) (y := radius)
    (by rw [I32.min_eq]; omega) (by rw [I32.max_eq]; omega)
  unfold addRow
  apply WP.spec_bind hsub
  intro xlo hlo
  apply WP.spec_bind hadd
  intro xhi hhi
  simp only [core.ops.range.RangeInclusive.new, bind_ok]
  have hrow :
      suffix (cell size.val y.val) ⟨xlo, xhi, false⟩ = row cx.val radius.val size.val y.val := by
    simp [suffix, remaining, hlo, hhi, row, two_mul]
  have hi := inner_spec size y hs ⟨xlo, xhi, false⟩ sites (by rwa [hrow])
  rwa [hrow] at hi

private theorem outer_eq_scan (radius size cx : I32) :
    ∃ wrap, (fun ((r, v) : Range × Sites) =>
      polyfish.functions.get_square_indices_loop0.body radius size cx r v) =
      scanBody (addRow wrap radius size cx) := by
  first
  | refine ⟨false, ?_⟩
    funext ⟨r, sites⟩
    unfold polyfish.functions.get_square_indices_loop0.body scanBody next
    apply congrArg (Aeneas.Std.bind (_))
    funext p
    rcases p with ⟨o, r'⟩
    cases o <;> simp [uncurry, addRow, addBy, subBy, Std.bind_assoc]
    done
  | refine ⟨true, ?_⟩
    funext ⟨r, sites⟩
    unfold polyfish.functions.get_square_indices_loop0.body scanBody next
    apply congrArg (Aeneas.Std.bind (_))
    funext p
    rcases p with ⟨o, r'⟩
    cases o <;> simp [uncurry, addRow, addBy, subBy, lift, Std.bind_assoc]

private theorem outer_spec (radius size cx : I32)
    (hs : 0 < size.val ∧ size.val ≤ 30)
    (hc : 0 ≤ cx.val ∧ cx.val < size.val) (hr : 0 ≤ radius.val ∧ radius.val ≤ 30)
    (iter : Range) (sites : Sites)
    (hcap : sites.val.length + (suffix (row cx.val radius.val size.val) iter).length ≤ Usize.max) :
    polyfish.functions.get_square_indices_loop0 iter radius size sites cx ⦃ result =>
      result.val.map IScalar.val = sites.val.map IScalar.val ++
        suffix (row cx.val radius.val size.val) iter ⦄ := by
  unfold polyfish.functions.get_square_indices_loop0
  obtain ⟨wrap, hshape⟩ := outer_eq_scan radius size cx
  rw [hshape]
  exact scan_spec (addRow wrap radius size cx) (row cx.val radius.val size.val)
    (fun y v h => addRow_spec wrap radius size cx y hs hc hr v h) iter sites hcap

/-- The clipped square, with increasing rows and increasing columns within each row. -/
def squareSites (idx radius size : Int) : List Int :=
  let cy := idx / size
  let cx := idx % size
  (integerRange (cy - radius) (2 * radius + 1).toNat).flatMap (row cx radius size)

private theorem length_integerRange (start : Int) (n : Nat) :
    (integerRange start n).length = n := by
  induction n generalizing start with
  | zero => rfl
  | succ n ih => simp [integerRange, ih]

private theorem length_row_le (cx radius size y : Int) :
    (row cx radius size y).length ≤ (2 * radius + 1).toNat := by
  suffices ∀ xs : List Int, (xs.flatMap (cell size y)).length ≤ xs.length by
    simpa [row, length_integerRange] using this (integerRange (cx - radius) (2 * radius + 1).toNat)
  intro xs
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have hcell : (cell size y x).length ≤ 1 := by unfold cell; split <;> simp
    simp only [List.flatMap_cons, List.length_append, List.length_cons]
    omega

theorem length_square_le (idx radius size : Int) :
    (squareSites idx radius size).length ≤ (2 * radius + 1).toNat * (2 * radius + 1).toNat := by
  suffices ∀ ys : List Int,
      (ys.flatMap (row (idx % size) radius size)).length ≤ ys.length * (2 * radius + 1).toNat by
    simpa [squareSites, length_integerRange] using
      this (integerRange (idx / size - radius) (2 * radius + 1).toNat)
  intro ys
  induction ys with
  | nil => simp
  | cons y ys ih =>
    simpa [Nat.add_mul, Nat.add_comm] using Nat.add_le_add (length_row_le (idx % size) radius size y) ih

/-- The translated Rust helper succeeds and produces the full ordered neighborhood. -/
theorem square_indices_correct (idx radius size : I32)
    (hs : 0 < size.val ∧ size.val ≤ 30) (hr : 0 ≤ radius.val ∧ radius.val ≤ 30)
    (hi : 0 ≤ idx.val ∧ idx.val < size.val * size.val) :
    polyfish.functions.get_square_indices idx radius size ⦃ sites =>
      sites.val.map IScalar.val = squareSites idx.val radius.val size.val ⦄ := by
  have hnz : size.val ≠ 0 := by omega
  unfold polyfish.functions.get_square_indices
  apply WP.spec_bind (I32.rem_spec idx hnz)
  intro cx hcx
  rw [Int.tmod_eq_emod_of_nonneg hi.1] at hcx
  have hcx' : 0 ≤ cx.val ∧ cx.val < size.val := by
    rw [hcx]
    exact ⟨Int.emod_nonneg _ hnz, Int.emod_lt_of_pos _ hs.1⟩
  apply WP.spec_bind (I32.div_spec (x := idx) (y := size) hnz (by omega))
  intro cy hcy
  rw [Int.tdiv_eq_ediv_of_nonneg hi.1] at hcy
  have hcy' : 0 ≤ cy.val ∧ cy.val < size.val := by
    rw [hcy]
    exact ⟨Int.ediv_nonneg hi.1 (by omega), Int.ediv_lt_of_lt_mul hs.1 hi.2⟩
  have hcap : (squareSites idx.val radius.val size.val).length ≤ Usize.max := by
    have hrange : (2 * radius.val + 1).toNat ≤ 61 := by omega
    have hlen := (length_square_le idx.val radius.val size.val).trans (Nat.mul_le_mul hrange hrange)
    rcases Usize.bounds_eq with h | h
    · rw [h, U32.max_eq]; omega
    · rw [h, U64.max_eq]; omega
  have scan (wrap : Bool) : (do
      let ylo ← subBy wrap cy radius
      let yhi ← addBy wrap cy radius
      let iter ← core.ops.range.RangeInclusive.new ylo yhi
      polyfish.functions.get_square_indices_loop0 iter radius size (alloc.vec.Vec.new I32) cx)
      ⦃ sites => sites.val.map IScalar.val = squareSites idx.val radius.val size.val ⦄ := by
    let hsub := sub_spec wrap (x := cy) (y := radius)
      (by rw [I32.min_eq]; omega) (by rw [I32.max_eq]; omega)
    let hadd := add_spec wrap (x := cy) (y := radius)
      (by rw [I32.min_eq]; omega) (by rw [I32.max_eq]; omega)
    refine WP.spec_bind hsub ?_
    intro ylo hlo
    refine WP.spec_bind hadd ?_
    intro yhi hhi
    simp only [core.ops.range.RangeInclusive.new, bind_ok]
    have hrows : suffix (row cx.val radius.val size.val) ⟨ylo, yhi, false⟩ =
        squareSites idx.val radius.val size.val := by
      simp [suffix, remaining, hlo, hhi, hcx, hcy, squareSites, two_mul]
    have h := outer_spec radius size cx hs hcx' hr ⟨ylo, yhi, false⟩ (alloc.vec.Vec.new I32)
      (by simpa [hrows, alloc.vec.Vec.new] using hcap)
    simpa [hrows, alloc.vec.Vec.new] using h
  first
  | exact scan false
  | exact scan true

/-- The modeled execution returns `Result.ok` with the exact ordered neighborhood. -/
theorem square_indices_returns (idx radius size : I32)
    (hs : 0 < size.val ∧ size.val ≤ 30) (hr : 0 ≤ radius.val ∧ radius.val ≤ 30)
    (hi : 0 ≤ idx.val ∧ idx.val < size.val * size.val) :
    ∃ sites, polyfish.functions.get_square_indices idx radius size = Result.ok sites ∧
      sites.val.map IScalar.val = squareSites idx.val radius.val size.val := by
  have h := square_indices_correct idx radius size hs hr hi
  generalize polyfish.functions.get_square_indices idx radius size = result at h ⊢
  cases result using Result.cases with
  | ret sites => exact ⟨sites, rfl, (WP.spec_ok sites).mp h⟩
  | vis effect k => simp at h
  | div => simp at h

private theorem mem_integerRange (start : Int) (n : Nat) (x : Int) :
    x ∈ integerRange start n ↔ start ≤ x ∧ x < start + ↑n := by
  induction n generalizing start with
  | zero => simp [integerRange]
  | succ n ih =>
    simp only [integerRange, List.mem_cons, ih, Int.natCast_succ]
    omega

private theorem mem_cell (size y x i : Int) :
    i ∈ cell size y x ↔ inMap size x ∧ inMap size y ∧ i = y * size + x := by
  unfold cell
  split <;> simp_all

/-- A site lies in the list exactly when its coordinates lie in the board and square. -/
theorem mem_squareSites (idx radius size i : Int) (hr : 0 ≤ radius) :
    i ∈ squareSites idx radius size ↔
      ∃ (y x : Int),
        (0 ≤ y ∧ y < size) ∧ (0 ≤ x ∧ x < size) ∧
        idx / size - radius ≤ y ∧ y ≤ idx / size + radius ∧
        idx % size - radius ≤ x ∧ x ≤ idx % size + radius ∧
        i = y * size + x := by
  simp only [squareSites, row, List.mem_flatMap, mem_cell, inMap, mem_integerRange,
    Int.toNat_of_nonneg (show 0 ≤ 2 * radius + 1 by omega)]
  constructor
  · rintro ⟨y, hy, x, hx, hxMap, hyMap, rfl⟩
    exact ⟨y, x, hyMap, hxMap, hy.1, by omega, hx.1, by omega, rfl⟩
  · rintro ⟨y, x, hyMap, hxMap, hylo, hyhi, hxlo, hxhi, rfl⟩
    exact ⟨y, ⟨hylo, by omega⟩, x, ⟨hxlo, by omega⟩, hxMap, hyMap, rfl⟩

/-- The center is present whenever it is a valid board index. -/
theorem center_mem_squareSites (idx radius size : Int)
    (hs : 0 < size) (hr : 0 ≤ radius) (hi : 0 ≤ idx ∧ idx < size * size) :
    idx ∈ squareSites idx radius size := by
  rw [mem_squareSites _ _ _ _ hr]
  refine ⟨idx / size, idx % size, ?_, ?_, by omega, by omega, by omega, by omega, ?_⟩
  · exact ⟨Int.ediv_nonneg hi.1 (by omega), Int.ediv_lt_of_lt_mul hs hi.2⟩
  · exact ⟨Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ hs⟩
  · simpa only [Int.mul_comm (idx / size) size, Int.add_comm (size * (idx / size)) (idx % size)]
      using (Int.emod_add_mul_ediv idx size).symm

/-- Every returned flat index can be used to address the board. -/
theorem squareSites_index_in_bounds (idx radius size i : Int) (hs : 0 < size) (hr : 0 ≤ radius)
    (h : i ∈ squareSites idx radius size) : 0 ≤ i ∧ i < size * size := by
  obtain ⟨y, x, ⟨hy0, hy1⟩, ⟨hx0, hx1⟩, _, _, _, _, rfl⟩ :=
    (mem_squareSites _ _ _ _ hr).mp h
  have hb : (y + 1) * size ≤ size * size := Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
  rw [Int.add_mul, Int.one_mul] at hb
  have hn := Int.mul_nonneg hy0 (show 0 ≤ size by omega)
  omega

private theorem integerRange_sorted (start : Int) (n : Nat) :
    (integerRange start n).Pairwise (· < ·) := by
  induction n generalizing start with
  | zero => simp [integerRange]
  | succ n ih =>
    rw [integerRange, List.pairwise_cons]
    refine ⟨?_, ih (start + 1)⟩
    intro x hx
    have := (mem_integerRange (start + 1) n x).mp hx
    omega

private theorem row_sorted (cx radius size y : Int) :
    (row cx radius size y).Pairwise (· < ·) := by
  rw [row, List.pairwise_flatMap]
  constructor
  · intro x _
    unfold cell
    split <;> simp
  · apply (integerRange_sorted (cx - radius) (2 * radius + 1).toNat).imp
    intro x x' hxx' i hi j hj
    obtain ⟨_, _, rfl⟩ := (mem_cell _ _ _ _).mp hi
    obtain ⟨_, _, rfl⟩ := (mem_cell _ _ _ _).mp hj
    omega

private theorem mem_row_coords (cx radius size y i : Int) (h : i ∈ row cx radius size y) :
    ∃ x, inMap size x ∧ i = y * size + x := by
  obtain ⟨x, _, hx⟩ := List.mem_flatMap.mp h
  obtain ⟨hxMap, _, hi⟩ := (mem_cell _ _ _ _).mp hx
  exact ⟨x, hxMap, hi⟩

/-- Flat indices increase strictly in row-major order, which also excludes duplicates. -/
theorem squareSites_sorted (idx radius size : Int) (hs : 0 < size) :
    (squareSites idx radius size).Pairwise (· < ·) := by
  rw [squareSites, List.pairwise_flatMap]
  constructor
  · intro y _
    exact row_sorted _ _ _ y
  · apply (integerRange_sorted (idx / size - radius) (2 * radius + 1).toNat).imp
    intro y y' hyy' i hi j hj
    obtain ⟨x, ⟨hx0, hx1⟩, rfl⟩ := mem_row_coords _ _ _ _ _ hi
    obtain ⟨x', ⟨hx'0, hx'1⟩, rfl⟩ := mem_row_coords _ _ _ _ _ hj
    have hmul : (y + 1) * size ≤ y' * size :=
      Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
    rw [Int.add_mul, Int.one_mul] at hmul
    omega

end PolyfishGeometry

#print axioms PolyfishGeometry.square_indices_correct
#print axioms PolyfishGeometry.square_indices_returns

#print axioms PolyfishGeometry.mem_squareSites
#print axioms PolyfishGeometry.center_mem_squareSites
#print axioms PolyfishGeometry.squareSites_index_in_bounds
#print axioms PolyfishGeometry.squareSites_sorted
#print axioms PolyfishGeometry.length_square_le
