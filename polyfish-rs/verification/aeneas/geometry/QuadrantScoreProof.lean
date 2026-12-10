import QuadrantFilterProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish.mapgen.quadrant_capitals

namespace QuadrantScoreProof

def indexInBoard (width index : Int) : Prop := 0 ≤ index ∧ index < width * width

def distance (width a b : Int) : Int :=
  (a % width - b % width) ^ 2 + (a / width - b / width) ^ 2

private theorem wrapAdd (a b : I32) (bounds : -2147483648 ≤ a.val + b.val ∧ a.val + b.val < 2147483648) :
    (I32.wrapping_add a b).val = a.val + b.val := by
  rw [I32.wrapping_add_val_eq]
  exact Int.bmod_eq_of_le bounds.1 bounds.2

private theorem wrapSub (a b : I32) (bounds : -2147483648 ≤ a.val - b.val ∧ a.val - b.val < 2147483648) :
    (I32.wrapping_sub a b).val = a.val - b.val := by
  rw [I32.wrapping_sub_val_eq]
  exact Int.bmod_eq_of_le bounds.1 bounds.2

private theorem wrapMul (a b : I32) (bounds : -2147483648 ≤ a.val * b.val ∧ a.val * b.val < 2147483648) :
    (I32.wrapping_mul a b).val = a.val * b.val := by
  rw [I32.wrapping_mul_val_eq]
  exact Int.bmod_eq_of_le bounds.1 bounds.2

private theorem coordinates (width index : Int) (hw : 0 < width) (hi : indexInBoard width index) :
    0 ≤ index % width ∧ index % width < width ∧ 0 ≤ index / width ∧ index / width < width := by
  exact ⟨Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ hw, Int.ediv_nonneg hi.1 (by omega),
    (Int.ediv_lt_iff_lt_mul hw).mpr hi.2⟩

private theorem division (a b : I32) (ha : 0 ≤ a.val) (hb : 0 < b.val) :
    (a / b) ⦃ r => r.val = a.val / b.val ⦄ := by
  simpa only [Int.tdiv_eq_ediv_of_nonneg ha] using
    I32.div_spec (x := a) (y := b) (by omega) (by omega)

private theorem remainder (a b : I32) (ha : 0 ≤ a.val) (hb : 0 < b.val) :
    (a % b) ⦃ r => r.val = a.val % b.val ⦄ := by
  simpa only [Int.tmod_eq_emod_of_nonneg ha] using I32.rem_spec a (y := b) (by omega)

theorem distance_exact (width a b : I32) (hw : 0 < width.val ∧ width.val ≤ 30)
    (ha : indexInBoard width.val a.val) (hb : indexInBoard width.val b.val) :
    polyfish.functions.get_squared_euclidean_distance a b width ⦃ r =>
      r.val = distance width.val a.val b.val ∧ 0 ≤ r.val ∧ r.val ≤ 1682 ⦄ := by
  obtain ⟨hax0, hax1, hay0, hay1⟩ := coordinates width.val a.val hw.1 ha
  obtain ⟨hbx0, hbx1, hby0, hby1⟩ := coordinates width.val b.val hw.1 hb
  unfold polyfish.functions.get_squared_euclidean_distance
  apply WP.spec_bind (remainder a width ha.1 hw.1)
  intro ax hax
  apply WP.spec_bind (division a width ha.1 hw.1)
  intro ay hay
  apply WP.spec_bind (remainder b width hb.1 hw.1)
  intro bx hbx
  apply WP.spec_bind (division b width hb.1 hw.1)
  intro by_ hby
  let dx := I32.wrapping_sub ax bx
  let dy := I32.wrapping_sub ay by_
  have hdx : dx.val = ax.val - bx.val := wrapSub _ _ (by omega)
  have hdy : dy.val = ay.val - by_.val := wrapSub _ _ (by omega)
  have hwmax := hw.2
  have dxRange : -29 ≤ dx.val ∧ dx.val ≤ 29 := by omega
  have dyRange : -29 ≤ dy.val ∧ dy.val ≤ 29 := by omega
  have dxSquare : 0 ≤ dx.val * dx.val ∧ dx.val * dx.val ≤ 841 := by
    constructor <;> nlinarith [sq_nonneg dx.val, mul_nonneg (by omega : 0 ≤ 29 - dx.val)
      (by omega : 0 ≤ 29 + dx.val)]
  have dySquare : 0 ≤ dy.val * dy.val ∧ dy.val * dy.val ≤ 841 := by
    constructor <;> nlinarith [sq_nonneg dy.val, mul_nonneg (by omega : 0 ≤ 29 - dy.val)
      (by omega : 0 ≤ 29 + dy.val)]
  have hxx := wrapMul dx dx (by omega)
  have hyy := wrapMul dy dy (by omega)
  simp only [lift, bind_ok, WP.spec_ok]
  change (I32.wrapping_add (I32.wrapping_mul dx dx) (I32.wrapping_mul dy dy)).val = _ ∧ _
  rw [wrapAdd _ _ (by omega), hxx, hyy]
  constructor
  · simp [distance, pow_two, hdx, hdy, hax, hay, hbx, hby]
  · omega

#print axioms distance_exact

private theorem nextIndex (i : Usize) (h : i.val < Usize.max) :
    (Usize.wrapping_add i 1#usize).val = i.val + 1 := by
  rw [Usize.wrapping_add_val_eq]
  have size : Usize.max + 1 = UScalar.size .Usize := by
    simp [Usize.max, Usize.size, Usize.numBits, Nat.sub_add_cancel]
  change (i.val + 1) % UScalar.size .Usize = _
  rw [← size]
  exact Nat.mod_eq_of_lt (by omega)

private theorem nearest_nonnegative (width center : I32) (cells : Slice I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hcenter : indexInBoard width.val center.val)
    (hcells : ∀ cell ∈ cells.val, indexInBoard width.val cell.val) :
    candidates_loop0_loop0 width cells center core.num.I32.MAX 0#usize ⦃ r => 0 ≤ r.val ⦄ := by
  let inv (state : I32 × Usize) := 0 ≤ state.1.val ∧ state.2.val ≤ cells.length
  unfold candidates_loop0_loop0
  refine loop.spec_decr_nat (fun (s : I32 × Usize) => cells.length - s.2.val) inv _ _ _ ?_ ?_
  · rintro ⟨minimum, i⟩ ⟨hminimum, hi⟩
    unfold candidates_loop0_loop0.body
    by_cases hlt : i.val < cells.length
    · have hcondition : i < cells.len := by simpa [UScalar.lt_equiv] using hlt
      simp only [hcondition, ite_true]
      apply WP.spec_bind (Slice.index_usize_spec cells i hlt)
      intro cell hcell
      have hBoard : indexInBoard width.val cell.val := by
        rw [hcell]
        exact hcells _ (List.getElem_mem _)
      apply WP.spec_bind (distance_exact width center cell hw hcenter hBoard)
      intro score hscore
      have hcap : cells.length ≤ Usize.max := cells.property
      have hn := nextIndex i (by omega : i.val < Usize.max)
      simp only [lift, bind_ok, WP.spec_ok, inv, hn, core.cmp.impls.OrdI32.min_val]
      exact ⟨⟨le_min hminimum hscore.2.1, by omega⟩, by omega⟩
    · have hcondition : ¬ i < cells.len := by simpa [UScalar.lt_equiv] using hlt
      simpa only [hcondition, ite_false, WP.spec_ok] using hminimum
  · simp [inv, core.num.I32.MAX, I32.rMax]

private theorem center_in_board (qx qy half width span : I32)
    (hqxBound : 0 ≤ qx.val ∧ qx.val ≤ 1) (hqyBound : 0 ≤ qy.val ∧ qy.val ≤ 1)
    (hw : 2 ≤ width.val ∧ width.val ≤ 30) (hs : span.val = width.val / 2)
    (hhalf : half.val = span.val / 2) :
    let x := I32.wrapping_add (I32.wrapping_mul qx span) half
    let y := I32.wrapping_add (I32.wrapping_mul qy span) half
    let center := I32.wrapping_add (I32.wrapping_mul y width) x
    indexInBoard width.val center.val := by
  have hspan : 1 ≤ span.val ∧ span.val ≤ 15 := by omega
  have hscale (q : I32) (bound : 0 ≤ q.val ∧ q.val ≤ 1) :
      0 ≤ q.val * span.val ∧ q.val * span.val ≤ span.val :=
    ⟨mul_nonneg bound.1 (by omega), by simpa using mul_le_mul_of_nonneg_right bound.2 (by omega : 0 ≤ span.val)⟩
  let baseX := I32.wrapping_mul qx span
  let baseY := I32.wrapping_mul qy span
  have hxBase : baseX.val = qx.val * span.val := wrapMul _ _ (by have := hscale qx hqxBound; omega)
  have hyBase : baseY.val = qy.val * span.val := wrapMul _ _ (by have := hscale qy hqyBound; omega)
  have hxScale := hscale qx hqxBound
  have hyScale := hscale qy hqyBound
  let x := I32.wrapping_add baseX half
  let y := I32.wrapping_add baseY half
  let row := I32.wrapping_mul y width
  have hx : x.val = baseX.val + half.val := wrapAdd _ _ (by omega)
  have hy : y.val = baseY.val + half.val := wrapAdd _ _ (by omega)
  have hxBoard : 0 ≤ x.val ∧ x.val < width.val := by omega
  have hyBoard : 0 ≤ y.val ∧ y.val < width.val := by omega
  have bounds : 0 ≤ y.val * width.val ∧ y.val * width.val ≤ 900 := by
    constructor
    · exact mul_nonneg hyBoard.1 (by omega)
    · nlinarith [mul_nonneg (by omega : 0 ≤ 30 - y.val) (by omega : 0 ≤ width.val)]
  have hrow : row.val = y.val * width.val := wrapMul _ _ (by omega)
  have hindex : (I32.wrapping_add row x).val = row.val + x.val := wrapAdd _ _ (by omega)
  change indexInBoard width.val (I32.wrapping_add row x).val
  unfold indexInBoard
  rw [hindex, hrow]
  constructor
  · omega
  · nlinarith [mul_nonneg (by omega : 0 ≤ width.val - y.val - 1) (by omega : 0 ≤ width.val)]

abbrev Used := Array Bool 16#usize
abbrev Scores := alloc.vec.Vec (I32 × I32)

def unused (used : Used) (count : Nat) : List Int :=
  ((List.range count).filter (fun quad => !(used.val[quad]?.getD true))).map Int.ofNat

def maximumWitness (rows : List (I32 × I32)) (maximum : I32) : Prop :=
  (∀ row ∈ rows, 0 ≤ row.2.val ∧ row.2.val ≤ maximum.val) ∧
    ((rows = [] ∧ maximum.val = -1) ∨ ∃ quad, (quad, maximum) ∈ rows)

private theorem appendMaximum (rows : List (I32 × I32)) (maximum quad score : I32)
    (hmax : maximumWitness rows maximum) (hscore : 0 ≤ score.val) :
    maximumWitness (rows ++ [(quad, score)]) (core.cmp.impls.OrdI32.max maximum score) := by
  let new := core.cmp.impls.OrdI32.max maximum score
  have hnew : new.val = max maximum.val score.val := core.cmp.impls.OrdI32.max_val _ _
  constructor
  · intro row hrow
    rw [List.mem_append, List.mem_singleton] at hrow
    rcases hrow with hrow | rfl
    · exact ⟨(hmax.1 _ hrow).1, (hmax.1 _ hrow).2.trans (by rw [hnew]; exact le_max_left _ _)⟩
    · exact ⟨hscore, by rw [hnew]; exact le_max_right _ _⟩
  · right
    by_cases h : score.val ≤ maximum.val
    · have heq : new = maximum := IScalar.eq_of_val_eq (by rw [hnew, max_eq_left h])
      rcases hmax.2 with ⟨_, hzero⟩ | ⟨previous, hprevious⟩
      · omega
      · refine ⟨previous, ?_⟩
        change (previous, new) ∈ rows ++ [(quad, score)]
        rw [heq]
        exact List.mem_append_left _ hprevious
    · have heq : new = score := IScalar.eq_of_val_eq (by rw [hnew, max_eq_right (by omega)])
      refine ⟨quad, ?_⟩
      change (quad, new) ∈ rows ++ [(quad, score)]
      rw [heq]
      exact List.mem_append_right _ (by simp)

private theorem unused_succ (used : Used) (quad : Nat) :
    unused used (quad + 1) = unused used quad ++
      (if used.val[quad]?.getD true then [] else [Int.ofNat quad]) := by
  simp only [unused, List.range_succ, List.filter_append, List.map_append]
  cases h : used.val[quad]?.getD true <;> simp [h]

private theorem cast_quad (quad : I32) (bounds : 0 ≤ quad.val ∧ quad.val < 4) :
    lift (IScalar.hcast .Usize quad) ⦃ r => r.val = quad.val.toNat ⦄ := by
  have fits : quad.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
  have h : ((IScalar.hcast .Usize quad).val : Int) = quad.val := by
    simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize quad ⟨bounds.1, fits⟩
  simp only [lift, WP.spec_ok]
  omega

theorem score_scan (width span : I32) (used : Used) (cells : Slice I32)
    (hw : 2 ≤ width.val ∧ width.val ≤ 30) (hs : span.val = width.val / 2)
    (hcells : ∀ cell ∈ cells.val, indexInBoard width.val cell.val) :
    candidates_loop0 width 2#i32 span used cells 4#i32 (alloc.vec.Vec.new (I32 × I32)) (-1)#i32 0#i32 ⦃ r =>
      r.1.val.map (fun row => row.1.val) = unused used 4 ∧ maximumWitness r.1.val r.2 ⦄ := by
  let inv (state : Scores × I32 × I32) :=
    let (scores, maximum, quad) := state
    0 ≤ quad.val ∧ quad.val ≤ 4 ∧
      scores.val.map (fun row : I32 × I32 => row.1.val) = unused used quad.val.toNat ∧ maximumWitness scores.val maximum
  unfold candidates_loop0
  refine loop.spec_decr_nat (fun (s : Scores × I32 × I32) => (4 - s.2.2.val).toNat) inv _ _ _ ?_ ?_
  · rintro ⟨scores, maximum, quad⟩ ⟨hlo, hhi, hids, hmax⟩
    change 0 ≤ quad.val at hlo
    change quad.val ≤ 4 at hhi
    change scores.val.map (fun row => row.1.val) = unused used quad.val.toNat at hids
    change maximumWitness scores.val maximum at hmax
    unfold candidates_loop0.body
    by_cases hq : quad.val < 4
    · have hcondition : quad < 4#i32 := by simpa [IScalar.lt_equiv] using hq
      simp only [hcondition, ite_true]
      apply WP.spec_bind (cast_quad quad ⟨hlo, hq⟩)
      intro index hindex
      have hlen : used.val.length = 16 := used.property
      have hin : index.val < used.length := by change index.val < used.val.length; omega
      apply WP.spec_bind (Array.index_usize_spec used index hin)
      intro flag hflag
      have hflag' : used.val[quad.val.toNat]?.getD true = flag := by
        rw [← hindex, List.getElem?_eq_getElem hin, ← hflag]
        rfl
      let next := I32.wrapping_add quad 1#i32
      have hnextBound : -2147483648 ≤ quad.val + (1#i32).val ∧ quad.val + (1#i32).val < 2147483648 := by
        change -2147483648 ≤ quad.val + 1 ∧ quad.val + 1 < 2147483648
        omega
      have hn : next.val = quad.val + 1 := wrapAdd _ _ hnextBound
      have htoNat : next.val.toNat = quad.val.toNat + 1 := by omega
      have hstep := unused_succ used quad.val.toNat
      have hdec : (4 - next.val).toNat < (4 - quad.val).toNat := by omega
      cases hb : flag
      · simp only [Bool.false_eq_true, ite_false]
        apply WP.spec_bind (remainder quad 2#i32 hlo (by decide))
        intro qx hqx
        apply WP.spec_bind (division quad 2#i32 hlo (by decide))
        intro qy hqy
        simp only [lift, bind_ok]
        apply WP.spec_bind (division span 2#i32 (by omega) (by decide))
        intro half hhalf
        change qx.val = quad.val % 2 at hqx
        change qy.val = quad.val / 2 at hqy
        change half.val = span.val / 2 at hhalf
        have hcenter := center_in_board qx qy half width span (by omega) (by omega) hw hs hhalf
        apply WP.spec_bind (nearest_nonnegative width _ cells ⟨by omega, hw.2⟩ hcenter hcells)
        intro score hscore
        have hsize : scores.length < Usize.max := by
          have heq := congrArg List.length hids
          have hfilter := (List.filter_sublist (p := fun j => !(used.val[j]?.getD true))
            (l := List.range quad.val.toNat)).length_le
          simp only [List.length_range] at hfilter
          simp only [unused, List.length_map] at heq
          change scores.val.length < Usize.max
          have hmaxSize := (show (16 : Nat) ≤ Usize.max by scalar_tac)
          omega
        apply WP.spec_bind (alloc.vec.Vec.push_spec scores (quad, score) hsize)
        intro rows hrows
        simp only [WP.spec_ok]
        change (0 ≤ next.val ∧ next.val ≤ 4 ∧ rows.val.map (fun row => row.1.val) = unused used next.val.toNat ∧
          maximumWitness rows.val (core.cmp.impls.OrdI32.max maximum score)) ∧ _
        refine ⟨⟨by omega, by omega, ?_, ?_⟩, hdec⟩
        · simp only [hrows, List.map_append, hids, htoNat, hstep, hflag', hb, Bool.false_eq_true, ite_false]
          simp [Int.toNat_of_nonneg hlo]
        · rw [hrows]
          exact appendMaximum _ _ _ _ hmax hscore
      · simp only [ite_true, lift, bind_ok, WP.spec_ok, inv]
        change (0 ≤ next.val ∧ next.val ≤ 4 ∧ scores.val.map (fun row => row.1.val) = unused used next.val.toNat ∧
          maximumWitness scores.val maximum) ∧ _
        refine ⟨⟨by omega, by omega, ?_, hmax⟩, hdec⟩
        simpa only [htoNat, hstep, hflag', hb, ite_true, List.append_nil] using hids
    · have hcondition : ¬ quad < 4#i32 := by simpa [IScalar.lt_equiv] using hq
      have hfinish : quad.val.toNat = 4 := by omega
      simp only [hcondition, ite_false, WP.spec_ok]
      exact ⟨by simpa only [hfinish] using hids, hmax⟩
  · simp [inv, unused, maximumWitness, alloc.vec.Vec.new]

#print axioms score_scan

def candidateResult (used : Used) (result : QuadrantFilterProof.Candidates) : Prop :=
  result.val ≠ [] ∧ (result.val.map IScalar.val).Sublist (unused used 4)

theorem candidates_nonempty (width span : I32) (used : Used) (cells : Slice I32)
    (hw : 2 ≤ width.val ∧ width.val ≤ 30) (hs : span.val = width.val / 2)
    (hcells : ∀ cell ∈ cells.val, indexInBoard width.val cell.val)
    (hfree : ∃ quad : Nat, quad < 4 ∧ used.val[quad]? = some false) :
    candidates width 2#i32 span used cells ⦃ candidateResult used ⦄ := by
  obtain ⟨quad, hquad, hflag⟩ := hfree
  have hmem : (Int.ofNat quad) ∈ unused used 4 := by
    apply List.mem_map.mpr
    exact ⟨quad, List.mem_filter.mpr ⟨List.mem_range.mpr hquad, by simp [hflag]⟩, rfl⟩
  unfold candidates
  have hfour : I32.wrapping_mul 2#i32 2#i32 = 4#i32 := by decide
  simp only [lift, bind_ok, hfour]
  apply WP.spec_bind (score_scan width span used cells hw hs hcells)
  rintro ⟨rows, maximum⟩ ⟨hids, hmax⟩
  have hrows : rows.val ≠ [] := by
    intro empty
    rw [← hids, empty] at hmem
    simp at hmem
  obtain ⟨best, hbest⟩ := hmax.2.resolve_left (fun h => hrows h.1)
  have hnonnegative : 0 ≤ maximum.val := (hmax.1 _ hbest).1
  apply WP.spec_bind (division maximum 2#i32 hnonnegative (by decide))
  intro threshold hthreshold
  have hpass : maximum ≥ threshold := by
    change threshold ≤ maximum
    rw [IScalar.le_equiv]
    change threshold.val = maximum.val / 2 at hthreshold
    omega
  apply WP.spec_mono (QuadrantFilterProof.filter_exact rows threshold)
  intro result hresult
  constructor
  · have hkeep : best ∈ result.val := by
      rw [hresult]
      exact List.mem_map.mpr ⟨(best, maximum), List.mem_filter.mpr ⟨hbest,
        by simp [QuadrantFilterProof.accepts, hpass]⟩, rfl⟩
    intro empty
    simp [empty] at hkeep
  · rw [hresult, List.map_map, ← hids]
    exact (List.filter_sublist (p := QuadrantFilterProof.accepts threshold) (l := rows.val)).map
      (fun row : I32 × I32 => row.1.val)

#print axioms candidates_nonempty

end QuadrantScoreProof
