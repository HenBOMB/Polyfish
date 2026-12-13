import BoardResourcesDense

open Aeneas Aeneas.Std Result
open polyfish.states.board_resources

namespace BoardResourcesDenseProof

private theorem position (key : I32) (bounds : 0 ≤ key.val) :
    lift (IScalar.hcast .Usize key) ⦃ i => i.val = key.val.toNat ⦄ := by
  have fits : key.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
  apply WP.spec_mono (IScalar.hcast_inBounds_spec .Usize key ⟨bounds, fits⟩)
  intro i hi
  change (i.val : Int) = key.val at hi
  omega

theorem slot_get_exact {T : Type u} (cells : Slice (Option T)) (key : I32)
    (nonnegative : 0 ≤ key.val) :
    slots.get cells key ⦃ value => value = cells.val[key.val.toNat]?.join ⦄ := by
  unfold slots.get
  apply WP.spec_bind (position key nonnegative)
  intro index hindex
  simp only [core.slice.Slice.get, core.slice.index.Usize.get,
    Slice.getElem?_Usize_eq, bind_ok, hindex]
  cases cells.val[key.val.toNat]? with
  | none => exact (WP.spec_ok _).mpr rfl
  | some entry => cases entry <;> exact (WP.spec_ok _).mpr rfl

theorem slot_put_exact {T : Type u} (cells : Slice (Option T)) (index : Usize) (entry : T)
    (inside : index.val < cells.length) :
    slots.put cells index entry ⦃ r =>
      r.1 = cells.val[index.val] ∧ r.2.val = cells.val.set index.val (some entry) ⦄ := by
  unfold slots.put
  apply WP.spec_bind (Slice.index_mut_usize_spec cells index inside)
  rintro ⟨previous, back⟩ ⟨hprevious, hback⟩
  apply (WP.spec_ok _).mpr
  exact ⟨hprevious, by rw [hback, Slice.set_val_eq]⟩

theorem dense_get_exact (cells : alloc.vec.Vec (Option (Option polyfish.states.ResourceState)))
    (order : alloc.vec.Vec U16) (key : I32) (nonnegative : 0 ≤ key.val) :
    BoardResources.get (.Dense cells order) key
      ⦃ value => value = cells.val[key.val.toNat]?.join ⦄ := by
  unfold BoardResources.get
  simpa only [alloc.vec.Vec.deref, Slice.from_val] using
    slot_get_exact (alloc.vec.Vec.deref cells) key nonnegative

private abbrev Entry := Option polyfish.states.ResourceState
private abbrev Cells := alloc.vec.Vec (Option Entry)

private theorem dense_limit :
    (Usize.wrapping_add (core.convert.num.FromUsizeU16.from core.num.U16.MAX) 1#usize).val = 65536 := by
  rw [Usize.wrapping_add_val_eq, core.convert.num.FromUsizeU16.from_val_eq]
  have h16 : core.num.U16.MAX.val = 65535 := by decide
  have h1 : (1#usize).val = 1 := by scalar_tac
  have hsize : 65536 < UScalar.size .Usize := by
    have : 65536 < Usize.max := by
      rcases Usize.bounds_eq with h | h <;> rw [h] <;> simp [U32.max_eq, U64.max_eq]
    rw [Usize.max, Usize.numBits] at this
    rw [UScalar.size]
    omega
  rw [h16, h1, Nat.mod_eq_of_lt (by simpa using hsize)]

private theorem fill_empty (count : Usize) :
    BoardResources.for_board_loop count (alloc.vec.Vec.with_capacity (Option Entry) count)
      ⦃ cells => cells.val = List.replicate count.val none ⦄ := by
  let inv (cells : Cells) : Prop :=
    cells.length ≤ count.val ∧ cells.val = List.replicate cells.length none
  unfold BoardResources.for_board_loop
  refine loop.spec_decr_nat (fun (cells : Cells) => count.val - cells.length) inv _ _ _ ?_ ?_
  · intro cells hinv
    obtain ⟨hlen, hcells⟩ : cells.length ≤ count.val ∧
        cells.val = List.replicate cells.length none := hinv
    unfold BoardResources.for_board_loop.body
    by_cases hmore : cells.length < count.val
    · have hguard : cells.len < count := by simpa [UScalar.lt_equiv, alloc.vec.Vec.len_val] using hmore
      simp only [hguard, ite_true]
      have hcapacity : cells.val.length < Usize.max := by
        have hcount : count.val ≤ Usize.max := by
          rw [Usize.max, Usize.numBits]
          have h := count.hmax
          omega
        exact Nat.lt_of_lt_of_le hmore hcount
      apply WP.spec_bind (alloc.vec.Vec.push_spec cells none hcapacity)
      intro next hnext
      apply (WP.spec_ok _).mpr
      have hlenNext : next.length = cells.length + 1 := by
        change next.val.length = cells.val.length + 1
        simp [hnext]
      exact ⟨⟨by omega, by rw [hnext, hlenNext, List.replicate_succ', ← hcells]⟩, by omega⟩
    · have hguard : ¬ cells.len < count := by simpa [UScalar.lt_equiv, alloc.vec.Vec.len_val] using hmore
      simp only [hguard, ite_false, WP.spec_ok]
      have eq : cells.length = count.val := by omega
      simpa only [eq] using hcells
  · simp [inv, alloc.vec.Vec.with_capacity, alloc.vec.Vec.new]

theorem dense_constructor (count : Usize) (bounded : count.val ≤ 65536) :
    BoardResources.for_board count ⦃ board =>
      ∃ cells order, board = .Dense cells order ∧ cells.length = count.val ∧
        cells.val = List.replicate count.val none ∧ order.val = [] ⦄ := by
  unfold BoardResources.for_board
  simp only [lift, bind_ok]
  have h : ¬ count > Usize.wrapping_add (core.convert.num.FromUsizeU16.from core.num.U16.MAX) 1#usize := by
    simp only [GT.gt, UScalar.lt_equiv, dense_limit]
    omega
  simp only [h, ite_false]
  apply WP.spec_bind (fill_empty count)
  intro cells hcells
  apply (WP.spec_ok _).mpr
  refine ⟨cells, alloc.vec.Vec.new U16, rfl, ?_, hcells, rfl⟩
  change cells.val.length = count.val
  simp [hcells]

theorem dense_insert_exact (cells : Cells) (order : alloc.vec.Vec U16)
    (key : I32) (entry : Entry) (nonnegative : 0 ≤ key.val)
    (inside : key.val.toNat < cells.length) (capacity : order.length < Usize.max) :
    BoardResources.insert (.Dense cells order) key entry ⦃ result =>
      result.1 = cells.val[key.val.toNat] ∧
      ∃ updated nextOrder, result.2 = .Dense updated nextOrder ∧
        updated.val = cells.val.set key.val.toNat (some entry) ∧
        nextOrder.val = if result.1.isNone then order.val ++ [IScalar.hcast .U16 key]
                        else order.val ⦄ := by
  unfold BoardResources.insert
  apply WP.spec_bind (position key nonnegative)
  intro index hindex
  have hinside : index.val < cells.length := by rw [hindex]; exact inside
  have hguard : index < cells.len := by simpa [UScalar.lt_equiv, alloc.vec.Vec.len_val] using hinside
  simp only [hguard, ite_true, alloc.vec.Vec.deref_mut, lift, bind_ok]
  apply WP.spec_bind (slot_put_exact cells.slice index entry hinside)
  rintro ⟨previous, updated⟩ ⟨hprevious, hupdated⟩
  change previous = cells.val[index.val] at hprevious
  change updated.val = cells.val.set index.val (some entry) at hupdated
  have heq : previous = cells.val[key.val.toNat] := by simpa only [hindex] using hprevious
  have hset : updated.val = cells.val.set key.val.toNat (some entry) := by simpa only [hindex] using hupdated
  cases previous with
  | none =>
    simp only [core.option.Option.is_none, Option.isNone]
    apply WP.spec_bind (alloc.vec.Vec.push_spec order (IScalar.hcast .U16 key) capacity)
    intro nextOrder hnextOrder
    exact (WP.spec_ok _).mpr ⟨heq, ⟨⟨updated⟩, nextOrder, rfl, hset, hnextOrder⟩⟩
  | some old =>
    simp only [core.option.Option.is_none, Option.isNone]
    exact (WP.spec_ok _).mpr ⟨heq, ⟨⟨updated⟩, order, rfl, hset, rfl⟩⟩

theorem dense_read_after_insert (cells : Cells) (order : alloc.vec.Vec U16)
    (key : I32) (entry : Entry) (nonnegative : 0 ≤ key.val)
    (inside : key.val.toNat < cells.length) (capacity : order.length < Usize.max) :
    (do
      let (_, updated) ← BoardResources.insert (.Dense cells order) key entry
      BoardResources.get updated key) ⦃ value => value = some entry ⦄ := by
  apply WP.spec_bind (dense_insert_exact cells order key entry nonnegative inside capacity)
  rintro ⟨_, board⟩ ⟨_, updated, nextOrder, hboard, hset, _⟩
  change board = .Dense updated nextOrder at hboard
  rw [hboard]
  apply WP.spec_mono (dense_get_exact updated nextOrder key nonnegative)
  intro value hvalue
  rw [hvalue, hset, List.getElem?_set]
  change key.val.toNat < cells.val.length at inside
  simp [inside]

theorem first_resource_write (count : Usize) (bounded : count.val ≤ 65536)
    (key : I32) (entry : Entry) (nonnegative : 0 ≤ key.val) (inside : key.val.toNat < count.val) :
    (do
      let board ← BoardResources.for_board count
      let (before, updated) ← BoardResources.insert board key entry
      let after ← BoardResources.get updated key
      ok (before, after)) ⦃ result => result = (none, some entry) ⦄ := by
  apply WP.spec_bind (dense_constructor count bounded)
  rintro board ⟨cells, order, hboard, hlen, hempty, horder⟩
  rw [hboard]
  have hinside : key.val.toNat < cells.length := hlen ▸ inside
  have hcapacity : order.length < Usize.max := by
    change order.val.length < Usize.max
    rw [horder]
    rcases Usize.bounds_eq with h | h <;> rw [h] <;> simp [U32.max_eq, U64.max_eq]
  apply WP.spec_bind (dense_insert_exact cells order key entry nonnegative hinside hcapacity)
  rintro ⟨before, resultBoard⟩ ⟨hbefore, updated, nextOrder, hresult, hset, _⟩
  have hwasEmpty : before = none := by
    change before = cells.val[key.val.toNat] at hbefore
    exact hbefore.trans (by simp [hempty])
  change resultBoard = .Dense updated nextOrder at hresult
  rw [hresult]
  apply WP.spec_bind (dense_get_exact updated nextOrder key nonnegative)
  intro after hafter
  have hwritten : after = some entry := by
    rw [hafter, hset, List.getElem?_set]
    change key.val.toNat < cells.val.length at hinside
    simp [hinside]
  exact (WP.spec_ok _).mpr (by rw [hwasEmpty, hwritten])

#print axioms first_resource_write
#print axioms dense_constructor
#print axioms dense_insert_exact
#print axioms dense_read_after_insert

#print axioms dense_get_exact
#print axioms slot_get_exact
#print axioms slot_put_exact

end BoardResourcesDenseProof
