import InitialBoard

open Aeneas Aeneas.Std Result ControlFlow
open polyfish.types polyfish.mapgen

namespace InitialBoardProof

def width : MapSize → I32
  | .Tiny => 11#i32
  | .Small => 14#i32
  | .Normal => 16#i32
  | .Large => 18#i32
  | .Huge => 20#i32
  | .Massive => 30#i32

def rowMajor (n : Nat) : List Int := (List.range n).map Int.ofNat

def blank (tile : GenTile) : Prop :=
  tile.terrain_type = .Ocean ∧ tile.above = none ∧ tile.tribe_affinity = none ∧
    tile.orig_tribe_affinity = none

def tiles (count : I32) (map : alloc.vec.Vec GenTile) : Prop :=
  map.val.map (fun t => t.idx.val) = rowMajor count.val.toNat ∧
    ∀ t ∈ map.val, blank t

private theorem width_exact (size : MapSize) : size.get_size = ok (width size) := by
  cases size <;> rfl

private theorem width_bounds (size : MapSize) :
    0 < (width size).val ∧ (width size).val ≤ 30 := by
  cases size <;> decide

private theorem product_exact (size : MapSize) :
    let w := width size
    (I32.wrapping_mul w w).val = w.val * w.val := by
  cases size <;> decide

private theorem toUsize_exact (count : I32) (bounded : 0 ≤ count.val ∧ count.val ≤ 900) :
    (IScalar.hcast .Usize count).val = count.val.toNat := by
  have fits : count.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
  have h : ((IScalar.hcast .Usize count).val : Int) = count.val := by
    simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize count ⟨bounded.1, fits⟩
  omega

private theorem build_tiles (count : I32) (reserved : Usize)
    (bounded : 0 ≤ count.val ∧ count.val ≤ 900) :
    board_init.initial_board_loop count (alloc.vec.Vec.with_capacity GenTile reserved) 0#i32
      ⦃ map => tiles count map ⦄ := by
  let stateInv (state : alloc.vec.Vec GenTile × I32) :=
    let (map, index) := state
    0 ≤ index.val ∧ index.val ≤ count.val ∧ tiles index map
  unfold board_init.initial_board_loop
  refine loop.spec_decr_nat (fun (state : alloc.vec.Vec GenTile × I32) => (count.val - state.2.val).toNat)
    stateInv _ _ _ ?_ ?_
  · rintro ⟨map, index⟩ ⟨hlo, hhi, hmap, hblank⟩
    unfold board_init.initial_board_loop.body
    by_cases hlt : index.val < count.val
    · have hcondition : index < count := by simpa [IScalar.lt_equiv] using hlt
      simp only [hcondition, ite_true, GenTile.new, bind_ok]
      have hlen : map.length = index.val.toNat := by
        have h := congrArg List.length hmap
        simpa [rowMajor] using h
      have capacity : map.length < Usize.max := by
        have hmax : (901 : Nat) ≤ Usize.max := by scalar_tac
        omega
      let tile : GenTile := ⟨index, .Ocean, none, none, none⟩
      change (do
        let map' ← alloc.vec.Vec.push map tile
        let index' ← lift (I32.wrapping_add index 1#i32)
        ok (cont (β := alloc.vec.Vec GenTile) (map', index'))) ⦃ _ ⦄
      apply WP.spec_bind (alloc.vec.Vec.push_spec map tile capacity)
      intro map' hpush
      let next := I32.wrapping_add index 1#i32
      have hnext : next.val = index.val + 1 := by
        unfold next
        rw [I32.wrapping_add_val_eq]
        change (index.val + 1).bmod 4294967296 = index.val + 1
        apply Int.bmod_eq_of_le <;> omega
      have hs : next.val.toNat = index.val.toNat + 1 := by omega
      simp only [lift, bind_ok, WP.spec_ok]
      change stateInv (map', next) ∧ (count.val - next.val).toNat < (count.val - index.val).toNat
      refine ⟨⟨by omega, by omega, ?_, ?_⟩, by omega⟩
      · rw [hpush, List.map_append, hmap, hs]
        simp [rowMajor, List.range_succ, tile, hlo]
      · intro t hmem
        rw [hpush, List.mem_append, List.mem_singleton] at hmem
        obtain hbefore | rfl := hmem
        · exact hblank t hbefore
        · simp [tile, blank]
    · have hcondition : ¬ index < count := by simpa [IScalar.lt_equiv] using hlt
      have hfinish : index.val = count.val := by omega
      simpa only [hcondition, ite_false, WP.spec_ok, tiles, hfinish] using And.intro hmap hblank
  · simp [stateInv, tiles, rowMajor, alloc.vec.Vec.with_capacity, alloc.vec.Vec.new, bounded.1]

theorem initial_board_exact (size : MapSize) :
    board_init.initial_board size ⦃ r =>
      let (w, count, map, land) := r
      w = width size ∧ 0 < w.val ∧ w.val ≤ 30 ∧ count.val = w.val * w.val ∧
        map.length = count.val.toNat ∧ tiles count map ∧
        land.val = List.replicate count.val.toNat false ∧ land.length = count.val.toNat ⦄ := by
  unfold board_init.initial_board
  rw [width_exact]
  simp only [lift, bind_ok]
  let w := width size
  let count := I32.wrapping_mul w w
  have hsize := width_bounds size
  have hcount : count.val = w.val * w.val := product_exact size
  have bounded : 0 ≤ count.val ∧ count.val ≤ 900 := by
    have hw : 0 < w.val ∧ w.val ≤ 30 := hsize
    rw [hcount]
    have nonnegative : 0 ≤ w.val := by omega
    exact ⟨mul_nonneg nonnegative nonnegative, by
      nlinarith [mul_nonneg nonnegative (by omega : 0 ≤ 30 - w.val)]⟩
  apply WP.spec_bind (build_tiles count (IScalar.hcast .Usize count) bounded)
  intro map ht
  have hlength : map.length = count.val.toNat := by
    have h := congrArg List.length ht.1
    simpa [rowMajor] using h
  apply WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl)
  intro land hland
  change land.val = List.replicate (IScalar.hcast .Usize count).val false ∧
    land.length = (IScalar.hcast .Usize count).val at hland
  have hcast := toUsize_exact count bounded
  rw [hcast] at hland
  exact (WP.spec_ok _).mpr ⟨rfl, hsize.1, hsize.2, hcount, hlength, ht, hland⟩

theorem empty_settlements_exact (count : I32) (bounded : 0 ≤ count.val ∧ count.val ≤ 900) :
    board_init.empty_settlements count ⦃ result =>
      result.val = List.replicate count.val.toNat 0#i32 ∧ result.length = count.val.toNat ⦄ := by
  unfold board_init.empty_settlements
  simp only [lift, bind_ok]
  have hcast := toUsize_exact count bounded
  simpa only [hcast] using alloc.vec.from_elem_global_spec core.clone.CloneI32 (0#i32)
    (IScalar.hcast .Usize count) rfl

#print axioms initial_board_exact
#print axioms empty_settlements_exact

end InitialBoardProof
