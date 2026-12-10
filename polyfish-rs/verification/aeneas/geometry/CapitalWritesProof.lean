import CapitalWrites

open Aeneas Aeneas.Std Result ControlFlow
open polyfish.mapgen polyfish.types

namespace CapitalWritesProof

abbrev Position (index : I32) : Nat := index.val.toNat

def writeFlag (capitals : List I32) (initial : List α) (value : α) : List α :=
  capitals.foldl (fun board index => board.set (Position index) value) initial

theorem flag_at (capitals : List I32) (initial : List α) (value : α) (cell : Nat) :
    (writeFlag capitals initial value)[cell]? =
      if cell ∈ capitals.map Position then initial[cell]?.map (fun _ => value) else initial[cell]? := by
  induction capitals generalizing initial with
  | nil => simp [writeFlag]
  | cons head rest ih =>
    change (writeFlag rest (initial.set (Position head) value) value)[cell]? = _
    rw [ih, List.getElem?_set']
    by_cases hhead : Position head = cell
    · by_cases hrest : cell ∈ rest.map Position <;>
        cases initial[cell]? <;> simp [hhead, hrest]
    · have hrev : cell ≠ Position head := Ne.symm hhead
      simp [hhead, hrev]

def capitalTile (tribe : TribeType) (tile : GenTile) : GenTile :=
  { tile with
      terrain_type := .Field
      above := some "capital"
      tribe_affinity := some tribe
      orig_tribe_affinity := some tribe }

def writeTiles (assignments : List (I32 × TribeType)) (initial : List GenTile) : List GenTile :=
  assignments.foldl (fun board (index, tribe) => board.modify (Position index) (capitalTile tribe)) initial

private theorem modify_at (xs : List GenTile) (cell : Nat) (hin : cell < xs.length) (tribe : TribeType) :
    xs.modify cell (capitalTile tribe) = xs.set cell (capitalTile tribe xs[cell]) := by
  apply List.ext_getElem?
  intro i
  rw [List.getElem?_modify, List.getElem?_set]
  by_cases heq : cell = i
  · subst i
    simp [hin]
  · simp [heq]

private theorem position (board : Slice α) (index : I32)
    (hnonnegative : 0 ≤ index.val) (hin : Position index < board.length) :
    lift (IScalar.hcast .Usize index) ⦃ i => i.val = Position index ⦄ := by
  have limit : board.length ≤ UScalar.max .Usize := by
    rw [UScalar.max_USize_eq]
    exact board.property
  have fits : index.val ≤ (UScalar.max .Usize : Int) := by
    change index.val.toNat < board.length at hin
    omega
  apply WP.spec_mono (IScalar.hcast_inBounds_spec .Usize index ⟨hnonnegative, fits⟩)
  intro i hi
  change i.val = index.val.toNat
  omega

private theorem increment (list : Slice α) (i : Usize) (hin : i.val < list.length) :
    (Usize.wrapping_add i 1#usize).val = i.val + 1 := by
  have limit : list.length ≤ Usize.max := list.length_ineq
  have hmax : Usize.max = UScalar.size .Usize - 1 := by rw [Usize.max, Usize.numBits, UScalar.size]
  have hpositive : 0 < UScalar.size .Usize := by
    rw [UScalar.size]
    exact Nat.pow_pos (by decide : 0 < 2)
  rw [Usize.wrapping_add_val_eq]
  change (i.val + 1) % UScalar.size .Usize = i.val + 1
  exact Nat.mod_eq_of_lt (by omega)

theorem mark_capitals_exact (capitals : Slice I32) (settlements : Slice I32)
    (valid : ∀ index ∈ capitals.val, 0 ≤ index.val ∧ Position index < settlements.length) :
    capital_writes.mark_capitals capitals settlements ⦃ result =>
      result.length = settlements.length ∧
      result.val = writeFlag capitals.val settlements.val 2#i32 ⦄ := by
  let stateInv (state : Slice I32 × Usize) :=
    let (current, i) := state
    i.val ≤ capitals.length ∧ current.length = settlements.length ∧
      current.val = writeFlag (capitals.val.take i.val) settlements.val 2#i32
  unfold capital_writes.mark_capitals capital_writes.mark_capitals_loop
  refine loop.spec_decr_nat (fun (state : Slice I32 × Usize) => capitals.length - state.2.val)
    stateInv _ _ _ ?_ ?_
  · rintro ⟨current, i⟩ ⟨hpos, hlength, hvalues⟩
    unfold capital_writes.mark_capitals_loop.body
    by_cases hin : i.val < capitals.length
    · have hcondition : i < capitals.len := by
        simpa [UScalar.lt_equiv, Slice.len_val] using hin
      simp only [hcondition, ite_true]
      apply WP.spec_bind (Slice.index_usize_spec capitals i hin)
      intro index hindex
      have hmember : index ∈ capitals.val := hindex ▸ List.getElem_mem _
      obtain ⟨h0, h1⟩ := valid index hmember
      rw [← hlength] at h1
      apply WP.spec_bind (position current index h0 h1)
      intro cell hcell
      change (do
        let updated ← Slice.update current cell 2#i32
        let next ← lift (Usize.wrapping_add i 1#usize)
        ok (cont (β := Slice I32) (updated, next))) ⦃ _ ⦄
      apply WP.spec_bind (Slice.update_spec current cell 2#i32 (hcell ▸ h1))
      intro updated hwrite
      have hnext := increment capitals i hin
      simp only [lift, bind_ok, WP.spec_ok]
      refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
      · simpa only [hwrite, Slice.set_length] using hlength
      · rw [hwrite, Slice.set_val_eq, hcell, hvalues, hnext, List.take_succ_eq_append_getElem hin, ← hindex]
        simp [writeFlag, List.foldl_append]
    · have hcondition : ¬ i < capitals.len := by
        simpa [UScalar.lt_equiv, Slice.len_val] using hin
      have hend : i.val = capitals.length := by omega
      simpa only [hcondition, ite_false, WP.spec_ok, hend, List.take_length] using And.intro hlength hvalues
  · simp [stateInv, writeFlag]

theorem markers_from_empty (capitals : Slice I32) (settlements : Slice I32)
    (valid : ∀ index ∈ capitals.val, 0 ≤ index.val ∧ Position index < settlements.length)
    (empty : settlements.val = List.replicate settlements.length 0#i32) :
    capital_writes.mark_capitals capitals settlements ⦃ r =>
      r.length = settlements.length ∧ ∀ cell < settlements.length,
      r.val[cell]? = some (if cell ∈ capitals.val.map Position then 2#i32 else 0#i32) ⦄ := by
  apply WP.spec_mono (mark_capitals_exact capitals settlements valid)
  rintro r ⟨hlength, hwrite⟩
  refine ⟨hlength, ?_⟩
  intro cell hcell
  rw [hwrite, flag_at, empty, List.getElem?_replicate]
  by_cases selected : cell ∈ capitals.val.map Position <;> simp [hcell, selected]

theorem stamp_capitals_exact {Tag : Type} (tagInst : core.ops.function.Fn Tag Unit String)
    (capitals : Slice I32) (tribes : Slice TribeType) (map : Slice GenTile) (land : Slice Bool)
    (tagState : Tag) (htribes : capitals.length ≤ tribes.length)
    (valid : ∀ index ∈ capitals.val, 0 ≤ index.val ∧ Position index < map.length ∧ Position index < land.length)
    (htag : tagInst.call tagState () = .ok "capital") :
    capital_writes.stamp_capitals tagInst capitals tribes map land tagState ⦃ r =>
      r.1.length = map.length ∧ r.2.length = land.length ∧
      r.1.val = writeTiles (capitals.val.zip tribes.val) map.val ∧
      r.2.val = writeFlag capitals.val land.val true ⦄ := by
  let assignments := capitals.val.zip tribes.val
  have hzip : assignments.length = capitals.length := by simp [assignments, List.length_zip, Nat.min_eq_left htribes]
  let stateInv (state : Slice GenTile × Slice Bool × Usize) :=
    let (currentMap, currentLand, i) := state
    i.val ≤ capitals.length ∧ currentMap.length = map.length ∧ currentLand.length = land.length ∧
      currentMap.val = writeTiles (assignments.take i.val) map.val ∧
      currentLand.val = writeFlag (capitals.val.take i.val) land.val true
  unfold capital_writes.stamp_capitals capital_writes.stamp_capitals_loop
  refine loop.spec_decr_nat (fun (state : Slice GenTile × Slice Bool × Usize) => capitals.length - state.2.2.val)
    stateInv _ _ _ ?_ ?_
  · rintro ⟨currentMap, currentLand, i⟩ ⟨hpos, hmaplen, hlandlen, hmap, hland⟩
    unfold capital_writes.stamp_capitals_loop.body
    by_cases hin : i.val < capitals.length
    · have hcondition : i < capitals.len := by
        simpa [UScalar.lt_equiv, Slice.len_val] using hin
      simp only [hcondition, ite_true]
      apply WP.spec_bind (Slice.index_usize_spec capitals i hin)
      intro index hindex
      have hmember : index ∈ capitals.val := hindex ▸ List.getElem_mem _
      obtain ⟨h0, hm, hl⟩ := valid index hmember
      rw [← hmaplen] at hm
      rw [← hlandlen] at hl
      apply WP.spec_bind (position currentMap index h0 hm)
      intro cell hcell
      apply WP.spec_bind (Slice.index_usize_spec tribes i (lt_of_lt_of_le hin htribes))
      intro tribe htribe
      simp only [htag, bind_ok]
      apply WP.spec_bind (Slice.index_mut_usize_spec currentMap cell (hcell ▸ hm))
      rintro ⟨tile, back⟩ ⟨htile, hback⟩
      apply WP.spec_bind (Slice.update_spec currentLand cell true (hcell ▸ hl))
      intro nextLand hnextLand
      have hnext := increment capitals i hin
      have hdefined : i.val < assignments.length := by omega
      have hpair : assignments[i.val] = (index, tribe) := by
        simp [assignments, List.getElem_zip, hindex, htribe]
      simp only [lift, bind_ok, WP.spec_ok]
      change stateInv (back (capitalTile tribe tile), nextLand, Usize.wrapping_add i 1#usize) ∧ _
      refine ⟨⟨by omega, ?_, ?_, ?_, ?_⟩, by omega⟩
      · simpa only [hback, Slice.set_length] using hmaplen
      · simpa only [hnextLand, Slice.set_length] using hlandlen
      · rw [hback, Slice.set_val_eq]
        have htile' : tile = currentMap.val[Position index] := by simpa only [hcell] using htile
        rw [htile', hcell, ← modify_at currentMap.val (Position index) hm tribe]
        rw [hmap, hnext, List.take_succ_eq_append_getElem hdefined, hpair]
        simp [writeTiles, List.foldl_append]
      · rw [hnextLand, Slice.set_val_eq, hcell, hland, hnext, List.take_succ_eq_append_getElem hin, ← hindex]
        simp [writeFlag, List.foldl_append]
    · have hcondition : ¬ i < capitals.len := by
        simpa [UScalar.lt_equiv, Slice.len_val] using hin
      have hend : i.val = capitals.length := by omega
      have hassigned : i.val = assignments.length := by omega
      have hdoneMap : assignments.take i.val = assignments := by rw [hassigned, List.take_length]
      rw [hdoneMap] at hmap
      rw [hend, List.take_length] at hland
      simpa only [hcondition, ite_false, WP.spec_ok, assignments] using
        And.intro hmaplen (And.intro hlandlen (And.intro hmap hland))
  · simp [stateInv, writeTiles, writeFlag]

#print axioms flag_at
#print axioms mark_capitals_exact
#print axioms markers_from_empty
#print axioms stamp_capitals_exact

end CapitalWritesProof
