import StartingResourceOrder

open Aeneas Aeneas.Std Result
open polyfish.mapgen VillageArithmetic

namespace StartingResources

private abbrev Position (index : I32) : Nat := index.val.toNat

def protectedFrame (initial current : Slice GenTile) (targets : List I32) : Prop :=
  current.length = initial.length ∧
  ∀ pos, (pos ∉ targets.map Position ∨
    ∃ tile, initial.val[pos]? = some tile ∧ tile.above.isSome) →
    current.val[pos]? = initial.val[pos]?

private theorem protected_update (initial current : Slice GenTile) (targets : List I32)
    (index : I32) (position : Usize) (tile : GenTile)
    (hframe : protectedFrame initial current targets) (hindex : index ∈ targets)
    (hposition : position.val = Position index)
    (hempty : ∀ old, initial.val[Position index]? = some old → old.above = none) :
    protectedFrame initial (current.set position tile) targets := by
  refine ⟨by simpa using hframe.1, ?_⟩
  intro pos hprotected
  have hne : position.val ≠ pos := by
    intro heq
    subst pos
    rw [hposition] at hprotected
    obtain houtside | ⟨old, hold, htag⟩ := hprotected
    · exact houtside (List.mem_map_of_mem hindex)
    · simp [hempty old hold] at htag
  rw [Slice.set_val_eq, List.getElem?_set_ne hne]
  exact hframe.2 _ hprotected

private def writeTile (terrain : polyfish.types.TerrainType) (tag : String) (tile : GenTile) : GenTile :=
  { tile with terrain_type := terrain, above := some tag }

def keysPreserved (initial current : Slice GenTile) : Prop :=
  ∀ (pos : Nat), current.val[pos]?.map (fun (tile : GenTile) => tile.idx.val) =
    initial.val[pos]?.map (fun (tile : GenTile) => tile.idx.val)

private theorem keys_update (initial current : Slice GenTile) (position : Usize)
    (terrain : polyfish.types.TerrainType) (tag : String) (tile : GenTile)
    (haddress : position.val < current.length) (htile : tile = current.val[position.val])
    (keys : keysPreserved initial current) :
    keysPreserved initial (current.set position (writeTile terrain tag tile)) := by
  intro pos
  rw [Slice.set_val_eq]
  by_cases address : pos = position.val
  · subst pos
    rw [List.getElem?_set_self haddress, ← keys position.val, List.getElem?_eq_getElem haddress, ← htile]
    rfl
  · rw [List.getElem?_set_ne (Ne.symm address)]
    exact keys pos

theorem place_preserves_keys_and_tagged {Draw Tag : Type}
    (drawInst : core.ops.function.FnMut Draw Usize Usize)
    (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (candidates : Slice I32) (needed : I32)
    (terrain : polyfish.types.TerrainType) (draw : Draw) (tagState : Tag) (valid : Draw → Prop)
    (hsize : candidates.length ≤ 900) (hvalid : valid draw)
    (hDraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call_mut state len ⦃ r => r.1.val < len.val ∧ valid r.2 ⦄)
    (hTag : makeTag.call tagState () ⦃ _ => True ⦄)
    (hCandidates : ∀ index ∈ candidates.val, 0 ≤ index.val ∧ Position index < map.length ∧
      ∀ tile, map.val[Position index]? = some tile → tile.above = none) :
    starting_resources.place_drylands drawInst makeTag map candidates needed terrain draw tagState ⦃ result =>
      protectedFrame map result.1 candidates.val ∧ keysPreserved map result.1 ∧ valid result.2.2 ⦄ := by
  let inv (state : Slice GenTile × Slice I32 × Draw × Usize × I32) : Prop :=
    let (current, active, rng, remaining, placed) := state
    protectedFrame map current candidates.val ∧ keysPreserved map current ∧ valid rng ∧
      active.length = candidates.length ∧ remaining.val ≤ active.length ∧
      0 ≤ placed.val ∧ (∀ index ∈ active.val.take remaining.val, index ∈ candidates.val)
  unfold starting_resources.place_drylands starting_resources.place_drylands_loop
  refine loop.spec_decr_nat
    (fun (state : Slice GenTile × Slice I32 × Draw × Usize × I32) => state.2.2.2.1.val)
    inv _ _ _ ?_ ?_
  · rintro ⟨current, active, state, remaining, placed⟩ ⟨hframe, keys, hv, hlen, hremaining, hplaced, hactive⟩
    change protectedFrame map current candidates.val at hframe
    change keysPreserved map current at keys
    change valid state at hv
    change active.length = candidates.length at hlen
    change remaining.val ≤ active.length at hremaining
    change 0 ≤ placed.val at hplaced
    change ∀ index ∈ active.val.take remaining.val, index ∈ candidates.val at hactive
    unfold starting_resources.place_drylands_loop.body
    by_cases hmore : placed < needed
    · simp only [hmore, ite_true]
      by_cases hnonempty : remaining ≠ 0#usize
      · have hb : (remaining != 0#usize) = true := by simpa using hnonempty
        simp only [hb, ite_true]
        have hpositive : 0 < remaining.val := by scalar_tac
        have hrange : remaining.val ≤ 900 := by omega
        apply WP.spec_bind (hDraw state remaining hv hpositive hrange)
        rintro ⟨pick, nextDraw⟩ ⟨hpick, hnextDraw⟩
        change pick.val < remaining.val at hpick
        apply WP.spec_bind (remove_preserves_order active pick remaining hpick hremaining)
        rintro ⟨index, shifted⟩ ⟨hindex, hshiftedLength, hshifted⟩
        change shifted.length = active.length at hshiftedLength
        have hpickBound : pick.val < active.val.length := lt_of_lt_of_le hpick hremaining
        change index = active.val[pick.val] at hindex
        have hmem : index ∈ candidates.val := by
          apply hactive
          apply List.mem_iff_getElem?.mpr
          exact ⟨pick.val, by rw [List.getElem?_take_of_lt hpick, List.getElem?_eq_getElem hpickBound, hindex]⟩
        obtain ⟨hpos, hupp, hempty⟩ := hCandidates index hmem
        first
        | refine WP.spec_bind (usize_sub_wp false (x := remaining) (y := 1#usize) (by scalar_tac)) ?_
        | refine WP.spec_bind (usize_sub_wp true (x := remaining) (y := 1#usize) (by scalar_tac)) ?_
        intro nextRemaining hnextRemaining
        have hremain : nextRemaining.val = remaining.val - 1 := by scalar_tac
        have hnextBound : nextRemaining.val ≤ shifted.length := by omega
        have hcast : index.val ≤ (UScalar.max .Usize : Int) := by
          have hcap : map.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
          change index.val.toNat < map.length at hupp
          omega
        let advance (wrap : Bool) := do
          let position ← lift (IScalar.hcast .Usize index)
          let (tile, back) ← current.index_mut_usize position
          let tag ← makeTag.call tagState ()
          let nextPlaced ← addBy wrap placed 1#i32
          ok (ControlFlow.cont (β := Slice GenTile × Slice I32 × Draw)
            (back (writeTile terrain tag tile), shifted, nextDraw, nextRemaining, nextPlaced))
        first
        | change advance false ⦃ _ ⦄
        | change advance true ⦃ _ ⦄
        apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize index ⟨hpos, hcast⟩)
        intro position hposition
        have hpositionVal : position.val = Position index := by unfold Position; scalar_tac
        have haddress : position.val < current.length := by
          have hfLength := hframe.1
          omega
        apply WP.spec_bind (Slice.index_mut_usize_spec current position haddress)
        rintro ⟨tile, back⟩ ⟨htile, hback⟩
        apply WP.spec_bind hTag
        intro tag _
        have hplacedLt : placed.val < needed.val := by simpa [IScalar.lt_equiv] using hmore
        first
        | refine WP.spec_bind (add_wp false (x := placed) (y := 1#i32) (by scalar_tac) (by scalar_tac)) ?_
        | refine WP.spec_bind (add_wp true (x := placed) (y := 1#i32) (by scalar_tac) (by scalar_tac)) ?_
        intro nextPlaced hnextPlaced
        have hplacedVal : nextPlaced.val = placed.val + 1 := by scalar_tac
        apply (WP.spec_ok _).mpr
        refine ⟨⟨?_, ?_, hnextDraw, hshiftedLength.trans hlen, hnextBound, by omega, ?_⟩, ?_⟩
        · rw [hback]
          exact protected_update map current candidates.val index position _ hframe hmem hpositionVal hempty
        · rw [hback]
          exact keys_update map current position terrain tag tile haddress htile keys
        · intro selected hselected
          apply hactive
          apply List.mem_of_mem_eraseIdx (i := pick.val)
          change selected ∈ shifted.val.take nextRemaining.val at hselected
          rwa [hremain, hshifted] at hselected
        · change nextRemaining.val < remaining.val
          omega
      · have hb : ¬ (remaining != 0#usize) = true := by simpa using hnonempty
        simp [hb, WP.spec_ok, hframe, keys, hv]
    · simp [hmore, WP.spec_ok, hframe, keys, hv]
  · refine ⟨⟨rfl, fun _ _ => rfl⟩, fun _ => rfl, hvalid, rfl, le_rfl, by decide, ?_⟩
    intro index hindex
    exact List.mem_of_mem_take hindex

theorem place_preserves_tagged {Draw Tag : Type}
    (drawInst : core.ops.function.FnMut Draw Usize Usize)
    (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (candidates : Slice I32) (needed : I32)
    (terrain : polyfish.types.TerrainType) (draw : Draw) (tagState : Tag) (valid : Draw → Prop)
    (hsize : candidates.length ≤ 900) (hvalid : valid draw)
    (hDraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call_mut state len ⦃ r => r.1.val < len.val ∧ valid r.2 ⦄)
    (hTag : makeTag.call tagState () ⦃ _ => True ⦄)
    (hCandidates : ∀ index ∈ candidates.val, 0 ≤ index.val ∧ Position index < map.length ∧
      ∀ tile, map.val[Position index]? = some tile → tile.above = none) :
    starting_resources.place_drylands drawInst makeTag map candidates needed terrain draw tagState ⦃ result =>
      protectedFrame map result.1 candidates.val ∧ valid result.2.2 ⦄ := by
  apply WP.spec_mono (place_preserves_keys_and_tagged drawInst makeTag map candidates needed
    terrain draw tagState valid hsize hvalid hDraw hTag hCandidates)
  rintro _ ⟨frame, _, validDone⟩
  exact ⟨frame, validDone⟩

#print axioms place_preserves_keys_and_tagged
#print axioms place_preserves_tagged

end StartingResources
