import StartingResourceProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen VillageArithmetic

namespace StartingResources

private abbrev Position (index : I32) : Nat := index.val.toNat

private theorem allows_terrain_total (terrain target : types.TerrainType) :
    starting_resources.allows_terrain terrain target ⦃ _ => True ⦄ := by
  unfold starting_resources.allows_terrain types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq
  simp only [bind_ok]
  split <;> cases terrain <;> simp [WP.spec_ok]

private theorem allows_candidate_sound (tile : GenTile) (index capital : I32)
    (terrain : types.TerrainType) :
    starting_resources.allows_candidate tile index capital terrain ⦃ accepted =>
      accepted = true → index ≠ capital ∧ tile.above = none ⦄ := by
  unfold starting_resources.allows_candidate
  by_cases heq : index = capital
  · simp [heq, WP.spec_ok]
  · have hb : (index != capital) = true := by simpa using heq
    simp only [hb, ite_true]
    cases tile.above with
    | none =>
      simp only [core.option.Option.is_none]
      apply WP.spec_mono (allows_terrain_total tile.terrain_type terrain)
      exact fun _ _ _ => ⟨heq, trivial⟩
    | some tag => simp [core.option.Option.is_none, WP.spec_ok]

private def Accepted (map : Slice GenTile) (square : Slice I32) (capital index : I32) : Prop :=
  index ∈ square.val ∧ index ≠ capital ∧
    ∀ tile, map.val[Position index]? = some tile → tile.above = none

theorem collect_preserves_membership (map : Slice GenTile) (square : Slice I32)
    (capital : I32) (terrain : types.TerrainType) (hsize : square.length ≤ 900)
    (hindices : ∀ index ∈ square.val, 0 ≤ index.val ∧ Position index < map.length) :
    starting_resources.collect_drylands map square capital terrain ⦃ candidates =>
      candidates.length ≤ square.length ∧ ∀ index ∈ candidates.val, Accepted map square capital index ⦄ := by
  let inv (state : alloc.vec.Vec I32 × Usize) : Prop :=
    let (candidates, slot) := state
    candidates.length ≤ slot.val ∧ slot.val ≤ square.length ∧
      ∀ index ∈ candidates.val, Accepted map square capital index
  unfold starting_resources.collect_drylands starting_resources.collect_drylands_loop
  refine loop.spec_decr_nat (fun (state : alloc.vec.Vec I32 × Usize) => square.length - state.2.val)
    inv _ _ _ ?_ ?_
  · rintro ⟨candidates, slot⟩ ⟨hcount, hslot, hcandidates⟩
    unfold starting_resources.collect_drylands_loop.body
    by_cases hmore : slot.val < square.length
    · have hcondition : slot < Slice.len square := by simpa [UScalar.lt_equiv] using hmore
      simp only [hcondition, ite_true]
      apply WP.spec_bind (Slice.index_usize_spec square slot hmore)
      intro index hindex
      have hindexMem : index ∈ square.val := by rw [hindex]; exact List.getElem_mem _
      obtain ⟨hlo, hhi⟩ := hindices index hindexMem
      have hmax : index.val ≤ (UScalar.max .Usize : Int) := by
        have hcap : map.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
        change index.val.toNat < map.length at hhi
        omega
      apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize index ⟨hlo, hmax⟩)
      intro position hposition
      have hval : position.val = Position index := by unfold Position; scalar_tac
      have haddress : position.val < map.length := by simpa only [hval] using hhi
      apply WP.spec_bind (Slice.index_usize_spec map position haddress)
      intro tile htile
      apply WP.spec_bind (allows_candidate_sound tile index capital terrain)
      intro accepted haccepted
      have hpush : (if accepted then alloc.vec.Vec.push candidates index else .ok candidates) ⦃ updated =>
          updated.length ≤ slot.val + 1 ∧ ∀ site ∈ updated.val, Accepted map square capital site ⦄ := by
        cases accepted with
        | false => simp only [Bool.false_eq_true, ite_false, WP.spec_ok]; exact ⟨by omega, hcandidates⟩
        | true =>
          have hcapacity : candidates.length < Usize.max := by
            have hmaxSize : (901 : Nat) ≤ Usize.max := by scalar_tac
            omega
          simp only [ite_true]
          apply WP.spec_mono (alloc.vec.Vec.push_spec candidates index hcapacity)
          intro updated hupdated
          have hlength : updated.length = candidates.length + 1 := by
            change updated.val.length = candidates.val.length + 1
            simp [hupdated]
          refine ⟨by omega, ?_⟩
          intro site hsite
          simp only [hupdated, List.mem_append, List.mem_singleton] at hsite
          obtain hsite | rfl := hsite
          · exact hcandidates _ hsite
          · obtain ⟨hne, hempty⟩ := haccepted rfl
            refine ⟨hindexMem, hne, ?_⟩
            intro old hold
            have heq : old = tile := by
              rw [← hval, List.getElem?_eq_getElem haddress, ← htile] at hold
              exact (Option.some.inj hold).symm
            simpa only [heq] using hempty
      apply WP.spec_bind hpush
      intro updated ⟨hlen, hsites⟩
      first
      | refine WP.spec_bind (bump_wp false (x := slot) (by scalar_tac)) ?_
      | refine WP.spec_bind (bump_wp true (x := slot) (by scalar_tac)) ?_
      intro next hnext
      have hnextVal : next.val = slot.val + 1 := by scalar_tac
      apply (WP.spec_ok _).mpr
      exact ⟨⟨by omega, by omega, hsites⟩, by change square.length - next.val < square.length - slot.val; omega⟩
    · have hcondition : ¬ slot < Slice.len square := by simpa [UScalar.lt_equiv] using hmore
      simp only [hcondition, ite_false, WP.spec_ok]
      exact ⟨by omega, hcandidates⟩
  · simp [inv, alloc.vec.Vec.new]

theorem square_preserves_keys_tagged_and_capital {Draw Tag : Type}
    (drawInst : core.ops.function.FnMut Draw Usize Usize)
    (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (square : Slice I32) (capital needed : I32)
    (terrain : types.TerrainType) (draw : Draw) (tagState : Tag) (valid : Draw → Prop)
    (hsize : square.length ≤ 900) (hvalid : valid draw)
    (hDraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call_mut state len ⦃ r => r.1.val < len.val ∧ valid r.2 ⦄)
    (hTag : makeTag.call tagState () ⦃ _ => True ⦄)
    (hindices : ∀ index ∈ square.val, 0 ≤ index.val ∧ Position index < map.length)
    (hcapital : 0 ≤ capital.val) :
    starting_resources.place_drylands_from_square drawInst makeTag
      map square capital needed terrain draw tagState ⦃ result =>
      protectedFrame map result.1 square.val ∧
        result.1.val[Position capital]? = map.val[Position capital]? ∧
        keysPreserved map result.1 ∧ valid result.2 ⦄ := by
  unfold starting_resources.place_drylands_from_square
  apply WP.spec_bind (collect_preserves_membership map square capital terrain hsize hindices)
  intro candidates ⟨hlen, hmem⟩
  simp only [alloc.vec.Vec.deref_mut, lift, bind_ok]
  have hCandidates : ∀ index ∈ candidates.val, 0 ≤ index.val ∧ Position index < map.length ∧
      ∀ tile, map.val[Position index]? = some tile → tile.above = none := by
    intro index hindex
    obtain ⟨hsquare, _, hempty⟩ := hmem index hindex
    exact ⟨(hindices index hsquare).1, (hindices index hsquare).2, hempty⟩
  apply WP.spec_bind (place_preserves_keys_and_tagged drawInst makeTag map candidates.slice needed terrain
    draw tagState valid (hlen.trans hsize) hvalid hDraw hTag hCandidates)
  rintro ⟨updated, _, next⟩ ⟨hframe, keys, hnext⟩
  apply (WP.spec_ok _).mpr
  refine ⟨⟨hframe.1, ?_⟩, ?_, keys, hnext⟩
  · intro pos hprotected
    apply hframe.2
    obtain hexcluded | htagged := hprotected
    · left
      intro hpos
      obtain ⟨site, hsite, rfl⟩ := List.mem_map.mp hpos
      exact hexcluded (List.mem_map_of_mem (hmem site hsite).1)
    · exact Or.inr htagged
  · apply hframe.2
    left
    intro hpos
    obtain ⟨site, hsite, hpos⟩ := List.mem_map.mp hpos
    obtain ⟨hsquare, hnotCapital, _⟩ := hmem site hsite
    have hsiteNonneg := (hindices site hsquare).1
    unfold Position at hpos
    exact hnotCapital (by scalar_tac)

theorem square_preserves_tagged_and_capital {Draw Tag : Type}
    (drawInst : core.ops.function.FnMut Draw Usize Usize)
    (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (square : Slice I32) (capital needed : I32)
    (terrain : types.TerrainType) (draw : Draw) (tagState : Tag) (valid : Draw → Prop)
    (hsize : square.length ≤ 900) (hvalid : valid draw)
    (hDraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call_mut state len ⦃ r => r.1.val < len.val ∧ valid r.2 ⦄)
    (hTag : makeTag.call tagState () ⦃ _ => True ⦄)
    (hindices : ∀ index ∈ square.val, 0 ≤ index.val ∧ Position index < map.length)
    (hcapital : 0 ≤ capital.val) :
    starting_resources.place_drylands_from_square drawInst makeTag
      map square capital needed terrain draw tagState ⦃ result =>
      protectedFrame map result.1 square.val ∧
        result.1.val[Position capital]? = map.val[Position capital]? ∧ valid result.2 ⦄ := by
  apply WP.spec_mono (square_preserves_keys_tagged_and_capital drawInst makeTag map square capital
    needed terrain draw tagState valid hsize hvalid hDraw hTag hindices hcapital)
  rintro _ ⟨frame, capitalTile, _, validDone⟩
  exact ⟨frame, capitalTile, validDone⟩

#print axioms collect_preserves_membership
#print axioms square_preserves_keys_tagged_and_capital
#print axioms square_preserves_tagged_and_capital

end StartingResources
