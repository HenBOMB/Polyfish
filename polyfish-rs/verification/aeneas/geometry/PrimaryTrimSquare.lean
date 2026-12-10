import GeometryUniversal
import PrimaryTrimProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen PolyfishGeometry VillageArithmetic

namespace PrimaryTrim

theorem collect_sound {Match : Type} (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (map : Slice GenTile) (sites : Slice I32) (matcher : Match) (mayClear : Nat → Prop)
    (hsize : sites.length ≤ 900)
    (hindices : ∀ index ∈ sites.val, 0 ≤ index.val ∧ index.val.toNat < map.length)
    (hmatch : ∀ index ∈ sites.val, ∀ tile, map.val[index.val.toNat]? = some tile →
      matchInst.call matcher tile.above ⦃ yes => yes = true → mayClear index.val.toNat ⦄) :
    trim_resources.collect_matches matchInst map sites matcher ⦃ candidates =>
      candidates.length ≤ sites.length ∧
        ∀ index ∈ candidates.val, index ∈ sites.val ∧ mayClear index.val.toNat ⦄ := by
  let inv (state : alloc.vec.Vec I32 × Usize) : Prop :=
    let (candidates, slot) := state
    candidates.length ≤ slot.val ∧ slot.val ≤ sites.length ∧
      ∀ index ∈ candidates.val, index ∈ sites.val ∧ mayClear index.val.toNat
  unfold trim_resources.collect_matches trim_resources.collect_matches_loop
  refine loop.spec_decr_nat (fun (state : alloc.vec.Vec I32 × Usize) => sites.length - state.2.val)
    inv _ _ _ ?_ ?_
  · rintro ⟨candidates, slot⟩ ⟨hcount, hslot, hcandidates⟩
    unfold trim_resources.collect_matches_loop.body
    by_cases hmore : slot.val < sites.length
    · have hcondition : slot < Slice.len sites := by simpa [UScalar.lt_equiv] using hmore
      simp only [hcondition, ite_true]
      apply WP.spec_bind (Slice.index_usize_spec sites slot hmore)
      intro index hindex
      have hindexMem : index ∈ sites.val := by rw [hindex]; exact List.getElem_mem _
      obtain ⟨hlo, hhi⟩ := hindices index hindexMem
      have hmax : index.val ≤ (UScalar.max .Usize : Int) := by
        have hcap : map.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
        omega
      apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize index ⟨hlo, hmax⟩)
      intro position hposition
      have hval : position.val = index.val.toNat := by scalar_tac
      have haddress : position.val < map.length := by simpa only [hval] using hhi
      apply WP.spec_bind (Slice.index_usize_spec map position haddress)
      intro tile htile
      have htileIn : map.val[index.val.toNat]? = some tile := by
        rw [← hval, List.getElem?_eq_getElem haddress, ← htile]
      unfold trim_resources.matches_tile
      apply WP.spec_bind (hmatch index hindexMem tile htileIn)
      intro accepted haccepted
      have hpush : (if accepted then alloc.vec.Vec.push candidates index else .ok candidates) ⦃ updated =>
          updated.length ≤ slot.val + 1 ∧
            ∀ site ∈ updated.val, site ∈ sites.val ∧ mayClear site.val.toNat ⦄ := by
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
          · exact ⟨hindexMem, haccepted rfl⟩
      apply WP.spec_bind hpush
      intro updated ⟨hlen, hsites⟩
      first
      | refine WP.spec_bind (bump_wp false (x := slot) (by scalar_tac)) ?_
      | refine WP.spec_bind (bump_wp true (x := slot) (by scalar_tac)) ?_
      intro next hnext
      have hnextVal : next.val = slot.val + 1 := by scalar_tac
      apply (WP.spec_ok _).mpr
      exact ⟨⟨by omega, by omega, hsites⟩, by change sites.length - next.val < sites.length - slot.val; omega⟩
    · have hcondition : ¬ slot < Slice.len sites := by simpa [UScalar.lt_equiv] using hmore
      simp only [hcondition, ite_false, WP.spec_ok]
      exact ⟨by omega, hcandidates⟩
  · simp [inv, alloc.vec.Vec.new]

theorem trim_preserves_non_tag {Match Draw : Type} (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (drawInst : core.ops.function.Fn Unit (Draw × Usize) (Draw × Usize)) (map : Slice GenTile)
    (center width : I32) (matcher : Match) (draw : Draw) (valid : Draw → Prop) (mayClear : Nat → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hcenter : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val) (hvalid : valid draw)
    (hdraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call () (state, len) ⦃ r => r.2.val < len.val ∧ valid r.1 ⦄)
    (hmatch : ∀ (pos : Nat), (pos : Int) ∈ squareSites center.val 1 width.val → ∀ tile,
      map.val[pos]? = some tile → matchInst.call matcher tile.above ⦃ yes => yes = true → mayClear pos ⦄) :
    trim_resources.trim_primary matchInst drawInst map center width matcher draw () ⦃ result =>
      frame map result.2 (fun pos => (pos : Int) ∈ squareSites center.val 1 width.val ∧ mayClear pos) ∧
        GenTileFrame.nonTag map result.2 ∧ valid result.1 ⦄ := by
  unfold trim_resources.trim_primary
  apply WP.spec_bind (square_indices_correct center 1#i32 width hw (by decide) hcenter)
  intro sites hsites
  change sites.val.map IScalar.val = squareSites center.val 1 width.val at hsites
  have hsiteValue (index : I32) (hm : index ∈ sites.val) : index.val ∈ squareSites center.val 1 width.val :=
    hsites ▸ List.mem_map_of_mem hm
  have hindices : ∀ index ∈ sites.val, 0 ≤ index.val ∧ index.val.toNat < map.length := by
    intro index hmem
    have hb := squareSites_index_in_bounds center.val 1 width.val index.val hw.1 (by decide) (hsiteValue index hmem)
    omega
  have hsize : sites.slice.length ≤ 900 := by
    have hwidth : width.val * width.val ≤ (30 : Int) * 30 := mul_le_mul hw.2 hw.2 (by omega) (by decide)
    have hsorted := squareSites_sorted center.val 1 width.val hw.1
    have hdistinct : (squareSites center.val 1 width.val).Nodup := hsorted.imp (fun h => ne_of_lt h)
    have hsubset : squareSites center.val 1 width.val ⊆ (List.range 900).map Int.ofNat := by
      intro index hmem
      have hb := squareSites_index_in_bounds center.val 1 width.val index hw.1 (by decide) hmem
      exact List.mem_map.mpr ⟨index.toNat, List.mem_range.mpr (by omega), Int.toNat_of_nonneg hb.1⟩
    have hlength := congrArg List.length hsites
    simp only [List.length_map] at hlength
    change sites.val.length ≤ 900
    rw [hlength]
    simpa only [List.length_map, List.length_range] using hdistinct.length_le_of_subset hsubset
  have hmatches : ∀ index ∈ sites.val, ∀ tile, map.val[index.val.toNat]? = some tile →
      matchInst.call matcher tile.above ⦃ yes => yes = true → mayClear index.val.toNat ⦄ := by
    intro index hindex tile htile
    apply hmatch _ _ tile htile
    rw [Int.toNat_of_nonneg (hindices index hindex).1]
    exact hsiteValue index hindex
  have hderef : sites.deref = sites.slice := by
    unfold alloc.vec.Vec.deref
    exact Slice.val_from sites.slice _
  dsimp only
  rw [hderef]
  refine WP.spec_bind (k := fun candidates => do
    let (slice, _) ← lift (alloc.vec.Vec.deref_mut candidates)
    let (next, updated, _) ← trim_resources.clear_excess drawInst map slice draw ()
    ok (next, updated)) (collect_sound matchInst map sites.slice matcher mayClear hsize hindices hmatches) ?_
  intro candidates ⟨hlen, hcandidates⟩
  simp only [alloc.vec.Vec.deref_mut, lift, bind_ok]
  have hc : ∀ index ∈ candidates.val, 0 ≤ index.val ∧ index.val.toNat < map.length ∧
      ((index.val.toNat : Int) ∈ squareSites center.val 1 width.val ∧ mayClear index.val.toNat) := by
    intro index hindex
    obtain ⟨hsite, hmay⟩ := hcandidates index hindex
    obtain ⟨hlo, hhi⟩ := hindices index hsite
    exact ⟨hlo, hhi, by rw [Int.toNat_of_nonneg hlo]; exact hsiteValue index hsite, hmay⟩
  refine WP.spec_bind (k := fun (next, updated, _) => ok (next, updated))
    (clear_preserves_non_tag drawInst map candidates.slice draw valid
    (fun pos => (pos : Int) ∈ squareSites center.val 1 width.val ∧ mayClear pos)
    (hlen.trans hsize) hvalid hdraw hc) ?_
  rintro ⟨next, updated, _⟩ ⟨hframe, fields, hnext⟩
  exact (WP.spec_ok _).mpr ⟨hframe, fields, hnext⟩

#print axioms collect_sound
theorem trim_preserves {Match Draw : Type} (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (drawInst : core.ops.function.Fn Unit (Draw × Usize) (Draw × Usize)) (map : Slice GenTile)
    (center width : I32) (matcher : Match) (draw : Draw) (valid : Draw → Prop) (mayClear : Nat → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hcenter : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val) (hvalid : valid draw)
    (hdraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call () (state, len) ⦃ r => r.2.val < len.val ∧ valid r.1 ⦄)
    (hmatch : ∀ (pos : Nat), (pos : Int) ∈ squareSites center.val 1 width.val → ∀ tile,
      map.val[pos]? = some tile → matchInst.call matcher tile.above ⦃ yes => yes = true → mayClear pos ⦄) :
    trim_resources.trim_primary matchInst drawInst map center width matcher draw () ⦃ result =>
      frame map result.2 (fun pos => (pos : Int) ∈ squareSites center.val 1 width.val ∧ mayClear pos) ∧
        valid result.1 ⦄ := by
  apply WP.spec_mono (trim_preserves_non_tag matchInst drawInst map center width matcher
    draw valid mayClear hw hcenter hmap hvalid hdraw hmatch)
  rintro _ ⟨outside, _, validDone⟩
  exact ⟨outside, validDone⟩

#print axioms trim_preserves
#print axioms trim_preserves_non_tag

end PrimaryTrim
