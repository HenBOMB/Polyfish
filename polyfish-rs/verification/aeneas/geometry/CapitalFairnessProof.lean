import GeometryUniversal
import VillagePruningProof
import GenTileFrame

open Aeneas Aeneas.Std Result
open polyfish.mapgen PolyfishGeometry VillageArithmetic

namespace CapitalFairness

private theorem swap_members (sites : Slice I32) (a b : Usize)
    (ha : a.val < sites.length) (hb : b.val < sites.length) :
    core.slice.Slice.swap sites a b ⦃ next =>
      next.length = sites.length ∧ ∀ x ∈ next.val, x ∈ sites.val ⦄ := by
  apply WP.spec_mono (core.slice.Slice.swap_spec sites a b ha hb)
  intro next hn
  refine ⟨hn.1, ?_⟩
  intro x hx
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
  have his : i < sites.length := by simpa only [hn.1] using hi
  rw [← getElem!_pos next.val i hi]
  by_cases hia : i = a.val
  · rw [hia, hn.2.1, getElem!_pos sites.val _ hb]
    exact List.getElem_mem _
  by_cases hib : i = b.val
  · rw [hib, hn.2.2.1, getElem!_pos sites.val _ ha]
    exact List.getElem_mem _
  rw [hn.2.2.2 _ hia hib, getElem!_pos sites.val _ his]
  exact List.getElem_mem _

private theorem shuffle_members {Draw : Type}
    (drawInst : core.ops.function.Fn Unit (Draw × Usize) (Draw × Usize))
    (sites : Slice I32) (draw : Draw) (valid : Draw → Prop)
    (hvalid : valid draw) (hsize : sites.length ≤ 900)
    (hdraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call () (state, len) ⦃ r => r.2.val < len.val ∧ valid r.1 ⦄) :
    fairness.shuffle drawInst sites draw () ⦃ result =>
      result.2.length = sites.length ∧ (∀ x ∈ result.2.val, x ∈ sites.val) ∧ valid result.1 ⦄ := by
  let inv (state : Slice I32 × Draw × Usize) : Prop :=
    state.1.length = sites.length ∧ (∀ x ∈ state.1.val, x ∈ sites.val) ∧ valid state.2.1
  unfold fairness.shuffle fairness.shuffle_loop
  refine loop.spec_decr_nat
    (fun (state : Slice I32 × Draw × Usize) => sites.length - state.2.2.val)
    inv _ _ _ ?_ ⟨rfl, fun _ h => h, hvalid⟩
  rintro ⟨current, state, slot⟩ ⟨hlen, hsites, hv⟩
  change current.length = sites.length at hlen
  change ∀ x ∈ current.val, x ∈ sites.val at hsites
  change valid state at hv
  unfold fairness.shuffle_loop.body
  by_cases hmore : slot.val < current.length
  · have hcondition : slot < current.len := by simpa [UScalar.lt_equiv] using hmore
    have hpos : 0 < current.len.val := by
      change 0 < current.length
      omega
    have hlenBound : current.len.val ≤ 900 := by
      change current.length ≤ 900
      omega
    simp only [hcondition, ite_true]
    apply WP.spec_bind (hdraw state current.len hv hpos hlenBound)
    rintro ⟨next, a⟩ ⟨ha, hn⟩
    apply WP.spec_bind (hdraw next current.len hn hpos hlenBound)
    rintro ⟨final, b⟩ ⟨hb, hf⟩
    apply WP.spec_bind (swap_members current a b ha hb)
    intro shuffled hshuffled
    have hslot : slot.val + (1#usize).val ≤ Usize.max := by
      have hcap : current.length ≤ Usize.max := by simp
      change slot.val + 1 ≤ Usize.max
      omega
    first
    | refine WP.spec_bind (bump_wp false hslot) ?_
    | refine WP.spec_bind (bump_wp true hslot) ?_
    intro slot' hslot'
    have hslotEq : slot'.val = slot.val + 1 := by scalar_tac
    apply (WP.spec_ok _).mpr
    refine ⟨⟨hshuffled.1.trans hlen, fun x hx => hsites x (hshuffled.2 x hx), hf⟩, ?_⟩
    change sites.length - slot'.val < sites.length - slot.val
    omega
  · have hcondition : ¬ slot < current.len := by simpa [UScalar.lt_equiv] using hmore
    simp only [hcondition, ite_false, WP.spec_ok]
    exact ⟨hlen, hsites, hv⟩

def outsideFrame (initial current : Slice GenTile) (targets : List Int) : Prop :=
  current.length = initial.length ∧
  ∀ pos, Int.ofNat pos ∉ targets → current.val[pos]? = initial.val[pos]?

private theorem frame_update (initial current : Slice GenTile) (targets : List Int)
    (position : Usize) (tile : GenTile) (hframe : outsideFrame initial current targets)
    (htarget : Int.ofNat position.val ∈ targets) :
    outsideFrame initial (current.set position tile) targets := by
  refine ⟨by simpa using hframe.1, ?_⟩
  intro pos hpos
  have hne : position.val ≠ pos := fun heq => hpos (heq ▸ htarget)
  rw [Slice.set_val_eq, List.getElem?_set_ne hne]
  exact hframe.2 pos hpos

private theorem apply_targets {Tag : Type} (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (center width score maxScore : I32)
    (terrain : polyfish.types.TerrainType) (tagState : Tag) (sites : alloc.vec.Vec I32)
    (hw : 0 < width.val) (hmap : (map.length : Int) = width.val * width.val)
    (hscore : score.val ≤ I32.max - 4) (hmax : maxScore.val < I32.max)
    (htag : makeTag.call tagState () ⦃ _ => True ⦄)
    (hsubset : ∀ site ∈ sites.val, site.val ∈ squareSites center.val 2 width.val) :
    fairness.inject_loop makeTag map score maxScore terrain tagState sites 0#usize ⦃ result =>
      outsideFrame map result (squareSites center.val 2 width.val) ∧ GenTileFrame.nonTag map result ⦄ := by
  let targets := squareSites center.val 2 width.val
  let inv (state : Slice GenTile × I32 × Usize) : Prop :=
    outsideFrame map state.1 targets ∧ GenTileFrame.nonTag map state.1 ∧ state.2.1.val ≤ I32.max - 4
  unfold fairness.inject_loop
  refine loop.spec_decr_nat (fun (state : Slice GenTile × I32 × Usize) => sites.length - state.2.2.val)
    inv _ _ _ ?_ ⟨⟨rfl, fun _ _ => rfl⟩, fun _ => rfl, hscore⟩
  rintro ⟨current, count, slot⟩ ⟨hframe, fields, hcount⟩
  change outsideFrame map current targets at hframe
  change count.val ≤ I32.max - 4 at hcount
  unfold fairness.inject_loop.body
  by_cases hmore : slot.val < sites.length
  · have hcondition : slot < sites.len := by simpa [UScalar.lt_equiv] using hmore
    simp only [hcondition, ite_true, alloc.vec.Vec.index_slice_index]
    first
    | refine WP.spec_bind (add_wp false (x := count) (y := 4#i32) (by scalar_tac) (by scalar_tac)) ?_
    | refine WP.spec_bind (add_wp true (x := count) (y := 4#i32) (by scalar_tac) (by scalar_tac)) ?_
    intro threshold hthreshold
    have hthresholdVal : threshold.val = count.val + 4 := by scalar_tac
    by_cases hstop : maxScore ≤ threshold
    · simp [hstop, WP.spec_ok, hframe, fields, targets]
    · simp only [hstop, ite_false]
      have hcontinues : threshold.val < maxScore.val := by
        simpa [IScalar.le_equiv] using hstop
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec sites slot hmore) ?_
      intro index hindex
      have htarget : index.val ∈ targets := by
        rw [hindex]
        exact hsubset _ (List.getElem_mem _)
      have hbound := squareSites_index_in_bounds center.val 2 width.val index.val hw (by decide) htarget
      have hcast : index.val ≤ (UScalar.max .Usize : Int) := by
        have hcap : current.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
        have hlength := hframe.1
        omega
      let tagStep (wrap : Bool) (tile : GenTile) : Result (I32 × Option String) :=
        if core.option.Option.is_none tile.above then do
          let sameTerrain ← polyfish.types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq tile.terrain_type terrain
          if sameTerrain then
            let tag ← makeTag.call tagState ()
            let nextCount ← addBy wrap count 2#i32
            ok (nextCount, some tag)
          else ok (count, tile.above)
        else ok (count, tile.above)
      let writeCandidate (wrap : Bool) := do
        let position ← lift (IScalar.hcast .Usize index)
        let (tile, back) ← current.index_mut_usize position
        let (nextCount, tag) ← tagStep wrap tile
        let nextSlot ← bump wrap slot
        ok (ControlFlow.cont (β := Slice GenTile) (back { tile with above := tag }, nextCount, nextSlot))
      first
      | change writeCandidate false ⦃ _ ⦄
      | change writeCandidate true ⦃ _ ⦄
      apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize index ⟨hbound.1, hcast⟩)
      intro position hposition
      have hpositionVal : (position.val : Int) = index.val := by scalar_tac
      have hpos : position.val < current.length := by
        have hlength := hframe.1
        omega
      apply WP.spec_bind (Slice.index_mut_usize_spec current position hpos)
      rintro ⟨tile, back⟩ ⟨htile, hback⟩
      have hstep (wrap : Bool) : tagStep wrap tile ⦃ r => r.1.val ≤ I32.max - 4 ⦄ := by
        unfold tagStep
        by_cases hnone : core.option.Option.is_none tile.above
        · simp only [hnone, ite_true]
          have heq : polyfish.types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq tile.terrain_type terrain
              ⦃ _ => True ⦄ := by
            unfold polyfish.types.TerrainType.Insts.CoreCmpPartialEqTerrainType.eq
            cases tile.terrain_type <;> cases terrain <;> simp [WP.spec_ok]
          apply WP.spec_bind heq
          intro same _
          cases same
          · simpa [WP.spec_ok] using hcount
          · simp only [ite_true]
            apply WP.spec_bind htag
            intro tag _
            apply WP.spec_bind (add_wp wrap (x := count) (y := 2#i32) (by scalar_tac) (by scalar_tac))
            intro next hnext
            have hval : next.val = count.val + 2 := by scalar_tac
            apply (WP.spec_ok _).mpr
            change next.val ≤ I32.max - 4
            omega
        · simpa only [hnone, Bool.false_eq_true, ite_false, WP.spec_ok] using hcount
      first
      | refine WP.spec_bind (hstep false) ?_
      | refine WP.spec_bind (hstep true) ?_
      rintro ⟨nextCount, tag⟩ hnextCount
      have hslot : slot.val + (1#usize).val ≤ Usize.max := by
        have hcap : sites.length ≤ Usize.max := sites.len_ineq
        change slot.val + 1 ≤ Usize.max
        omega
      first
      | refine WP.spec_bind (bump_wp false hslot) ?_
      | refine WP.spec_bind (bump_wp true hslot) ?_
      intro nextSlot hnextSlot
      have hval : nextSlot.val = slot.val + 1 := by scalar_tac
      apply (WP.spec_ok _).mpr
      refine ⟨⟨?_, ?_, hnextCount⟩, ?_⟩
      · rw [hback]
        apply frame_update map current targets position _ hframe
        change (position.val : Int) ∈ targets
        rwa [hpositionVal]
      · rw [hback]
        exact GenTileFrame.setting_tag map current position tile tag hpos htile fields
      · change sites.length - nextSlot.val < sites.length - slot.val
        omega
  · have hcondition : ¬ slot < sites.len := by simpa [UScalar.lt_equiv] using hmore
    simp [hcondition, WP.spec_ok, hframe, fields, targets]

private theorem square_count (center width : I32) (hw : 0 < width.val ∧ width.val ≤ 30) :
    (squareSites center.val 2 width.val).length ≤ 900 := by
  have hwidth : width.val * width.val ≤ (30 : Int) * 30 :=
    mul_le_mul hw.2 hw.2 (by omega) (by decide)
  have hdistinct : (squareSites center.val 2 width.val).Nodup :=
    (squareSites_sorted center.val 2 width.val hw.1).imp (fun h => ne_of_lt h)
  have hsubset : squareSites center.val 2 width.val ⊆ (List.range 900).map Int.ofNat := by
    intro index hmem
    have hb := squareSites_index_in_bounds center.val 2 width.val index hw.1 (by decide) hmem
    apply List.mem_map.mpr
    exact ⟨index.toNat, List.mem_range.mpr (by omega), Int.toNat_of_nonneg hb.1⟩
  simpa only [List.length_map, List.length_range] using hdistinct.length_le_of_subset hsubset

theorem inject_preserves_non_tag {Draw Tag : Type}
    (drawInst : core.ops.function.Fn Unit (Draw × Usize) (Draw × Usize))
    (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (center width score maxScore : I32)
    (terrain : polyfish.types.TerrainType) (draw : Draw) (tagState : Tag) (valid : Draw → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30)
    (hcenter : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hscore : score.val ≤ I32.max - 4) (hmax : maxScore.val < I32.max)
    (hvalid : valid draw)
    (hdraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call () (state, len) ⦃ r => r.2.val < len.val ∧ valid r.1 ⦄)
    (htag : makeTag.call tagState () ⦃ _ => True ⦄) :
    fairness.inject drawInst makeTag map center width score maxScore terrain draw () tagState ⦃ result =>
      outsideFrame map result.2 (squareSites center.val 2 width.val) ∧
        GenTileFrame.nonTag map result.2 ∧ valid result.1 ⦄ := by
  unfold fairness.inject
  apply WP.spec_bind (square_indices_correct center 2#i32 width hw (by decide) hcenter)
  intro sites hsites
  have hsize : sites.slice.length ≤ 900 := by
    have hlength := congrArg List.length hsites
    simp only [List.length_map] at hlength
    change sites.val.length ≤ 900
    rw [hlength]
    exact square_count center width hw
  simp only [alloc.vec.Vec.deref_mut, lift, bind_ok]
  apply WP.spec_bind (shuffle_members drawInst sites.slice draw valid hvalid hsize hdraw)
  rintro ⟨next, shuffled⟩ ⟨_, hshuffled, hnext⟩
  have hsubset : ∀ site ∈ shuffled.val, site.val ∈ squareSites center.val 2 width.val := by
    intro site hsite
    change (_ : Int) ∈ squareSites center.val (2#i32).val width.val
    rw [← hsites]
    exact List.mem_map_of_mem (hshuffled site hsite)
  apply WP.spec_bind (apply_targets makeTag map center width score maxScore terrain tagState
    ⟨shuffled⟩ hw.1 hmap hscore hmax htag hsubset)
  rintro result ⟨hresult, fields⟩
  exact (WP.spec_ok _).mpr ⟨hresult, fields, hnext⟩

theorem inject_preserves_outside {Draw Tag : Type}
    (drawInst : core.ops.function.Fn Unit (Draw × Usize) (Draw × Usize))
    (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (center width score maxScore : I32)
    (terrain : polyfish.types.TerrainType) (draw : Draw) (tagState : Tag) (valid : Draw → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30)
    (hcenter : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hscore : score.val ≤ I32.max - 4) (hmax : maxScore.val < I32.max)
    (hvalid : valid draw)
    (hdraw : ∀ state len, valid state → 0 < len.val → len.val ≤ 900 →
      drawInst.call () (state, len) ⦃ r => r.2.val < len.val ∧ valid r.1 ⦄)
    (htag : makeTag.call tagState () ⦃ _ => True ⦄) :
    fairness.inject drawInst makeTag map center width score maxScore terrain draw () tagState ⦃ result =>
      outsideFrame map result.2 (squareSites center.val 2 width.val) ∧ valid result.1 ⦄ := by
  apply WP.spec_mono (inject_preserves_non_tag drawInst makeTag map center width score maxScore
    terrain draw tagState valid hw hcenter hmap hscore hmax hvalid hdraw htag)
  rintro _ ⟨outside, _, validDone⟩
  exact ⟨outside, validDone⟩

#print axioms inject_preserves_outside
#print axioms inject_preserves_non_tag

end CapitalFairness
