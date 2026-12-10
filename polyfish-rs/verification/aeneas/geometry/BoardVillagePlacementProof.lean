import BoardEligibilityProof
import VillageWritesProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish.mapgen polyfish.mapgen.placement PolyfishVillagePruning VillageWrites

namespace BoardVillagePlacement

private abbrev Candidates := alloc.vec.Vec I32
private abbrev markStatus (_ : I32) : I32 := 1#i32

private theorem recorded_start {α : Type} (initial : Slice α) (change : α → α) :
    recorded initial change [] initial := by
  simp [recorded]

private theorem recorded_step {α : Type} (initial : Slice α) (change : α → α)
    (idem : ∀ x, change (change x) = change x)
    {chosen : List I32} {current next : Slice α} {selected : I32}
    (before : recorded initial change chosen current)
    (hin : Position selected < current.length)
    (update : next.val = current.val.set (Position selected) (change current.val[Position selected])) :
    recorded initial change (chosen ++ [selected]) next := by
  obtain ⟨hlength, hread⟩ := before
  constructor
  · change next.val.length = initial.length
    rw [update, List.length_set]
    exact hlength
  intro cell
  simp only [update, List.map_append, List.mem_append]
  by_cases hcell : cell = Position selected
  · subst cell
    simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil,
      or_false, or_true, ite_true]
    rw [List.getElem?_set_self hin]
    have hsome : some current.val[Position selected] = current.val[Position selected]? :=
      (List.getElem?_eq_getElem hin).symm
    change (some current.val[Position selected]).map change = _
    rw [hsome, hread]
    split
    · cases initial.val[Position selected]? <;> simp [idem]
    · rfl
  · rw [List.getElem?_set_ne (Ne.symm hcell)]
    simpa [hcell] using hread cell

private theorem trace_extend (profile : MapgenProfile) (width : I32)
    {initial current next : Candidates} {chosen : List I32} {selected : I32}
    (trace : PruningTrace profile width initial chosen current)
    (member : selected ∈ current.val)
    (pruned : MapgenProfile.prune_village_candidates profile current selected width = .ok next) :
    PruningTrace profile width initial (chosen ++ [selected]) next := by
  induction trace with
  | stop current => exact .select member pruned (.stop next)
  | select previousMember pruning rest ih => exact .select previousMember pruning (ih member pruned)

theorem place_on_board_exact {Draw Tag : Type}
    (drawInst : core.ops.function.FnMut Draw Usize Usize)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (candidates : Candidates) (draw : Draw) (map : Slice GenTile) (settlements : Slice I32)
    (profile : MapgenProfile) (width : I32) (tagState : Tag) (drawValid : Draw → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hlen : candidates.length ≤ 900)
    (hboard : ∀ a ∈ candidates.val, on_board width a)
    (hmap : (map.length : Int) = width.val * width.val)
    (hsettlements : (settlements.length : Int) = width.val * width.val)
    (hdrawInit : drawValid draw)
    (hdraw : ∀ d len, drawValid d → 0 < len.val → len.val ≤ 900 →
      drawInst.call_mut d len ⦃ r => r.1.val < len.val ∧ drawValid r.2 ⦄)
    (htag : tagInst.call tagState () = .ok "village") :
    village_writes.place_on_board drawInst tagInst candidates draw map settlements profile width tagState ⦃ r =>
      ∃ chosen remaining, remaining.val = [] ∧ PruningTrace profile width candidates chosen remaining ∧
        chosen ⊆ candidates.val ∧ chosen.length ≤ candidates.length ∧
        chosen.Pairwise (fun a b => spacing profile ≤ distance b.val a.val width.val) ∧
        drawValid r.1 ∧ recorded map finishedTile chosen r.2.1 ∧ recorded settlements markStatus chosen r.2.2 ⦄ := by
  let stateInv (state : Candidates × Draw × Slice GenTile × Slice I32) : Prop :=
    let (v, d, m, s) := state
    ∃ chosen, PruningTrace profile width candidates chosen v ∧
      (∀ a ∈ v.val, on_board width a) ∧ drawValid d ∧
      recorded map finishedTile chosen m ∧ recorded settlements markStatus chosen s
  unfold village_writes.place_on_board village_writes.place_on_board_loop
  refine loop.spec_decr_nat (fun (state : Candidates × Draw × Slice GenTile × Slice I32) => state.1.length)
    stateInv _ _ _ ?_ ⟨[], .stop candidates, hboard, hdrawInit, recorded_start _ _, recorded_start _ _⟩
  rintro ⟨v, d, m, s⟩ ⟨chosen, trace, hboardV, hd, hm, hs⟩
  obtain ⟨hsubset, hbound, hspacing⟩ := pruning_trace profile width hw trace hboard
  unfold village_writes.place_on_board_loop.body alloc.vec.Vec.is_empty
  simp only [bind_ok]
  by_cases hempty : v.length = 0
  · simp only [hempty, decide_true, ite_true, WP.spec_ok]
    exact ⟨chosen, v, List.length_eq_zero_iff.mp hempty, trace, hsubset, by omega, hspacing, hd, hm, hs⟩
  · have hlive : 0 < v.len.val := by rw [alloc.vec.Vec.len_val]; omega
    have hmax : v.len.val ≤ 900 := by rw [alloc.vec.Vec.len_val]; omega
    simp only [hempty, decide_false, Bool.false_eq_true, ite_false, alloc.vec.Vec.index_slice_index]
    apply WP.spec_bind (hdraw d v.len hd hlive hmax)
    rintro ⟨index, nextDraw⟩ ⟨hindex, hnextDraw⟩
    change (do
      let selected ← v.index_usize index
      let nextSettlements ← village_writes.mark s selected
      let next ← MapgenProfile.prune_village_candidates profile v selected width
      let nextMap ← village_writes.finish tagInst m selected tagState
      ok (ControlFlow.cont (β := Draw × Slice GenTile × Slice I32)
        (next, nextDraw, nextMap, nextSettlements))) ⦃ _ ⦄
    apply WP.spec_bind (alloc.vec.Vec.index_usize_spec v index hindex)
    intro selected hselectedAt
    have hmember : selected ∈ v.val := hselectedAt ▸ List.getElem_mem _
    obtain ⟨hpos, hupp⟩ := hboardV selected hmember
    have hslen := hs.1
    have hmlen := hm.1
    have hsIn : Position selected < s.length := by unfold Position; omega
    have hmIn : Position selected < m.length := by unfold Position; omega
    apply WP.spec_bind (mark_exact s selected hpos hsIn)
    intro nextSettlements hnextSettlements
    have hnext : MapgenProfile.prune_village_candidates profile v selected width ⦃ next =>
        next.val = v.val.filter (stays profile selected width) ∧ next.length < v.length ⦄ :=
      WP.spec_and (prune_exact profile v selected width hw ⟨hpos, hupp⟩ hboardV)
        (prune_shrinks profile v selected width hw hmember hboardV)
    generalize heq : MapgenProfile.prune_village_candidates profile v selected width = computed at hnext ⊢
    cases computed using Result.cases with
    | ret next =>
      obtain ⟨hfilter, hshrink⟩ := (WP.spec_ok next).mp hnext
      simp only [bind_ok]
      apply WP.spec_bind (finish_exact tagInst m selected tagState htag hpos hmIn)
      intro nextMap hnextMap
      simp only [WP.spec_ok]
      have hnextMapRecorded := recorded_step map finishedTile
        (by rintro ⟨_, terrain, _, _, _⟩; cases terrain <;> rfl)
        hm hmIn hnextMap
      have hnextSettlementsRecorded := recorded_step settlements markStatus (by intro; rfl)
        hs hsIn hnextSettlements
      refine ⟨⟨chosen ++ [selected], trace_extend profile width trace hmember heq,
        ?_, hnextDraw, hnextMapRecorded, hnextSettlementsRecorded⟩, hshrink⟩
      intro a ha
      rw [hfilter, List.mem_filter] at ha
      exact hboardV a ha.1
    | vis effect k => simp at hnext
    | div => simp at hnext

#print axioms place_on_board_exact

def phaseResult {Draw : Type} (tileCount width : I32) (profile : MapgenProfile)
    (map : Slice GenTile) (land : Slice Bool) (settlements : Slice I32) (drawValid : Draw → Prop)
    (r : Slice GenTile × Slice I32 × Draw) : Prop :=
  ∃ (initial remaining : Candidates) (chosen : List I32),
    initial.val.map IScalar.val = OuterVillage.eligibleIndices
      (VillageEligibility.boardEligibilityFlag profile width map land settlements) tileCount.val.toNat ∧
    remaining.val = [] ∧ PruningTrace profile width initial chosen remaining ∧
    chosen.length ≤ tileCount.val.toNat ∧
    chosen.Pairwise (fun a b => spacing profile ≤ distance b.val a.val width.val) ∧
    (∀ index ∈ chosen, on_board width index ∧
      VillageEligibility.boardEligibility profile width map land settlements index.val ∧
      ∀ capital : Fin settlements.length, settlements.val[capital.val]'capital.isLt = 2#i32 →
        3 ≤ distance index.val (Int.ofNat capital.val) width.val) ∧
    recorded map finishedTile chosen r.1 ∧ recorded settlements markStatus chosen r.2.1 ∧ drawValid r.2.2

theorem place_post_terrain_exact {Draw Tag : Type}
    (drawInst : core.ops.function.FnMut Draw Usize Usize)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (tileCount width : I32) (profile : MapgenProfile)
    (map : Slice GenTile) (land : Slice Bool) (settlements : Slice I32) (draw : Draw)
    (tagState : Tag) (drawValid : Draw → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (map.length : Int) = tileCount.val) (hland : (land.length : Int) = tileCount.val)
    (hsettlements : (settlements.length : Int) = tileCount.val) (hdrawInit : drawValid draw)
    (hdraw : ∀ d len, drawValid d → 0 < len.val → len.val ≤ 900 →
      drawInst.call_mut d len ⦃ r => r.1.val < len.val ∧ drawValid r.2 ⦄)
    (htag : tagInst.call tagState () = .ok "village") :
    village_writes.place_post_terrain drawInst tagInst tileCount width profile map land settlements draw tagState
      ⦃ phaseResult tileCount width profile map land settlements drawValid ⦄ := by
  have htilesBound : tileCount.val ≤ 900 := by
    rw [htiles]
    nlinarith [mul_nonneg (by omega : 0 ≤ width.val) (by omega : 0 ≤ 30 - width.val)]
  unfold village_writes.place_post_terrain
  apply WP.spec_bind (VillageEligibility.collect_board_exact tileCount width profile map land
    settlements hw htiles hmap hland hsettlements)
  intro candidates hcandidates
  have hlen : candidates.length ≤ tileCount.val.toNat := by
    have hlength := congrArg List.length hcandidates
    simp only [List.length_map] at hlength
    change candidates.val.length ≤ _
    rw [hlength]
    have h := List.length_filter_le (VillageEligibility.boardEligibilityFlag profile width map land settlements)
      ((List.range tileCount.val.toNat).map Int.ofNat)
    simpa [OuterVillage.eligibleIndices] using h
  have hmembers (index : I32) (hindex : index ∈ candidates.val) :
      on_board width index ∧ VillageEligibility.boardEligibility profile width map land settlements index.val := by
    have hmem : index.val ∈ candidates.val.map IScalar.val := List.mem_map_of_mem hindex
    rw [hcandidates, OuterVillage.eligibleIndices] at hmem
    obtain ⟨hrange, hflag⟩ := List.mem_filter.mp hmem
    obtain ⟨offset, hoffset, hvalue⟩ := List.mem_map.mp hrange
    have hlt := List.mem_range.mp hoffset
    change (offset : Int) = index.val at hvalue
    exact ⟨⟨by omega, by omega⟩, by simpa [VillageEligibility.boardEligibilityFlag] using hflag⟩
  apply WP.spec_bind (place_on_board_exact drawInst tagInst candidates draw map settlements profile
    width tagState drawValid hw (by omega) (fun index hindex => (hmembers index hindex).1)
    (hmap.trans htiles) (hsettlements.trans htiles) hdrawInit hdraw htag)
  rintro ⟨nextDraw, nextMap, nextSettlements⟩
    ⟨chosen, remaining, hempty, htrace, hsubset, hcount, hspacing, hd, hm, hs⟩
  apply (WP.spec_ok _).mpr
  unfold phaseResult
  refine ⟨candidates, remaining, chosen, hcandidates, hempty, htrace, hcount.trans hlen, hspacing, ?_, hm, hs, hd⟩
  intro index hindex
  obtain ⟨hon, heligible⟩ := hmembers index (hsubset hindex)
  refine ⟨hon, heligible, ?_⟩
  intro capital hcapital
  obtain ⟨actual, tile, landAt, hvalue, _, _, haccepted⟩ := heligible
  have hclear := haccepted.2.2.2.2 capital
  simpa [VillageEligibility.clearAt, VillageEligibility.threshold, hcapital, hvalue] using hclear

#print axioms place_post_terrain_exact

end BoardVillagePlacement
