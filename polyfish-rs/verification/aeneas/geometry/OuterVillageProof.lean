import VillagePlacement
import VillagePruningProof

open Aeneas Aeneas.Std Result ControlFlow
open PolyfishVillagePruning

namespace OuterVillage

private abbrev Candidates := alloc.vec.Vec I32
private abbrev Profile := polyfish.mapgen.placement.MapgenProfile
private abbrev pruneProduction := polyfish.mapgen.placement.MapgenProfile.prune_village_candidates

private theorem trace_extend (profile : Profile) (width : I32)
    {initial current next : Candidates} {chosen : List I32} {selected : I32}
    (trace : PruningTrace profile width initial chosen current)
    (member : selected ∈ current.val)
    (pruned : pruneProduction profile current selected width = .ok next) :
    PruningTrace profile width initial (chosen ++ [selected]) next := by
  induction trace with
  | stop current => exact .select member pruned (.stop next)
  | select previousMember pruning rest ih => exact .select previousMember pruning (ih member pruned)

theorem place_terminates {Draw Mark Prune Finish : Type}
    (drawInst : core.ops.function.FnMut Draw Usize Usize)
    (markInst : core.ops.function.FnMut Mark I32 Unit)
    (pruneInst : core.ops.function.Fn Prune (Candidates × I32) Candidates)
    (finishInst : core.ops.function.FnMut Finish I32 Unit)
    (draw : Draw) (mark : Mark) (prune : Prune) (finish : Finish)
    (profile : Profile) (width : I32) (candidates : Candidates)
    (drawValid : Draw → Prop) (marks : List I32 → Mark → Prop) (finishes : List I32 → Finish → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hlen : candidates.length ≤ 900)
    (hboard : ∀ a ∈ candidates.val, on_board width a)
    (hdrawInit : drawValid draw) (hmarkInit : marks [] mark) (hfinishInit : finishes [] finish)
    (hdraw : ∀ d len, drawValid d → 0 < len.val → len.val ≤ 900 →
      drawInst.call_mut d len ⦃ r => r.1.val < len.val ∧ drawValid r.2 ⦄)
    (hmark : ∀ m chosen selected, marks chosen m → on_board width selected →
      markInst.call_mut m selected ⦃ r => marks (chosen ++ [selected]) r.2 ⦄)
    (hprune : ∀ v selected, pruneInst.call prune (v, selected) =
      pruneProduction profile v selected width)
    (hfinish : ∀ f chosen selected, finishes chosen f → on_board width selected →
      finishInst.call_mut f selected ⦃ r => finishes (chosen ++ [selected]) r.2 ⦄) :
    polyfish.mapgen.village_placement.place drawInst markInst pruneInst finishInst candidates draw mark prune finish ⦃ r =>
      ∃ chosen remaining, remaining.val = [] ∧ PruningTrace profile width candidates chosen remaining ∧
        chosen ⊆ candidates.val ∧ chosen.length ≤ candidates.length ∧
        chosen.Pairwise (fun a b => spacing profile ≤ distance b.val a.val width.val) ∧
        drawValid r.1 ∧ marks chosen r.2.1 ∧ finishes chosen r.2.2 ⦄ := by
  let stateInv (state : Candidates × Draw × Mark × Finish) : Prop :=
    let (v, d, m, f) := state
    ∃ chosen, PruningTrace profile width candidates chosen v ∧
      (∀ a ∈ v.val, on_board width a) ∧ drawValid d ∧ marks chosen m ∧ finishes chosen f
  unfold polyfish.mapgen.village_placement.place polyfish.mapgen.village_placement.place_loop
  refine loop.spec_decr_nat (fun (state : Candidates × Draw × Mark × Finish) => state.1.length)
    stateInv _ _ _ ?_ ⟨[], .stop candidates, hboard, hdrawInit, hmarkInit, hfinishInit⟩
  rintro ⟨v, d, m, f⟩ ⟨chosen, trace, hboardV, hd, hm, hf⟩
  obtain ⟨hsubset, hbound, hspacing⟩ := pruning_trace profile width hw trace hboard
  unfold polyfish.mapgen.village_placement.place_loop.body alloc.vec.Vec.is_empty
  simp only [bind_ok]
  by_cases hempty : v.length = 0
  · simp only [hempty, decide_true, ite_true, WP.spec_ok]
    exact ⟨chosen, v, List.length_eq_zero_iff.mp hempty, trace, hsubset, by omega, hspacing, hd, hm, hf⟩
  · have hlive : 0 < v.len.val := by rw [alloc.vec.Vec.len_val]; omega
    have hmax : v.len.val ≤ 900 := by rw [alloc.vec.Vec.len_val]; omega
    simp only [hempty, decide_false, Bool.false_eq_true, ite_false, alloc.vec.Vec.index_slice_index]
    apply WP.spec_bind (hdraw d v.len hd hlive hmax)
    rintro ⟨index, nextDraw⟩ ⟨hindex, hnextDraw⟩
    change (do
      let selected ← v.index_usize index
      let (_, nextMark) ← markInst.call_mut m selected
      let next ← pruneInst.call prune (v, selected)
      let (_, nextFinish) ← finishInst.call_mut f selected
      ok (ControlFlow.cont (β := Draw × Mark × Finish) (next, nextDraw, nextMark, nextFinish))) ⦃ _ ⦄
    apply WP.spec_bind (alloc.vec.Vec.index_usize_spec v index hindex)
    intro selected hs
    have hmember : selected ∈ v.val := hs ▸ List.getElem_mem _
    have hselected := hboardV selected hmember
    apply WP.spec_bind (hmark m chosen selected hm hselected)
    rintro ⟨_, nextMark⟩ hnextMark
    rw [hprune]
    have hnext : pruneProduction profile v selected width ⦃ next =>
        next.val = v.val.filter (stays profile selected width) ∧ next.length < v.length ⦄ :=
      WP.spec_and (prune_exact profile v selected width hw hselected hboardV)
        (prune_shrinks profile v selected width hw hmember hboardV)
    generalize heq : pruneProduction profile v selected width = computed at hnext ⊢
    cases computed using Result.cases with
    | ret next =>
      obtain ⟨hfilter, hshrink⟩ := (WP.spec_ok next).mp hnext
      simp only [bind_ok]
      apply WP.spec_bind (hfinish f chosen selected hf hselected)
      rintro ⟨_, nextFinish⟩ hnextFinish
      simp [WP.spec_ok]
      refine ⟨⟨chosen ++ [selected], trace_extend profile width trace hmember heq,
        ?_, hnextDraw, hnextMark, hnextFinish⟩, hshrink⟩
      intro a ha
      rw [hfilter, List.mem_filter] at ha
      exact hboardV a ha.1
    | vis effect k => simp at hnext
    | div => simp at hnext

#print axioms place_terminates

end OuterVillage
