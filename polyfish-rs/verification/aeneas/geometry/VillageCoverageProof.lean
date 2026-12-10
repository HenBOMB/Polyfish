import BoardVillagePlacementProof

open Aeneas Aeneas.Std
open polyfish.mapgen polyfish.mapgen.placement PolyfishVillagePruning VillageWrites

namespace VillageCoverage

private abbrev Candidates := alloc.vec.Vec I32

theorem trace_covers_or_survives (profile : MapgenProfile) (width : I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) {initial remaining : Candidates}
    {chosen : List I32} (trace : PruningTrace profile width initial chosen remaining)
    (hboard : ∀ a ∈ initial.val, on_board width a) (candidate : I32)
    (hmem : candidate ∈ initial.val) :
    candidate ∈ remaining.val ∨
      ∃ selected ∈ chosen, distance candidate.val selected.val width.val < spacing profile := by
  induction trace with
  | stop _ => exact Or.inl hmem
  | @select current next remaining selected later hselected hprune _ ih =>
    have hexact := prune_exact profile current selected width hw (hboard selected hselected) hboard
    rw [hprune, WP.spec_ok] at hexact
    cases hstay : stays profile selected width candidate with
    | false =>
      refine Or.inr ⟨selected, List.mem_cons_self, ?_⟩
      have hblocked : ¬ spacing profile ≤ distance candidate.val selected.val width.val := by
        simpa [stays] using hstay
      exact lt_of_not_ge hblocked
    | true =>
      have hnextBoard : ∀ a ∈ next.val, on_board width a := by
        intro a ha
        rw [hexact, List.mem_filter] at ha
        exact hboard a ha.1
      have hnext : candidate ∈ next.val := by
        rw [hexact, List.mem_filter]
        exact ⟨hmem, hstay⟩
      rcases ih hnextBoard hnext with hremaining | ⟨cover, hcover, hdistance⟩
      · exact Or.inl hremaining
      · exact Or.inr ⟨cover, List.mem_cons_of_mem _ hcover, hdistance⟩

def coversInitialEligible {Draw : Type} (tileCount width : I32) (profile : MapgenProfile)
    (map : Slice GenTile) (land : Slice Bool) (settlements : Slice I32)
    (result : Slice GenTile × Slice I32 × Draw) : Prop :=
  ∃ chosen : List I32,
    recorded map finishedTile chosen result.1 ∧ recorded settlements (fun _ => 1#i32) chosen result.2.1 ∧
    (∀ selected ∈ chosen, on_board width selected ∧
      VillageEligibility.boardEligibility profile width map land settlements selected.val) ∧
    ∀ candidate ∈ OuterVillage.eligibleIndices
        (VillageEligibility.boardEligibilityFlag profile width map land settlements) tileCount.val.toNat,
      ∃ selected ∈ chosen, distance candidate selected.val width.val < spacing profile

theorem phase_covers_initial_eligible {Draw : Type} (tileCount width : I32) (profile : MapgenProfile)
    (map : Slice GenTile) (land : Slice Bool) (settlements : Slice I32) (drawValid : Draw → Prop)
    (result : Slice GenTile × Slice I32 × Draw)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile map land settlements drawValid result) :
    coversInitialEligible tileCount width profile map land settlements result := by
  obtain ⟨initial, remaining, chosen, hinitial, hempty, htrace, _, _, hchosen, hmap, hmarks, _⟩ := hphase
  have hboard : ∀ a ∈ initial.val, on_board width a := by
    intro a ha
    have hmem : a.val ∈ initial.val.map IScalar.val := List.mem_map_of_mem ha
    rw [hinitial, OuterVillage.eligibleIndices] at hmem
    obtain ⟨offset, hoffset, hvalue⟩ := List.mem_map.mp (List.mem_filter.mp hmem).1
    have hlt := List.mem_range.mp hoffset
    change (offset : Int) = a.val at hvalue
    exact ⟨by omega, by omega⟩
  refine ⟨chosen, hmap, hmarks, fun selected hmem => ?_, ?_⟩
  · exact ⟨(hchosen selected hmem).1, (hchosen selected hmem).2.1⟩
  · intro candidate hmem
    rw [← hinitial] at hmem
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hmem
    rcases trace_covers_or_survives profile width hw htrace hboard a ha with hsurvives | hcovered
    · simp [hempty] at hsurvives
    · exact hcovered

theorem place_post_terrain_covers_initial_eligible {Draw Tag : Type}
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
      ⦃ coversInitialEligible tileCount width profile map land settlements ⦄ := by
  apply WP.spec_mono (BoardVillagePlacement.place_post_terrain_exact drawInst tagInst tileCount width profile
    map land settlements draw tagState drawValid hw htiles hmap hland hsettlements hdrawInit hdraw htag)
  intro result hphase
  exact phase_covers_initial_eligible tileCount width profile map land settlements drawValid result hw htiles hphase

#print axioms VillageCoverage.trace_covers_or_survives
#print axioms VillageCoverage.phase_covers_initial_eligible
#print axioms VillageCoverage.place_post_terrain_covers_initial_eligible

end VillageCoverage
