import LighthouseCornersProof

open Aeneas Aeneas.Std Result
open polyfish.mapgen PolyfishVillagePruning VillageEligibility VillageWrites VillageArithmetic

namespace LighthouseWrites

private def tagged (tag : String) (tile : GenTile) : GenTile :=
  { tile with above := some tag }

private def stamp (tag : String) (tiles : List GenTile) (index : I32) : List GenTile :=
  tiles.modify (Position index) (tagged tag)

private theorem folded_tag (tag : String) (sites : List I32) (tiles : List GenTile) (pos : Nat) :
    (sites.foldl (stamp tag) tiles)[pos]? =
      if pos ∈ sites.map Position then tiles[pos]?.map (tagged tag) else tiles[pos]? := by
  induction sites generalizing tiles with
  | nil => simp
  | cons index rest ih =>
    rw [List.foldl_cons, ih]
    by_cases h : pos = Position index
    · subst pos
      simp only [stamp, List.getElem?_modify_eq, List.map_cons, List.mem_cons,
        true_or, ite_true]
      split
      · cases tiles[Position index]? <;> rfl
      · rfl
    · rw [stamp, List.getElem?_modify_ne _ _ (Ne.symm h)]
      simp [h]

private theorem place_loop_exact {Tag : Type} (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (tagState : Tag) (sites : Array I32 4#usize) (tag : String)
    (htag : makeTag.call tagState () = .ok tag)
    (hb : ∀ index ∈ sites.val, 0 ≤ index.val ∧ Position index < map.length) :
    lighthouses.place_loop makeTag map tagState sites 0#usize ⦃ result =>
      recorded map (tagged tag) sites.val result ⦄ := by
  let inv (state : Slice GenTile × Usize) : Prop :=
    state.1.length = map.length ∧
      state.1.val = (sites.val.take state.2.val).foldl (stamp tag) map.val
  unfold lighthouses.place_loop
  refine loop.spec_decr_nat (fun (state : Slice GenTile × Usize) => sites.length - state.2.val)
    inv _ _ _ ?_ ⟨rfl, rfl⟩
  rintro ⟨current, slot⟩ ⟨hlen, hrecord⟩
  change current.length = map.length at hlen
  change current.val = (sites.val.take slot.val).foldl (stamp tag) map.val at hrecord
  unfold lighthouses.place_loop.body
  have hliftSites : lift (Array.to_slice sites) = ok (Array.to_slice sites) := rfl
  have hliftIndex (index : I32) : lift (IScalar.hcast .Usize index) = ok (IScalar.hcast .Usize index) := rfl
  simp only [hliftSites, hliftIndex, bind_ok]
  by_cases hmore : slot.val < sites.length
  · have hcondition : slot < (Array.to_slice sites).len := by
      simpa [UScalar.lt_equiv, Slice.length, Array.to_slice, Array.length] using hmore
    simp only [hcondition, ite_true, htag, bind_ok]
    apply WP.spec_bind (Array.index_usize_spec sites slot hmore)
    intro index hindex
    have hmem : index ∈ sites.val := by rw [hindex]; exact List.getElem_mem _
    obtain ⟨hpos, hupp⟩ := hb index hmem
    have hcast : index.val ≤ (UScalar.max .Usize : Int) := by
      have hcap : current.length ≤ UScalar.max .Usize := by simp [UScalar.max_USize_eq]
      change index.val.toNat < map.length at hupp
      omega
    let position := IScalar.hcast .Usize index
    have hposition : (position.val : Int) = index.val := by
      simpa only [position, lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize index ⟨hpos, hcast⟩
    have hpositionVal : position.val = Position index := by unfold Position; scalar_tac
    have haddress : position.val < current.length := by omega
    let update (wrap : Bool) := do
      let (tile, back) ← current.index_mut_usize position
      let nextSlot ← bump wrap slot
      ok (ControlFlow.cont (β := Slice GenTile) (back (tagged tag tile), nextSlot))
    first
    | change update false ⦃ _ ⦄
    | change update true ⦃ _ ⦄
    refine WP.spec_bind (Slice.index_mut_usize_spec current position haddress) ?_
    rintro ⟨tile, back⟩ ⟨htile, hback⟩
    have hsize : sites.length ≤ Usize.max := by
      simpa [Array.to_slice, Array.length] using sites.to_slice.property
    have hslot : slot.val + (1#usize).val ≤ Usize.max := by
      change slot.val + 1 ≤ Usize.max
      omega
    first
    | refine WP.spec_bind (bump_wp false hslot) ?_
    | refine WP.spec_bind (bump_wp true hslot) ?_
    intro nextSlot hnextSlot
    have hnext : nextSlot.val = slot.val + 1 := by scalar_tac
    apply (WP.spec_ok _).mpr
    refine ⟨⟨by rw [hback]; simpa using hlen, ?_⟩, ?_⟩
    · change (back (tagged tag tile)).val = (sites.val.take nextSlot.val).foldl (stamp tag) map.val
      rw [hback, Slice.set_val_eq, hnext, List.take_succ_eq_append_getElem hmore, List.foldl_append]
      change current.val.set position.val (tagged tag tile) =
        stamp tag ((sites.val.take slot.val).foldl (stamp tag) map.val) sites.val[slot.val]
      rw [← hrecord, ← hindex, stamp, ← hpositionVal]
      let _ : Inhabited GenTile := ⟨tile⟩
      rw [List.modify_eq_set, List.getElem?_eq_getElem haddress, ← htile]
      rfl
    · change sites.length - nextSlot.val < sites.length - slot.val
      omega
  · have hcondition : ¬ slot < (Array.to_slice sites).len := by
      simpa [UScalar.lt_equiv, Slice.length, Array.to_slice, Array.length] using hmore
    simp only [hcondition, ite_false, WP.spec_ok]
    refine ⟨hlen, fun pos => ?_⟩
    have hslots : sites.val.length ≤ slot.val := by
      simpa [Array.length] using Nat.le_of_not_gt hmore
    rw [hrecord, List.take_of_length_le hslots, folded_tag]

theorem place_exact {Tag : Type} (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (width version : I32) (tagState : Tag) (tag : String)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hmap : (map.length : Int) = width.val * width.val)
    (htag : 114 ≤ version.val → makeTag.call tagState () = .ok tag) :
    lighthouses.place makeTag map width version tagState ⦃ result =>
      result.length = map.length ∧
      (version.val < 114 → result = map) ∧
      (114 ≤ version.val → ∃ sites : Array I32 4#usize,
        sites.val.map IScalar.val = [0, width.val - 1, width.val * (width.val - 1), width.val * width.val - 1] ∧
        (∀ index ∈ sites.val, on_board width index ∧
          ∀ profile : polyfish.mapgen.placement.MapgenProfile,
            edgePolicy profile (edgeDistance index.val width.val) = false) ∧
        recorded map (tagged tag) sites.val result) ⦄ := by
  unfold lighthouses.place
  by_cases hversion : 114 ≤ version.val
  · have hbranch : 114#i32 ≤ version := by simpa [IScalar.le_equiv] using hversion
    simp only [hbranch, ite_true]
    apply WP.spec_bind (WP.spec_and (LighthouseCorners.corners_exact width hw)
      (LighthouseCorners.corners_exclude_village_edges width hw))
    rintro sites ⟨hexact, hsites⟩
    have hb : ∀ index ∈ sites.val, 0 ≤ index.val ∧ Position index < map.length := by
      intro index hindex
      have hboard := (hsites index hindex).1
      change 0 ≤ index.val ∧ index.val < width.val * width.val at hboard
      refine ⟨hboard.1, ?_⟩
      have hupper := hboard.2
      unfold Position
      omega
    apply WP.spec_mono (place_loop_exact makeTag map tagState sites tag (htag hversion) hb)
    intro result hresult
    exact ⟨hresult.1, fun h => (by omega : False).elim, fun _ => ⟨sites, hexact, hsites, hresult⟩⟩
  · have hbranch : ¬ 114#i32 ≤ version := by simpa [IScalar.le_equiv] using hversion
    simp [hbranch, WP.spec_ok, hversion]

theorem place_preserves_selected {Tag Draw : Type} (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (width version : I32) (tagState : Tag) (tag : String)
    (tileCount : I32) (profile : polyfish.mapgen.placement.MapgenProfile)
    (phaseInput : Slice GenTile) (land : Slice Bool) (settlements : Slice I32)
    (valid : Draw → Prop) (phaseOutput : Slice GenTile × Slice I32 × Draw)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hmap : (map.length : Int) = width.val * width.val)
    (htag : 114 ≤ version.val → makeTag.call tagState () = .ok tag)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile phaseInput land settlements valid phaseOutput) :
    lighthouses.place makeTag map width version tagState ⦃ result =>
      result.length = map.length ∧
      ∃ (initial remaining : alloc.vec.Vec I32) (chosen : List I32),
        remaining.val = [] ∧ PruningTrace profile width initial chosen remaining ∧
        recorded phaseInput finishedTile chosen phaseOutput.1 ∧
        recorded settlements (fun _ => 1#i32) chosen phaseOutput.2.1 ∧
        ∀ selected ∈ chosen, result.val[Position selected]? = map.val[Position selected]? ⦄ := by
  obtain ⟨initial, remaining, chosen, _, hempty, htrace, _, _, hchosen, htiles, hsettlements, _⟩ := hphase
  apply WP.spec_mono (place_exact makeTag map width version tagState tag hw hmap htag)
  intro result ⟨hlen, hbefore, hafter⟩
  refine ⟨hlen, initial, remaining, chosen, hempty, htrace, htiles, hsettlements, ?_⟩
  intro selected hselected
  by_cases hversion : 114 ≤ version.val
  · obtain ⟨sites, _, hsites, hrecord⟩ := hafter hversion
    have hnot : Position selected ∉ sites.val.map Position := by
      intro hmem
      obtain ⟨index, hindex, hposition⟩ := List.mem_map.mp hmem
      obtain ⟨hboard, heligible, _⟩ := hchosen selected hselected
      obtain ⟨hcorner, hpolicy⟩ := hsites index hindex
      have heq : selected.val = index.val := by
        have hpositive := hboard.1
        have hnonnegative := hcorner.1
        unfold Position at hposition
        omega
      obtain ⟨actual, tile, landAt, hvalue, _, _, hpolicy'⟩ := heligible
      have hedge := hpolicy'.2.2.2.1
      rw [hvalue, heq, hpolicy profile] at hedge
      contradiction
    simpa only [hnot, ite_false] using hrecord.2 (Position selected)
  · rw [hbefore (by omega)]

#print axioms place_exact
#print axioms place_preserves_selected

end LighthouseWrites
