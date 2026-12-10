import LighthouseWritesProof
import RuinPassProof
import StarfishProof

open Aeneas Aeneas.Std Result
open polyfish.mapgen PolyfishVillagePruning VillageEligibility VillageWrites

namespace AsymmetricTail

def protectedAt (map : Slice GenTile) (settlements : Slice I32)
    (width : I32) (profile : placement.MapgenProfile) (pos : Nat) : Prop :=
  (∃ cell : Fin settlements.length, cell.val = pos ∧ 0 < (settlements.val[cell.val]'cell.isLt).val) ∧
  (∃ tile, map.val[pos]? = some tile ∧ tile.above.isSome) ∧
  edgePolicy profile (edgeDistance (Int.ofNat pos) width.val) = true

def newlyMarked (before after : Slice I32) (pos : Nat) : Prop :=
  before.val[pos]? = some 0#i32 ∧ after.val[pos]? = some 1#i32

def run {Draw RuinNeighbors StarfishNeighbors RuinTag StarfishTag LightTag : Type}
    (drawInst : core.ops.function.FnMut Draw I32 I32)
    (ruinNeighborsInst : core.ops.function.Fn RuinNeighbors (Slice GenTile × Slice I32 × I32) Bool)
    (starfishNeighborsInst : core.ops.function.Fn StarfishNeighbors (Slice GenTile × I32) Bool)
    (ruinTagInst : core.ops.function.Fn RuinTag Unit String)
    (starfishTagInst : core.ops.function.Fn StarfishTag Unit String)
    (lightTagInst : core.ops.function.Fn LightTag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (width version tileCount ruinCount starfishCount : I32)
    (draw : Draw) (ruinNeighbors : RuinNeighbors) (starfishNeighbors : StarfishNeighbors)
    (ruinTag : RuinTag) (starfishTag : StarfishTag) (lightTag : LightTag) : Result (Slice GenTile × Draw) := do
  let (afterRuins, ruinDraw) ← ruins.place drawInst ruinNeighborsInst ruinTagInst map settlements tileCount
    ruinCount 0#i32 draw ruinNeighbors ruinTag
  let (afterStarfish, starfishDraw) ← starfish.place drawInst starfishNeighborsInst starfishTagInst
    afterRuins tileCount starfishCount ruinDraw starfishNeighbors starfishTag
  let afterLights ← lighthouses.place lightTagInst afterStarfish width version lightTag
  ok (afterLights, starfishDraw)

theorem late_writers_preserve_protected {Draw RuinNeighbors StarfishNeighbors RuinTag StarfishTag LightTag : Type}
    (drawInst : core.ops.function.FnMut Draw I32 I32)
    (ruinNeighborsInst : core.ops.function.Fn RuinNeighbors (Slice GenTile × Slice I32 × I32) Bool)
    (starfishNeighborsInst : core.ops.function.Fn StarfishNeighbors (Slice GenTile × I32) Bool)
    (ruinTagInst : core.ops.function.Fn RuinTag Unit String)
    (starfishTagInst : core.ops.function.Fn StarfishTag Unit String)
    (lightTagInst : core.ops.function.Fn LightTag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (width version tileCount ruinCount starfishCount : I32)
    (profile : placement.MapgenProfile) (draw : Draw) (valid : Draw → Prop)
    (ruinNeighbors : RuinNeighbors) (starfishNeighbors : StarfishNeighbors)
    (ruinTag : RuinTag) (starfishTag : StarfishTag) (lightTag : LightTag) (lightValue : String)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (map.length : Int) = tileCount.val) (hsettlements : (settlements.length : Int) = tileCount.val)
    (hvalid : valid draw)
    (hdraw : ∀ rng, valid rng → drawInst.call_mut rng tileCount ⦃ r =>
      (0 ≤ r.1.val ∧ r.1.val < tileCount.val) ∧ valid r.2 ⦄)
    (hruinNeighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < tileCount.val → ruinNeighborsInst.call ruinNeighbors (current, settlements, index) ⦃ _ => True ⦄)
    (hstarfishNeighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < tileCount.val → starfishNeighborsInst.call starfishNeighbors (current, index) ⦃ _ => True ⦄)
    (hruinTag : ruinTagInst.call ruinTag () ⦃ _ => True ⦄)
    (hstarfishTag : starfishTagInst.call starfishTag () ⦃ _ => True ⦄)
    (hlightTag : 114 ≤ version.val → lightTagInst.call lightTag () = .ok lightValue) :
    run drawInst ruinNeighborsInst starfishNeighborsInst ruinTagInst starfishTagInst lightTagInst map settlements
      width version tileCount ruinCount starfishCount draw ruinNeighbors starfishNeighbors ruinTag starfishTag lightTag ⦃ result =>
      result.1.length = map.length ∧ valid result.2 ∧
        ∀ pos, protectedAt map settlements width profile pos → result.1.val[pos]? = map.val[pos]? ⦄ := by
  unfold run
  apply WP.spec_bind (RuinPass.place_preserves_settled_tiles drawInst ruinNeighborsInst ruinTagInst map
    settlements tileCount ruinCount 0#i32 draw ruinNeighbors ruinTag valid hmap hsettlements
    hvalid hdraw hruinNeighbors hruinTag)
  rintro ⟨afterRuins, ruinDraw⟩ ⟨⟨hruinLength, hruinFrame⟩, hruinDraw⟩
  change afterRuins.length = map.length at hruinLength
  change valid ruinDraw at hruinDraw
  have hruinIndex (pos : Nat) (hprotected : protectedAt map settlements width profile pos) :
      afterRuins.val[pos]? = map.val[pos]? := by
    obtain ⟨cell, hpos, hstatus⟩ := hprotected.1
    exact hpos ▸ hruinFrame cell hstatus
  apply WP.spec_bind (Starfish.place_preserves_tagged drawInst starfishNeighborsInst starfishTagInst
    afterRuins tileCount starfishCount ruinDraw starfishNeighbors starfishTag valid
    (by simpa only [hruinLength] using hmap) hruinDraw hdraw
    (fun current index hlength hlo hhi => hstarfishNeighbors current index (hlength.trans hruinLength) hlo hhi)
    hstarfishTag)
  rintro ⟨afterStarfish, finalDraw⟩ ⟨hstarfishFrame, hfinalDraw⟩
  change Starfish.frame afterRuins afterStarfish at hstarfishFrame
  have hstarfishLength : afterStarfish.length = map.length := hstarfishFrame.1.trans hruinLength
  have hstarfishIndex (pos : Nat) (hprotected : protectedAt map settlements width profile pos) :
      afterStarfish.val[pos]? = map.val[pos]? := by
    obtain ⟨tile, htile, htag⟩ := hprotected.2.1
    have htaggedAfterRuins : afterRuins.val[pos]? = some tile := (hruinIndex pos hprotected).trans htile
    exact ((hstarfishFrame.2 pos).2 tile htaggedAfterRuins htag).trans htile.symm
  apply WP.spec_bind (LighthouseWrites.place_exact lightTagInst afterStarfish width version lightTag lightValue hw
    (by simpa only [hstarfishLength, htiles] using hmap) hlightTag)
  intro afterLights ⟨hlightLength, hbefore, hafter⟩
  apply (WP.spec_ok _).mpr
  refine ⟨hlightLength.trans hstarfishLength, hfinalDraw, ?_⟩
  intro pos hprotected
  suffices h : afterLights.val[pos]? = afterStarfish.val[pos]? by exact h.trans (hstarfishIndex pos hprotected)
  by_cases hversion : 114 ≤ version.val
  · obtain ⟨sites, _, hsites, hrecord⟩ := hafter hversion
    have hnot : pos ∉ sites.val.map Position := by
      intro hmem
      obtain ⟨index, hindex, hpos⟩ := List.mem_map.mp hmem
      obtain ⟨hboard, hcorner⟩ := hsites index hindex
      have hindexVal : Int.ofNat pos = index.val := hpos ▸ Int.toNat_of_nonneg hboard.1
      have hedge := hprotected.2.2
      rw [hindexVal, hcorner profile] at hedge
      contradiction
    simpa only [hnot, ite_false] using hrecord.2 pos
  · rw [hbefore (by omega)]

theorem phase_positions_are_protected {Draw : Type} (tileCount width : I32)
    (profile : placement.MapgenProfile) (phaseInput current : Slice GenTile) (land : Slice Bool)
    (phaseSettlements : Slice I32) (valid : Draw → Prop) (phaseOutput : Slice GenTile × Slice I32 × Draw)
    (hmap : (phaseInput.length : Int) = width.val * width.val)
    (hsettlements : (phaseSettlements.length : Int) = width.val * width.val)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile phaseInput land phaseSettlements valid phaseOutput)
    (hcarried : ∀ pos, newlyMarked phaseSettlements phaseOutput.2.1 pos →
      current.val[pos]? = phaseOutput.1.val[pos]?) :
    ∃ (initial remaining : alloc.vec.Vec I32) (chosen : List I32),
      remaining.val = [] ∧ PruningTrace profile width initial chosen remaining ∧
      recorded phaseInput finishedTile chosen phaseOutput.1 ∧
      recorded phaseSettlements (fun _ => 1#i32) chosen phaseOutput.2.1 ∧
      (∀ pos, pos ∈ chosen.map Position ↔ newlyMarked phaseSettlements phaseOutput.2.1 pos) ∧
      ∀ selected ∈ chosen,
        protectedAt current phaseOutput.2.1 width profile (Position selected) ∧
        current.val[Position selected]? = phaseOutput.1.val[Position selected]? := by
  obtain ⟨initial, remaining, chosen, _, hempty, htrace, _, _, hchosen, htiles, hstatuses, _⟩ := hphase
  have newly_exact (pos : Nat) : pos ∈ chosen.map Position ↔ newlyMarked phaseSettlements phaseOutput.2.1 pos := by
    constructor
    · intro hmem
      obtain ⟨index, hindex, rfl⟩ := List.mem_map.mp hmem
      obtain ⟨actual, tile, landAt, hvalue, _, _, haccepted⟩ := (hchosen index hindex).2.1
      have hzero : phaseSettlements.val[Position index]? = some 0#i32 := by
        simpa only [Position, hvalue] using haccepted.2.1
      refine ⟨hzero, ?_⟩
      rw [hstatuses.2, ite_eq_left hmem, hzero]
      rfl
    · intro ⟨hzero, hone⟩
      by_contra hnot
      rw [hstatuses.2, ite_eq_right hnot, hzero] at hone
      exact (by decide : (some 0#i32 : Option I32) ≠ some 1#i32) hone
  refine ⟨initial, remaining, chosen, hempty, htrace, htiles, hstatuses, newly_exact, ?_⟩
  intro selected hselected
  obtain ⟨hboard, heligible, _⟩ := hchosen selected hselected
  change 0 ≤ selected.val ∧ selected.val < width.val * width.val at hboard
  have hmapPos : Position selected < phaseInput.length := by unfold Position; omega
  have hsettPos : Position selected < phaseSettlements.length := by unfold Position; omega
  let cell : Fin phaseOutput.2.1.length := ⟨Position selected, by rw [hstatuses.1]; exact hsettPos⟩
  have hmem : Position selected ∈ chosen.map Position := List.mem_map_of_mem hselected
  have hstatus : phaseOutput.2.1.val[Position selected]? = some 1#i32 := ((newly_exact _).mp hmem).2
  have hpositive : 0 < (phaseOutput.2.1.val[cell.val]'cell.isLt).val := by
    change 0 < (phaseOutput.2.1.val[Position selected]'cell.isLt).val
    have heq : phaseOutput.2.1.val[Position selected]'cell.isLt = 1#i32 := by
      rw [List.getElem?_eq_getElem cell.isLt, Option.some.injEq] at hstatus
      exact hstatus
    rw [heq]
    decide
  let placed := finishedTile phaseInput.val[Position selected]
  have htag : placed.above = some "village" := rfl
  have hplaced : phaseOutput.1.val[Position selected]? = some placed := by
    rw [htiles.2, ite_eq_left hmem, List.getElem?_eq_getElem hmapPos]
    rfl
  have hcarry := hcarried (Position selected) ((newly_exact _).mp hmem)
  have hcurrent := hcarry.trans hplaced
  obtain ⟨actual, tile, landAt, hvalue, _, _, haccepted⟩ := heligible
  have hedge := haccepted.2.2.2.1
  have hposValue : Int.ofNat (Position selected) = selected.val := Int.toNat_of_nonneg hboard.1
  refine ⟨⟨⟨cell, rfl, hpositive⟩, ⟨placed, hcurrent, by simp [htag]⟩, ?_⟩, hcarry⟩
  simpa only [hvalue, hposValue] using hedge

theorem late_writers_preserve_selected
    {Draw PhaseDraw RuinNeighbors StarfishNeighbors RuinTag StarfishTag LightTag : Type}
    (drawInst : core.ops.function.FnMut Draw I32 I32)
    (ruinNeighborsInst : core.ops.function.Fn RuinNeighbors (Slice GenTile × Slice I32 × I32) Bool)
    (starfishNeighborsInst : core.ops.function.Fn StarfishNeighbors (Slice GenTile × I32) Bool)
    (ruinTagInst : core.ops.function.Fn RuinTag Unit String)
    (starfishTagInst : core.ops.function.Fn StarfishTag Unit String)
    (lightTagInst : core.ops.function.Fn LightTag Unit String)
    (map phaseInput : Slice GenTile) (land : Slice Bool) (phaseSettlements : Slice I32)
    (width version tileCount ruinCount starfishCount : I32) (profile : placement.MapgenProfile)
    (draw : Draw) (valid : Draw → Prop) (phaseValid : PhaseDraw → Prop)
    (phaseOutput : Slice GenTile × Slice I32 × PhaseDraw)
    (ruinNeighbors : RuinNeighbors) (starfishNeighbors : StarfishNeighbors)
    (ruinTag : RuinTag) (starfishTag : StarfishTag) (lightTag : LightTag) (lightValue : String)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (map.length : Int) = tileCount.val) (hphaseMap : (phaseInput.length : Int) = width.val * width.val)
    (hphaseSettlements : (phaseSettlements.length : Int) = width.val * width.val)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile phaseInput land phaseSettlements phaseValid phaseOutput)
    (hcarried : ∀ pos, newlyMarked phaseSettlements phaseOutput.2.1 pos →
      map.val[pos]? = phaseOutput.1.val[pos]?)
    (hvalid : valid draw)
    (hdraw : ∀ rng, valid rng → drawInst.call_mut rng tileCount ⦃ r =>
      (0 ≤ r.1.val ∧ r.1.val < tileCount.val) ∧ valid r.2 ⦄)
    (hruinNeighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < tileCount.val → ruinNeighborsInst.call ruinNeighbors (current, phaseOutput.2.1, index) ⦃ _ => True ⦄)
    (hstarfishNeighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < tileCount.val → starfishNeighborsInst.call starfishNeighbors (current, index) ⦃ _ => True ⦄)
    (hruinTag : ruinTagInst.call ruinTag () ⦃ _ => True ⦄)
    (hstarfishTag : starfishTagInst.call starfishTag () ⦃ _ => True ⦄)
    (hlightTag : 114 ≤ version.val → lightTagInst.call lightTag () = .ok lightValue) :
    run drawInst ruinNeighborsInst starfishNeighborsInst ruinTagInst starfishTagInst lightTagInst
      map phaseOutput.2.1 width version tileCount ruinCount starfishCount draw ruinNeighbors starfishNeighbors
      ruinTag starfishTag lightTag ⦃ result =>
      result.1.length = map.length ∧ valid result.2 ∧
        ∀ pos, newlyMarked phaseSettlements phaseOutput.2.1 pos → result.1.val[pos]? = phaseOutput.1.val[pos]? ⦄ := by
  obtain ⟨_, _, chosen, _, _, _, hstatuses, hmarked, hselected⟩ :=
    phase_positions_are_protected tileCount width profile phaseInput map land phaseSettlements phaseValid
      phaseOutput hphaseMap hphaseSettlements hphase hcarried
  have hsettlements : (phaseOutput.2.1.length : Int) = tileCount.val := by
    rw [hstatuses.1, hphaseSettlements, ← htiles]
  apply WP.spec_mono (late_writers_preserve_protected drawInst ruinNeighborsInst starfishNeighborsInst
    ruinTagInst starfishTagInst lightTagInst map phaseOutput.2.1 width version tileCount ruinCount starfishCount
    profile draw valid ruinNeighbors starfishNeighbors ruinTag starfishTag lightTag lightValue hw htiles hmap
    hsettlements hvalid hdraw hruinNeighbors hstarfishNeighbors hruinTag hstarfishTag hlightTag)
  intro result ⟨hlen, hrng, hframe⟩
  refine ⟨hlen, hrng, ?_⟩
  intro pos hnew
  obtain ⟨index, hindex, rfl⟩ := List.mem_map.mp ((hmarked pos).mpr hnew)
  obtain ⟨hprotected, hsame⟩ := hselected index hindex
  exact (hframe _ hprotected).trans hsame

#print axioms late_writers_preserve_protected
#print axioms phase_positions_are_protected
#print axioms late_writers_preserve_selected

end AsymmetricTail
