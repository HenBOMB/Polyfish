import PostSettlementTrim
import PostSettlementScores

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.dotnet_rng PolyfishGeometry PolyfishVillagePruning PolyfishRandom
open PostSettlementFrames

namespace PostSettlementCarry

theorem apply_fairness_carries (map : Slice GenTile) (capitals : Slice I32) (width : I32)
    (rng : DotNetRandom) (selectedCell : Nat → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hmap : (map.length : Int) = width.val * width.val)
    (hvalid : Valid rng) (fits : PostSettlementScores.tagsFit map)
    (hcenters : ∀ center ∈ capitals.val, on_board width center ∧
      ∀ pos, selectedCell pos → Int.ofNat pos ∉ squareSites center.val 2 width.val) :
    post_settlement.apply_fairness PostSettlementOrder.draw map capitals width rng () ⦃ carries map selectedCell ⦄ := by
  by_cases single : capitals.len ≤ 1#usize
  · simp only [post_settlement.apply_fairness, single, ite_true, WP.spec_ok]
    exact ⟨rfl, hvalid, fun _ _ => rfl⟩
  rw [PostSettlementOrder.fairness_snapshot_before_writes map capitals width rng single]
  apply WP.spec_bind (PostSettlementScores.snapshot_scores_bounded map capitals width hw hmap
    (fun center hmember => (hcenters center hmember).1) fits)
  intro scores ⟨keys, bounds⟩
  have lengthEq : scores.length = capitals.length := by simpa using congrArg List.length keys
  have zero : (0#usize).val < scores.length := by
    have nonempty : (1#usize).val < capitals.len.val := by simpa [UScalar.le_equiv] using single
    rw [lengthEq]
    scalar_tac
  apply WP.spec_bind (alloc.vec.Vec.index_usize_spec scores 0#usize zero)
  rintro ⟨center, score⟩ hit
  have first : scores.val[0]? = some (center, score) := by
    change scores.val[(0#usize).val]? = some (center, score)
    rw [hit, List.getElem?_eq_getElem zero]
  apply WP.spec_bind (PostSettlementOrder.maximum_of_scores scores center score first)
  intro maximum ⟨witness, _⟩
  obtain ⟨pair, member, scoreEq⟩ := List.mem_map.mp witness
  have maxBound : maximum.val < I32.max := by
    rw [← scoreEq]
    have pairBound := (bounds pair member).2
    scalar_tac
  apply fairness_loop_carries map width rng scores 0#usize maximum selectedCell hw hmap hvalid maxBound
  intro entry member
  have cap : entry.1 ∈ scores.val.map Prod.fst := List.mem_map_of_mem member
  rw [keys] at cap
  obtain ⟨within, outside⟩ := hcenters entry.1 cap
  exact ⟨within, by have := (bounds entry member).2; scalar_tac, outside⟩

#print axioms apply_fairness_carries

def fairnessThenTrim (map : Slice GenTile) (capitals : Slice I32) (width : I32)
    (rng : DotNetRandom) : Result BoardState := do
  let (nextRng, updated) ← post_settlement.apply_fairness PostSettlementOrder.draw map capitals width rng ()
  post_settlement.trim_all PostSettlementOrder.draw updated capitals width nextRng ()

def TrimTagsAfterFairness (map : Slice GenTile) (capitals : Slice I32) (width : I32)
    (rng : DotNetRandom) : Prop :=
  ∀ afterFairness : BoardState,
    post_settlement.apply_fairness PostSettlementOrder.draw map capitals width rng () = ok afterFairness →
    ∀ current, PostSettlementTrim.Reached capitals width (afterFairness.2, afterFairness.1, 0#usize) current →
      PostSettlementTrim.tagsFit current.1

theorem fairness_then_trim_carries (map : Slice GenTile) (capitals : Slice I32) (width : I32)
    (rng : DotNetRandom) (selectedCell : Nat → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hmap : (map.length : Int) = width.val * width.val)
    (hvalid : Valid rng) (fits : PostSettlementScores.tagsFit map)
    (hcenters : ∀ center ∈ capitals.val, on_board width center ∧
      ∀ pos, selectedCell pos → ∀ radius : Int, 0 ≤ radius → radius ≤ 2 →
        Int.ofNat pos ∉ squareSites center.val radius width.val)
    (trimTags : TrimTagsAfterFairness map capitals width rng) :
    fairnessThenTrim map capitals width rng ⦃ carries map selectedCell ⦄ := by
  have fair := apply_fairness_carries map capitals width rng selectedCell hw hmap hvalid fits
    (fun center hmember => ⟨(hcenters center hmember).1,
      fun pos selected => (hcenters center hmember).2 pos selected 2 (by decide) (by decide)⟩)
  obtain ⟨⟨fairRng, fairMap⟩, exactFair, lengthEq, validFair, fairFrame⟩ :=
    PostSettlementTrim.succeeds _ _ fair
  unfold fairnessThenTrim
  rw [exactFair, bind_ok]
  apply WP.spec_mono (PostSettlementTrim.trim_all_carries fairMap capitals width fairRng selectedCell hw
    (by simpa only [lengthEq] using hmap) validFair
    (fun center hmember => ⟨(hcenters center hmember).1,
      fun pos selected => (hcenters center hmember).2 pos selected 1 (by decide) (by decide)⟩)
    (trimTags (fairRng, fairMap) exactFair))
  rintro result ⟨trimLength, validTrim, trimFrame⟩
  exact ⟨trimLength.trans lengthEq, validTrim, fun pos selected =>
    (trimFrame pos selected).trans (fairFrame pos selected)⟩

#print axioms fairness_then_trim_carries

def throughTrim (map : Slice GenTile) (settlements capitals : Slice I32) (tileCount width : I32)
    (rng : DotNetRandom) : Result BoardState := do
  let (afterVisit, nextRng) ← settlement_resources.visit_all_concrete map settlements tileCount width rng
  fairnessThenTrim afterVisit capitals width nextRng

private theorem after_visits_tags_fit {initial visited : Slice GenTile}
    (validTags : SettlementResourceLoop.representableTags initial)
    (writtenTags : ResourceVisit.tagsFrom initial visited SettlementResourceLoop.allowedTag) :
    PostSettlementScores.tagsFit visited := by
  intro tile member tag memberTag
  obtain ⟨index, inBoard⟩ := List.getElem?_of_mem member
  have onTile : tile.above = some tag := by simpa [Option.mem_def] using memberTag
  rcases writtenTags index tile inBoard tag onTile with existed | generated
  · cases prior : initial.val[index]? with
    | none => simp [prior] at existed
    | some old => exact validTags old (List.mem_of_getElem? prior) tag (by simpa [prior] using existed)
  · simp only [SettlementResourceLoop.allowedTag, List.mem_cons, List.not_mem_nil, or_false] at generated
    rcases generated with rfl | rfl | rfl | rfl | rfl | rfl <;>
      exact Nat.le_trans (by decide +kernel : _ ≤ 6) (by scalar_tac)

theorem concrete_visits_fairness_and_trim (map : Slice GenTile) (settlements capitals : Slice I32)
    (tileCount width : I32) (rng : DotNetRandom) (selectedCell : Nat → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hsettlements : (settlements.length : Int) = tileCount.val) (hmap : (map.length : Int) = tileCount.val)
    (hvalid : Valid rng) (fits : SettlementResourceLoop.representableTags map)
    (occupied : ∀ pos, selectedCell pos → ResourceVisit.occupiedAt map pos)
    (hcenters : ∀ center ∈ capitals.val, on_board width center ∧
      ∀ pos, selectedCell pos → ∀ radius : Int, 0 ≤ radius → radius ≤ 2 →
        Int.ofNat pos ∉ squareSites center.val radius width.val)
    (trimTags : ∀ afterVisit,
      settlement_resources.visit_all_concrete map settlements tileCount width rng = ok afterVisit →
      TrimTagsAfterFairness afterVisit.1 capitals width afterVisit.2) :
    throughTrim map settlements capitals tileCount width rng ⦃ carries map selectedCell ⦄ := by
  have visit := SettlementResourceBridge.visit_all_carry map settlements tileCount width rng
    hvalid hw htiles hsettlements hmap fits
  obtain ⟨⟨visitMap, visitRng⟩, exactVisit, hlength, validVisit, tags, unchanged, _⟩ :=
    PostSettlementTrim.succeeds _ _ visit
  unfold throughTrim
  rw [exactVisit, bind_ok]
  apply WP.spec_mono (fairness_then_trim_carries visitMap capitals width visitRng selectedCell hw
    (by simpa only [hlength, htiles] using hmap) validVisit (after_visits_tags_fit fits tags) hcenters
    (trimTags (visitMap, visitRng) exactVisit))
  rintro result ⟨trimLength, validTrim, trimFrame⟩
  exact ⟨trimLength.trans hlength, validTrim, fun pos selected =>
    (trimFrame pos selected).trans ((unchanged pos).2 (occupied pos selected))⟩

theorem captured_run_through_trim (late : PostSettlementOrder.Late)
    (map : Slice GenTile) (settlements capitals : Slice I32) (land : Slice Bool)
    (tileCount width : I32) (mapSize : types.MapSize) (mapType : types.MapType)
    (version : I32) (shapeWater : Bool) (rng : DotNetRandom) :
    post_settlement.run settlement_resources.visit_all_concrete late
      map settlements capitals land tileCount width mapSize mapType version shapeWater rng = (do
        let (trimRng, trimmed) ← throughTrim map settlements capitals tileCount width rng
        let (afterLate, lateRng) ← late trimmed settlements land tileCount width mapSize mapType version shapeWater trimRng
        ok (lateRng, afterLate)) := by
  rw [PostSettlementOrder.exact_order]
  simp only [throughTrim, fairnessThenTrim, Std.bind_assoc]
  apply congrArg (Aeneas.Std.bind (settlement_resources.visit_all_concrete map settlements tileCount width rng))
  funext ⟨afterVisit, visitRng⟩
  exact (Std.bind_assoc _ _ _).symm

#print axioms concrete_visits_fairness_and_trim
#print axioms captured_run_through_trim

private theorem distance_of_site (center radius width site : Int) (positive : 0 < width)
    (nonnegative : 0 ≤ radius) (member : site ∈ squareSites center radius width) :
    distance site center width ≤ radius := by
  obtain ⟨y, x, _, hx, hylo, hyhi, hxlo, hxhi, rfl⟩ :=
    (mem_squareSites center radius width site nonnegative).mp member
  have column : (y * width + x) % width = x := by
    rw [Int.add_comm]
    simp [Int.emod_eq_of_lt hx.1 hx.2]
  have row : (y * width + x) / width = y := by
    rw [Int.add_comm, Int.mul_comm y width, Int.add_mul_ediv_left _ _ (by omega : width ≠ 0),
      Int.ediv_eq_zero_of_lt hx.1 hx.2, zero_add]
  unfold distance
  rw [column, row]
  exact max_le (abs_le.mpr ⟨by omega, by omega⟩) (abs_le.mpr ⟨by omega, by omega⟩)

theorem newly_marked_villages_through_trim {PhaseDraw : Type}
    (map : Slice GenTile) (phaseInput : Slice GenTile) (land : Slice Bool) (before capitals : Slice I32)
    (tileCount width : I32) (profile : placement.MapgenProfile) (rng : DotNetRandom)
    (phaseValid : PhaseDraw → Prop) (phaseOutput : Slice GenTile × Slice I32 × PhaseDraw)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hsettlements : (phaseOutput.2.1.length : Int) = tileCount.val) (hmap : (map.length : Int) = tileCount.val)
    (hphaseInput : (phaseInput.length : Int) = tileCount.val)
    (hvalid : Valid rng) (fits : SettlementResourceLoop.representableTags map)
    (prior : BoardVillagePlacement.phaseResult tileCount width profile phaseInput land before phaseValid phaseOutput)
    (selectedAtEntry : ∀ pos, EarlyResourceCarry.newlyMarked before phaseOutput.2.1 pos →
      map.val[pos]? = phaseOutput.1.val[pos]?)
    (capitalMarkers : ∀ center ∈ capitals.val, EarlyResourceCarry.markedCapital before center)
    (trimTags : ∀ afterVisit,
      settlement_resources.visit_all_concrete map phaseOutput.2.1 tileCount width rng = ok afterVisit →
      TrimTagsAfterFairness afterVisit.1 capitals width afterVisit.2) :
    throughTrim map phaseOutput.2.1 capitals tileCount width rng ⦃ result =>
      result.2.length = map.length ∧ Valid result.1 ∧
      ∀ pos, EarlyResourceCarry.newlyMarked before phaseOutput.2.1 pos →
        result.2.val[pos]? = phaseOutput.1.val[pos]? ⦄ := by
  obtain ⟨_, _, chosen, _, _, _, _, _, chosenProps, tilesWritten, marks, _⟩ := prior
  have chosenMark (pos : Nat) (marked : EarlyResourceCarry.newlyMarked before phaseOutput.2.1 pos) :
      pos ∈ chosen.map VillageWrites.Position := by
    by_contra absent
    obtain ⟨old, new⟩ := marked
    rw [marks.2 pos, ite_eq_right absent, old] at new
    exact (by decide : (some 0#i32 : Option I32) ≠ some 1#i32) new
  have occupied (pos : Nat) (marked : EarlyResourceCarry.newlyMarked before phaseOutput.2.1 pos) :
      ResourceVisit.occupiedAt map pos := by
    have chosenCell := chosenMark pos marked
    obtain ⟨index, inList, indexEq⟩ := List.mem_map.mp chosenCell
    have onBoard := (chosenProps index inList).1
    have inRange : pos < phaseInput.length := by
      change index.val.toNat = pos at indexEq
      change 0 ≤ index.val ∧ index.val < width.val * width.val at onBoard
      omega
    have written := tilesWritten.2 pos
    rw [ite_eq_left chosenCell, List.getElem?_eq_getElem inRange] at written
    exact ⟨VillageWrites.finishedTile phaseInput.val[pos], (selectedAtEntry pos marked).trans written, by rfl⟩
  have centers (center : I32) (inList : center ∈ capitals.val) : on_board width center ∧
      ∀ pos, EarlyResourceCarry.newlyMarked before phaseOutput.2.1 pos → ∀ radius : Int,
        0 ≤ radius → radius ≤ 2 → Int.ofNat pos ∉ squareSites center.val radius width.val := by
    obtain ⟨capital, equals, status⟩ := capitalMarkers center inList
    have below : capital.val < before.length := capital.isLt
    have sizes := marks.1
    have onBoard : on_board width center := by
      change 0 ≤ center.val ∧ center.val < width.val * width.val
      change center.val = (capital.val : Int) at equals
      omega
    refine ⟨onBoard, ?_⟩
    intro pos marked radius nonnegative atMost inSquare
    obtain ⟨chosenIndex, chosenMember, atPos⟩ := List.mem_map.mp (chosenMark pos marked)
    have nonnegativeIndex := (chosenProps chosenIndex chosenMember).1.1
    have slotFits : Int.ofNat pos = chosenIndex.val := by
      change chosenIndex.val.toNat = pos at atPos
      exact atPos ▸ Int.toNat_of_nonneg nonnegativeIndex
    have distant := (chosenProps chosenIndex chosenMember).2.2 capital status
    have near := distance_of_site center.val radius width.val (Int.ofNat pos) hw.1 nonnegative inSquare
    rw [slotFits, equals] at near
    omega
  apply WP.spec_mono (concrete_visits_fairness_and_trim map phaseOutput.2.1 capitals tileCount width rng
    (EarlyResourceCarry.newlyMarked before phaseOutput.2.1) hw htiles hsettlements hmap hvalid fits occupied centers trimTags)
  rintro result ⟨lengthEq, valid, frame⟩
  exact ⟨lengthEq, valid, fun pos marked => (frame pos marked).trans (selectedAtEntry pos marked)⟩

#print axioms newly_marked_villages_through_trim

end PostSettlementCarry
