import CapitalFairnessRng
import PrimaryTrimSquare
import SettlementResourceProof
import StartingResourceRng
import BoardVillagePlacementProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.dotnet_rng polyfish.mapgen PolyfishGeometry PolyfishVillagePruning PolyfishRandom VillageWrites

namespace EarlyResourceCarry

structure StartingJob (Tag : Type) where
  center : I32
  needed : I32
  terrain : types.TerrainType
  tag : Tag

structure FairnessJob (Tag : Type) where
  center : I32
  score : I32
  maximum : I32
  terrain : types.TerrainType
  tag : Tag

structure TrimJob (Match : Type) where
  center : I32
  matcher : Match

abbrev State := Slice GenTile × DotNetRandom

def newlyMarked (before after : Slice I32) (pos : Nat) : Prop :=
  before.val[pos]? = some 0#i32 ∧ after.val[pos]? = some 1#i32

def positiveCenters (settlements : Slice I32) : List Int :=
  ((List.range settlements.length).filter (fun pos =>
    settlements.val[pos]?.any (fun status => decide (0 < status.val)))).map Int.ofNat

def markedCapital (settlements : Slice I32) (center : I32) : Prop :=
  ∃ cell : Fin settlements.length,
    center.val = Int.ofNat cell.val ∧ settlements.val[cell.val]'cell.isLt = 2#i32

private def productionDraw : core.ops.function.FnMut DotNetRandom Usize Usize where
  FnOnceInst := {call_once := fun rng len => Prod.fst <$> OuterVillage.nextIndex rng len}
  call_mut := OuterVillage.nextIndex

private def startStep {Tag : Type} (makeTag : core.ops.function.Fn Tag Unit String) (width : I32)
    (job : StartingJob Tag) (state : State) : Result State := do
  let sites ← functions.get_square_indices job.center 1#i32 width
  starting_resources.place_drylands_from_square productionDraw makeTag state.1 sites.slice
    job.center job.needed job.terrain state.2 job.tag

def visitStep {Choice : Type} (choose : core.ops.function.FnMut Choice (Bool × types.TerrainType) (Option String))
    (prepare : Slice GenTile → I32 → DotNetRandom → Result Choice) (rngOf : Choice → DotNetRandom)
    (width center : I32) (state : State) : Result State := do
  let before ← prepare state.1 center state.2
  let (board, after) ← resources.visit_settlement choose state.1 center width before
  ok (board, rngOf after)

private def fairnessStep {Tag : Type} (makeTag : core.ops.function.Fn Tag Unit String) (width : I32)
    (job : FairnessJob Tag) (state : State) : Result State := do
  let (rng, board) ← fairness.inject CapitalFairness.productionDraw makeTag state.1 job.center width
    job.score job.maximum job.terrain state.2 () job.tag
  ok (board, rng)

private def trimStep {Match : Type} (matchInst : core.ops.function.Fn Match (Option String) Bool) (width : I32)
    (job : TrimJob Match) (state : State) : Result State := do
  let (rng, board) ← trim_resources.trim_primary matchInst CapitalFairness.productionDraw state.1
    job.center width job.matcher state.2 ()
  ok (board, rng)

def runJobs {Job : Type} (step : Job → State → Result State) : List Job → State → Result State
  | [], state => ok state
  | job :: rest, state => do
    let updated ← step job state
    runJobs step rest updated

def run {StartTag Choice FairTag Match : Type}
    (startTag : core.ops.function.Fn StartTag Unit String)
    (choose : core.ops.function.FnMut Choice (Bool × types.TerrainType) (Option String))
    (fairTag : core.ops.function.Fn FairTag Unit String)
    (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (prepare : Slice GenTile → I32 → DotNetRandom → Result Choice) (rngOf : Choice → DotNetRandom)
    (width : I32) (starting : List (StartingJob StartTag)) (centers : List I32)
    (fairnessJobs : List (FairnessJob FairTag)) (trimJobs : List (TrimJob Match)) (state : State) : Result State := do
  let afterStart ← runJobs (startStep startTag width) starting state
  let afterVisits ← runJobs (visitStep choose prepare rngOf width) centers afterStart
  let afterFairness ← runJobs (fairnessStep fairTag width) fairnessJobs afterVisits
  runJobs (trimStep matchInst width) trimJobs afterFairness

private theorem runJobs_preserves {Job : Type} (step : Job → State → Result State) (jobs : List Job)
    (state : State) (inv : State → Prop) (hstate : inv state)
    (hstep : ∀ job ∈ jobs, ∀ current, inv current → step job current ⦃ inv ⦄) :
    runJobs step jobs state ⦃ inv ⦄ := by
  induction jobs generalizing state with
  | nil => exact (WP.spec_ok _).mpr hstate
  | cons job rest ih =>
    unfold runJobs
    apply WP.spec_bind (hstep job List.mem_cons_self state hstate)
    intro next hnext
    exact ih next hnext (fun task ht current hv => hstep task (List.mem_cons_of_mem _ ht) current hv)

private theorem distance_of_site (center radius width site : Int) (hw : 0 < width)
    (hr : 0 ≤ radius) (hsite : site ∈ squareSites center radius width) :
    distance site center width ≤ radius := by
  obtain ⟨y, x, hy, hx, hylo, hyhi, hxlo, hxhi, rfl⟩ :=
    (mem_squareSites center radius width site hr).mp hsite
  have hcolumn : (y * width + x) % width = x := by
    rw [Int.add_comm]
    simp [Int.emod_eq_of_lt hx.1 hx.2]
  have hrow : (y * width + x) / width = y := by
    rw [Int.add_comm, Int.mul_comm y width, Int.add_mul_ediv_left _ _ (by omega : width ≠ 0),
      Int.ediv_eq_zero_of_lt hx.1 hx.2, zero_add]
  unfold distance
  rw [hcolumn, hrow]
  exact max_le (abs_le.mpr ⟨by omega, by omega⟩) (abs_le.mpr ⟨by omega, by omega⟩)

private theorem mark_in_trace (before after : Slice I32) (chosen : List I32)
    (hrecord : recorded before (fun _ => 1#i32) chosen after) (pos : Nat)
    (hmark : newlyMarked before after pos) : pos ∈ chosen.map Position := by
  by_contra hnot
  obtain ⟨h0, h1⟩ := hmark
  rw [hrecord.2, ite_eq_right hnot, h0] at h1
  exact (by decide : (some 0#i32 : Option I32) ≠ some 1#i32) h1

theorem phase_carry {PhaseDraw StartTag Choice FairTag Match : Type}
    (startTag : core.ops.function.Fn StartTag Unit String)
    (choose : core.ops.function.FnMut Choice (Bool × types.TerrainType) (Option String))
    (fairTag : core.ops.function.Fn FairTag Unit String)
    (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (prepare : Slice GenTile → I32 → DotNetRandom → Result Choice) (rngOf : Choice → DotNetRandom)
    (tileCount width : I32) (profile : placement.MapgenProfile) (phaseInput : Slice GenTile)
    (land : Slice Bool) (phaseSettlements : Slice I32) (phaseValid : PhaseDraw → Prop)
    (phaseOutput : Slice GenTile × Slice I32 × PhaseDraw) (rng : DotNetRandom)
    (starting : List (StartingJob StartTag)) (centers : List I32)
    (fairnessJobs : List (FairnessJob FairTag)) (trimJobs : List (TrimJob Match))
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (phaseInput.length : Int) = tileCount.val) (hsettlements : (phaseSettlements.length : Int) = tileCount.val)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile phaseInput land phaseSettlements phaseValid phaseOutput)
    (hvalid : Valid rng)
    (hstarting : ∀ job ∈ starting, on_board width job.center ∧ startTag.call job.tag () ⦃ _ => True ⦄)
    (hcenterOrder : centers.map IScalar.val = positiveCenters phaseOutput.2.1)
    (hprepare : ∀ board center state, board.length = phaseInput.length → on_board width center → Valid state →
      prepare board center state ⦃ prep => rngOf prep = state ⦄)
    (hchoose : ∀ state inner terrain, Valid (rngOf state) →
      choose.call_mut state (inner, terrain) ⦃ r => Valid (rngOf r.2) ⦄)
    (hfair : ∀ job ∈ fairnessJobs, on_board width job.center ∧ markedCapital phaseSettlements job.center ∧
      job.score.val ≤ I32.max - 4 ∧ job.maximum.val < I32.max ∧ fairTag.call job.tag () ⦃ _ => True ⦄)
    (htrim : ∀ job ∈ trimJobs, on_board width job.center ∧ markedCapital phaseSettlements job.center ∧
      ∀ tag, matchInst.call job.matcher tag ⦃ _ => True ⦄) :
    run startTag choose fairTag matchInst prepare rngOf width starting centers fairnessJobs trimJobs
      (phaseOutput.1, rng) ⦃ result =>
      result.1.length = phaseInput.length ∧ Valid result.2 ∧
        ∀ pos, newlyMarked phaseSettlements phaseOutput.2.1 pos → result.1.val[pos]? = phaseOutput.1.val[pos]? ⦄ := by
  obtain ⟨initial, remaining, chosen, _, hempty, htrace, _, _, hchosen, htilesWritten, hmarks, _⟩ := hphase
  let inv (state : State) : Prop := state.1.length = phaseInput.length ∧ Valid state.2 ∧
    ∀ pos, newlyMarked phaseSettlements phaseOutput.2.1 pos → state.1.val[pos]? = phaseOutput.1.val[pos]?
  have htagged (pos : Nat) (hmark : newlyMarked phaseSettlements phaseOutput.2.1 pos) :
      ResourceVisit.occupiedAt phaseOutput.1 pos := by
    have hmem := mark_in_trace phaseSettlements phaseOutput.2.1 chosen hmarks pos hmark
    obtain ⟨index, hindex, hpos⟩ := List.mem_map.mp hmem
    have hi := (hchosen index hindex).1
    change 0 ≤ index.val ∧ index.val < width.val * width.val at hi
    change index.val.toNat = pos at hpos
    have hin : pos < phaseInput.length := by omega
    have hread := htilesWritten.2 pos
    rw [ite_eq_left hmem, List.getElem?_eq_getElem hin] at hread
    exact ⟨finishedTile phaseInput.val[pos], hread, by rfl⟩
  have houtside (pos : Nat) (hmark : newlyMarked phaseSettlements phaseOutput.2.1 pos)
      (center : I32) (hc : markedCapital phaseSettlements center) (radius : Int) (hr : 0 ≤ radius ∧ radius ≤ 2) :
      Int.ofNat pos ∉ squareSites center.val radius width.val := by
    intro hsite
    obtain ⟨capital, hcenter, hstatus⟩ := hc
    have hmem := mark_in_trace phaseSettlements phaseOutput.2.1 chosen hmarks pos hmark
    obtain ⟨index, hindex, hpos⟩ := List.mem_map.mp hmem
    have hi := (hchosen index hindex).1.1
    have hvalue : Int.ofNat pos = index.val := hpos ▸ Int.toNat_of_nonneg hi
    have hspace := (hchosen index hindex).2.2 capital hstatus
    have hdist := distance_of_site center.val radius width.val (Int.ofNat pos) hw.1 hr.1 hsite
    rw [hvalue, hcenter] at hdist
    omega
  have hcenters : ∀ center ∈ centers, on_board width center := by
    intro center hcenter
    have hmem : center.val ∈ positiveCenters phaseOutput.2.1 :=
      hcenterOrder ▸ List.mem_map_of_mem hcenter
    unfold positiveCenters at hmem
    obtain ⟨pos, hpos, hEq⟩ := List.mem_map.mp hmem
    have hin := List.mem_range.mp (List.mem_filter.mp hpos).1
    rw [hmarks.1] at hin
    change (pos : Int) = center.val at hEq
    change 0 ≤ center.val ∧ center.val < width.val * width.val
    rw [← hEq]
    exact ⟨by omega, by omega⟩
  have hinv : inv (phaseOutput.1, rng) := ⟨htilesWritten.1, hvalid, fun _ _ => rfl⟩
  have hstart_step : ∀ job ∈ starting, ∀ current, inv current → startStep startTag width job current ⦃ inv ⦄ := by
    intro job hjob current ⟨hlen, hv, hcarry⟩
    obtain ⟨hc, htag⟩ := hstarting job hjob
    unfold startStep
    apply WP.spec_mono (StartingResources.radius_one_seeded startTag current.1 job.center width job.needed
      job.terrain current.2 job.tag hv htag hw hc (by simpa only [hlen, htiles] using hmap))
    intro result ⟨hresultLen, hframe, hresultValid⟩
    refine ⟨hresultLen.trans hlen, hresultValid, ?_⟩
    intro pos hmark
    obtain ⟨tile, htile, hhasTag⟩ := htagged pos hmark
    exact (hframe pos (Or.inr (Or.inr ⟨tile, (hcarry pos hmark).trans htile, hhasTag⟩))).trans (hcarry pos hmark)
  have hvisit_step : ∀ center ∈ centers, ∀ current, inv current → visitStep choose prepare rngOf width center current ⦃ inv ⦄ := by
    intro center hcenter current ⟨hlen, hv, hcarry⟩
    have hc := hcenters center hcenter
    unfold visitStep
    apply WP.spec_bind (hprepare current.1 center current.2 hlen hc hv)
    intro prep hprep
    apply WP.spec_bind (SettlementResource.visit_settlement_preserves choose current.1 center width prep
      (fun state => Valid (rngOf state)) hw hc (by simpa only [hlen, htiles] using hmap)
      (by rw [hprep]; exact hv) hchoose)
    rintro ⟨board, next⟩ ⟨hresultLen, hresultValid, hframe⟩
    apply (WP.spec_ok _).mpr
    refine ⟨hresultLen.trans hlen, hresultValid, ?_⟩
    intro pos hmark
    obtain ⟨tile, htile, hhasTag⟩ := htagged pos hmark
    exact ((hframe pos).2 ⟨tile, (hcarry pos hmark).trans htile, hhasTag⟩).trans (hcarry pos hmark)
  have hfair_step : ∀ job ∈ fairnessJobs, ∀ current, inv current → fairnessStep fairTag width job current ⦃ inv ⦄ := by
    intro job hjob current ⟨hlen, hv, hcarry⟩
    obtain ⟨hc, hcap, hscore, hmax, htag⟩ := hfair job hjob
    unfold fairnessStep
    apply WP.spec_bind (CapitalFairness.inject_seeded fairTag current.1 job.center width job.score job.maximum
      job.terrain current.2 job.tag hw hc (by simpa only [hlen, htiles] using hmap) hscore hmax hv htag)
    rintro ⟨rng, board⟩ ⟨hframe, hvalidResult⟩
    apply (WP.spec_ok _).mpr
    refine ⟨hframe.1.trans hlen, hvalidResult, ?_⟩
    intro pos hmark
    exact (hframe.2 pos (houtside pos hmark job.center hcap 2 (by decide))).trans (hcarry pos hmark)
  have htrim_step : ∀ job ∈ trimJobs, ∀ current, inv current → trimStep matchInst width job current ⦃ inv ⦄ := by
    intro job hjob current ⟨hlen, hv, hcarry⟩
    obtain ⟨hc, hcap, hmatching⟩ := htrim job hjob
    have hmatch (pos : Nat) (_ : (pos : Int) ∈ squareSites job.center.val 1 width.val) (tile : GenTile)
        (_ : current.1.val[pos]? = some tile) : matchInst.call job.matcher tile.above ⦃ b => b = true → True ⦄ :=
      WP.spec_mono (hmatching tile.above) (fun _ _ _ => trivial)
    unfold trimStep
    apply WP.spec_bind (PrimaryTrim.trim_preserves matchInst CapitalFairness.productionDraw current.1 job.center width
      job.matcher current.2 Valid (fun _ => True) hw hc (by simpa only [hlen, htiles] using hmap)
      hv CapitalFairness.productionDraw_valid hmatch)
    rintro ⟨rng, board⟩ ⟨hframe, hvalidResult⟩
    apply (WP.spec_ok _).mpr
    refine ⟨hframe.1.trans hlen, hvalidResult, ?_⟩
    intro pos hmark
    exact (hframe.2 pos (fun h => houtside pos hmark job.center hcap 1 (by decide) h.1)).trans (hcarry pos hmark)
  unfold run
  apply WP.spec_bind (runJobs_preserves (startStep startTag width) starting _ inv hinv hstart_step)
  intro afterStart hafterStart
  apply WP.spec_bind (runJobs_preserves (visitStep choose prepare rngOf width) centers _ inv hafterStart hvisit_step)
  intro afterVisits hafterVisits
  apply WP.spec_bind (runJobs_preserves (fairnessStep fairTag width) fairnessJobs _ inv hafterVisits hfair_step)
  intro afterFairness hafterFairness
  exact runJobs_preserves (trimStep matchInst width) trimJobs _ inv hafterFairness htrim_step

#print axioms phase_carry

end EarlyResourceCarry
