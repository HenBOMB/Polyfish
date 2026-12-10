import EarlyResourceCarry
import SettlementCentersProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.dotnet_rng polyfish.mapgen PolyfishRandom PolyfishVillagePruning

namespace EarlyResourceSchedule

theorem phase_carry {PhaseDraw StartTag Choice FairTag Match : Type}
    (startTag : core.ops.function.Fn StartTag Unit String)
    (choose : core.ops.function.FnMut Choice (Bool × types.TerrainType) (Option String))
    (fairTag : core.ops.function.Fn FairTag Unit String)
    (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (prepare : Slice GenTile → I32 → DotNetRandom → Result Choice) (rngOf : Choice → DotNetRandom)
    (tileCount width : I32) (profile : placement.MapgenProfile) (phaseInput : Slice GenTile)
    (land : Slice Bool) (phaseSettlements : Slice I32) (phaseValid : PhaseDraw → Prop)
    (phaseOutput : Slice GenTile × Slice I32 × PhaseDraw) (rng : DotNetRandom)
    (starting : List (EarlyResourceCarry.StartingJob StartTag))
    (fairnessJobs : List (EarlyResourceCarry.FairnessJob FairTag))
    (trimJobs : List (EarlyResourceCarry.TrimJob Match))
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (phaseInput.length : Int) = tileCount.val)
    (hsettlements : (phaseSettlements.length : Int) = tileCount.val)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile phaseInput land phaseSettlements
      phaseValid phaseOutput)
    (hvalid : Valid rng)
    (hstarting : ∀ job ∈ starting, on_board width job.center ∧ startTag.call job.tag () ⦃ _ => True ⦄)
    (hprepare : ∀ board center state, board.length = phaseInput.length → on_board width center → Valid state →
      prepare board center state ⦃ prep => rngOf prep = state ⦄)
    (hchoose : ∀ state inner terrain, Valid (rngOf state) →
      choose.call_mut state (inner, terrain) ⦃ r => Valid (rngOf r.2) ⦄)
    (hfair : ∀ job ∈ fairnessJobs, on_board width job.center ∧
      EarlyResourceCarry.markedCapital phaseSettlements job.center ∧ job.score.val ≤ I32.max - 4 ∧
      job.maximum.val < I32.max ∧ fairTag.call job.tag () ⦃ _ => True ⦄)
    (htrim : ∀ job ∈ trimJobs, on_board width job.center ∧
      EarlyResourceCarry.markedCapital phaseSettlements job.center ∧
      ∀ tag, matchInst.call job.matcher tag ⦃ _ => True ⦄) :
    (do
      let centers ← settlement_centers.collect tileCount phaseOutput.2.1
      EarlyResourceCarry.run startTag choose fairTag matchInst prepare rngOf width starting centers.val
        fairnessJobs trimJobs (phaseOutput.1, rng)) ⦃ result =>
      result.1.length = phaseInput.length ∧ Valid result.2 ∧
        ∀ pos, EarlyResourceCarry.newlyMarked phaseSettlements phaseOutput.2.1 pos →
          result.1.val[pos]? = phaseOutput.1.val[pos]? ⦄ := by
  have hcount : (phaseOutput.2.1.length : Int) = tileCount.val := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, hmarks, _⟩ := hphase
    rw [hmarks.1, hsettlements]
  have hsize : 0 ≤ tileCount.val ∧ tileCount.val ≤ 900 := by
    rw [htiles]
    constructor <;> nlinarith [hw.1, hw.2]
  apply WP.spec_bind (SettlementCenters.collect_exact tileCount phaseOutput.2.1 hsize hcount)
  intro centers horder
  exact EarlyResourceCarry.phase_carry startTag choose fairTag matchInst prepare rngOf tileCount width profile
    phaseInput land phaseSettlements phaseValid phaseOutput rng starting centers.val fairnessJobs trimJobs
    hw htiles hmap hsettlements hphase hvalid hstarting horder hprepare hchoose hfair htrim

#print axioms phase_carry

end EarlyResourceSchedule
