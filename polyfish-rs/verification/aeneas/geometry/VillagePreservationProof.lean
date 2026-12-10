import AsymmetricTailProof
import CertifiedRange
import EarlyResourceCarry

open Aeneas Aeneas.Std Result
open polyfish polyfish.dotnet_rng polyfish.mapgen PolyfishRandom PolyfishVillagePruning
open EarlyResourceCarry (StartingJob FairnessJob TrimJob markedCapital positiveCenters)

namespace VillagePreservation

abbrev PlacementResult := Slice GenTile × Slice I32 × DotNetRandom

private def tailDraw : core.ops.function.FnMut DotNetRandom I32 I32 where
  FnOnceInst := {call_once := fun rng count => Prod.fst <$> CapturedFloatRange.nextRange rng 0#i32 count}
  call_mut := fun rng count => CapturedFloatRange.nextRange rng 0#i32 count

def run {StartTag Choice FairTag Match RuinNeighbors StarfishNeighbors RuinTag StarfishTag LightTag : Type}
    (startTag : core.ops.function.Fn StartTag Unit String)
    (choose : core.ops.function.FnMut Choice (Bool × types.TerrainType) (Option String))
    (fairTag : core.ops.function.Fn FairTag Unit String)
    (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (prepare : Slice GenTile → I32 → DotNetRandom → Result Choice) (rngOf : Choice → DotNetRandom)
    (ruinNeighborsInst : core.ops.function.Fn RuinNeighbors (Slice GenTile × Slice I32 × I32) Bool)
    (starfishNeighborsInst : core.ops.function.Fn StarfishNeighbors (Slice GenTile × I32) Bool)
    (ruinTagInst : core.ops.function.Fn RuinTag Unit String)
    (starfishTagInst : core.ops.function.Fn StarfishTag Unit String)
    (lightTagInst : core.ops.function.Fn LightTag Unit String)
    (tileCount width version ruinCount starfishCount : I32) (phaseOutput : PlacementResult)
    (starting : List (StartingJob StartTag)) (centers : List I32)
    (fairnessJobs : List (FairnessJob FairTag)) (trimJobs : List (TrimJob Match))
    (ruinNeighbors : RuinNeighbors) (starfishNeighbors : StarfishNeighbors)
    (ruinTag : RuinTag) (starfishTag : StarfishTag) (lightTag : LightTag) : Result EarlyResourceCarry.State := do
  let (afterResources, draw) ← EarlyResourceCarry.run startTag choose fairTag matchInst prepare rngOf
    width starting centers fairnessJobs trimJobs (phaseOutput.1, phaseOutput.2.2)
  AsymmetricTail.run tailDraw ruinNeighborsInst starfishNeighborsInst ruinTagInst starfishTagInst lightTagInst
    afterResources phaseOutput.2.1 width version tileCount ruinCount starfishCount draw
    ruinNeighbors starfishNeighbors ruinTag starfishTag lightTag

theorem preserves_selected
    {StartTag Choice FairTag Match RuinNeighbors StarfishNeighbors RuinTag StarfishTag LightTag : Type}
    (startTag : core.ops.function.Fn StartTag Unit String)
    (choose : core.ops.function.FnMut Choice (Bool × types.TerrainType) (Option String))
    (fairTag : core.ops.function.Fn FairTag Unit String)
    (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (prepare : Slice GenTile → I32 → DotNetRandom → Result Choice) (rngOf : Choice → DotNetRandom)
    (ruinNeighborsInst : core.ops.function.Fn RuinNeighbors (Slice GenTile × Slice I32 × I32) Bool)
    (starfishNeighborsInst : core.ops.function.Fn StarfishNeighbors (Slice GenTile × I32) Bool)
    (ruinTagInst : core.ops.function.Fn RuinTag Unit String)
    (starfishTagInst : core.ops.function.Fn StarfishTag Unit String)
    (lightTagInst : core.ops.function.Fn LightTag Unit String)
    (tileCount width version ruinCount starfishCount : I32) (profile : placement.MapgenProfile)
    (phaseInput : Slice GenTile) (land : Slice Bool) (phaseSettlements : Slice I32)
    (phaseOutput : PlacementResult)
    (starting : List (StartingJob StartTag)) (centers : List I32)
    (fairnessJobs : List (FairnessJob FairTag)) (trimJobs : List (TrimJob Match))
    (ruinNeighbors : RuinNeighbors) (starfishNeighbors : StarfishNeighbors)
    (ruinTag : RuinTag) (starfishTag : StarfishTag) (lightTag : LightTag) (lightValue : String)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hmap : (phaseInput.length : Int) = tileCount.val) (hsettlements : (phaseSettlements.length : Int) = tileCount.val)
    (hphase : BoardVillagePlacement.phaseResult tileCount width profile phaseInput land phaseSettlements Valid phaseOutput)
    (hstarting : ∀ job ∈ starting, on_board width job.center ∧ startTag.call job.tag () ⦃ _ => True ⦄)
    (hcenterOrder : centers.map IScalar.val = positiveCenters phaseOutput.2.1)
    (hprepare : ∀ board center state, board.length = phaseInput.length → on_board width center → Valid state →
      prepare board center state ⦃ prep => rngOf prep = state ⦄)
    (hchoose : ∀ state inner terrain, Valid (rngOf state) →
      choose.call_mut state (inner, terrain) ⦃ r => Valid (rngOf r.2) ⦄)
    (hfair : ∀ job ∈ fairnessJobs, on_board width job.center ∧ markedCapital phaseSettlements job.center ∧
      job.score.val ≤ I32.max - 4 ∧ job.maximum.val < I32.max ∧ fairTag.call job.tag () ⦃ _ => True ⦄)
    (htrim : ∀ job ∈ trimJobs, on_board width job.center ∧ markedCapital phaseSettlements job.center ∧
      ∀ tag, matchInst.call job.matcher tag ⦃ _ => True ⦄)
    (hruinNeighbors : ∀ current index, current.length = phaseInput.length → 0 ≤ index.val →
      index.val < tileCount.val → ruinNeighborsInst.call ruinNeighbors (current, phaseOutput.2.1, index) ⦃ _ => True ⦄)
    (hstarfishNeighbors : ∀ current index, current.length = phaseInput.length → 0 ≤ index.val →
      index.val < tileCount.val → starfishNeighborsInst.call starfishNeighbors (current, index) ⦃ _ => True ⦄)
    (hruinTag : ruinTagInst.call ruinTag () ⦃ _ => True ⦄)
    (hstarfishTag : starfishTagInst.call starfishTag () ⦃ _ => True ⦄)
    (hlightTag : 114 ≤ version.val → lightTagInst.call lightTag () = .ok lightValue) :
    run startTag choose fairTag matchInst prepare rngOf ruinNeighborsInst starfishNeighborsInst
      ruinTagInst starfishTagInst lightTagInst tileCount width version ruinCount starfishCount phaseOutput
      starting centers fairnessJobs trimJobs ruinNeighbors starfishNeighbors ruinTag starfishTag lightTag ⦃ result =>
      result.1.length = phaseInput.length ∧ Valid result.2 ∧
        ∀ pos, EarlyResourceCarry.newlyMarked phaseSettlements phaseOutput.2.1 pos →
          result.1.val[pos]? = phaseOutput.1.val[pos]? ⦄ := by
  have hvalid : Valid phaseOutput.2.2 := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hv⟩ := hphase
    exact hv
  have hdraw : ∀ rng, Valid rng → tailDraw.call_mut rng tileCount ⦃ r =>
      (0 ≤ r.1.val ∧ r.1.val < tileCount.val) ∧ Valid r.2 ⦄ := by
    intro rng hrng
    have hpos : 0 < tileCount.val := by rw [htiles]; exact mul_pos hw.1 hw.1
    have hzero : (0#i32 : I32).val = 0 := by decide
    apply WP.spec_mono (PolyfishBinary64.nextRange_positive rng hrng 0#i32 tileCount (hzero.symm ▸ hpos))
    intro result h
    exact ⟨⟨hzero ▸ h.1, h.2.1⟩, h.2.2⟩
  unfold run
  apply WP.spec_bind (EarlyResourceCarry.phase_carry startTag choose fairTag matchInst prepare rngOf
    tileCount width profile phaseInput land phaseSettlements Valid phaseOutput phaseOutput.2.2
    starting centers fairnessJobs trimJobs hw htiles hmap hsettlements hphase hvalid
    hstarting hcenterOrder hprepare hchoose hfair htrim)
  rintro ⟨afterResources, next⟩ ⟨hlen, hv, hcarry⟩
  change afterResources.length = phaseInput.length at hlen
  have htailCarry : ∀ pos, AsymmetricTail.newlyMarked phaseSettlements phaseOutput.2.1 pos →
      afterResources.val[pos]? = phaseOutput.1.val[pos]? := hcarry
  change AsymmetricTail.run tailDraw ruinNeighborsInst starfishNeighborsInst ruinTagInst starfishTagInst lightTagInst
    afterResources
    phaseOutput.2.1 width version tileCount ruinCount starfishCount next
    ruinNeighbors starfishNeighbors ruinTag starfishTag lightTag ⦃ _ ⦄
  apply WP.spec_mono (AsymmetricTail.late_writers_preserve_selected tailDraw ruinNeighborsInst starfishNeighborsInst
    ruinTagInst starfishTagInst lightTagInst afterResources phaseInput land phaseSettlements
    width version tileCount ruinCount starfishCount profile next Valid Valid phaseOutput
    ruinNeighbors starfishNeighbors ruinTag starfishTag lightTag lightValue hw htiles
    (by simpa only [hlen] using hmap) (hmap.trans htiles) (hsettlements.trans htiles) hphase htailCarry hv hdraw
    (fun current index hlength hlo hhi => hruinNeighbors current index (hlength.trans hlen) hlo hhi)
    (fun current index hlength hlo hhi => hstarfishNeighbors current index (hlength.trans hlen) hlo hhi)
    hruinTag hstarfishTag hlightTag)
  intro result ⟨hfinalLength, hfinalValid, hfinalCarry⟩
  exact ⟨hfinalLength.trans hlen, hfinalValid, hfinalCarry⟩

#print axioms preserves_selected

end VillagePreservation
