import OuterVillageProof
import NextIndexSlice
import CertifiedRange

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng PolyfishRandom PolyfishVillagePruning

namespace OuterVillage

theorem nextIndex_valid (rng : DotNetRandom) (len : Usize) (valid : Valid rng)
    (hpos : 0 < len.val) (hmax : len.val ≤ 900) :
    nextIndex rng len ⦃ r => r.1.val < len.val ∧ Valid r.2 ⦄ := by
  have hcast : (UScalar.hcast .I32 len).val = (len.val : Int) := by
    have hfit : (len.val : Int) ≤ IScalar.max .I32 := by
      rw [IScalar.max_I32_eq]
      omega
    simpa only [lift, WP.spec_ok] using UScalar.hcast_inBounds_spec .I32 len hfit
  unfold nextIndex
  have hzero : (0#i32 : I32).val = 0 := by decide
  apply WP.spec_bind (PolyfishBinary64.nextRange_positive rng valid 0#i32 (UScalar.hcast .I32 len)
    (by rw [hzero, hcast]; omega))
  rintro ⟨index, next⟩ ⟨hlo, hhi, hv⟩
  change (0#i32 : I32).val ≤ index.val at hlo
  change index.val < (UScalar.hcast .I32 len).val at hhi
  rw [hzero] at hlo
  rw [hcast] at hhi
  have hcastIndex : ((IScalar.hcast .Usize index).val : Int) = index.val := by
    have hfit : index.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
    simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize index ⟨hlo, hfit⟩
  change Result.ok (IScalar.hcast .Usize index, next) ⦃ r => r.1.val < len.val ∧ Valid r.2 ⦄
  apply (WP.spec_ok _).mpr
  change (IScalar.hcast .Usize index).val < len.val ∧ Valid next
  exact ⟨by omega, hv⟩

private abbrev Candidates := alloc.vec.Vec I32
private abbrev Profile := polyfish.mapgen.placement.MapgenProfile

private def drawInst : core.ops.function.FnMut DotNetRandom Usize Usize where
  FnOnceInst := {call_once := fun rng len => Prod.fst <$> nextIndex rng len}
  call_mut := nextIndex

private def pruneCall (config : Profile × I32) (request : Candidates × I32) : Result Candidates :=
  polyfish.mapgen.placement.MapgenProfile.prune_village_candidates config.1 request.1 request.2 config.2

private def pruneInst : core.ops.function.Fn (Profile × I32) (Candidates × I32) Candidates where
  FnMutInst := {
    FnOnceInst := {call_once := pruneCall}
    call_mut := fun config request => (fun result => (result, config)) <$> pruneCall config request
  }
  call := pruneCall

theorem place_with_seeded_draws {Mark Finish : Type}
    (markInst : core.ops.function.FnMut Mark I32 Unit) (finishInst : core.ops.function.FnMut Finish I32 Unit)
    (rng : DotNetRandom) (mark : Mark) (finish : Finish) (profile : Profile) (width : I32)
    (candidates : Candidates) (marks : List I32 → Mark → Prop) (finishes : List I32 → Finish → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hlen : candidates.length ≤ 900)
    (hboard : ∀ a ∈ candidates.val, on_board width a)
    (hvalid : Valid rng) (hmarkInit : marks [] mark) (hfinishInit : finishes [] finish)
    (hmark : ∀ m chosen selected, marks chosen m → on_board width selected →
      markInst.call_mut m selected ⦃ r => marks (chosen ++ [selected]) r.2 ⦄)
    (hfinish : ∀ f chosen selected, finishes chosen f → on_board width selected →
      finishInst.call_mut f selected ⦃ r => finishes (chosen ++ [selected]) r.2 ⦄) :
    polyfish.mapgen.village_placement.place drawInst markInst pruneInst finishInst candidates rng mark (profile, width) finish ⦃ r =>
      ∃ chosen remaining, remaining.val = [] ∧ PruningTrace profile width candidates chosen remaining ∧
        chosen ⊆ candidates.val ∧ chosen.length ≤ candidates.length ∧
        chosen.Pairwise (fun a b => spacing profile ≤ distance b.val a.val width.val) ∧
        Valid r.1 ∧ marks chosen r.2.1 ∧ finishes chosen r.2.2 ⦄ := by
  exact place_terminates drawInst markInst pruneInst finishInst rng mark (profile, width) finish
    profile width candidates Valid marks finishes hw hlen hboard hvalid hmarkInit hfinishInit
    nextIndex_valid hmark (fun _ _ => rfl) hfinish

#print axioms nextIndex_valid
#print axioms place_with_seeded_draws

end OuterVillage
