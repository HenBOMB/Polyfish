import RngState

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng

namespace PolyfishRandom

private theorem mbig_val : MBIG.val = 2147483647 := by
  unfold MBIG
  decide

private def advance (index : Usize) : Result Usize := do
  let next ← index + 1#usize
  if next ≥ 56#usize then ok 1#usize else ok next

private theorem advance_spec (index : Usize) (h : index.val < 56) :
    advance index ⦃ next => 1 ≤ next.val ∧ next.val < 56 ⦄ := by
  unfold advance
  have hmax : index.val + (1#usize).val ≤ Usize.max := by scalar_tac
  apply WP.spec_bind (Usize.add_spec hmax)
  intro next hn
  simp only [UScalar.ofNatCore_val_eq] at hn
  change (if 56 ≤ next.val then ok 1#usize else ok next) ⦃ next => _ ⦄
  split <;> simp only [WP.spec_ok, UScalar.ofNatCore_val_eq] <;> omega

private theorem array_update_nonnegative {a : Std.Array I32 56#usize} {i : Usize} {x : I32}
    (ha : ∀ y ∈ a.val, 0 ≤ y.val) (hx : 0 ≤ x.val) :
    ∀ y ∈ (a.set i x).val, 0 ≤ y.val := by
  intro y hy
  have hy' : y ∈ a.val ∨ y = x := List.mem_or_eq_of_mem_set (by simpa using hy)
  rcases hy' with hy' | rfl
  · exact ha y hy'
  · exact hx

private def normalize (diff : I32) : Result I32 := do
  let clipped ← if diff = MBIG then diff - 1#i32 else ok diff
  if clipped < 0#i32 then clipped + MBIG else ok clipped

private theorem normalize_spec (diff : I32) (hdiff : -2147483647 ≤ diff.val) :
    normalize diff ⦃ value => 0 ≤ value.val ∧ value.val < 2147483647 ⦄ := by
  unfold normalize
  have hclip : (if diff = MBIG then diff - 1#i32 else ok diff)
      ⦃ clipped => -2147483647 ≤ clipped.val ∧ clipped.val < 2147483647 ⦄ := by
    split
    · rename_i h
      subst diff
      have hsub : I32.min ≤ MBIG.val - (1#i32).val ∧ MBIG.val - (1#i32).val ≤ I32.max := by
        rw [mbig_val]
        scalar_tac
      apply WP.spec_mono (I32.sub_spec hsub.1 hsub.2)
      intro _ hval
      simp [mbig_val] at hval
      omega
    · rename_i hd
      simp only [WP.spec_ok]
      have hne : diff.val ≠ 2147483647 := by
        intro heq
        exact hd (IScalar.eq_of_val_eq (heq.trans mbig_val.symm))
      have hbound : diff.val ≤ 2147483647 := by scalar_tac
      omega
  apply WP.spec_bind hclip
  intro clipped hc
  change (if clipped.val < 0 then clipped + MBIG else ok clipped) ⦃ value => _ ⦄
  split
  · rename_i hneg
    have hadd : I32.min ≤ clipped.val + MBIG.val ∧ clipped.val + MBIG.val ≤ I32.max := by
      rw [mbig_val]
      scalar_tac
    apply WP.spec_mono (I32.add_spec hadd.1 hadd.2)
    intro _ hv
    rw [mbig_val] at hv
    omega
  · simp only [WP.spec_ok]
    omega

private def sampleImpl (rng : DotNetRandom) : Result (I32 × DotNetRandom) := do
  let i ← advance rng.inext
  let j ← advance rng.inextp
  let a ← Std.Array.index_usize rng.seed_array i
  let b ← Std.Array.index_usize rng.seed_array j
  let diff ← a - b
  let value ← normalize diff
  let updated ← Std.Array.update rng.seed_array i value
  ok (value, { inext := i, inextp := j, seed_array := updated })

private theorem sampleImpl_eq (rng : DotNetRandom) : sampleImpl rng = rng.internal_sample := by
  simp [sampleImpl, DotNetRandom.internal_sample, advance, normalize]

theorem internal_sample_bounds (rng : DotNetRandom) (h : Valid rng) :
    rng.internal_sample ⦃ outcome =>
      0 ≤ outcome.1.val ∧ outcome.1.val < 2147483647 ∧ Valid outcome.2 ⦄ := by
  rw [← sampleImpl_eq]
  unfold sampleImpl
  obtain ⟨hleft, hright, harray⟩ := h
  apply WP.spec_bind (advance_spec rng.inext hleft)
  intro i hi
  apply WP.spec_bind (advance_spec rng.inextp hright)
  intro j hj
  have hib : i.val < rng.seed_array.length := by simpa using hi.2
  have hjb : j.val < rng.seed_array.length := by simpa using hj.2
  have ha := harray _ (List.getElem_mem (show i.val < rng.seed_array.val.length by simpa using hib))
  have hb := harray _ (List.getElem_mem (show j.val < rng.seed_array.val.length by simpa using hjb))
  apply WP.spec_bind (Std.Array.index_usize_spec _ i hib)
  intro a hia
  apply WP.spec_bind (Std.Array.index_usize_spec _ j hjb)
  intro b hjb'
  rw [← hia] at ha
  rw [← hjb'] at hb
  have ha' : a.val ≤ 2147483647 := by scalar_tac
  have hb' : b.val ≤ 2147483647 := by scalar_tac
  have hsub : I32.min ≤ a.val - b.val ∧ a.val - b.val ≤ I32.max := by
    scalar_tac
  apply WP.spec_bind (I32.sub_spec hsub.1 hsub.2)
  intro diff hd
  have hdiff : -2147483647 ≤ diff.val := by omega
  apply WP.spec_bind (normalize_spec diff hdiff)
  intro value hv
  apply WP.spec_bind (Std.Array.update_spec _ i value hib)
  intro updated hu
  simp only [WP.spec_ok]
  exact ⟨hv.1, hv.2, hi.2, hj.2, hu ▸ array_update_nonnegative harray hv.1⟩

end PolyfishRandom

#print axioms PolyfishRandom.internal_sample_bounds
