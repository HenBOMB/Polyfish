import RngConstructorProof

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng

namespace PolyfishRandom

set_option linter.unusedTactic false
set_option linter.unreachableTactic false

private theorem returned {α : Type} (r : Result α) (expected : α) (h : r ⦃ x => x = expected ⦄) :
    r = ok expected := by
  cases r with
  | ret x =>
    change (ok x) ⦃ x => x = expected ⦄ at h
    rw [WP.spec_ok] at h
    subst x
    rfl
  | vis e k => exact (WP.spec_vis e k |>.mp h).elim
  | div => exact (WP.spec_div.mp h).elim

private theorem index0_next : ((0#usize) + (1#usize)) = ok 1#usize := by
  apply returned
  apply WP.spec_mono (Usize.add_spec (by scalar_tac))
  intro x hx
  exact UScalar.eq_of_val_eq hx

private theorem index21_next : ((21#usize) + (1#usize)) = ok 22#usize := by
  apply returned
  apply WP.spec_mono (Usize.add_spec (by scalar_tac))
  intro x hx
  exact UScalar.eq_of_val_eq hx

private theorem diff : ((1440537475#i32) - (2028425576#i32)) = ok (-587888101)#i32 := by
  apply returned
  apply WP.spec_mono (I32.sub_spec (by scalar_tac) (by scalar_tac))
  intro x hx
  exact IScalar.eq_of_val_eq hx

private theorem sampleFromZero (rng : DotNetRandom)
    (hr : rng.inext = 0#usize ∧ rng.inextp = 21#usize ∧
      rng.seed_array.index_usize 1#usize = ok 1440537475#i32 ∧
      rng.seed_array.index_usize 22#usize = ok 2028425576#i32) :
    rng.internal_sample ⦃ outcome => outcome.1.val = 1559595546 ⦄ := by
  obtain ⟨hl, hr, ha, hb⟩ := hr
  simp only [DotNetRandom.internal_sample, hl, hr, index0_next, index21_next, bind_ok,
    ite_eq_right (show ¬ 1#usize ≥ 56#usize by decide),
    ite_eq_right (show ¬ 22#usize ≥ 56#usize by decide), ha, hb, diff,
    ite_eq_right (show (-587888101)#i32 ≠ MBIG by unfold MBIG; decide)]
  try rw [ite_eq_left (show (-587888101)#i32 < 0#i32 by decide)]
  try
    have hb : MBIG.val = 2147483647 := by unfold MBIG; decide
    have hlo : I32.min ≤ ((-587888101)#i32).val + MBIG.val := by rw [hb]; scalar_tac
    have hhi : ((-587888101)#i32).val + MBIG.val ≤ I32.max := by rw [hb]; scalar_tac
    apply WP.spec_bind (I32.add_spec hlo hhi)
    intro value hv
  apply WP.spec_bind (Std.Array.update_spec rng.seed_array 1#usize _ (by simp))
  intro _ _
  simp only [WP.spec_ok]
  first | simpa [hb] using hv | decide

private theorem takeOne : (do
    let rng ← DotNetRandom.new 0#i32
    let (value, _) ← rng.internal_sample
    ok value) ⦃ x => x.val = 1559595546 ⦄ := by
  apply WP.spec_bind seed_zero_inputs
  intro rng hr
  apply WP.spec_bind (sampleFromZero rng hr)
  rintro ⟨x, _⟩ h
  change (ok x) ⦃ r => _ ⦄
  simpa only [WP.spec_ok] using h

theorem seed_zero_sample : (do
    let rng ← DotNetRandom.new 0#i32
    let (value, _) ← rng.internal_sample
    ok value) = ok 1559595546#i32 := by
  apply returned
  apply WP.spec_mono takeOne
  intro x hx
  exact IScalar.eq_of_val_eq hx

end PolyfishRandom

#print axioms PolyfishRandom.seed_zero_sample
