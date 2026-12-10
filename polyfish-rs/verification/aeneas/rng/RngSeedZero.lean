import RngConstructorProof

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng

namespace PolyfishRandom
open Arithmetic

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

private theorem index0_next (wrap : Bool) : uadd wrap 0#usize 1#usize = ok 1#usize := by
  apply returned
  apply WP.spec_mono (uadd_spec wrap (by scalar_tac))
  intro x hx
  exact UScalar.eq_of_val_eq hx

private theorem index21_next (wrap : Bool) : uadd wrap 21#usize 1#usize = ok 22#usize := by
  apply returned
  apply WP.spec_mono (uadd_spec wrap (by scalar_tac))
  intro x hx
  exact UScalar.eq_of_val_eq hx

private theorem diff (wrap : Bool) :
    isub wrap 1440537475#i32 2028425576#i32 = ok (-587888101)#i32 := by
  apply returned
  apply WP.spec_mono (isub_spec wrap (by scalar_tac) (by scalar_tac))
  intro x hx
  exact IScalar.eq_of_val_eq hx

private def store (rng : DotNetRandom) (value : I32) : Result (I32 × DotNetRandom) := do
  let updated ← rng.seed_array.update 1#usize value
  ok (value, { inext := 1#usize, inextp := 22#usize, seed_array := updated })

private theorem store_spec (rng : DotNetRandom) (value : I32) :
    store rng value ⦃ outcome => outcome.1.val = value.val ⦄ := by
  unfold store
  apply WP.spec_bind (Std.Array.update_spec rng.seed_array 1#usize value (by simp))
  intro _ _
  simp

-- The two proof paths check the production sampler and the mutant.
set_option linter.unusedTactic false in
set_option linter.unreachableTactic false in
set_option linter.unusedSimpArgs false in
private theorem sampleFromZero (rng : DotNetRandom)
    (hr : rng.inext = 0#usize ∧ rng.inextp = 21#usize ∧
      rng.seed_array.index_usize 1#usize = ok 1440537475#i32 ∧
      rng.seed_array.index_usize 22#usize = ok 2028425576#i32) :
    rng.internal_sample ⦃ outcome => outcome.1.val = 1559595546 ⦄ := by
  obtain ⟨hl, hr, ha, hb⟩ := hr
  have hi0 : Usize.wrapping_add 0#usize 1#usize = 1#usize :=
    Result.ok_injective (index0_next true)
  have hi21 : Usize.wrapping_add 21#usize 1#usize = 22#usize :=
    Result.ok_injective (index21_next true)
  have hd : I32.wrapping_sub 1440537475#i32 2028425576#i32 = (-587888101)#i32 :=
    Result.ok_injective (diff true)
  have h0 := index0_next false
  have h21 := index21_next false
  have hdiff := diff false
  simp only [uadd, isub, Bool.false_eq_true, ite_false] at h0 h21 hdiff
  simp only [DotNetRandom.internal_sample, hl, hr, hi0, hi21, h0, h21, lift, bind_ok,
    ite_eq_right (show ¬ 1#usize ≥ 56#usize by decide),
    ite_eq_right (show ¬ 22#usize ≥ 56#usize by decide), ha, hb, hdiff, hd,
    ite_eq_right (show (-587888101)#i32 ≠ MBIG by unfold MBIG; decide)]
  first
  | change store rng (-587888101)#i32 ⦃ outcome => _ ⦄
    apply WP.spec_mono (store_spec rng (-587888101)#i32)
    intro _ hv
    rw [hv]
    decide
  | rw [ite_eq_left (show (-587888101)#i32 < 0#i32 by decide)]
    have hb : MBIG.val = 2147483647 := by unfold MBIG; decide
    have hlo : I32.min ≤ ((-587888101)#i32).val + MBIG.val := by rw [hb]; scalar_tac
    have hhi : ((-587888101)#i32).val + MBIG.val ≤ I32.max := by rw [hb]; scalar_tac
    first
    | change (do let value ← iadd false (-587888101)#i32 MBIG; store rng value) ⦃ outcome => _ ⦄
      apply WP.spec_bind (iadd_spec false hlo hhi)
    | change (do let value ← iadd true (-587888101)#i32 MBIG; store rng value) ⦃ outcome => _ ⦄
      apply WP.spec_bind (iadd_spec true hlo hhi)
    intro value hv
    apply WP.spec_mono (store_spec rng value)
    intro _ hstore
    rw [hstore, hv, hb]
    decide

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
