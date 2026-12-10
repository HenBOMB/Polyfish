import RngConstructorProof
import RngSampleProof

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng

namespace PolyfishRandom

def samples : Nat → DotNetRandom → Result (List I32)
  | 0, _ => ok []
  | n + 1, rng => do
    let (x, next) ← rng.internal_sample
    let rest ← samples n next
    ok (x :: rest)

private theorem samples_bounds (n : Nat) (rng : DotNetRandom) (h : Valid rng) :
    samples n rng ⦃ xs => xs.length = n ∧ ∀ x ∈ xs, (0 ≤ x.val ∧ x.val < 2147483647) ⦄ := by
  induction n generalizing rng with
  | zero => simp [samples]
  | succ n ih =>
    simp only [samples]
    apply WP.spec_bind (internal_sample_bounds rng h)
    rintro ⟨x, next⟩ ⟨hx0, hx1, hn⟩
    apply WP.spec_bind (ih next hn)
    intro rest ⟨hlen, hrest⟩
    simp only [WP.spec_ok]
    refine ⟨by simp [hlen], ?_⟩
    intro y hy
    rcases List.mem_cons.mp hy with rfl | hy
    · exact ⟨hx0, hx1⟩
    · exact hrest _ hy

theorem seeded_samples_bounds (seed : I32) (n : Nat) :
    (do let rng ← DotNetRandom.new seed; samples n rng) ⦃ xs =>
      xs.length = n ∧ ∀ x ∈ xs, 0 ≤ x.val ∧ x.val < 2147483647 ⦄ := by
  apply WP.spec_bind (new_valid seed)
  exact samples_bounds n

end PolyfishRandom

#print axioms PolyfishRandom.seeded_samples_bounds
