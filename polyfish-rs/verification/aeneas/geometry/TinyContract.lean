import TinyDuel

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.states
open BoardConstruction QuotaProof

namespace Tiny

/-- Check the return contract independently of the generator proof's intermediate predicates. -/
theorem returned_starts (cfg : MapGenSettings) (profile : placement.MapgenProfile)
    (size : cfg.size = .Tiny) (dry : cfg.map_type = .Drylands)
    (count : cfg.tribes.val.length = 2) (mode : cfg.symmetric = true → profile = .Legacy) :
    ∃ (board : GameState) (caps : Capitals),
      v2.tiny_duel cfg profile = ok (some board) ∧
      Quotas cfg board ∧ caps.val.length = 2 ∧ board.tribes.val.length = 2 ∧
      NoExtras caps 11#i32 board ∧
      (∀ i j (hi : i < caps.val.length) (hj : j < caps.val.length),
        caps.val[i].idx = caps.val[j].idx → i = j) ∧
      ∀ i (hi : i < cfg.tribes.val.length) (hc : i < caps.val.length),
        ∃ pid : I32, pid.val = (i : Int) + 1 ∧ Started board pid cfg.tribes.val[i] caps.val[i] := by
  obtain ⟨board, run, caps, _, two, _, unique, complete, extras, _⟩ :=
    tiny_duel_total cfg profile size dry count mode
  exact ⟨board, caps, run, complete.1, two, complete.2.1.trans count, extras, unique, complete.2.2⟩

end Tiny

#print axioms Tiny.returned_starts
