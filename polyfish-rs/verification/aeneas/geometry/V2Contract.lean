import V2Drylands

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.states
open BoardConstruction QuotaProof

namespace V2

/-- Check the full domain and the returned board independently of the assembly invariant. -/
theorem returned_starts (cfg : MapGenSettings) (profile : placement.MapgenProfile)
    (dry : cfg.map_type = .Drylands) (count : cfg.tribes.val.length ≤ 6)
    (mode : profile = .Legacy ∨ (cfg.tribes.val.length = 2 ∧ cfg.symmetric = false)) :
    ∃ (board : GameState) (caps : Capitals),
      v2.drylands cfg profile = ok (some board) ∧
      Quotas cfg board ∧ caps.val.length = cfg.tribes.val.length ∧
      board.tribes.val.length = cfg.tribes.val.length ∧
      NoExtras caps board.settings.size board ∧ Regions cfg board.settings.size caps ∧
      (∀ i j (hi : i < caps.val.length) (hj : j < caps.val.length),
        caps.val[i].idx = caps.val[j].idx → i = j) ∧
      ∀ i (hi : i < cfg.tribes.val.length) (hc : i < caps.val.length),
        ∃ pid : I32, pid.val = (i : Int) + 1 ∧ Started board pid cfg.tribes.val[i] caps.val[i] := by
  have legal : allowed profile .Drylands cfg.tribes.val.length cfg.symmetric = true := by
    rcases mode with rfl | ⟨two, asym⟩
    · rfl
    · cases profile <;> simp [allowed, two, asym]
  obtain ⟨board, run, caps, _, len, _, regions, unique, complete, extras, _⟩ :=
    drylands_total cfg profile dry count legal
  exact ⟨board, caps, run, complete.1, len, complete.2.1, extras, regions, unique, complete.2.2⟩

theorem no_players (cfg : MapGenSettings) (dry : cfg.map_type = .Drylands)
    (empty : cfg.tribes.val = []) :
    ∃ board, v2.drylands cfg .Legacy = ok (some board) ∧ board.tribes.val = [] ∧
      ∀ k, on_board board.settings.size k →
        ∃ tile, board_tiles.BoardTiles.get board.tiles k = ok (some tile) ∧
          tile.capital_of = 0#i32 ∧ tile._unit_owner_id = none := by
  obtain ⟨b, caps, run, _, len, seats, extras, _⟩ :=
    returned_starts cfg .Legacy dry (by simp [empty]) (.inl rfl)
  have nil : caps.val = [] := by simpa [empty] using len
  refine ⟨b, run, by simpa [empty] using seats, ?_⟩
  intro k hk
  obtain ⟨tile, get, _, unclaimed, _⟩ := extras k hk
  exact ⟨tile, get, unclaimed (by simp [nil])⟩

end V2

#print axioms V2.returned_starts
#print axioms V2.no_players
