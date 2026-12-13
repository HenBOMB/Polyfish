import TerritoryProof
import PlayerProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.states polyfish.types polyfish.mapgen polyfish.mapgen.players
open polyfish.states.board_tiles BoardTilesDenseProof TerritoryProof PolyfishGeometry
namespace QuotaProof
set_option maxHeartbeats 2500000
set_option maxRecDepth 4000

abbrev Roster := alloc.vec.Vec Seat

structure Ready (p : Prepared) (ts : Slice TribeType) (xs : Rows) : Prop where
  count : ts.val.length ≤ 6
  seats : p.seats.val.length = ts.val.length
  width : 0 < p.board.settings.size.val ∧ p.board.settings.size.val ≤ 30
  indexed : p.board.tiles = .Indexed xs
  size : (xs.val.length : Int) = p.board.settings.size.val * p.board.settings.size.val
  major : RowMajor xs.val
  caps : ∀ s ∈ p.seats.val, on_board p.board.settings.size s.capital.idx

def square (w : I32) (s : Seat) := squareSites s.capital.idx.val 1 w.val

def Protected (p : Prepared) (n : Nat) (s : Seat) (key : I32) : Prop :=
  key.val ∈ square p.board.settings.size s ∧
    ∀ (j : Nat) (hj : j < p.seats.val.length),
      key.val ∈ square p.board.settings.size p.seats.val[j] → n = j

private def SeatsAt (p : Prepared) (seats : Roster) (n : Nat) : Prop :=
  seats.val.length = p.seats.val.length ∧
  ∀ (j : Nat) (hj : j < p.seats.val.length),
    ∃ s, seats.val[j]? = some s ∧ s.capital = p.seats.val[j].capital ∧
      s.player.units = p.seats.val[j].player.units ∧
      (j < n → s.city._territory.val.map IScalar.val = square p.board.settings.size p.seats.val[j])

private def Claims (p : Prepared) (xs ys : Rows) (n : Nat) : Prop :=
  ∀ (j : Nat) (hj : j < p.seats.val.length) (k : I32) (t : TileState),
    Protected p j p.seats.val[j] k → At xs k t →
    ∃ u, At ys k u ∧ u.terrain_type = t.terrain_type ∧
      u.capital_of.val = (if j < n ∧ k = p.seats.val[j].capital.idx then (j : Int) + 1 else t.capital_of.val) ∧
      (j < n → u.owner.val = (j : Int) + 1)

private theorem claims_next {p : Prepared} {xs ys zs : Rows} {i : Nat} {pid : I32}
    (hi : i < p.seats.val.length) (hid : pid.val = (i : Int) + 1)
    (prior : Claims p xs ys i) (width : 0 < p.board.settings.size.val)
    (change : Changes ys zs pid p.seats.val[i].capital.idx
      (fun k => k.val ∈ square p.board.settings.size p.seats.val[i])) :
    Claims p xs zs (i + 1) := by
  intro j hj k t protect atTile
  obtain ⟨u, hu, land, mark, owner⟩ := prior j hj k t protect atTile
  have bounds := squareSites_index_in_bounds _ _ _ _ width (by decide : (0 : Int) ≤ 1) protect.1
  obtain ⟨v, hv, terrain, yes, no⟩ := change k u bounds.1 hu
  refine ⟨v, hv, terrain.trans land, ?_⟩
  by_cases same : j = i
  · subst j
    obtain ⟨own, marker⟩ := yes protect.1
    by_cases hc : k = p.seats.val[i].capital.idx <;> simp [own, marker, hid, hc, mark]
  · obtain ⟨own, marker⟩ := no (fun h => same (protect.2 i hi h))
    simp only [own, marker, mark, show j < i + 1 ↔ j < i by omega, true_and]
    exact owner

private theorem seats_next {p : Prepared} {seats : Roster} {i : Usize}
    (hi : i.val < p.seats.val.length) (current : SeatsAt p seats i.val)
    (s : Seat) (entry : seats.val[i.val]? = some s) (sites : alloc.vec.Vec I32)
    (eq : sites.val.map IScalar.val = square p.board.settings.size p.seats.val[i.val]) :
    SeatsAt p (seats.set i {s with city := {s.city with _territory := sites}}) (i.val + 1) := by
  refine ⟨by simp [alloc.vec.Vec.set_val_eq, current.1], ?_⟩
  intro j hj
  obtain ⟨old, found, cap, units, previous⟩ := current.2 j hj
  rw [alloc.vec.Vec.set_val_eq, List.getElem?_set]
  by_cases same : i.val = j
  · subst j
    have fit : i.val < seats.val.length := by rw [current.1]; exact hi
    have sameSeat := Option.some.inj (found.symm.trans entry)
    subst old
    rw [ite_eq_left rfl, ite_eq_left fit]
    exact ⟨_, rfl, cap, units, fun _ => eq⟩
  · rw [ite_eq_right same]
    exact ⟨old, found, cap, units, fun h => previous (by omega)⟩


private def Stage (p : Prepared) (xs : Rows) (board : GameState) (seats : Roster) (n : Nat) :=
  board = {p.board with tiles := board.tiles} ∧ SeatsAt p seats n ∧
    ∃ ys : Rows, board.tiles = .Indexed ys ∧ ys.val.length = xs.val.length ∧
      RowMajor ys.val ∧ Claims p xs ys n

theorem player_number (i : Usize) (bound : i.val < 6) :
    (I32.wrapping_add (UScalar.hcast .I32 i) 1#i32).val = (i.val : Int) + 1 := by
  have hfit : (i.val : Int) ≤ IScalar.max .I32 := by rw [IScalar.max_I32_eq]; omega
  have hc : (UScalar.hcast .I32 i).val = (i.val : Int) := by
    simpa only [lift, WP.spec_ok] using UScalar.hcast_inBounds_spec .I32 i hfit
  rw [I32.wrapping_add_val_eq, hc, show (1#i32).val = 1 by decide]
  apply Int.bmod_eq_of_le <;> omega

private theorem claim_square (p : Prepared) (ts : Slice TribeType) (xs : Rows)
    (h : Ready p ts xs) (board : GameState) (seats : Roster) (i : Usize)
    (step : Stage p xs board seats i.val) (more : i.val < p.seats.val.length) :
    finish_loop.body ts ⟨board, seats⟩ i ⦃ flow =>
      ∃ q : Prepared, flow = cont (q, Usize.wrapping_add i 1#usize) ∧
        Stage p xs q.board q.seats (i.val + 1) ⦄ := by
  obtain ⟨frame, seated, ys, boardTiles, len, major, claims⟩ := step
  have fit : i.val < seats.length := by change i.val < seats.val.length; rwa [seated.1]
  have inside : i < seats.len := by simpa [UScalar.lt_equiv] using fit
  have hi : i.val < ts.length := by rw [h.seats] at more; exact more
  have six := h.count
  have bound : i.val < 6 := by change i.val < ts.val.length at hi; omega
  have number := player_number i bound
  have width : board.settings.size = p.board.settings.size := congrArg (fun b => b.settings.size) frame
  let old := p.seats.val[i.val]
  have valid := h.caps old (List.getElem_mem more)
  obtain ⟨sites, ran, order⟩ := square_indices_returns old.capital.idx 1#i32
    p.board.settings.size h.width (by decide) valid
  rw [show (1#i32).val = 1 by decide] at order
  change sites.val.map IScalar.val = square p.board.settings.size old at order
  have small := length_square_le old.capital.idx.val 1 p.board.settings.size.val
  change (square p.board.settings.size old).length ≤ 9 at small
  rw [← order, List.length_map] at small
  have norm : sites.deref.val = sites.val := by simp [alloc.vec.Vec.deref]
  have range : ∀ key ∈ sites.deref.val, 0 ≤ key.val ∧ key.val < ys.val.length := by
    intro key hk
    rw [norm] at hk
    have mem : key.val ∈ square p.board.settings.size old := by
      rw [← order]
      exact List.mem_map_of_mem hk
    rw [len, h.size]
    exact squareSites_index_in_bounds _ _ _ _ h.width.1 (by decide : (0 : Int) ≤ 1) mem
  have total : ys.val.length ≤ 900 := by
    have size := h.size
    obtain ⟨a, b⟩ := h.width
    have : p.board.settings.size.val * p.board.settings.size.val ≤ 900 := by nlinarith
    omega
  obtain ⟨s, found, cap, _, _⟩ := seated.2 i.val more
  have here := Option.some.inj ((List.getElem?_eq_getElem fit).symm.trans found)
  unfold finish_loop.body
  simp only [inside, ite_true, alloc.vec.Vec.index_slice_index, alloc.vec.Vec.index_mut_slice_index]
  apply WP.spec_bind (alloc.vec.Vec.index_usize_spec seats i fit)
  intro source hs
  rw [hs, here, cap, width, ran]
  simp only [lift, bind_ok]
  apply WP.spec_bind (Slice.index_usize_spec ts i hi)
  intro tribe _
  rw [boardTiles]
  apply WP.spec_bind (claimed ys _ old.capital tribe sites.deref
    (by rw [norm]; omega) range total major)
  rintro tiles ⟨zs, tilesEq, zsLen, major', changes⟩
  apply WP.spec_bind (alloc.vec.Vec.index_mut_usize_spec seats i fit)
  rintro ⟨v, back⟩ ⟨hv, hb⟩
  change v = seats.val[i.val] at hv
  change back = seats.set i at hb
  have hv' : v = s := hv.trans here
  simp only [hb, hv']
  apply (WP.spec_ok _).mpr
  refine ⟨_, rfl, ?_, seats_next more seated s found sites order, zs, tilesEq,
    zsLen.trans len, major', ?_⟩
  · rw [frame]
  · apply claims_next more number claims h.width.1
    intro k t hk read
    have same : k.val ∈ square p.board.settings.size old ↔ k ∈ sites.deref.val := by
      rw [← order, norm, List.mem_map]
      exact ⟨fun ⟨a, ha, he⟩ => IScalar.eq_of_val_eq he ▸ ha, fun ha => ⟨k, ha, rfl⟩⟩
    change k.val ∈ square p.board.settings.size p.seats.val[i.val] ↔ k ∈ sites.deref.val at same
    simpa only [same] using changes k t hk read

private theorem settle (p : Prepared) (ts : Slice TribeType) (xs : Rows) (h : Ready p ts xs) :
    finish_loop p ts 0#usize ⦃ out => Stage p xs out.1 out.2 p.seats.val.length ⦄ := by
  let inv (pair : Prepared × Usize) := pair.2.val ≤ p.seats.val.length ∧
    Stage p xs pair.1.board pair.1.seats pair.2.val
  unfold finish_loop
  refine loop.spec_decr_nat (fun (q : Prepared × Usize) => p.seats.val.length - q.2.val)
    inv _ _ _ ?_ ?_
  · rintro ⟨⟨board, seats⟩, i⟩ ⟨bound, current⟩
    change i.val ≤ p.seats.val.length at bound
    change Stage p xs board seats i.val at current
    by_cases more : i.val < p.seats.val.length
    · apply WP.spec_mono (claim_square p ts xs h board seats i current more)
      rintro _ ⟨q, rfl, next⟩
      have six := h.count
      have size := h.seats
      have inc := next_slot i (by omega)
      change ( (Usize.wrapping_add i 1#usize).val ≤ p.seats.val.length ∧
        Stage p xs q.board q.seats (Usize.wrapping_add i 1#usize).val ) ∧
        p.seats.val.length - (Usize.wrapping_add i 1#usize).val < p.seats.val.length - i.val
      rw [inc]
      exact ⟨⟨more, next⟩, by omega⟩
    · have stop : ¬ i < seats.len := by simpa [UScalar.lt_equiv, alloc.vec.Vec.length, current.2.1.1] using more
      simp only [finish_loop.body, stop, ite_false]
      apply (WP.spec_ok _).mpr
      exact (show i.val = p.seats.val.length by omega) ▸ current
  · refine ⟨Nat.zero_le _, rfl, ⟨rfl, ?_⟩, xs, h.indexed, rfl, h.major, ?_⟩
    · intro j hj
      exact ⟨_, List.getElem?_eq_getElem hj, rfl, rfl, by simp⟩
    · intro j hj k t _ atTile
      exact ⟨t, atTile, rfl, by simp, by simp⟩


def Finished (p : Prepared) (xs : Rows) (ts : Slice TribeType) (b : GameState) : Prop :=
  b = {p.board with tiles := b.tiles, tribes := b.tribes} ∧
  (alloc.vec.Vec.val b.tribes).length = ts.val.length ∧ (∃ rows, b.tiles = .Indexed rows) ∧
  ∀ (j : Nat) (hj : j < ts.val.length) (fit : j < p.seats.val.length),
    let seat := p.seats.val[j]
    ∃ pid : I32, pid.val = (j : Int) + 1 ∧ Recorded b pid ts.val[j] seat.capital.idx ∧
      (∃ player city, board_tribes.BoardTribes.get b.tribes pid = ok (some player) ∧
        player.starting_tile_coords = seat.capital ∧ player.units = seat.player.units ∧
        player.cities.val = [city] ∧ city._territory.val.map IScalar.val = square p.board.settings.size seat) ∧
      ∀ k t, Protected p j seat k → At xs k t →
        ∃ u, BoardTiles.get b.tiles k = ok (some u) ∧ u.owner = pid ∧
          u.terrain_type = t.terrain_type ∧
          u.capital_of = (if k = seat.capital.idx then pid else t.capital_of)

theorem finish_players (p : Prepared) (ts : Slice TribeType) (xs : Rows) (h : Ready p ts xs) :
    players.finish p ts ⦃ b => Finished p xs ts b ⦄ := by
  unfold players.finish
  apply WP.spec_bind (settle p ts xs h)
  rintro ⟨board, seats⟩ ⟨frame, prepared, rows, indexed, len, _, claims⟩
  change SeatsAt p seats p.seats.val.length at prepared
  change board = {p.board with tiles := board.tiles} at frame
  change board.tiles = .Indexed rows at indexed
  apply WP.spec_mono (publish_players ⟨board,seats⟩ ts h.count (prepared.1.trans h.seats))
  rintro b ⟨published, count, entries⟩
  change b = {board with tribes := b.tribes} at published
  have finalTiles : b.tiles = .Indexed rows := by rw [published]; exact indexed
  refine ⟨?_, count, ⟨rows, finalTiles⟩, ?_⟩
  · rw [published, frame]
  intro j hj fit
  obtain ⟨seat, pid, seatAt, hid, recd, player, city, lookup, start, units, cities, territory⟩ :=
    entries j hj
  obtain ⟨s, read, center, kept, sites⟩ := prepared.2 j fit
  change seats.val[j]? = some seat at seatAt
  have same := Option.some.inj (read.symm.trans seatAt)
  subst s
  rw [center] at recd start
  refine ⟨pid, hid, recd, ⟨player, city, lookup, start, units.trans kept, cities, ?_⟩, ?_⟩
  · rw [territory]
    exact sites fit
  intro k t protectedKey old
  obtain ⟨u, ⟨stored, hit⟩, terrain, marker, owner⟩ := claims j fit k t protectedKey old
  have bounds := squareSites_index_in_bounds _ _ _ _ h.width.1 (by decide : (0 : Int) ≤ 1) protectedKey.1
  have small : k.val ≤ 900 := by
    obtain ⟨lo, hi⟩ := h.width
    nlinarith [bounds.2]
  refine ⟨u, ?_, IScalar.eq_of_val_eq ((owner fit).trans hid.symm), terrain, ?_⟩
  · rw [finalTiles]
    exact read_at rows k stored u ⟨bounds.1, small⟩ hit
  · apply IScalar.eq_of_val_eq
    by_cases same : k = p.seats.val[j].capital.idx <;> simp only [marker, same, fit, hid,
      true_and, ite_true, ite_false]

theorem draft_players (cfg : MapGenSettings) (profile : placement.MapgenProfile)
    (p : Prepared) (xs : Rows) (h : Ready p cfg.tribes.deref xs)
    (run : quota.prepare_draft cfg profile = ok (some p)) :
    quota.draft cfg profile ⦃ out => ∃ b, out = some b ∧ Finished p xs cfg.tribes.deref b ⦄ := by
  simp only [quota.draft, run, bind_ok]
  apply WP.spec_bind (finish_players p cfg.tribes.deref xs h)
  exact fun b hb => (WP.spec_ok _).mpr ⟨b, rfl, hb⟩

theorem fallback_players (cfg : MapGenSettings) (profile : placement.MapgenProfile)
    (plan : alloc.vec.Vec quota.reserve.Start) (p : Prepared) (xs : Rows)
    (h : Ready p cfg.tribes.deref xs)
    (run : quota.canonical.construct cfg profile plan = ok p) :
    quota.fallback cfg profile plan ⦃ b => Finished p xs cfg.tribes.deref b ⦄ := by
  simp only [quota.fallback, run, bind_ok]
  exact finish_players p cfg.tribes.deref xs h

#print axioms finish_players
#print axioms draft_players
#print axioms fallback_players

end QuotaProof
