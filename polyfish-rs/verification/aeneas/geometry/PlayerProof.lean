import QuotaProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.states polyfish.mapgen polyfish.types
open polyfish.states.board_tribes polyfish.mapgen.players
namespace QuotaProof

set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

private abbrev Rows := alloc.vec.Vec (I32 × TribeState)

private theorem lookup_slot (xs : Rows) (i : Nat) (id : I32) (p : TribeState)
    (hi : i < xs.val.length) (hid : id.val = (i : Int) + 1)
    (entry : xs.val[i] = (id, p)) :
    BoardTribes.get xs id = ok (some p) := by
  have positive : id > 0#i32 := by simp [GT.gt, IScalar.lt_equiv]; omega
  let offset := I32.wrapping_sub id 1#i32
  have hsub : offset.val = (i : Int) := by
    unfold offset
    rw [I32.wrapping_sub_val_eq, Int.bmod_eq_of_le (by scalar_tac) (by scalar_tac)]
    scalar_tac
  let slot := IScalar.hcast .Usize offset
  have hslot : slot.val = i := by
    have fits : offset.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
    have cast := IScalar.hcast_inBounds_spec .Usize offset ⟨by omega, fits⟩
    simp only [lift, WP.spec_ok] at cast
    change (slot.val : Int) = offset.val at cast
    omega
  have inside : slot.val < xs.length := by rw [hslot]; exact hi
  have guard : slot < xs.len := by simpa [UScalar.lt_equiv] using inside
  have read : xs.index_usize slot = ok (id, p) := by
    have spec := alloc.vec.Vec.index_usize_spec xs slot inside
    cases h : xs.index_usize slot using Result.cases <;> rw [h] at spec <;> simp_all [WP.spec_ok]
  unfold BoardTribes.get BoardTribes.position
  simp only [positive, ite_true, lift, bind_ok]
  change (do
    let idx ← (if slot < xs.len then (do
      let (key, _) ← xs.index_usize slot
      if key = id then ok (some slot) else BoardTribes.position_loop0 xs id 0#usize)
      else BoardTribes.position_loop1 xs id 0#usize)
    match idx with
    | none => ok none
    | some j => do let (_, v) ← xs.index_usize j; ok (some v)) = _
  simp [guard, read]

private abbrev Seats := alloc.vec.Vec Seat
private abbrev Iter := alloc.vec.into_iter.IntoIter Seat

private def remaining (it : Iter) : List Seat := alloc.vec.Vec.val it

private def prefixCorrect (seats : Seats) (ts : Slice TribeType) (xs : Rows) : Prop :=
  ∀ (i : Nat) (hi : i < xs.val.length) (hs : i < seats.val.length) (ht : i < ts.val.length),
    ∃ id p city, xs.val[i] = (id, p) ∧ id.val = (i : Int) + 1 ∧
      p.id = id ∧ p.tribe_type = ts.val[i] ∧ p.starting_tile_coords = seats.val[i].capital ∧
      p.cities.val = [city] ∧ city.idx = seats.val[i].capital.idx ∧ city.owner = id ∧
      p.units = seats.val[i].player.units ∧ city._territory = seats.val[i].city._territory

private theorem next_cons (iter : Iter) (seat : Seat) (more : List Seat)
    (cons : remaining iter = seat :: more) :
    ∃ next : Iter, remaining next = more ∧
      alloc.vec.into_iter.IteratorIntoIter.next iter = ok (some seat, next) := by
  unfold alloc.vec.into_iter.IteratorIntoIter.next
  unfold remaining at cons
  split
  · rename_i empty
    rw [cons] at empty
    cases empty
  · rename_i head tail step
    have same : head = seat ∧ tail = more := by simpa [cons, eq_comm] using step
    obtain ⟨rfl, rfl⟩ := same
    exact ⟨_, alloc.vec.Vec.from_val _ _, rfl⟩


private theorem roster_exact (ts : Slice TribeType) (seats : Seats)
    (count : ts.val.length ≤ 6) (size : seats.val.length = ts.val.length) :
    roster ts seats ⦃ xs => (alloc.vec.Vec.val xs).length = ts.val.length ∧
      prefixCorrect seats ts xs ⦄ := by
  let inv (s : Iter × Rows) :=
    s.2.val.length + (remaining s.1).length = seats.val.length ∧
    seats.val.drop s.2.val.length = remaining s.1 ∧ prefixCorrect seats ts s.2
  unfold roster
  simp only [BoardTribes.with_capacity, bind_ok]
  have init : alloc.vec.IntoIteratorVec.into_iter seats ⦃ it => it = seats ⦄ := by
    exact (WP.spec_ok seats).mpr rfl
  apply WP.spec_bind init
  intro it hit
  subst it
  unfold roster_loop
  refine loop.spec_decr_nat (fun (s : Iter × Rows) => (remaining s.1).length)
    inv _ _ _ ?_ ?_
  · rintro ⟨iter, xs⟩ ⟨hlen, hdrop, hprefix⟩
    change xs.val.length + (remaining iter).length = seats.val.length at hlen
    change seats.val.drop xs.val.length = remaining iter at hdrop
    unfold roster_loop.body
    cases rest : remaining iter with
    | nil =>
      have stop : alloc.vec.into_iter.IteratorIntoIter.next iter = ok (none, iter) := by
        unfold alloc.vec.into_iter.IteratorIntoIter.next
        unfold remaining at rest
        split
        · rfl
        · rename_i head tail step
          rw [rest] at step
          cases step
      rw [rest, List.length_nil] at hlen
      simp only [stop, bind_ok]
      apply (WP.spec_ok _).mpr
      exact ⟨by omega, hprefix⟩
    | cons seat tail =>
      obtain ⟨next, left, runNext⟩ := next_cons iter seat tail rest
      rw [rest, List.length_cons] at hlen
      rw [rest] at hdrop
      have pos : xs.len.val = xs.val.length := by simp
      have inside : xs.len.val < ts.length := by change xs.len.val < ts.val.length; omega
      have room : 6 < Usize.max := by
        rcases Usize.bounds_eq with h | h <;> rw [h] <;> simp [U32.max_eq, U64.max_eq]
      let id := I32.wrapping_add (UScalar.hcast .I32 xs.len) 1#i32
      have hid : id.val = (xs.val.length : Int) + 1 := by
        have fit : (xs.len.val : Int) ≤ IScalar.max .I32 := by rw [IScalar.max_I32_eq]; omega
        have cast : (UScalar.hcast .I32 xs.len).val = (xs.len.val : Int) := by
          simpa only [lift, WP.spec_ok] using UScalar.hcast_inBounds_spec .I32 xs.len fit
        have h1 : (1#i32).val = 1 := by decide
        unfold id
        rw [I32.wrapping_add_val_eq, cast, h1, Int.bmod_eq_of_le (by omega) (by omega), pos]
      have thisSeat : seats.val[xs.val.length]? = some seat := by
        simpa using congrArg List.head? hdrop
      have more : seats.val.drop (xs.val.length + 1) = tail := by
        rw [← List.drop_drop, hdrop]; rfl
      simp only [runNext, BoardTribes.len, bind_ok, lift]
      apply WP.spec_bind (Slice.index_usize_spec ts xs.len inside)
      intro tribe htribe
      let city := {seat.city with owner := id, idx := seat.capital.idx}
      let empty := alloc.vec.Vec.with_capacity CityState 1#usize
      have zero : empty.val = [] := by simp [empty, alloc.vec.Vec.with_capacity, alloc.vec.Vec.new]
      apply WP.spec_bind (alloc.vec.Vec.push_spec empty city (by rw [zero, List.length_nil]; omega))
      intro cities hc
      let player := { seat.player with id := id, tribe_type := tribe, cities := cities, starting_tile_coords := seat.capital }
      have add : BoardTribes.push_seat xs id player ⦃ ys =>
          alloc.vec.Vec.val ys = xs.val ++ [(id, player)] ⦄ := by
        unfold BoardTribes.push_seat
        apply WP.spec_bind (alloc.vec.Vec.push_spec xs (id, player) (by omega))
        intro ys hy
        exact (WP.spec_ok _).mpr hy
      apply WP.spec_bind add
      intro ys hy
      apply (WP.spec_ok _).mpr
      have length : ys.val.length = xs.val.length + 1 := by simp [hy]
      refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
      · simp only [left, length]; omega
      · simp only [length, more, left]
      · intro i hi hs ht
        change i < ys.val.length at hi
        by_cases before : i < xs.val.length
        · obtain ⟨a,b,c,old,h⟩ := hprefix i before hs ht
          exact ⟨a,b,c,by simpa [hy, List.getElem_append_left before] using old,h⟩
        · have eq : i = xs.val.length := by omega
          subst i
          have same := (List.getElem?_eq_getElem hs).symm.trans thisSeat
          have seatEq := Option.some.inj same
          refine ⟨id, player, city, ?_, hid, rfl, ?_, ?_, ?_, ?_, rfl, ?_, ?_⟩
          · simp [hy]
          · simpa [player, pos] using htribe
          · simp [player, seatEq]
          · simp [player, hc, zero]
          · simp [city, seatEq]
          · simp [player, seatEq]
          · simp [city, seatEq]
      · simp [left]
  · simp [inv, remaining, prefixCorrect, alloc.vec.Vec.with_capacity, alloc.vec.Vec.new]

def PlayersPublished (prepared : Prepared) (ts : Slice TribeType) (board : GameState) : Prop :=
  board = {prepared.board with tribes := board.tribes} ∧
  (alloc.vec.Vec.val board.tribes).length = ts.val.length ∧
  ∀ (i : Nat) (hi : i < ts.val.length),
    ∃ seat pid, prepared.seats.val[i]? = some seat ∧ pid.val = (i : Int) + 1 ∧
      Recorded board pid ts.val[i] seat.capital.idx ∧
      ∃ player city, board_tribes.BoardTribes.get board.tribes pid = ok (some player) ∧
        player.starting_tile_coords = seat.capital ∧ player.units = seat.player.units ∧
        player.cities.val = [city] ∧ city._territory = seat.city._territory

theorem publish_players (prepared : Prepared) (ts : Slice TribeType)
    (count : ts.val.length ≤ 6) (size : prepared.seats.val.length = ts.val.length) :
    publish prepared ts ⦃ board => PlayersPublished prepared ts board ⦄ := by
  unfold publish
  apply WP.spec_bind (roster_exact ts prepared.seats count size)
  rintro rows ⟨length, entries⟩
  apply (WP.spec_ok _).mpr
  refine ⟨rfl, length, ?_⟩
  intro i hi
  have hs : i < prepared.seats.val.length := by omega
  have hr : i < (alloc.vec.Vec.val rows).length := by omega
  obtain ⟨id, p, city, entry, hid, pid, tribe, coords, cities, idx, owner, units, territory⟩ :=
    entries i hr hs hi
  have read := lookup_slot rows i id p hr hid entry
  refine ⟨prepared.seats.val[i], id, List.getElem?_eq_getElem hs, hid,
    ⟨p, city, read, pid, tribe, ?_, cities, idx, owner⟩, p, city, read, coords, units, cities, territory⟩
  rw [coords]

theorem draft_players (cfg : MapGenSettings) (p : placement.MapgenProfile) (prepared : Prepared)
    (count : cfg.tribes.val.length ≤ 6)
    (h : quota.prepare_draft cfg p = ok (some prepared))
    (size : prepared.seats.val.length = cfg.tribes.val.length) :
    quota.draft cfg p ⦃ result => ∃ board, result = some board ∧
      PlayersPublished prepared cfg.tribes.deref board ⦄ := by
  simp only [quota.draft, h, bind_ok]
  apply WP.spec_bind (publish_players prepared cfg.tribes.deref
    (by simpa [alloc.vec.Vec.deref] using count) (by simpa [alloc.vec.Vec.deref] using size))
  intro board hboard
  exact (WP.spec_ok _).mpr ⟨board, rfl, hboard⟩

theorem fallback_players (cfg : MapGenSettings) (p : placement.MapgenProfile)
    (plan : alloc.vec.Vec quota.reserve.Start) (prepared : Prepared)
    (count : cfg.tribes.val.length ≤ 6)
    (h : quota.canonical.construct cfg p plan = ok prepared)
    (size : prepared.seats.val.length = cfg.tribes.val.length) :
    quota.fallback cfg p plan ⦃ board => PlayersPublished prepared cfg.tribes.deref board ⦄ := by
  simp only [quota.fallback, h, bind_ok]
  exact publish_players prepared cfg.tribes.deref
    (by simpa [alloc.vec.Vec.deref] using count) (by simpa [alloc.vec.Vec.deref] using size)

#print axioms publish_players
#print axioms draft_players
#print axioms fallback_players

end QuotaProof
