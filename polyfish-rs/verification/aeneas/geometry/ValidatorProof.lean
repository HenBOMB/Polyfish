import SearchProof
import ReservedBoard

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.states polyfish.types polyfish.mapgen polyfish.mapgen.quota
open polyfish.mapgen.players polyfish.states.board_tiles
open BoardTilesDenseProof TerritoryProof PolyfishGeometry

namespace QuotaProof
set_option maxHeartbeats 2500000
set_option maxRecDepth 4000

private theorem same_result {α : Type} {a b : α} (h : ok a = ok b) : a = b := by
  simpa using h

private theorem covers (w cap k : I32) (xs : Slice I32)
    (size : 0 < w.val) (bounds : on_board w k)
    (exactSites : xs.val.map IScalar.val = squareSites cap.val 1 w.val)
    (near : distance cap.val k.val w.val = 1) : k ∈ xs.val := by
  have h : k.val ∈ squareSites cap.val 1 w.val := by
    rw [mem_squareSites _ _ _ _ (by decide)]
    have close := max_le_iff.mp (show max |cap.val % w.val - k.val % w.val|
        |cap.val / w.val - k.val / w.val| ≤ 1 from near.le)
    rw [abs_le, abs_le] at close
    refine ⟨k.val / w.val, k.val % w.val,
      ⟨Int.ediv_nonneg bounds.1 size.le, Int.ediv_lt_of_lt_mul size bounds.2⟩,
      ⟨Int.emod_nonneg _ size.ne', Int.emod_lt_of_pos _ size⟩, ?_, ?_, ?_, ?_, ?_⟩
    · omega
    · omega
    · omega
    · omega
    · rw [Int.add_comm, Int.emod_add_ediv_mul]
  rw [← exactSites, List.mem_map] at h
  obtain ⟨v, hv, eq⟩ := h
  exact IScalar.eq_of_val_eq eq ▸ hv

private theorem found_all {s : GameState} {pid cap a b : I32} {t : TribeType}
    {xs : Slice I32} (width : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30)
    (inside : on_board s.settings.size cap)
    (exactSites : xs.val.map IScalar.val = squareSites cap.val 1 s.settings.size.val)
    (found : Found s pid t cap xs a b)
    (needs : required t ≠ none → ∃ i, Site s pid t cap i ∧
      (t ≠ .Zebasi → ∃ j, i ≠ j ∧ Site s pid t cap j)) :
    required t ≠ none → neighbor s cap a pid t = ok true ∧
      (t ≠ .Zebasi → a ≠ b ∧ neighbor s cap b pid t = ok true) := by
  intro need
  rcases found with ⟨first, second, diff⟩ | ⟨_, _, single⟩
  · exact ⟨first, fun _ => ⟨diff, second⟩⟩
  obtain ⟨i, hi, two⟩ := needs need
  have all (k : I32) (hk : Site s pid t cap k) : k = a :=
    single k (covers _ _ _ _ width.1 hk.1 exactSites hk.2.1) (neighbor_accepts width inside hk)
  refine ⟨by rw [← all i hi]; exact neighbor_accepts width inside hi, ?_⟩
  intro more
  obtain ⟨j, diff, hj⟩ := two more
  exact (diff ((all i hi).trans (all j hj).symm)).elim

private theorem seat_complete (s : GameState) (pid cap : I32) (t : TribeType)
    (width : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30)
    (dense : Dense s) (inside : on_board s.settings.size cap)
    (record : Recorded s pid t cap)
    (territory : ∃ player city, board_tribes.BoardTribes.get s.tribes pid = ok (some player) ∧
      player.cities.val = [city] ∧
      city._territory.val.map IScalar.val = squareSites cap.val 1 s.settings.size.val) :
    seat_ok s pid t ⦃ accepted => HasStart s pid t → accepted = true ⦄ := by
  obtain ⟨r, c, hr, rid, rt, start, cities, idx, owner⟩ := record
  obtain ⟨r', c', hr', hc', square⟩ := territory
  obtain rfl := Option.some.inj (same_result (hr.symm.trans hr'))
  have same : c = c' := by simpa using cities.symm.trans hc'
  subst c'
  have exactSites : c._territory.deref.val.map IScalar.val = squareSites cap.val 1 s.settings.size.val := by
    simpa [alloc.vec.Vec.deref] using square
  have small := length_square_le cap.val 1 s.settings.size.val
  rw [← exactSites, List.length_map] at small
  have nines : c._territory.deref.val.length ≤ 900 := le_trans small (by decide)
  have one : r.cities.len = 1#usize := by
    apply UScalar.eq_of_val_eq
    simp [cities]
  obtain ⟨city, read, eq⟩ := returns (alloc.vec.Vec.index_usize_spec r.cities 0#usize
    (by simp [alloc.vec.Vec.length, cities]))
  have cityEq : city = c := by simpa [cities] using eq
  rw [cityEq] at read
  have sameTribe : core.cmp.PartialEq.ne.trait_default TribeType.Insts.CoreCmpPartialEqTribeType t t =
      ok false := by
    simp [TribeType.Insts.CoreCmpPartialEqTribeType.eq, core.cmp.PartialEq.ne.trait_default,
      core.cmp.PartialEq.ne.default]
  have lo : ¬ cap < 0#i32 := by simp [IScalar.lt_equiv, inside.1]
  have hi : ¬ cap ≥ I32.wrapping_mul s.settings.size s.settings.size := by
    rw [GE.ge, IScalar.le_equiv, width_sq _ width]
    exact not_le.mpr inside.2
  have lookup : BoardTiles.get s.tiles cap ⦃ _ => True ⦄ := by
    obtain ⟨rows, tiles⟩ := dense.1
    simp only [tiles, BoardTiles.get]
    have small : cap.val ≤ 900 := by
      obtain ⟨a, b⟩ := width
      nlinarith [inside.2]
    exact WP.spec_mono (get_exact rows.deref cap ⟨inside.1, small⟩) (fun _ _ => trivial)
  obtain ⟨atCap, got, _⟩ := returns lookup
  obtain ⟨⟨a,b⟩, ran, found⟩ := returns (locate_complete s pid t cap _ dense width inside nines)
  simp only [seat_ok, player, hr, bind_ok, rid, rt, start, one, sameTribe, bne_self_eq_false,
    Bool.false_eq_true, ite_false, alloc.vec.Vec.index_slice_index, read, idx, owner, ran, lo,
    lift, hi, got]
  by_cases success : HasStart s pid t
  · obtain ⟨other, tile, ⟨rr, _, rread, _, _, rcap, _⟩, _, hit, marked, owns, needs⟩ := success
    obtain rfl := Option.some.inj (same_result (hr.symm.trans rread))
    have he : other = cap := rcap.symm.trans start
    rw [he] at hit needs
    have present : atCap = some tile := same_result (got.symm.trans hit)
    simp only [present, marked, owns, bne_self_eq_false, Bool.false_eq_true, ite_false]
    have foods := found_all width inside exactSites found needs
    have oneFood (need : required t ≠ none) :
        neighbor s cap a pid t ⦃ accepted => HasStart s pid t → accepted = true ⦄ := by
      have first : neighbor s cap a pid t = ok true := (foods need).1
      rw [first]
      exact (WP.spec_ok _).mpr (fun _ => rfl)
    have twoFoods (need : required t ≠ none) (two : t ≠ .Zebasi) :
        (if a != b then (do
          let good ← neighbor s cap a pid t
          if good then neighbor s cap b pid t else ok false) else ok false)
          ⦃ accepted => HasStart s pid t → accepted = true ⦄ := by
      have first : neighbor s cap a pid t = ok true := (foods need).1
      have pair : a ≠ b ∧ neighbor s cap b pid t = ok true := (foods need).2 two
      simp only [bne_iff_ne.mpr pair.1, first, pair.2, bind_ok, ite_true]
      exact (WP.spec_ok _).mpr (fun _ => rfl)
    cases t <;> first
      | exact (WP.spec_ok _).mpr (fun _ => rfl)
      | exact oneFood (by simp [required])
      | exact twoFoods (by simp [required]) (by intro heq; cases heq)
  · obtain ⟨v, testA, _⟩ := returns (neighbor_total s cap a pid t dense width inside)
    obtain ⟨z, testB, _⟩ := returns (neighbor_total s cap b pid t dense width inside)
    cases atCap
    · exact (WP.spec_ok _).mpr (fun h => (success h).elim)
    simp only
    split
    · exact (WP.spec_ok _).mpr (fun h => (success h).elim)
    split
    · exact (WP.spec_ok _).mpr (fun h => (success h).elim)
    have oneFood : neighbor s cap a pid t ⦃ accepted => HasStart s pid t → accepted = true ⦄ := by
      rw [testA]
      exact (WP.spec_ok _).mpr (fun h => (success h).elim)
    have twoFoods :
        (if a != b then (do
          let good ← neighbor s cap a pid t
          if good then neighbor s cap b pid t else ok false) else ok false)
          ⦃ accepted => HasStart s pid t → accepted = true ⦄ := by
      simp only [testA, testB, bind_ok]
      split_ifs <;> exact (WP.spec_ok _).mpr (fun h => (success h).elim)
    cases t <;> first
      | exact (WP.spec_ok _).mpr (fun _ => rfl)
      | exact oneFood
      | exact twoFoods


def ResourcesDense (p : Prepared) : Prop := ∃ cells order, p.board.resources = .Dense cells order

theorem validation_exact (cfg : MapGenSettings) (p : Prepared) (xs : Rows) (s : GameState)
    (ready : Ready p cfg.tribes.deref xs) (storage : ResourcesDense p)
    (finished : Finished p xs cfg.tribes.deref s) :
    valid cfg s ⦃ accepted => accepted = true ↔ Quotas cfg s ⦄ := by
  have ts : cfg.tribes.deref.val = cfg.tribes.val := by simp [alloc.vec.Vec.deref]
  have count := ready.count
  rw [ts] at count
  have complete : valid cfg s ⦃ accepted => Quotas cfg s → accepted = true ⦄ := by
    obtain ⟨frame, _, indexed, entries⟩ := finished
    have width : s.settings.size = p.board.settings.size := by rw [frame]
    have wide : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30 := by rw [width]; exact ready.width
    have dense : Dense s := ⟨indexed, by rw [frame]; exact storage⟩
    have anySize : cfg.size.get_size ⦃ _ => True ⦄ := by
      cases cfg.size <;> exact (WP.spec_ok _).mpr trivial
    unfold valid
    obtain ⟨w, hw, _⟩ := returns anySize
    rw [hw, bind_ok]
    split
    next mismatch =>
      apply (WP.spec_ok _).mpr
      intro q
      have eq : w = s.settings.size := same_result (hw.symm.trans q.1)
      simp [eq] at mismatch
    unfold all_seats all_seats_loop
    refine loop.spec_decr_nat (fun i : Usize => cfg.tribes.val.length - i.val)
      (fun _ => True) _ _ _ ?_ trivial
    intro i _
    simp only [all_seats_loop.body, lift, bind_ok]
    split
    next go =>
      have fit : i.val < cfg.tribes.deref.length := by simpa [UScalar.lt_equiv] using go
      have inList : i.val < cfg.tribes.deref.val.length := fit
      have seat : i.val < p.seats.val.length := by rw [ready.seats]; exact inList
      have hi : i.val < cfg.tribes.val.length := by rwa [ts] at inList
      have six : i.val < 6 := by omega
      have inc := TerritoryProof.next_slot i (by omega)
      obtain ⟨pid, hid, recorded, ⟨player, city, lookup, _, _, cities, area⟩, _⟩ :=
        entries i.val inList seat
      have id : I32.wrapping_add (UScalar.hcast .I32 i) 1#i32 = pid :=
        IScalar.eq_of_val_eq ((player_number i six).trans hid.symm)
      have inside := ready.caps p.seats.val[i.val] (List.getElem_mem seat)
      have check := seat_complete s pid p.seats.val[i.val].capital.idx
        cfg.tribes.deref.val[i.val] wide dense (by rw [width]; exact inside)
        recorded ⟨player, city, lookup, cities, by rw [width]; exact area⟩
      rw [id]
      apply WP.spec_bind (Slice.index_usize_spec _ _ fit)
      intro tribe htribe
      rw [htribe]
      apply WP.spec_bind check
      intro accepted ok
      cases accepted
      · apply (WP.spec_ok _).mpr
        intro quotas
        obtain ⟨other, otherId, start⟩ := quotas.2 i.val hi
        have same := IScalar.eq_of_val_eq (otherId.trans hid.symm)
        subst other
        exact ok (by simpa only [ts] using start)
      · exact (WP.spec_ok _).mpr ⟨trivial, by omega⟩
    · exact (WP.spec_ok _).mpr (fun _ => rfl)
  obtain ⟨accepted, ran, ok⟩ := returns complete
  rw [ran, WP.spec_ok]
  exact ⟨fun yes => valid_sound count (by rw [ran, yes]), ok⟩

#print axioms validation_exact


def DraftReady (cfg : MapGenSettings) (profile : placement.MapgenProfile) : Prop :=
  prepare_draft cfg profile ⦃ result => ∀ p, result = some p →
    ∃ xs, Ready p cfg.tribes.deref xs ∧ ResourcesDense p ⦄

def RecoveryReady (cfg : MapGenSettings) (profile : placement.MapgenProfile) : Prop :=
  ∀ w plan, cfg.size.get_size = ok w → reserve.build w cfg.tribes.deref = ok plan →
    canonical.construct cfg profile plan ⦃ p =>
      ∃ xs, Materialized cfg plan p xs ∧ ResourcesDense p ⦄

theorem generate_from_preparation (cfg : MapGenSettings) (profile : placement.MapgenProfile)
    (count : cfg.tribes.val.length ≤ 6)
    (seeded : DraftReady cfg profile) (recovery : RecoveryReady cfg profile) :
    quota.generate cfg profile ⦃ s => Quotas cfg s ⦄ := by
  have width : cfg.size.get_size ⦃ w => 11 ≤ w.val ∧ w.val ≤ 30 ⦄ := by
    cases cfg.size <;> simp only [MapSize.get_size, WP.spec_ok] <;> decide
  obtain ⟨w, size, wide⟩ := returns width
  obtain ⟨plan, built, _⟩ := returns (StartPlan.build_total w cfg.tribes.deref wide
    (by simpa [alloc.vec.Vec.deref] using count))
  have recover : (do
      let board ← fallback cfg profile plan
      let pass ← valid cfg board
      massert pass
      ok board) ⦃ s => Quotas cfg s ⦄ := by
    obtain ⟨p, run, xs, material, storage⟩ := returns (recovery w plan size built)
    have same : p.board.settings.size = w := same_result (material.width.symm.trans size)
    apply WP.spec_bind (fallback_quotas cfg profile plan p xs count (by rwa [same]) run material)
    rintro board ⟨quotaOk, ready, finished⟩
    apply WP.spec_bind (validation_exact cfg p xs board ready storage finished)
    intro passed iff
    rw [iff.mpr quotaOk]
    simp only [massert, ite_true, bind_ok, WP.spec_ok]
    exact quotaOk
  obtain ⟨drafted, ran, seeds⟩ := returns seeded
  simp only [quota.generate, size, built, bind_ok]
  cases drafted with
  | none =>
    simp only [draft, ran, bind_ok, quota.select]
    exact recover
  | some p =>
    obtain ⟨xs, ready, storage⟩ := seeds p rfl
    apply WP.spec_bind (draft_players cfg profile p xs ready ran)
    rintro _ ⟨b, rfl, finished⟩
    simp only [quota.select]
    apply WP.spec_bind (validation_exact cfg p xs b ready storage finished)
    intro yes iff
    cases yes
    · exact recover
    · exact (WP.spec_ok _).mpr (iff.mp rfl)

#print axioms generate_from_preparation

end QuotaProof
