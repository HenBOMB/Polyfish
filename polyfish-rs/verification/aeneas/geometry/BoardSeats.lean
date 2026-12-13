import StartingUnit
import FinishProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.states polyfish.types polyfish.mapgen polyfish.mapgen.players
open QuotaProof TerritoryProof

namespace BoardSeats
set_option maxHeartbeats 3000000
set_option maxRecDepth 4000

def UnitAt (tribe : TribeType) (pid : I32) (cap : coords.Coords) (p : TribeState) :=
  ∃ u, p.units.val = [u] ∧ StartingUnit.correct tribe pid cap u ∧ u.effects = 0#u16

theorem seat_total (tribe : TribeType) (pid : I32) (cap : coords.Coords) :
    board.seat tribe pid cap ⦃ s => s.capital = cap ∧ UnitAt tribe pid cap s.player ⦄ := by
  obtain ⟨u, hu, good, clear⟩ := StartingUnit.starts_total tribe pid cap
  unfold StartingUnit.start at hu
  unfold board.seat
  simp only [TribeState.Insts.CoreDefaultDefault.default, name.StateName.Insts.CoreDefaultDefault.default,
    enum_sets.UniqueImprovements.Insts.CoreDefaultDefault.default, tile_sets.PlayerIdSet.Insts.CoreDefaultDefault.default,
    deferred_map.DeferredMap.Insts.CoreDefaultDefault.default, coords.Coords.Insts.CoreDefaultDefault.default,
    CityState.Insts.CoreDefaultDefault.default, bind_ok, hu]
  cases tribe <;> simp [alloc.vec.Vec.push, alloc.vec.Vec.with_capacity, alloc.vec.Vec.new,
    U32.max_eq, WP.spec_ok, UnitAt, good, clear]

def Provided (ts : Slice TribeType) (cs : Slice coords.Coords) (xs : Roster) : Prop :=
  ∀ j (h : j < xs.val.length) (ht : j < ts.val.length) (hc : j < cs.val.length),
    xs.val[j].capital = cs.val[j] ∧
    ∃ pid : I32, pid.val = (j : Int) + 1 ∧ UnitAt ts.val[j] pid cs.val[j] xs.val[j].player

theorem seats_total (ts : Slice TribeType) (cs : Slice coords.Coords)
    (count : ts.val.length ≤ 6) (len : cs.val.length = ts.val.length) :
    board.seats ts cs ⦃ xs => xs.val.length = ts.val.length ∧ Provided ts cs xs ⦄ := by
  let inv (q : Roster × Usize) := q.1.val.length = q.2.val ∧
    q.2.val ≤ cs.val.length ∧ Provided ts cs q.1
  unfold board.seats board.seats_loop
  refine loop.spec_decr_nat (fun (q : Roster × Usize) => cs.val.length - q.2.val)
    inv _ _ _ ?_ ?_
  · rintro ⟨xs, i⟩ ⟨size, bound, old⟩
    change xs.val.length = i.val at size
    change i.val ≤ cs.val.length at bound
    change Provided ts cs xs at old
    unfold board.seats_loop.body
    by_cases more : i.val < cs.val.length
    · have inside : i < cs.len := by simpa [UScalar.lt_equiv] using more
      simp only [inside, ite_true]
      have fit : i.val < ts.val.length := by omega
      apply WP.spec_bind (Slice.index_usize_spec ts i fit)
      intro tribe ht
      simp only [ht, lift, bind_ok]
      apply WP.spec_bind (Slice.index_usize_spec cs i more)
      intro cap hc
      subst cap
      let id := I32.wrapping_add (UScalar.hcast .I32 i) 1#i32
      apply WP.spec_bind (seat_total ts.val[i.val] id cs.val[i.val])
      rintro seat ⟨center, units⟩
      have room : 6 < Usize.max := by
        rcases Usize.bounds_eq with h | h <;> rw [h] <;> simp [U32.max_eq, U64.max_eq]
      apply WP.spec_bind (alloc.vec.Vec.push_spec xs seat (by omega))
      intro ys pushed
      apply (WP.spec_ok _).mpr
      change inv (ys, Usize.wrapping_add i 1#usize) ∧
        cs.val.length - (Usize.wrapping_add i 1#usize).val < cs.val.length - i.val
      have inc := next_slot i (by omega)
      have sy : ys.val.length = i.val + 1 := by simp [pushed, size]
      refine ⟨⟨sy.trans inc.symm, by dsimp; omega, ?_⟩, by omega⟩
      intro j hj ht' hc'
      change j < ys.val.length at hj
      by_cases last : j = i.val
      · subst j
        have hit : ys.val[i.val] = seat := by simp [pushed, ← size]
        simp only [hit]
        exact ⟨center, id, player_number i (by omega), units⟩
      · have prior : j < xs.val.length := by omega
        have hit : ys.val[j] = xs.val[j] := by simp [pushed, List.getElem_append_left prior]
        simp only [hit]
        exact old j prior ht' hc'
    · have stop : ¬ i < cs.len := by simpa [UScalar.lt_equiv] using more
      simp only [stop, ite_false]
      exact (WP.spec_ok _).mpr ⟨by omega, old⟩
  · refine ⟨rfl, Nat.zero_le _, ?_⟩
    intro j hj
    exact (Nat.not_lt_zero j hj).elim

structure Loaded (cfg : MapGenSettings) (profile : placement.MapgenProfile)
    (layout : board.Layout) (caps : Slice coords.Coords) (sym : Bool) (w : I32)
    (p : Prepared) : Prop where
  width : p.board.settings.size = w
  settings : p.board.settings.seed = cfg.seed ∧ p.board.settings.version = cfg.version ∧
    p.board.settings.map_type = cfg.map_type ∧ p.board.settings.mapgen_profile = profile ∧
    p.board.settings.symmetric = (if sym then some true else none)
  indexed : p.board.tiles = .Indexed layout.tiles
  structures : p.board.structures = ⟨layout.structures, layout.structure_order, none⟩
  resources : p.board.resources = .Dense layout.resources layout.resource_order
  size : p.seats.val.length = cfg.tribes.val.length
  seats : Provided cfg.tribes.deref caps p.seats

theorem prepare_total (cfg : MapGenSettings) (profile : placement.MapgenProfile)
    (layout : board.Layout) (caps : Slice coords.Coords) (sym : Bool) (w : I32)
    (width : cfg.size.get_size = ok w)
    (count : cfg.tribes.val.length ≤ 6) (len : caps.val.length = cfg.tribes.val.length) :
    board.prepare cfg profile layout caps sym ⦃ p => Loaded cfg profile layout caps sym w p ⦄ := by
  have empty : ∃ b, GameState.Insts.CoreDefaultDefault.default = ok b := by
    simp only [GameState.Insts.CoreDefaultDefault.default, GameSettings.Insts.CoreDefaultDefault.default,
      default_turn, default_max_turns, name.StateName.Insts.CoreDefaultDefault.default,
      deferred_map.DeferredMap.Insts.CoreDefaultDefault.default,
      board_tribes.BoardTribes.Insts.CoreDefaultDefault.default,
      board_tiles.BoardTiles.Insts.CoreDefaultDefault.default, board_tiles.indexed.empty,
      board_structures.BoardStructures.Insts.CoreDefaultDefault.default,
      board_resources.BoardResources.Insts.CoreDefaultDefault.default,
      board_resources.BoardResources.from_rows, board_structures.BoardStructures.from_rows, lift, bind_ok]
    exact ⟨_, rfl⟩
  obtain ⟨b, hb⟩ := empty
  have ts : cfg.tribes.deref.val = cfg.tribes.val := by simp [alloc.vec.Vec.deref]
  have init := seats_total cfg.tribes.deref caps (by rwa [ts]) (by rwa [ts])
  cases sym <;>
    simp only [board.prepare, hb, width, board_tiles.BoardTiles.from_rows,
      deferred_map.DeferredMap.Insts.CoreDefaultDefault.default,
      board_resources.BoardResources.from_rows, board_structures.BoardStructures.from_rows,
      Bool.false_eq_true, ite_true, ite_false, lift, bind_ok] <;>
    apply WP.spec_bind init <;> rintro roster ⟨size, seats⟩ <;>
    exact (WP.spec_ok _).mpr ⟨rfl, ⟨rfl,rfl,rfl,rfl,rfl⟩, rfl, rfl, rfl, by rwa [ts] at size, seats⟩

#print axioms prepare_total
#print axioms seat_total
#print axioms seats_total
end BoardSeats
