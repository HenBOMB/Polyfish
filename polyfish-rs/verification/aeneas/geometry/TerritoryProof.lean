import BoardTilesDenseProof
import GeometryUniversal

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.states polyfish.mapgen polyfish.types
open polyfish.states.board_tiles polyfish.mapgen.players
open BoardTilesDenseProof
namespace TerritoryProof
set_option maxHeartbeats 1500000
set_option maxRecDepth 4000

abbrev Rows := alloc.vec.Vec (I32 × TileState)

theorem update_at (xs : Rows) (key stored : I32) (tile : TileState)
    (bounds : 0 ≤ key.val ∧ key.val ≤ 900) (major : RowMajor xs.val)
    (hit : xs.val[key.val.toNat]? = some (stored, tile)) :
    BoardTiles.get_mut (.Indexed xs) key ⦃ r => r.1 = some tile ∧ ∀ t : TileState,
      ∃ ys : Rows, r.2 (some t) = .Indexed ys ∧
        ys.val = xs.val.set key.val.toNat (stored, t) ∧ RowMajor ys.val ⦄ := by
  simp only [BoardTiles.get_mut, alloc.vec.Vec.deref_mut, lift, bind_ok]
  apply WP.spec_bind (get_mut_exact xs.slice key stored tile bounds major hit)
  rintro ⟨value, back⟩ ⟨hv, hback⟩
  apply (WP.spec_ok _).mpr
  refine ⟨hv, fun t => ⟨_, rfl, ?_⟩⟩
  exact hback t

theorem read_at (xs : Rows) (key stored : I32) (tile : TileState)
    (bounds : 0 ≤ key.val ∧ key.val ≤ 900)
    (hit : xs.val[key.val.toNat]? = some (stored, tile)) :
    BoardTiles.get (.Indexed xs) key = ok (some tile) := by
  have h := get_exact xs.deref key bounds
  have eq : xs.deref.val = xs.val := by simp [alloc.vec.Vec.deref]
  rw [eq] at h
  rw [hit] at h
  simp only [BoardTiles.get]
  change indexed.get xs.deref key = ok (some tile)
  generalize indexed.get xs.deref key = result at h ⊢
  cases result using Result.cases with
  | ret v => rw [(WP.spec_ok _).mp h]; rfl
  | vis _ _ => simp at h
  | div => simp at h

theorem next_slot (i : Usize) (h : i.val < 900) :
    (Usize.wrapping_add i 1#usize).val = i.val + 1 := by
  rw [Usize.wrapping_add_val_eq]
  have h1 : (1#usize).val = 1 := by scalar_tac
  rw [h1, Nat.mod_eq_of_lt]
  have : 900 < Usize.max := by
    rcases Usize.bounds_eq with h | h <;> rw [h] <;> simp [U32.max_eq, U64.max_eq]
  rw [Usize.max, Usize.numBits] at this
  rw [UScalar.size]
  omega

def ClaimedTile (pid : I32) (cap : coords.Coords) (key : I32) (before after : TileState) : Prop :=
  after.owner = pid ∧ after.terrain_type = before.terrain_type ∧
  after.capital_of = (if key = cap.idx then pid else before.capital_of) ∧
  after.coords = before.coords ∧ after.ruling_city_coords = some cap ∧
  after._unit_owner_id = (if key = cap.idx then some pid else before._unit_owner_id) ∧
  after.effects = before.effects

private theorem claimed_twice {pid cap key a b c} (first : ClaimedTile pid cap key a b)
    (next : ClaimedTile pid cap key b c) : ClaimedTile pid cap key a c := by
  obtain ⟨_, land, mark, coords, _, unit, fx⟩ := first
  obtain ⟨owns, land', mark', coords', ruler, unit', fx'⟩ := next
  exact ⟨owns, land'.trans land, by by_cases h : key = cap.idx <;> simp_all,
    coords'.trans coords, ruler, by by_cases h : key = cap.idx <;> simp_all, fx'.trans fx⟩

theorem claim_step (xs : Rows) (key stored : I32) (tile : TileState)
    (tribe : TribeType) (ts : Slice I32) (pid : I32) (cap : coords.Coords) (i : Usize)
    (inside : i.val < ts.length) (he : ts.val[i.val] = key)
    (bounds : 0 ≤ key.val ∧ key.val ≤ 900) (major : RowMajor xs.val)
    (hit : xs.val[key.val.toNat]? = some (stored, tile)) :
    claim_territory_loop.body ts pid tribe (.Indexed xs) cap i
      ⦃ out => ∃ (ys : Rows) (new : TileState),
        out = cont (.Indexed ys, cap, Usize.wrapping_add i 1#usize) ∧
        RowMajor ys.val ∧ ys.val = xs.val.set key.val.toNat (stored, new) ∧
        ClaimedTile pid cap key tile new ⦄ := by
  have hi : i < ts.len := (UScalar.lt_equiv ..).mpr (by simpa using inside)
  unfold claim_territory_loop.body
  simp only [hi, ite_true]
  apply WP.spec_bind (Slice.index_usize_spec ts i inside)
  intro k hk
  rw [hk, he]
  apply WP.spec_bind (update_at xs key stored tile bounds major hit)
  rintro ⟨v, back⟩ ⟨hv, hb⟩
  change v = some tile at hv
  subst v
  have neq (a b : TerrainType) :
      core.cmp.PartialEq.ne.trait_default TerrainType.Insts.CoreCmpPartialEqTerrainType a b
        ⦃ _ => True ⦄ := by
    unfold core.cmp.PartialEq.ne.trait_default
    change (do let r ← TerrainType.Insts.CoreCmpPartialEqTerrainType.eq a b; ok (!r)) ⦃ _ => True ⦄
    simp [TerrainType.Insts.CoreCmpPartialEqTerrainType.eq, WP.spec_ok]
  let marked := if key = cap.idx then {tile with capital_of := pid, _unit_owner_id := some pid} else tile
  let changed (bt : BoardTiles) := ∃ (rows : Rows) (t : TileState),
    bt = .Indexed rows ∧ RowMajor rows.val ∧ rows.val = xs.val.set key.val.toNat (stored, t) ∧
    ClaimedTile pid cap key tile t
  refine WP.spec_bind (Pₘ := fun r => changed r.1 ∧ r.2 = cap) ?_ ?_
  · refine WP.spec_bind (Pₘ := fun t => t = marked) ?_ ?_
    · split <;> simp_all only [WP.spec_ok, marked, ite_true, ite_false]
    rintro _ rfl
    refine WP.spec_bind (neq marked.terrain_type .Water) ?_
    intro b _
    have updated (climate : TribeType) : changed (back (some {marked with
        ruling_city_coords := some cap, owner := pid, climate})) := by
      obtain ⟨rows, eq, set, major'⟩ := hb {marked with
        ruling_city_coords := some cap, owner := pid, climate}
      refine ⟨rows, _, eq, major', set, ?_⟩
      by_cases h : key = cap.idx <;> simp [ClaimedTile, marked, h]
    refine WP.spec_bind (Pₘ := changed) ?_ (fun _ h => (WP.spec_ok _).mpr ⟨h, rfl⟩)
    cases b
    · exact (WP.spec_ok _).mpr (updated marked.climate)
    · apply WP.spec_bind (neq marked.terrain_type .Ocean)
      intro ocean _
      cases ocean
      · exact (WP.spec_ok _).mpr (updated marked.climate)
      · have climate : tribe_to_climate tribe ⦃ _ => True ⦄ := by
          cases tribe <;> exact (WP.spec_ok _).mpr trivial
        apply WP.spec_bind climate
        exact fun c _ => (WP.spec_ok _).mpr (updated c)
  · rintro ⟨_, c⟩ ⟨⟨rows, newTile, eq, maj, upd, prop⟩, he⟩
    dsimp only at eq he
    subst c
    simp only [eq, lift, bind_ok]
    exact (WP.spec_ok _).mpr ⟨rows, newTile, rfl, maj, upd, prop⟩


def At (xs : Rows) (key : I32) (tile : TileState) : Prop :=
  ∃ stored, xs.val[key.val.toNat]? = some (stored, tile)

def Changes (xs ys : Rows) (pid : I32) (cap : coords.Coords) (seen : I32 → Prop) : Prop :=
  ∀ k t, 0 ≤ k.val → At xs k t →
    ∃ u, At ys k u ∧ (seen k → ClaimedTile pid cap k t u) ∧ (¬seen k → u = t)

theorem claimed (xs : Rows) (pid : I32) (cap : coords.Coords) (tribe : TribeType)
    (ts : Slice I32) (count : ts.val.length ≤ 900)
    (square : ∀ k ∈ ts.val, 0 ≤ k.val ∧ k.val < xs.val.length)
    (size : xs.val.length ≤ 900) (major : RowMajor xs.val) :
    claim_territory (.Indexed xs) ts pid cap tribe
      ⦃ bt => ∃ ys : Rows, bt = .Indexed ys ∧ ys.val.length = xs.val.length ∧
        RowMajor ys.val ∧ Changes xs ys pid cap (· ∈ ts.val) ⦄ := by
  let Seen (n : Nat) (k : I32) := k ∈ ts.val.take n
  let inv (p : BoardTiles × coords.Coords × Usize) := ∃ rows : Rows,
    p.1 = .Indexed rows ∧ p.2.1 = cap ∧ rows.val.length = xs.val.length ∧
    RowMajor rows.val ∧ Changes xs rows pid cap (Seen p.2.2.val)
  unfold claim_territory claim_territory_loop
  refine loop.spec_decr_nat (fun (q : BoardTiles × coords.Coords × Usize) =>
    ts.val.length - q.2.2.val) inv _ _ _ ?_ ?_
  · rintro ⟨bt, c, i⟩ ⟨rows, eq, eqc, len, maj, look⟩
    change bt = .Indexed rows at eq
    change c = cap at eqc
    subst bt c
    change Changes xs rows pid cap (Seen i.val) at look
    by_cases more : i.val < ts.val.length
    · let atKey := ts.val[i.val]
      have slot := square atKey (List.getElem_mem more)
      have fit : atKey.val.toNat < rows.val.length := by omega
      obtain ⟨stored, tile, hrow⟩ : ∃ a b, rows.val[atKey.val.toNat]? = some (a, b) :=
        by
          obtain ⟨a, b, ha⟩ : ∃ a b, rows.val[atKey.val.toNat] = (a,b) := ⟨_, _, rfl⟩
          exact ⟨a,b, (List.getElem?_eq_getElem fit).trans (congrArg some ha)⟩
      apply WP.spec_mono (claim_step rows atKey stored tile tribe ts pid cap i more rfl
        ⟨slot.1, by omega⟩ maj hrow)
      rintro out ⟨ys, new, rfl, newMaj, updated, claimedHere⟩
      have succ := next_slot i (by omega)
      change inv (.Indexed ys, cap, Usize.wrapping_add i 1#usize) ∧
        ts.val.length - (Usize.wrapping_add i 1#usize).val < ts.val.length - i.val
      refine ⟨⟨ys, rfl, rfl, by simp [updated, len], newMaj, ?_⟩, by omega⟩
      change Changes xs ys pid cap (Seen (Usize.wrapping_add i 1#usize).val)
      rw [succ]
      intro k t hk ht
      obtain ⟨u, ⟨s, read⟩, hit, miss⟩ := look k t hk ht
      have step : Seen (i.val + 1) k ↔ Seen i.val k ∨ k = atKey := by
        unfold Seen
        rw [List.take_succ_eq_append_getElem more, List.mem_append, List.mem_singleton]
      by_cases same : k = atKey
      · subst k
        rw [hrow] at read
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj read)
        refine ⟨new, ⟨stored, ?_⟩, fun _ => ?_, fun h => (h (step.mpr (.inr rfl))).elim⟩
        · rw [updated, List.getElem?_set, ite_eq_left rfl, ite_eq_left fit]
        · by_cases prior : Seen i.val atKey
          · exact claimed_twice (hit prior) claimedHere
          · rwa [miss prior] at claimedHere
      · have diff : atKey.val.toNat ≠ k.val.toNat := by
          intro e
          exact same (IScalar.eq_of_val_eq (by omega))
        refine ⟨u, ⟨s, ?_⟩, ?_, ?_⟩
        · rw [updated, List.getElem?_set, ite_eq_right diff, read]
        · exact fun h => hit ((step.mp h).resolve_right same)
        · exact fun h => miss (fun earlier => h (step.mpr (.inl earlier)))
    · have stop : ¬ i < ts.len := by simpa [UScalar.lt_equiv] using more
      simp only [claim_territory_loop.body, stop, ite_false]
      apply (WP.spec_ok _).mpr
      exact ⟨rows, rfl, len, maj, by simpa [Seen, List.take_of_length_le (Nat.le_of_not_lt more)] using look⟩
  · refine ⟨xs, rfl, rfl, rfl, major, ?_⟩
    intro k t _ ht
    exact ⟨t, ht, by simp [Seen], fun _ => rfl⟩

#print axioms claimed
end TerritoryProof
