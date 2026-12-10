import BoardTilesDense

open Aeneas Aeneas.Std Result
open polyfish.states.board_tiles.indexed

namespace BoardTilesDenseProof

def RowMajor {T : Type u} (rows : List (I32 × T)) : Prop :=
  rows.map (fun row => row.1.val) = (List.range rows.length).map Int.ofNat

private theorem position (key : I32) (bounds : 0 ≤ key.val ∧ key.val ≤ 900) :
    lift (IScalar.hcast .Usize key) ⦃ i => i.val = key.val.toNat ⦄ := by
  have fits : key.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
  apply WP.spec_mono (IScalar.hcast_inBounds_spec .Usize key ⟨bounds.1, fits⟩)
  intro i hi
  change (i.val : Int) = key.val at hi
  omega

theorem empty_exact (T : Type u) :
    empty T ⦃ tiles => tiles.val = [] ∧ RowMajor tiles.val ⦄ := by
  simp [empty, RowMajor, alloc.vec.Vec.new, WP.spec_ok]

theorem get_exact {T : Type u} (tiles : Slice (I32 × T)) (key : I32)
    (bounds : 0 ≤ key.val ∧ key.val ≤ 900) :
    polyfish.states.board_tiles.indexed.get tiles key
      ⦃ value => value = tiles.val[key.val.toNat]?.map Prod.snd ⦄ := by
  unfold polyfish.states.board_tiles.indexed.get
  apply WP.spec_bind (position key bounds)
  intro i hi
  simp only [core.slice.Slice.get, core.slice.index.Usize.get,
    Slice.getElem?_Usize_eq, bind_ok, hi]
  cases tiles.val[key.val.toNat]? with
  | none => exact (WP.spec_ok _).mpr rfl
  | some row => rcases row with ⟨stored, tile⟩; exact (WP.spec_ok _).mpr rfl

theorem key_at_slot {T : Type u} (rows : List (I32 × T)) (major : RowMajor rows)
    (slot : Nat) (stored : I32) (tile : T) (hit : rows[slot]? = some (stored, tile)) :
    stored.val = slot := by
  have h := List.getElem?_eq_some_iff.mp hit
  have eq := congrArg (fun keys : List Int => keys[slot]?) major
  simpa [List.getElem?_map, List.getElem?_range, h.1, h.2] using eq

private theorem update_keeps_keys {T : Type u} (rows : List (I32 × T)) (major : RowMajor rows)
    (slot : Nat) (stored : I32) (tile replacement : T) (hit : rows[slot]? = some (stored, tile)) :
    RowMajor (rows.set slot (stored, replacement)) := by
  obtain ⟨within, atSlot⟩ := List.getElem?_eq_some_iff.mp hit
  have inKeys : slot < (rows.map (fun row => row.1.val)).length := by simpa using within
  have sameKey : (rows.map (fun row => row.1.val))[slot] = stored.val := by simp [atSlot]
  unfold RowMajor
  rw [List.length_set, List.map_set, ← sameKey, List.set_getElem_self inKeys]
  exact major

private theorem set_opt_some {T : Type u} (rows : List T) (slot : Nat) (replacement : T) :
    rows.set_opt slot (some replacement) = rows.set slot replacement := by
  induction rows generalizing slot with
  | nil => simp
  | cons row rest tail =>
    cases slot with
    | zero => simp
    | succ slot => simp [tail, List.set_cons_succ]

private theorem set_opt_none {T : Type u} (rows : List T) (slot : Nat) :
    rows.set_opt slot none = rows := by
  induction rows generalizing slot with
  | nil => simp
  | cons row rest tail =>
    cases slot with
    | zero => simp
    | succ slot => simp [tail]

theorem get_mut_exact {T : Type u} (tiles : Slice (I32 × T)) (key stored : I32) (tile : T)
    (bounds : 0 ≤ key.val ∧ key.val ≤ 900) (major : RowMajor tiles.val)
    (hit : tiles.val[key.val.toNat]? = some (stored, tile)) :
    get_mut tiles key ⦃ r => r.1 = some tile ∧ ∀ replacement : T,
      (r.2 (some replacement)).val = tiles.val.set key.val.toNat (stored, replacement) ∧
        RowMajor (r.2 (some replacement)).val ⦄ := by
  unfold get_mut
  apply WP.spec_bind (position key bounds)
  intro i hi
  simp only [core.slice.Slice.get_mut, core.slice.index.Usize.get_mut,
    Slice.getElem?_Usize_eq, bind_ok, hi, hit]
  apply (WP.spec_ok _).mpr
  refine ⟨rfl, fun replacement => ?_⟩
  have hset : (tiles.set_opt i (some (stored, replacement))).val = tiles.val.set key.val.toNat (stored, replacement) := by
    simp only [Slice.set_opt_val_eq, hi, set_opt_some]
  exact ⟨hset, hset ▸ update_keeps_keys tiles.val major key.val.toNat stored tile replacement hit⟩

theorem get_mut_miss {T : Type u} (tiles : Slice (I32 × T)) (key : I32)
    (bounds : 0 ≤ key.val ∧ key.val ≤ 900) (miss : tiles.val[key.val.toNat]? = none) :
    get_mut tiles key ⦃ r => r.1 = none ∧ ∀ replacement : Option T,
      (r.2 replacement).val = tiles.val ⦄ := by
  unfold get_mut
  apply WP.spec_bind (position key bounds)
  intro i hi
  simp only [core.slice.Slice.get_mut, core.slice.index.Usize.get_mut,
    Slice.getElem?_Usize_eq, bind_ok, hi, miss]
  exact (WP.spec_ok _).mpr ⟨rfl, fun _ => by simp only [Slice.set_opt_val_eq, set_opt_none]⟩

theorem append_exact {T : Type u} (tiles : alloc.vec.Vec (I32 × T)) (key : I32) (tile : T)
    (next : key.val = (tiles.length : Int)) (bounded : tiles.length < 900) (major : RowMajor tiles.val) :
    polyfish.states.board_tiles.indexed.insert tiles key tile
      ⦃ r => r.1 = .Ok none ∧ r.2.val = tiles.val ++ [(key, tile)] ∧
      RowMajor r.2.val ⦄ := by
  have keyBounds : 0 ≤ key.val ∧ key.val ≤ 900 := by omega
  unfold polyfish.states.board_tiles.indexed.insert
  apply WP.spec_bind (position key keyBounds)
  intro i hi
  have toPos : key.val.toNat = tiles.length := by omega
  have iLength : i = tiles.len := UScalar.eq_of_val_eq (hi.trans (toPos.trans tiles.len_val.symm))
  simp only [iLength, ite_true]
  have capacity : tiles.length < Usize.max := by
    rcases Usize.bounds_eq with h | h <;> rw [h] <;> simp only [U32.max_eq, U64.max_eq] <;> omega
  refine WP.spec_bind (alloc.vec.Vec.push_spec tiles (key, tile) capacity) ?_
  intro result hresult
  apply (WP.spec_ok _).mpr
  refine ⟨rfl, hresult, ?_⟩
  change RowMajor tiles.val at major
  unfold RowMajor at *
  rw [hresult, List.map_append, major]
  simp [List.range_succ, next]

theorem replace_exact {T : Type u} (tiles : alloc.vec.Vec (I32 × T)) (key stored : I32)
    (replacement previous : T) (bounds : 0 ≤ key.val ∧ key.val ≤ 900) (major : RowMajor tiles.val)
    (hit : tiles.val[key.val.toNat]? = some (stored, previous)) :
    polyfish.states.board_tiles.indexed.insert tiles key replacement
      ⦃ r => r.1 = .Ok (some previous) ∧ r.2.val = tiles.val.set key.val.toNat (stored, replacement) ∧
        RowMajor r.2.val ⦄ := by
  have lt : key.val.toNat < tiles.length := (List.getElem?_eq_some_iff.mp hit).1
  unfold polyfish.states.board_tiles.indexed.insert
  apply WP.spec_bind (position key bounds)
  intro i hi
  have notLength : i ≠ tiles.len := by
    intro eq
    have same := congrArg UScalar.val eq
    rw [hi, tiles.len_val] at same
    omega
  simp only [notLength, ite_false, alloc.vec.Vec.deref_mut, lift, bind_ok]
  apply WP.spec_bind (get_mut_exact tiles.slice key stored previous bounds major hit)
  rintro ⟨value, back⟩ ⟨observed, updated⟩
  change value = some previous at observed
  dsimp only
  rw [observed]
  exact (WP.spec_ok _).mpr ⟨rfl, updated replacement⟩

#print axioms empty_exact
#print axioms get_exact
#print axioms key_at_slot
#print axioms get_mut_exact
#print axioms get_mut_miss
#print axioms append_exact
#print axioms replace_exact

end BoardTilesDenseProof
