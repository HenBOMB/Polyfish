import QuotaProof
import TerritoryProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.states polyfish.types polyfish.mapgen polyfish.mapgen.quota
open polyfish.states.board_tiles polyfish.states.board_resources
namespace QuotaProof
set_option maxHeartbeats 2500000
set_option maxRecDepth 4000

def Dense (s : GameState) : Prop :=
  (∃ rows, s.tiles = .Indexed rows) ∧ (∃ slots order, s.resources = .Dense slots order)

theorem returns {α : Type} {m : Result α} {P : α → Prop} (h : WP.spec m P) :
    ∃ x, m = ok x ∧ P x := by
  cases m using Result.cases <;> simp_all [WP.spec_ok]

private theorem matches_total (s : GameState) (k pid : I32) (t : TribeType)
    (dense : Dense s) (bounds : 0 ≤ k.val ∧ k.val ≤ 900) :
    matches_site s k pid t ⦃ _ => True ⦄ := by
  obtain ⟨⟨rows, hr⟩, ⟨cells, order, hc⟩⟩ := dense
  have items : BoardResources.get s.resources k ⦃ _ => True ⦄ := by
    simp only [hc, BoardResources.get, slots.get, lift, bind_ok,
      core.slice.Slice.get, core.slice.index.Usize.get]
    split <;> (try split) <;> exact (WP.spec_ok _).mpr trivial
  have read : BoardTiles.get s.tiles k ⦃ _ => True ⦄ := by
    simp only [hr, BoardTiles.get]
    exact WP.spec_mono (BoardTilesDenseProof.get_exact rows.deref k bounds) (fun _ _ => trivial)
  unfold matches_site
  apply WP.spec_bind read
  rintro (_ | tile) _
  · exact (WP.spec_ok _).mpr trivial
  simp only
  split
  · exact (WP.spec_ok _).mpr trivial
  split
  · exact (WP.spec_ok _).mpr trivial
  apply WP.spec_bind items
  rintro (_ | (_ | item)) _
  · exact (WP.spec_ok _).mpr trivial
  · exact (WP.spec_ok _).mpr trivial
  cases t <;> simp [compatible, WP.spec_ok]
  all_goals cases tile.terrain_type <;> simp [WP.spec_ok]
  all_goals cases item.resource_type <;> exact (WP.spec_ok _).mpr trivial

theorem neighbor_total (s : GameState) (cap k pid : I32) (t : TribeType)
    (dense : Dense s) (width : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30)
    (origin : on_board s.settings.size cap) :
    neighbor s cap k pid t ⦃ _ => True ⦄ := by
  simp only [neighbor, lift, bind_ok]
  split
  next lo =>
    split
    next hi =>
      have hk : on_board s.settings.size k :=
        ⟨by simpa [GE.ge, IScalar.le_equiv] using lo,
         by simpa [IScalar.lt_equiv, width_sq _ width] using hi⟩
      apply WP.spec_bind (distance_spec cap k s.settings.size width origin hk)
      intro d _
      split
      · apply matches_total s k pid t dense
        obtain ⟨a, b⟩ := width
        exact ⟨hk.1, by nlinarith [hk.2]⟩
      · exact (WP.spec_ok _).mpr trivial
    · exact (WP.spec_ok _).mpr trivial
  · exact (WP.spec_ok _).mpr trivial

theorem neighbor_accepts {s : GameState} {cap k pid : I32} {t : TribeType}
    (width : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30)
    (origin : on_board s.settings.size cap) (site : Site s pid t cap k) :
    neighbor s cap k pid t = ok true := by
  obtain ⟨hk, near, tile, item, ht, own, empty, read, kind⟩ := site
  have lo : k ≥ 0#i32 := (IScalar.le_equiv ..).mpr hk.1
  have hi : k < I32.wrapping_mul s.settings.size s.settings.size := by
    rw [IScalar.lt_equiv, width_sq _ width]; exact hk.2
  obtain ⟨d, hd, val⟩ := returns (distance_spec cap k s.settings.size width origin hk)
  have dist : d = 1#i32 := IScalar.eq_of_val_eq (val.trans near)
  simp only [neighbor, lo, hi, lift, bind_ok, hd, dist, ite_true, matches_site,
    ht, own, empty, read, bne_self_eq_false, Bool.false_eq_true, ite_false]
  cases t <;> simp [required] at kind
  all_goals simp [compatible, ← kind.1, ← kind.2]


def Found (s : GameState) (pid : I32) (t : TribeType) (cap : I32) (xs : Slice I32)
    (a b : I32) : Prop :=
  let good := fun k => neighbor s cap k pid t = ok true
  (good a ∧ good b ∧ a ≠ b) ∨
    ((a = (-1)#i32 ∨ good a) ∧ b = (-1)#i32 ∧ ∀ k ∈ xs.val, good k → k = a)

theorem locate_complete (s : GameState) (pid : I32) (t : TribeType) (cap : I32) (xs : Slice I32)
    (dense : Dense s) (width : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30)
    (origin : on_board s.settings.size cap) (small : xs.val.length ≤ 900) :
    locate s pid t cap xs ⦃ pair => Found s pid t cap xs pair.1 pair.2 ⦄ := by
  let good := fun k => neighbor s cap k pid t = ok true
  have missing : ¬good (-1)#i32 := by
    simp [good, neighbor]
  let inv (pair : I32 × Usize) := (pair.1 = (-1)#i32 ∨ good pair.1) ∧
    ∀ k ∈ xs.val.take pair.2.val, good k → k = pair.1
  unfold locate locate_loop
  refine loop.spec_decr_nat (fun p : I32 × Usize => xs.val.length - p.2.val)
    inv _ _ _ ?_ ?_
  · rintro ⟨a, i⟩ ⟨known, scanned⟩
    change a = (-1)#i32 ∨ good a at known
    change ∀ k ∈ xs.val.take i.val, good k → k = a at scanned
    by_cases more : i.val < xs.val.length
    · have go : i < xs.len := by simpa [UScalar.lt_equiv] using more
      have next := TerritoryProof.next_slot i (by omega)
      have step (b : I32) (value : b = (-1)#i32 ∨ good b)
          (earlier : a = b ∨ a = (-1)#i32) (now : good xs.val[i.val] → xs.val[i.val] = b) :
          inv (b, Usize.wrapping_add i 1#usize) ∧
            xs.val.length - (Usize.wrapping_add i 1#usize).val < xs.val.length - i.val := by
        refine ⟨⟨value, ?_⟩, by omega⟩
        intro k h hk
        change k ∈ xs.val.take (Usize.wrapping_add i 1#usize).val at h
        rw [next, List.take_succ_eq_append_getElem more, List.mem_append, List.mem_singleton] at h
        rcases h with h | rfl
        · have prev := scanned k h hk
          rcases earlier with hab | empty
          · exact prev.trans hab
          · exact (missing ((prev.trans empty) ▸ hk)).elim
        · exact now hk
      simp only [locate_loop.body, go, ite_true, lift, bind_ok]
      apply WP.spec_bind (Slice.index_usize_spec xs i more)
      intro k hk
      obtain ⟨okSite, tested, _⟩ := returns (neighbor_total s cap k pid t dense width origin)
      rw [tested, bind_ok]
      change k = xs.val[i.val] at hk
      subst k
      cases okSite
      · exact (WP.spec_ok _).mpr (step a known (.inl rfl) (by simp [good, tested]))
      · simp only [ite_true]
        split
        next empty => exact (WP.spec_ok _).mpr (step _ (.inr tested) (.inr empty) (fun _ => rfl))
        next full =>
          split
          next diff =>
            exact (WP.spec_ok _).mpr (.inl ⟨known.resolve_left full, tested, by simpa using diff⟩)
          next same =>
            exact (WP.spec_ok _).mpr (step a known (.inl rfl) (fun _ => by symm; apply IScalar.eq_of_val_eq; simpa using same))
    · have stop : ¬ i < xs.len := by simpa [UScalar.lt_equiv] using more
      simp only [locate_loop.body, stop, ite_false]
      rw [List.take_of_length_le (Nat.le_of_not_lt more)] at scanned
      exact (WP.spec_ok _).mpr (.inr ⟨known, rfl, scanned⟩)
  · exact ⟨.inl rfl, by simp⟩

#print axioms locate_complete

end QuotaProof
