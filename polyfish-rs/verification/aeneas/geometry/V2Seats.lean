import V2Frame
import V2Starts

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types

namespace V2
set_option maxHeartbeats 2000000

private theorem seat_coords_total (w c : I32) (hw : 11 ≤ w.val) (hc : 0 ≤ c.val) :
    coords.Coords.from_index c w ⦃ z => BoardConstruction.Canonical w c z ⦄ := by
  have hn : w.val ≠ 0 := by omega
  unfold coords.Coords.from_index
  apply WP.spec_bind (I32.rem_spec c (y := w) hn)
  intro x hx
  apply WP.spec_bind (I32.div_spec (x := c) (y := w) hn (by omega))
  intro y hy
  rw [Int.tmod_eq_emod_of_nonneg hc] at hx
  rw [Int.tdiv_eq_ediv_of_nonneg hc] at hy
  exact (WP.spec_ok _).2 ⟨rfl, hx, hy⟩

private def Seats (cfg : MapGenSettings) (w : I32) (f : Frame)
    (homes : alloc.vec.Vec Home) (caps : alloc.vec.Vec coords.Coords) :=
  ∀ i (hi : i < homes.val.length) (hc : i < caps.val.length)
    (ht : i < cfg.tribes.val.length),
    SeatOK cfg.map_type w homes.val[i] caps.val[i] cfg.tribes.val[i] ∧
      caps.val[i].idx.val = ReservedLattice.index w.val (place f i)

theorem build_seats (cfg : MapGenSettings) (w : I32) (sym : Bool) (f : Frame)
    (hw : 11 ≤ w.val ∧ w.val ≤ 30) (hn : cfg.tribes.val.length ≤ 6)
    (frame : FrameOK f w.val cfg.tribes.val.length sym cfg.map_type) :
    Plan.choose_loop cfg.map_type cfg.tribes w cfg.tribes.len sym f
      (alloc.vec.Vec.with_capacity Home cfg.tribes.len)
      (alloc.vec.Vec.with_capacity coords.Coords cfg.tribes.len) .None ⦃ z =>
        z.1.val.length = cfg.tribes.val.length ∧ z.2.val.length = cfg.tribes.val.length ∧
          ∀ i (hi : i < z.1.val.length) (hc : i < z.2.val.length)
            (ht : i < cfg.tribes.val.length),
            SeatOK cfg.map_type w z.1.val[i] z.2.val[i] cfg.tribes.val[i] ∧
              z.2.val[i].idx.val = ReservedLattice.index w.val (place f i) ⦄ := by
  have room : 6 < Usize.max := by
    rcases Usize.bounds_eq with h | h <;> rw [h] <;> simp [U32.max_eq, U64.max_eq]
  let inv (s : alloc.vec.Vec Home × alloc.vec.Vec coords.Coords × ResourceType) :=
    s.2.1.val.length = s.1.val.length ∧ s.1.val.length ≤ cfg.tribes.val.length ∧
      Seats cfg w f s.1 s.2.1
  unfold Plan.choose_loop
  refine loop.spec_decr_nat (fun s : alloc.vec.Vec Home × alloc.vec.Vec coords.Coords ×
      ResourceType => cfg.tribes.val.length - s.1.val.length) inv _ _ _ ?_ ?_
  · rintro ⟨homes, caps, previous⟩ ⟨size, bound, prior⟩
    change caps.val.length = homes.val.length at size
    change homes.val.length ≤ cfg.tribes.val.length at bound
    change Seats cfg w f homes caps at prior
    have hnum : homes.len.val = homes.val.length := alloc.vec.Vec.len_val homes
    unfold Plan.choose_loop.body
    by_cases more : homes.val.length < cfg.tribes.val.length
    · have inside : homes.len < cfg.tribes.len := by
        simpa only [UScalar.lt_equiv, alloc.vec.Vec.len_val] using more
      have it : homes.len.val < cfg.tribes.val.length := by rwa [hnum]
      have hin := frame.inset homes.len.val it
      simp only [inside, ite_true, alloc.vec.Vec.index_slice_index]
      apply WP.spec_bind (site_total w f homes.len hw hin)
      intro center hcenter
      apply WP.spec_bind (alloc.vec.Vec.index_usize_spec cfg.tribes homes.len it)
      intro tribe htribe
      have reflect_total : (if sym then ok (decide (homes.len = 1#usize)) else ok false)
          ⦃ _ => True ⦄ := by
        split <;> exact (WP.spec_ok _).2 trivial
      apply WP.spec_bind reflect_total
      intro reflect _
      have shore : cfg.map_type = .Continents → Shore w (place f homes.len.val).2 := by
        intro eq
        have axis := frame.continents eq
        have bound : homes.len.val < 6 := by omega
        generalize homes.len.val = seat at bound ⊢
        rcases six bound with rfl|rfl|rfl|rfl|rfl|rfl <;> simp only [Shore, place] <;> omega
      apply WP.spec_bind (make_home w hw tribe center reflect previous (place f homes.len.val) hin hcenter cfg.map_type shore)
      intro home ⟨hcapital, hfits, hneed, aligned⟩
      apply WP.spec_bind (alloc.vec.Vec.push_spec homes home (by omega))
      intro homes' hhomes
      have nonneg : 0 ≤ center.val := by
        rw [hcenter]
        have pos : ReservedLattice.interior w.val (place f homes.len.val) := by
          obtain ⟨_, _, _, _⟩ := hin
          exact ⟨by omega, by omega, by omega, by omega⟩
        exact (ReservedLattice.index_in_bounds _ _ pos).1
      apply WP.spec_bind (seat_coords_total w center hw.1 nonneg)
      intro cap canon
      apply WP.spec_bind (alloc.vec.Vec.push_spec caps cap (by omega))
      intro caps' hcaps
      apply (WP.spec_ok _).2
      have homesLen : homes'.val.length = homes.val.length + 1 := by simp [hhomes]
      have capsLen : caps'.val.length = caps.val.length + 1 := by simp [hcaps]
      change (caps'.val.length = homes'.val.length ∧
          homes'.val.length ≤ cfg.tribes.val.length ∧ Seats cfg w f homes' caps') ∧
        cfg.tribes.val.length - homes'.val.length < cfg.tribes.val.length - homes.val.length
      refine ⟨⟨by omega, by omega, ?_⟩, by omega⟩
      intro j hj hc ht
      by_cases last : j = homes.val.length
      · subst j
        have hh : homes'.val[homes.val.length] = home := by simp [hhomes]
        have hcap : caps'.val[homes.val.length] = cap := by simp [hcaps, size]
        have htribe' : tribe = cfg.tribes.val[homes.val.length] := by simpa only [hnum] using htribe
        rw [hh, hcap, ← htribe']
        refine ⟨⟨by rw [hcapital]; exact canon, hfits, aligned, hneed⟩, ?_⟩
        simpa only [canon.1, hnum] using hcenter
      · have hj' : j < homes.val.length := by omega
        have hc' : j < caps.val.length := by omega
        have hh : homes'.val[j] = homes.val[j] := by
          simp only [hhomes, List.getElem_append_left hj']
        have hcap : caps'.val[j] = caps.val[j] := by
          simp only [hcaps, List.getElem_append_left hc']
        rw [hh, hcap]
        exact prior j hj' hc' ht
    · have stop : ¬ homes.len < cfg.tribes.len := by
        simpa only [UScalar.lt_equiv, alloc.vec.Vec.len_val] using more
      simp only [stop, ite_false, WP.spec_ok]
      exact ⟨by omega, by omega, prior⟩
  · refine ⟨rfl, Nat.zero_le _, ?_⟩
    intro j hj
    exact (Nat.not_lt_zero j hj).elim

#print axioms build_seats

end V2
