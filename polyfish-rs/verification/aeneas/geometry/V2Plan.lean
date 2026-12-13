import V2Seats

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types polyfish.states
open polyfish.mapgen.quota.reserve QuotaProof PolyfishGeometry ReservedLattice

namespace V2
set_option maxHeartbeats 4000000
set_option maxRecDepth 4000

def mirrorMode (cfg : MapGenSettings) : Bool :=
  cfg.symmetric && decide (cfg.tribes.val.length = 2)

def Regions (cfg : MapGenSettings) (w : I32) (caps : BoardConstruction.Capitals) :=
  ∃ f, FrameOK f w.val cfg.tribes.val.length (mirrorMode cfg) cfg.map_type ∧
    ∀ i (hi : i < caps.val.length), caps.val[i].idx.val = index w.val (place f i)

private theorem near_pos (w : Int) (pos : Point) (hw : 11 ≤ w) (hp : Inset w pos) (k : Int)
    (hk : k ∈ squareSites (index w pos) 1 w) : radiusOne pos (point w k) := by
  rw [mem_squareSites _ _ _ _ (by decide)] at hk
  obtain ⟨y, x, _, xx, y1, y2, x1, x2, rfl⟩ := hk
  have c := decode_index w pos (by omega) (by unfold Inset at hp; omega)
  have d := decode_index w (x, y) (by omega) xx
  change point w (y * w + x) = _ at d
  rw [d, ← c]
  exact ⟨x1, x2, y1, y2⟩

theorem width_size (size : MapSize) : ∃ w, size.get_size = ok w ∧
    11 ≤ w.val ∧ w.val ≠ 12 ∧ w.val ≤ 30 := by
  cases size <;> refine ⟨_, rfl, ?_⟩ <;> decide

theorem choose_total (cfg : MapGenSettings) (w draw : I32)
    (width : cfg.size.get_size = ok w) (hw : 11 ≤ w.val ∧ w.val ≠ 12 ∧ w.val ≤ 30)
    (hn : cfg.tribes.val.length ≤ 6) :
    v2.Plan.choose cfg w draw ⦃ p => Chosen p cfg ∧ p.symmetric = mirrorMode cfg ∧
      Regions cfg p.width p.capitals.deref ⦄ := by
  have wide : 11 ≤ w.val ∧ w.val ≤ 30 := ⟨hw.1, hw.2.2⟩
  have mode : (if cfg.symmetric then ok (decide (cfg.tribes.len = 2#usize)) else ok false) =
      ok (mirrorMode cfg) := by
    simp [mirrorMode, UScalar.eq_equiv]
    cases cfg.symmetric <;> rfl
  have crowd : decide (cfg.tribes.len ≥ 5#usize) = decide (5 ≤ cfg.tribes.val.length) := by
    simp [ge_iff_le, UScalar.le_equiv]
  have hs : mirrorMode cfg = true → cfg.tribes.val.length = 2 := by simp [mirrorMode]
  have range : 121 ≤ w.val * w.val ∧ w.val * w.val ≤ 900 := by constructor <;> nlinarith
  have mul := mul32 (a := w) (b := w) (by omega)
  have last := sub32 (a := I32.wrapping_mul w w) (b := 1#i32) (by change -2147483648 ≤ _ - 1 ∧ _ - 1 < 2147483648; omega)
  simp only [v2.Plan.choose, lift, bind_ok, mode, crowd]
  apply WP.spec_bind (frame_total w draw _ _ cfg.map_type hw hn hs (width_supported width))
  intro f limits
  apply WP.spec_bind (build_seats cfg w _ f wide hn limits)
  rintro ⟨homes, caps⟩ ⟨lh, lc, atSeat⟩
  dsimp only at lh lc atSeat
  have placed : ∀ i (hi : i < caps.val.length), caps.val[i].idx.val = index w.val (place f i) := by
    intro i hi
    exact (atSeat i (by omega) hi (by omega)).2
  simp only [Aeneas.Std.uncurry, WP.spec_ok]
  refine ⟨⟨⟨wide, ?_, mul, last⟩, rfl, width, hn, lh, lc, ?_, ?_⟩, trivial, f, limits, ?_⟩
  · change 121 ≤ (I32.wrapping_mul w w).val ∧ (I32.wrapping_mul w w).val ≤ 900
    omega
  · exact fun i hi hc ht => (atSeat i hi hc ht).1
  · intro i hi j hj k l r
    change i < caps.val.length at hi
    change j < caps.val.length at hj
    change k ∈ squareSites caps.val[i].idx.val 1 w.val at l
    change k ∈ squareSites caps.val[j].idx.val 1 w.val at r
    rw [placed] at l r
    have li : i < cfg.tribes.val.length := by omega
    have lj : j < cfg.tribes.val.length := by omega
    exact limits.apart i li j lj _ (near_pos _ _ hw.1 (limits.inset _ li) _ l)
      (near_pos _ _ hw.1 (limits.inset _ lj) _ r)
  · simpa [alloc.vec.Vec.deref] using placed

end V2
#print axioms V2.choose_total
