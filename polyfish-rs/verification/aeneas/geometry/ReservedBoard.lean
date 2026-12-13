import FinishProof
import StartPlan

open Aeneas Aeneas.Std Result
open polyfish polyfish.states polyfish.types polyfish.mapgen polyfish.mapgen.players
open polyfish.states.board_tiles polyfish.mapgen.quota.reserve
open BoardTilesDenseProof TerritoryProof PolyfishGeometry ReservedLattice
namespace QuotaProof
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

def Placed (p : Prepared) (xs : Rows) (s : Start) (k : I32) : Prop :=
  ∃ t item, At xs k t ∧ t.capital_of = 0#i32 ∧ t.terrain_type = s.terrain ∧
    board_resources.BoardResources.get p.board.resources k = ok (some (some item)) ∧
    item.resource_type = s.resource

structure Materialized (cfg : MapGenSettings) (plan : alloc.vec.Vec Start)
    (p : Prepared) (xs : Rows) : Prop where
  width : cfg.size.get_size = ok p.board.settings.size
  tiles : p.board.tiles = .Indexed xs
  size : (xs.val.length : Int) = p.board.settings.size.val * p.board.settings.size.val
  major : RowMajor xs.val
  seats : p.seats.val.length = cfg.tribes.val.length
  placed : ∀ (n : Nat) (hn : n < p.seats.val.length) (s : Start), plan.val[n]? = some s →
    p.seats.val[n].capital.idx = s.capital ∧
    ∃ a b : I32,
      ((a = s.first ∧ b = s.second) ∨
        (cfg.symmetric = true ∧ p.seats.val.length = 2 ∧ n = 1 ∧
          a.val = s.capital.val + 1 ∧ b.val = s.capital.val - 1)) ∧
      (1 ≤ s.count.val → Placed p xs s a) ∧ (2 ≤ s.count.val → Placed p xs s b)

private theorem square_iff (w c k : Int) (hw : 0 < w) (bounds : 0 ≤ k ∧ k < w * w) :
    k ∈ squareSites c 1 w ↔ radiusOne (point w c) (point w k) := by
  rw [mem_squareSites _ _ _ _ (by decide)]
  constructor
  · rintro ⟨y,x,_,hx,h1,h2,h3,h4,he⟩
    have decoded : point w k = (x,y) := by
      rw [he]
      exact decode_index w (x,y) hw hx
    rw [decoded]
    exact ⟨h3,h4,h1,h2⟩
  · rintro ⟨h1,h2,h3,h4⟩
    exact ⟨k / w, k % w, ⟨Int.ediv_nonneg bounds.1 hw.le, Int.ediv_lt_of_lt_mul hw bounds.2⟩,
      ⟨Int.emod_nonneg _ hw.ne', Int.emod_lt_of_pos _ hw⟩, h3,h4,h1,h2,
      by rw [Int.add_comm, Int.emod_add_ediv_mul]⟩

private theorem adjacent (w c k : Int) (ne : c ≠ k)
    (h : radiusOne (point w c) (point w k)) : distance c k w = 1 := by
  have eqc := Int.emod_add_ediv_mul c w
  have eqk := Int.emod_add_ediv_mul k w
  have diff : c / w ≠ k / w ∨ c % w ≠ k % w := by
    by_contra! equal
    rw [equal.1, equal.2] at eqc
    exact ne (eqc.symm.trans eqk)
  simp only [radiusOne, point] at h
  unfold distance
  apply le_antisymm
  · rw [max_le_iff, abs_le, abs_le]
    omega
  · by_contra! small
    rw [max_lt_iff, abs_lt, abs_lt] at small
    omega

private theorem requested (s : Start) (t : TribeType)
    (quota : (s.resource, s.terrain, s.count.val) = StartPlan.quota t)
    (need : required t ≠ none) :
    required t = some (s.terrain, s.resource) ∧ 1 ≤ s.count.val ∧ (t ≠ .Zebasi → 2 ≤ s.count.val) := by
  cases t <;> simp_all [required, StartPlan.quota]

private def Aligned (p : Prepared) : Prop :=
  ∀ (n : Nat) (hn : n < p.seats.val.length),
    p.seats.val[n].capital.idx.val = (StartPlan.positions p.board.settings.size.val p.seats.val.length n).1

private theorem exclusive {p : Prepared} (wide : 11 ≤ p.board.settings.size.val)
    (six : p.seats.val.length ≤ 6) (align : Aligned p)
    (i : Nat) (hi : i < p.seats.val.length) (k : I32)
    (key : let (c,a,b) := StartPlan.positions p.board.settings.size.val p.seats.val.length i
           k.val = c ∨ k.val = a ∨ k.val = b ∨ k.val = c + 1 ∨ k.val = c - 1) :
    on_board p.board.settings.size k ∧ Protected p i p.seats.val[i] k ∧
    radiusOne (point p.board.settings.size.val p.seats.val[i].capital.idx.val)
      (point p.board.settings.size.val k.val) := by
  have hw : 0 < p.board.settings.size.val := by omega
  have avail (j : Nat) (hj : j < p.seats.val.length) :=
    StartPlan.available p.board.settings.size.val p.seats.val.length j wide (by omega) (by omega)
  obtain ⟨_, _, _, _, ok⟩ := avail i hi
  obtain ⟨lo, top, near, other⟩ := ok k.val key
  have iff := square_iff _ p.seats.val[i].capital.idx.val k.val hw ⟨lo, top⟩
  have own : radiusOne (point p.board.settings.size.val p.seats.val[i].capital.idx.val)
      (point p.board.settings.size.val k.val) := by rw [align i hi]; exact near
  refine ⟨⟨lo,top⟩, ⟨iff.mpr own, ?_⟩, own⟩
  intro j hj mem
  have inside := (square_iff _ p.seats.val[j].capital.idx.val _ hw ⟨lo,top⟩).mp mem
  rw [align j hj] at inside
  unfold StartPlan.positions at inside
  dsimp only at inside
  rw [(avail j hj).2.2.2.1] at inside
  by_contra different
  exact other j (by omega) (by omega) (by omega) inside


theorem fallback_quotas (cfg : MapGenSettings) (profile : placement.MapgenProfile)
    (plan : alloc.vec.Vec Start) (p : Prepared) (xs : Rows)
    (count : cfg.tribes.val.length ≤ 6)
    (built : build p.board.settings.size cfg.tribes.deref = ok plan)
    (run : quota.canonical.construct cfg profile plan = ok p)
    (material : Materialized cfg plan p xs) :
    quota.fallback cfg profile plan ⦃ b => Quotas cfg b ∧
      Ready p cfg.tribes.deref xs ∧ Finished p xs cfg.tribes.deref b ⦄ := by
  let w := p.board.settings.size
  have wide : 11 ≤ w.val ∧ w.val ≤ 30 := by
    have hw : cfg.size.get_size = ok w := material.width
    cases hs : cfg.size <;> rw [hs] at hw <;>
      simp [MapSize.get_size] at hw <;> rw [← hw] <;> decide
  have six : p.seats.val.length ≤ 6 := by rw [material.seats]; exact count
  have ts : cfg.tribes.deref.val = cfg.tribes.val := by simp [alloc.vec.Vec.deref]
  have planned := StartPlan.build_total w cfg.tribes.deref wide
    (by simpa [alloc.vec.Vec.deref] using count)
  rw [built, WP.spec_ok] at planned
  have planAt : ∀ (n : Nat) (hn : n < cfg.tribes.val.length), ∃ s,
      plan.val[n]? = some s ∧ StartPlan.matchesPlan w.val p.seats.val.length n cfg.tribes.val[n] s := by
    simpa [Slice.length, ts, material.seats] using planned.2
  have align : Aligned p := by
    intro n hn
    obtain ⟨s, hs, pos, _⟩ := planAt n (material.seats ▸ hn)
    rw [(material.placed n hn s hs).1]
    exact congrArg Prod.fst pos
  have capAt (j : Nat) (hj : j < p.seats.val.length) :=
    exclusive wide.1 six align j hj p.seats.val[j].capital.idx (.inl (align j hj))
  have ready : Ready p cfg.tribes.deref xs := by
    refine ⟨by rw [ts]; exact count, by rw [ts]; exact material.seats,
      ⟨lt_of_lt_of_le (by decide : (0 : Int) < 11) wide.1, wide.2⟩, material.tiles, material.size,
      material.major, ?_⟩
    intro seat hs
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hs
    exact (capAt j hj).1
  apply WP.spec_mono (fallback_players cfg profile plan p xs ready run)
  intro board finished
  refine ⟨?_, ready, finished⟩
  obtain ⟨frame, _, _, entries⟩ := finished
  have width : board.settings.size = w := by rw [frame]
  have resource : board.resources = p.board.resources := by rw [frame]
  refine ⟨by rw [width]; exact material.width, ?_⟩
  intro n hn
  have fit : n < p.seats.val.length := by rw [material.seats]; exact hn
  let seat := p.seats.val[n]
  let cap := seat.capital.idx
  obtain ⟨pid, id, recorded, _, writes⟩ := entries n (by rwa [ts]) fit
  have correct : Recorded board pid cfg.tribes.val[n] cap := by
    simpa only [ts] using recorded
  obtain ⟨inside, unique, _⟩ := capAt n fit
  have capBounds : 0 ≤ cap.val ∧ cap.val < w.val * w.val := inside
  have len : (xs.val.length : Int) = w.val * w.val := material.size
  have index : cap.val.toNat < xs.val.length := by omega
  have atCap : At xs cap xs.val[cap.val.toNat].2 := ⟨xs.val[cap.val.toNat].1,
    by rw [List.getElem?_eq_getElem index]⟩
  obtain ⟨tile, read, own, _, marker, _⟩ := writes cap _ unique atCap
  refine ⟨pid, id, cap, tile, correct, by rw [width]; exact inside, read,
    by simpa [cap, seat] using marker, own, ?_⟩
  intro need
  obtain ⟨s, found, pos, quotas⟩ := planAt n hn
  obtain ⟨center, a, b, slots, left, right⟩ := material.placed n fit s found
  obtain ⟨wanted, one, two⟩ := requested s _ quotas need
  have geometry := StartPlan.available w.val p.seats.val.length n wide.1 (by omega) (by omega)
  have distinct : s.capital.val ≠ a.val ∧ s.capital.val ≠ b.val ∧ a.val ≠ b.val := by
    have d : let (c,a,b) := StartPlan.positions w.val p.seats.val.length n
             c ≠ a ∧ c ≠ b ∧ a ≠ b := ⟨geometry.1, geometry.2.1, geometry.2.2.1⟩
    rw [← pos] at d
    rcases slots with ⟨rfl, rfl⟩ | ⟨_, _, _, ha, hb⟩
    · exact d
    · omega
  have site (k : I32) (whereAt : k = a ∨ k = b) (placed : Placed p xs s k) :
      Site board pid cfg.tribes.val[n] cap k := by
    have ne : cap.val ≠ k.val := by
      change p.seats.val[n].capital.idx.val ≠ k.val
      rw [center]
      rcases whereAt with rfl | rfl
      · exact distinct.1
      · exact distinct.2.1
    have member : let (c,x,y) := StartPlan.positions w.val p.seats.val.length n
                  k.val = c ∨ k.val = x ∨ k.val = y ∨ k.val = c + 1 ∨ k.val = c - 1 := by
      rw [← pos]
      dsimp only
      rcases slots with ⟨rfl, rfl⟩ | ⟨_, _, _, ha, hb⟩ <;>
        rcases whereAt with rfl | rfl <;> omega
    obtain ⟨bounds, protectedKey, close⟩ := exclusive wide.1 six align n fit k member
    obtain ⟨t, item, old, neutral, terrain, get, kind⟩ := placed
    obtain ⟨u, hit, owner, same, mark, _⟩ := writes k t protectedKey old
    have diff : k ≠ p.seats.val[n].capital.idx := fun he => ne (congrArg IScalar.val he.symm)
    refine ⟨by rw [width]; exact bounds, by rw [width]; exact adjacent _ _ _ ne close,
      u, item, hit, owner, ?_, ?_, ?_⟩
    · rw [mark, ite_eq_right diff, neutral]
    · rw [resource, get]
    · rw [same, terrain, kind, wanted]
  refine ⟨a, site a (.inl rfl) (left one), ?_⟩
  intro twice
  exact ⟨b, fun e => distinct.2.2 (congrArg IScalar.val e),
    site b (.inr rfl) (right (two twice))⟩

#print axioms fallback_quotas

end QuotaProof
