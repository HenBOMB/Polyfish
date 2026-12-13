import ReservedStartProof

open Aeneas Aeneas.Std Result
open polyfish.types polyfish.mapgen.quota.reserve
open ReservedLattice

namespace StartPlan

set_option maxHeartbeats 1500000

def quota : TribeType → ResourceType × TerrainType × Int
  | .Imperius => (.Fruit, .Field, 2)
  | .Bardur | .Elyrion => (.Game, .Forest, 2)
  | .Zebasi => (.Crop, .Field, 1)
  | .Kickoo | .Aquarion => (.Fish, .Water, 2)
  | .Cymanti => (.Spores, .Field, 2)
  | _ => (.None, .Field, 0)

def anchor (w n i : Int) : Point :=
  if n = 2 ∧ i = 1 then (w - 3, w - 3) else capital i

def positions (w n i : Int) : Int × Int × Int :=
  let c := index w (anchor w n i)
  let row := if n = 2 ∧ i = 1 then c - w else c
  (c, row - 1, row + 1)

def matchesPlan (w n i : Int) (t : TribeType) (s : Start) : Prop :=
  (s.capital.val, s.first.val, s.second.val) = positions w n i ∧
  (s.resource, s.terrain, s.count.val) = quota t

private theorem sites_exact (w i : I32) (n : Int) (duel : Bool)
    (hw : 11 ≤ w.val ∧ w.val ≤ 30) (hi : 0 ≤ i.val ∧ i.val < 6)
    (hd : duel = true ↔ n = 2) :
    sites w i duel ⦃ r => (r.1.val, r.2.1.val, r.2.2.val) = positions w.val n i.val ⦄ := by
  have base := reserved_start_captured_exact w i hw hi
  have h1 : (1#i32).val = 1 := by decide
  have h3 : (3#i32).val = 3 := by decide
  unfold sites
  by_cases h : n = 2 ∧ i.val = 1
  · have one : i = 1#i32 := (IScalar.eq_equiv ..).mpr (by omega)
    simp only [hd.mpr h.1, one, ite_true, lift, bind_ok, WP.spec_ok,
      positions, anchor, index, h1, h.1, and_self]
    let a := I32.wrapping_sub w 3#i32
    have ha : a.val = w.val - 3 := by
      unfold a
      rw [I32.wrapping_sub_val_eq, h3]
      apply Int.bmod_eq_of_le <;> omega
    let m := I32.wrapping_mul a w
    have small : 0 ≤ a.val * w.val ∧ a.val * w.val ≤ 900 := by
      constructor <;> nlinarith
    have hm : m.val = a.val * w.val := by
      unfold m
      rw [I32.wrapping_mul_val_eq]
      apply Int.bmod_eq_of_le <;> omega
    let c := I32.wrapping_add m a
    have hc : c.val = m.val + a.val := by
      unfold c
      rw [I32.wrapping_add_val_eq]
      apply Int.bmod_eq_of_le <;> omega
    have hr : (I32.wrapping_sub c w).val = c.val - w.val := by
      rw [I32.wrapping_sub_val_eq]
      apply Int.bmod_eq_of_le <;> omega
    change (c.val, (I32.wrapping_sub (I32.wrapping_sub c w) 1#i32).val,
      (I32.wrapping_add (I32.wrapping_sub c w) 1#i32).val) =
      ((w.val - 3) * w.val + (w.val - 3), _, _)
    rw [I32.wrapping_sub_val_eq (x := I32.wrapping_sub c w) (y := 1#i32),
      I32.wrapping_add_val_eq (x := I32.wrapping_sub c w) (y := 1#i32), hr, h1,
      Int.bmod_eq_of_le (by omega) (by omega), Int.bmod_eq_of_le (by omega) (by omega),
      hc, hm, ha]
  · have neq : duel = true → i ≠ 1#i32 := by
      intro yes eq
      exact h ⟨hd.mp yes, by rw [eq, h1]⟩
    split
    · next yes => rw [ite_eq_right (neq yes)]
                  simpa only [positions, anchor, h, ite_false, reservedStart] using base
    · simpa only [positions, anchor, h, ite_false, reservedStart] using base

private theorem start_exact (w i : I32) (n : Int) (duel : Bool) (t : TribeType)
    (hw : 11 ≤ w.val ∧ w.val ≤ 30) (hi : 0 ≤ i.val ∧ i.val < 6)
    (hd : duel = true ↔ n = 2) :
    start w i duel t ⦃ s => matchesPlan w.val n i.val t s ⦄ := by
  unfold start
  apply WP.spec_bind (sites_exact w i n duel hw hi hd)
  rintro ⟨c, a, b⟩ exactSites
  cases t <;> apply (WP.spec_ok _).mpr <;> exact ⟨exactSites, rfl⟩


private def prefixOK (w : I32) (tribes : Slice TribeType) (xs : List Start) : Prop :=
  ∀ (i : Nat) (hx : i < xs.length) (ht : i < tribes.val.length),
    matchesPlan w.val tribes.length i tribes.val[i] xs[i]

theorem build_total (w : I32) (tribes : Slice TribeType)
    (hw : 11 ≤ w.val ∧ w.val ≤ 30) (hn : tribes.length ≤ 6) :
    build w tribes ⦃ xs => xs.val.length = tribes.val.length ∧
      ∀ (i : Nat) (ht : i < tribes.val.length),
        ∃ s, xs.val[i]? = some s ∧ matchesPlan w.val tribes.length i tribes.val[i] s ⦄ := by
  let inv (xs : alloc.vec.Vec Start) :=
    xs.val.length ≤ tribes.val.length ∧ prefixOK w tribes xs.val
  unfold build build_loop
  refine loop.spec_decr_nat (fun (xs : alloc.vec.Vec Start) =>
    tribes.val.length - xs.val.length) inv _ _ _ ?_ ?_
  · intro xs hx
    obtain ⟨hlen, hxs⟩ := hx
    unfold build_loop.body
    by_cases h : xs.len < tribes.len
    · simp only [h, ite_true, lift, bind_ok]
      have inside : xs.len.val < tribes.length := (UScalar.lt_equiv ..).mp h
      have he : xs.len.val = xs.val.length := by simp
      have ht : tribes.length = tribes.val.length := rfl
      have fit : (xs.len.val : Int) ≤ IScalar.max .I32 := by rw [IScalar.max_I32_eq]; omega
      have hc : (UScalar.hcast .I32 xs.len).val = (xs.len.val : Int) := by
        simpa only [lift, WP.spec_ok] using UScalar.hcast_inBounds_spec .I32 xs.len fit
      apply WP.spec_bind (Slice.index_usize_spec tribes xs.len inside)
      intro t read
      have duel : decide (tribes.len = 2#usize) = true ↔ (tribes.length : Int) = 2 := by
        simp [UScalar.eq_equiv]
        omega
      apply WP.spec_bind (start_exact w (UScalar.hcast .I32 xs.len) tribes.length _ t hw
        (by omega) duel)
      intro entry matchEntry
      have capacity : xs.val.length < Usize.max := by
        have : 6 < Usize.max := by
          rcases Usize.bounds_eq with h | h <;> rw [h] <;> simp [U32.max_eq, U64.max_eq]
        omega
      apply WP.spec_bind (alloc.vec.Vec.push_spec xs entry capacity)
      intro ys push
      apply (WP.spec_ok _).mpr
      have more : ys.val.length = xs.val.length + 1 := by simp [push]
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      rw [push]
      intro i hi valid
      by_cases before : i < xs.val.length
      · rw [List.getElem_append_left before]
        exact hxs i before valid
      · simp only [List.length_append, List.length_singleton] at hi
        have eq : i = xs.len.val := by omega
        subst i
        rw [List.getElem_append_right (by omega)]
        simpa [he] using (show matchesPlan w.val tribes.length xs.len.val
          tribes.val[xs.len.val] entry from by rw [← read, ← hc]; exact matchEntry)
    · have done : xs.val.length = tribes.val.length := by
        simp [UScalar.lt_equiv] at h
        change tribes.val.length ≤ xs.val.length at h
        omega
      simp only [h, ite_false, WP.spec_ok]
      exact ⟨done, fun i hi => ⟨_, List.getElem?_eq_getElem (by omega), hxs i (by omega) hi⟩⟩
  · simp [inv, prefixOK, alloc.vec.Vec.with_capacity, alloc.vec.Vec.new]

#print axioms build_total


theorem disjoint (w n i j : Int) (p : Point) (hw : 11 ≤ w) (hn : n ≤ 6)
    (hi : 0 ≤ i ∧ i < n) (hj : 0 ≤ j ∧ j < n) (hne : i ≠ j)
    (owns : radiusOne (anchor w n i) p) : ¬radiusOne (anchor w n j) p := by
  intro other
  simp only [radiusOne, anchor, capital] at owns other
  split_ifs at owns other <;> omega

theorem available (w n i : Int) (hw : 11 ≤ w) (hn : n ≤ 6)
    (hi : 0 ≤ i ∧ i < n) :
    let (c, a, b) := positions w n i
    c ≠ a ∧ c ≠ b ∧ a ≠ b ∧ point w c = anchor w n i ∧
    ∀ k, k = c ∨ k = a ∨ k = b ∨ k = c + 1 ∨ k = c - 1 →
      0 ≤ k ∧ k < w * w ∧ radiusOne (point w c) (point w k) ∧
      ∀ j, 0 ≤ j → j < n → j ≠ i → ¬radiusOne (anchor w n j) (point w k) := by
  let center := anchor w n i
  let y := if n = 2 ∧ i = 1 then center.2 - 1 else center.2
  let l : Point := (center.1 - 1, y)
  let r : Point := (center.1 + 1, y)
  have box : 2 ≤ center.1 ∧ center.1 ≤ w - 3 ∧ 2 ≤ center.2 ∧ center.2 ≤ w - 3 := by
    simp only [center, anchor, capital]
    split <;> omega
  have own (p : Point) (hp : radiusOne center p) :
      0 ≤ index w p ∧ index w p < w * w ∧ point w (index w p) = p := by
    have h : interior w p := by unfold radiusOne at hp; unfold interior; omega
    exact ⟨(index_in_bounds w p h).1, (index_in_bounds w p h).2,
      decode_index w p (by omega) ⟨by have := h.1; omega, by have := h.2.1; omega⟩⟩
  have cc : radiusOne center center := by unfold radiusOne; omega
  have left : radiusOne center l := by simp only [radiusOne, l, y]; split <;> omega
  have right : radiusOne center r := by simp only [radiusOne, r, y]; split <;> omega
  have layout : positions w n i = (index w center, index w l, index w r) := by
    simp only [positions, index, l, r, y, center]
    split <;> simp [Int.sub_mul] <;> omega
  rw [layout]
  dsimp only
  have dc := (own center cc).2.2
  have dl := (own l left).2.2
  have dr := (own r right).2.2
  have neq (p q : Point) (dp : point w (index w p) = p)
      (dq : point w (index w q) = q) (ne : p.1 ≠ q.1) : index w p ≠ index w q := by
    intro eq
    rw [eq, dq] at dp
    exact ne (congrArg Prod.fst dp.symm)
  refine ⟨neq _ _ dc dl (by simp [l]; omega), neq _ _ dc dr (by simp [r]),
    neq _ _ dl dr (by simp [l,r]; omega), dc, ?_⟩
  rw [dc]
  have side (d : Int) (hd : d = 1 ∨ d = -1) :
      0 ≤ index w center + d ∧ index w center + d < w * w ∧
      radiusOne center (point w (index w center + d)) := by
    let p : Point := (center.1 + d, center.2)
    have close : radiusOne center p := by simp only [radiusOne, p]; omega
    have eq : index w center + d = index w p := by simp only [index, p]; omega
    rw [eq]
    obtain ⟨lo, hi, atP⟩ := own p close
    exact ⟨lo, hi, by rwa [atP]⟩
  intro k hk
  have inBounds : 0 ≤ k ∧ k < w * w ∧ radiusOne center (point w k) := by
    rcases hk with rfl | rfl | rfl | rfl | rfl
    · exact ⟨(own _ cc).1, (own _ cc).2.1, dc.symm ▸ cc⟩
    · exact ⟨(own _ left).1, (own _ left).2.1, by rwa [dl]⟩
    · exact ⟨(own _ right).1, (own _ right).2.1, by rwa [dr]⟩
    · exact side 1 (.inl rfl)
    · simpa only [sub_eq_add_neg] using side (-1) (.inr rfl)
  exact ⟨inBounds.1, inBounds.2.1, inBounds.2.2, fun j lo high ne =>
    disjoint w n i j _ hw hn hi ⟨lo, high⟩ (Ne.symm ne) inBounds.2.2⟩

theorem duel_mirror (w : Int) (hw : 11 ≤ w) :
    let (c, a, b) := positions w 2 0
    let (d, x, y) := positions w 2 1
    c + d = w*w - 1 ∧
      ∀ p q, p = a ∨ p = b → q = x ∨ q = y → p + q ≠ w*w - 1 := by
  simp [positions, index, anchor, capital, Int.sub_mul]
  constructor
  · ring
  · intro p q hp hq
    omega

#print axioms available
#print axioms duel_mirror

open polyfish.states polyfish.mapgen

private theorem success {α : Type} {m : Result α} {P : α → Prop} (h : WP.spec m P) :
    ∃ x, m = ok x ∧ P x := by
  cases m using Result.cases <;> simp_all [WP.spec_ok]

theorem dispatch (cfg : MapGenSettings) (p : placement.MapgenProfile)
    (hn : cfg.tribes.val.length ≤ 6) :
    ∃ (w : I32) (xs : alloc.vec.Vec Start),
      cfg.size.get_size = ok w ∧ xs.val.length = cfg.tribes.val.length ∧
      (∀ (i : Nat) (ht : i < cfg.tribes.val.length),
        ∃ s, xs.val[i]? = some s ∧ matchesPlan w.val cfg.tribes.val.length i cfg.tribes.val[i] s) ∧
      polyfish.mapgen.quota.generate cfg p = (do
        let candidate ← quota.draft cfg p
        let recover := do
          let board ← quota.fallback cfg p xs
          let valid ← quota.valid cfg board
          massert valid
          ok board
        match candidate with
        | none => recover
        | some board =>
          let valid ← quota.valid cfg board
          if valid then ok board else recover) := by
  have width : cfg.size.get_size ⦃ w => 11 ≤ w.val ∧ w.val ≤ 30 ⦄ := by
    cases cfg.size <;> simp only [MapSize.get_size, WP.spec_ok] <;> decide
  obtain ⟨w, hw, wide⟩ := success width
  obtain ⟨xs, hx, size, entries⟩ := success (build_total w cfg.tribes.deref wide
    (by simpa [alloc.vec.Vec.deref] using hn))
  refine ⟨w, xs, hw, ?_, ?_, ?_⟩
  · simpa [alloc.vec.Vec.deref] using size
  · simpa [alloc.vec.Vec.deref, Slice.length] using entries
  simp only [quota.generate, hw, bind_ok, hx]
  congr 1

#print axioms dispatch

end StartPlan
