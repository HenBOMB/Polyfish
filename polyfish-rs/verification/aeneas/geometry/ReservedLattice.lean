import Mathlib.Data.Int.DivMod
import Lean.Elab.Tactic.Omega

namespace ReservedLattice

abbrev Point := Int × Int

def capital (seat : Int) : Point :=
  (2 + 3 * (seat % 3), 2 + 3 * (seat / 3))

def left (seat : Int) : Point :=
  ((capital seat).1 - 1, (capital seat).2)

def right (seat : Int) : Point :=
  ((capital seat).1 + 1, (capital seat).2)

def interior (width : Int) (point : Point) : Prop :=
  0 < point.1 ∧ point.1 < width - 1 ∧
  0 < point.2 ∧ point.2 < width - 1

def radiusOne (center point : Point) : Prop :=
  center.1 - 1 ≤ point.1 ∧ point.1 ≤ center.1 + 1 ∧
  center.2 - 1 ≤ point.2 ∧ point.2 ≤ center.2 + 1

def index (width : Int) (point : Point) : Int :=
  point.2 * width + point.1

def point (width index : Int) : Point :=
  (index % width, index / width)

theorem decode_index (width : Int) (p : Point)
    (hwidth : 0 < width) (hx : 0 ≤ p.1 ∧ p.1 < width) :
    point width (index width p) = p := by
  rcases p with ⟨x, y⟩
  obtain ⟨hlo, hhi⟩ := hx
  change 0 ≤ x at hlo
  change x < width at hhi
  refine Prod.ext ?_ ?_
  · change (y * width + x) % width = x
    rw [Int.add_comm]
    simp [Int.emod_eq_of_lt hlo hhi]
  · change (y * width + x) / width = y
    rw [Int.add_comm, Int.mul_comm y width,
      Int.add_mul_ediv_left _ _ (by omega : width ≠ 0),
      Int.ediv_eq_zero_of_lt hlo hhi, Int.zero_add]

theorem index_in_bounds (width : Int) (p : Point)
    (hp : interior width p) : 0 ≤ index width p ∧ index width p < width * width := by
  obtain ⟨hx0, hx1, hy0, hy1⟩ := hp
  have hwidth : 0 ≤ width := by omega
  have hfirst : 0 ≤ p.2 * width := Int.mul_nonneg (by omega) hwidth
  have hy : p.2 + 1 ≤ width := by omega
  have hlast := Int.mul_le_mul_of_nonneg_right hy hwidth
  rw [Int.add_mul, Int.one_mul] at hlast
  unfold index
  omega

theorem reserved_sites_interior (width seat : Int) (hwidth : 11 ≤ width)
    (hseat : 0 ≤ seat ∧ seat < 6) :
    interior width (capital seat) ∧ interior width (left seat) ∧ interior width (right seat) := by
  simp only [interior, capital, left, right]
  omega

theorem radius_one_disjoint (a b : Int) (p : Point)
    (hab : a ≠ b)
    (hpa : radiusOne (capital a) p) : ¬ radiusOne (capital b) p := by
  intro hpb
  simp only [radiusOne, capital] at hpa hpb
  omega

theorem reserved_sites_local (seat : Int) :
    radiusOne (capital seat) (capital seat) ∧
    radiusOne (capital seat) (left seat) ∧ radiusOne (capital seat) (right seat) ∧
    left seat ≠ capital seat ∧ right seat ≠ capital seat ∧ left seat ≠ right seat := by
  have distinct (p q : Point) (hx : p.1 ≠ q.1) : p ≠ q := by
    intro hp
    exact hx (congrArg Prod.fst hp)
  refine ⟨?_, ?_, ?_, distinct _ _ ?_, distinct _ _ ?_, distinct _ _ ?_⟩ <;>
    simp only [radiusOne, left, right] <;> omega

def ownedSquare (width seat site : Int) : Prop :=
  radiusOne (capital seat) (point width site)

theorem reserved_capital_and_sites (width players seat : Int)
    (hwidth : 11 ≤ width) (hplayers : players ≤ 6) (hseat : 0 ≤ seat ∧ seat < players) :
    let center := index width (capital seat)
    let west := index width (left seat)
    let east := index width (right seat)
    (∀ site, site = center ∨ site = west ∨ site = east →
      0 ≤ site ∧ site < width * width ∧ ownedSquare width seat site ∧
      (∀ other, 0 ≤ other → other < players → other ≠ seat → ¬ ownedSquare width other site)) ∧
    west ≠ center ∧ east ≠ center ∧ west ≠ east := by
  dsimp only
  have hs : 0 ≤ seat ∧ seat < 6 := by omega
  obtain ⟨hc, hl, hr⟩ := reserved_sites_interior width seat hwidth hs
  obtain ⟨hcc, hcl, hcr, hlc, hrc, hlr⟩ := reserved_sites_local seat
  have decode (p : Point) (hp : interior width p) : point width (index width p) = p :=
    decode_index width p (by omega) ⟨by have := hp.1; omega, by have := hp.2.1; omega⟩
  have owns (p : Point) (hp : interior width p) (hpseat : radiusOne (capital seat) p) :
      0 ≤ index width p ∧ index width p < width * width ∧ ownedSquare width seat (index width p) ∧
      (∀ other, 0 ≤ other → other < players → other ≠ seat → ¬ ownedSquare width other (index width p)) := by
    refine ⟨(index_in_bounds width p hp).1, (index_in_bounds width p hp).2, ?_, ?_⟩
    · simpa only [ownedSquare, decode p hp] using hpseat
    · intro other hlo hhi hne
      rw [ownedSquare, decode p hp]
      exact radius_one_disjoint seat other p (Ne.symm hne) hpseat
  have distinct (p q : Point) (hp : interior width p) (hq : interior width q) (hne : p ≠ q) :
      index width p ≠ index width q := by
    intro heq
    apply hne
    simpa only [decode p hp, decode q hq] using congrArg (point width) heq
  refine ⟨?_, distinct _ _ hl hc hlc, distinct _ _ hr hc hrc, distinct _ _ hl hr hlr⟩
  intro site hsite
  rcases hsite with rfl | rfl | rfl
  · exact owns _ hc hcc
  · exact owns _ hl hcl
  · exact owns _ hr hcr

def reservedStart (width seat : Int) : Int × Int × Int :=
  let index := index width (capital seat)
  (index, index - 1, index + 1)

theorem reserved_start_layout (width players seat : Int)
    (hwidth : 11 ≤ width) (hplayers : players ≤ 6) (hseat : 0 ≤ seat ∧ seat < players) :
    let (center, west, east) := reservedStart width seat
    (∀ site, site = center ∨ site = west ∨ site = east →
      0 ≤ site ∧ site < width * width ∧ ownedSquare width seat site ∧
      (∀ other, 0 ≤ other → other < players → other ≠ seat → ¬ ownedSquare width other site)) ∧
    west ≠ center ∧ east ≠ center ∧ west ≠ east := by
  have hw : index width (left seat) = index width (capital seat) - 1 := by
    simp only [index, left]
    omega
  have he : index width (right seat) = index width (capital seat) + 1 := by
    simp only [index, right]
    omega
  simpa only [reservedStart, hw, he] using reserved_capital_and_sites width players seat hwidth hplayers hseat

#print axioms reserved_start_layout

end ReservedLattice
