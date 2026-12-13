import TinyCore
import GeometryUniversal
import QuotaProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.types polyfish.states
open polyfish.mapgen.quota.reserve QuotaProof PolyfishGeometry

namespace Tiny
set_option maxHeartbeats 3000000
set_option maxRecDepth 4000

def Need (t : TribeType) (r : ResourceType) (g : TerrainType) (n : I32) :=
  required t ≠ none → required t = some (g, r) ∧ n ≥ 1#i32 ∧ (t ≠ .Zebasi → n ≥ 2#i32)

private theorem sites_exact (t : TribeType) :
    ∃ r g n, Need t r g n ∧ ∀ c a b,
      for_sites c a b t = ok {capital := c, first := a, second := b,
                               resource := r, terrain := g, count := n} := by
  cases t <;> refine ⟨_, _, _, ?_, fun c a b => rfl⟩ <;>
    simp [Need, required]

abbrev Near (c k : I32) := on_board 11#i32 k ∧ k.val ∈ squareSites c.val 1 11

abbrev Fits (s : Start) :=
  Near s.capital s.capital ∧ Near s.capital s.first ∧ Near s.capital s.second ∧
  s.capital ≠ s.first ∧ s.capital ≠ s.second ∧ s.first ≠ s.second ∧
  distance s.capital.val s.first.val 11 = 1 ∧ distance s.capital.val s.second.val 11 = 1

abbrev Gap (l r : I32) :=
  ∀ k ∈ squareSites l.val 1 11, k ∉ squareSites r.val 1 11

structure Chosen (p : v2.Plan) (a b : TribeType) : Prop where
  left : Fits p.first.start
  right : Fits p.second.start
  apart : Gap p.first.start.capital p.second.start.capital
  needA : Need a p.first.start.resource p.first.start.terrain p.first.start.count
  needB : Need b p.second.start.resource p.second.start.terrain p.second.start.count

theorem choose_total (a b : TribeType) (sym : Bool) (version draw : I32) (hd : 0 ≤ draw.val) :
    v2.Plan.choose a b sym version draw ⦃ p => Chosen p a b ⦄ := by
  obtain ⟨r, g, n, ha, ea⟩ := sites_exact a
  obtain ⟨s, w, m, hb, eb⟩ := sites_exact b
  unfold v2.Plan.choose
  apply WP.spec_bind (rem_bounds draw 4#i32 hd (by decide))
  intro i _
  split <;> cases sym <;>
    simp only [Bool.false_eq_true, ite_false, ite_true, lift, bind_ok, lastKey, WIDTH, ea, eb,
      ResourceType.Insts.CoreCmpPartialEqResourceType.eq]
  all_goals try (by_cases he : r.read_discriminant = s.read_discriminant <;>
    simp only [he, decide_true, decide_false, ite_true, Bool.false_eq_true, ite_false,
      bind_ok, eq_self])
  all_goals
    simp only [Aeneas.Std.uncurry, bind_ok, WP.spec_ok]
    refine ⟨?_, ?_, ?_, ha, hb⟩
    · unfold Fits Near on_board
      dsimp only
      decide
    · unfold Fits Near on_board
      dsimp only
      decide
    · unfold Gap
      dsimp only
      decide

end Tiny
#print axioms Tiny.choose_total
