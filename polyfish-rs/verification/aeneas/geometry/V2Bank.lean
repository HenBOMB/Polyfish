import V2Core
import V2Paths
import V2Home

open Aeneas Aeneas.Std Result
open polyfish polyfish.types polyfish.states polyfish.mapgen polyfish.mapgen.v2

namespace V2
set_option maxHeartbeats 3000000

theorem coords_total (p : Plan) (hp : Bounds p) (k : I32) (h : Key p k) :
    coords.Coords.from_index k p.width ⦃ z => BoardConstruction.Canonical p.width k z ⦄ := by
  have wide := hp.wide.1
  have hw : p.width.val ≠ 0 := by omega
  unfold coords.Coords.from_index
  apply WP.spec_bind (I32.rem_spec k (y := p.width) hw)
  intro x hx
  apply WP.spec_bind (I32.div_spec (x := k) (y := p.width) hw (by omega))
  intro y hy
  rw [Int.tmod_eq_emod_of_nonneg h.1] at hx
  rw [Int.tdiv_eq_ediv_of_nonneg h.1] at hy
  exact (WP.spec_ok _).mpr ⟨rfl, hx, hy⟩

theorem bank_total (w k : I32) (xy : coords.Coords) (t : TerrainType)
    (hw : 11 ≤ w.val ∧ w.val ≤ 30) (h : BoardConstruction.Canonical w k xy) :
    geography.bank w xy t ⦃ out => BankRule w k out ∧ (Compatible w k t → out = t) ⦄ := by
  have two : (2#i32).val = 2 := by decide
  have one : (1#i32).val = 1 := by decide
  have zero : (0#i32).val = 0 := by decide
  have plus := add32 (a := w) (b := 2#i32) (by omega)
  simp only [geography.bank, lift, bind_ok]
  apply WP.spec_bind (I32.div_spec (x := I32.wrapping_add w 2#i32) (y := 4#i32)
    (by decide) (by intro e; exact (show (4#i32).val ≠ -1 by decide) e.2))
  intro d hd
  rw [Int.tdiv_eq_ediv_of_nonneg (by omega), plus, two] at hd
  change d.val = (w.val + 2) / 4 at hd
  have lo := sub32 (a := w) (b := d) (by omega)
  have hi := sub32 (a := I32.wrapping_sub w d) (b := 1#i32) (by omega)
  have endx := sub32 (a := w) (b := 1#i32) (by omega)
  simp only [IScalar.eq_equiv, IScalar.lt_equiv, IScalar.le_equiv, gt_iff_lt, ge_iff_le,
    h.2.1, h.2.2, lo, hi, endx, zero, one, hd]
  split_ifs <;> cases t <;>
    simp [WP.spec_ok, BankRule, Compatible, ReservedLattice.point, bankDepth] <;> omega

theorem output_total (p : Plan) (hp : Bounds p) (f : Fields) (k : I32) (hk : Key p k) :
    geography.Plan.output p f k ⦃ out =>
      (p.kind = .Continents → BankRule p.width k out.ground) ∧
      ∀ plot, p.read f k = ok plot → (p.kind = .Continents → Compatible p.width k plot.ground) →
        out = plot ⦄ := by
  obtain ⟨plot, read, _⟩ := QuotaProof.returns (read_total p hp f k hk)
  unfold geography.Plan.output
  cases kind : p.kind <;> simp only [read, bind_ok, WP.spec_ok, ite_true, Bool.false_eq_true,
    ite_false, reduceCtorEq, false_implies, true_and, true_implies, Result.ok.injEq]
  all_goals try solve | simp
  apply WP.spec_bind (coords_total p hp k hk)
  intro xy pos
  apply WP.spec_bind (bank_total p.width k xy plot.ground hp.wide pos)
  rintro t ⟨rule, agree⟩
  rw [WP.spec_ok]
  refine ⟨rule, ?_⟩
  intro a e safe
  subst a
  rw [agree safe]

end V2

#print axioms V2.coords_total
#print axioms V2.bank_total
#print axioms V2.output_total
