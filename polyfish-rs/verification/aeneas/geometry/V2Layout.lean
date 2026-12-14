import V2Core
import BoardConstruction

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.types polyfish.states polyfish.mapgen polyfish.mapgen.v2

namespace V2

structure Projection (p : v2.Plan) (f : Fields) (k : I32) (cell : LayoutWrites.Cell) : Prop where
  neutral : cell.tile.capital_of = 0#i32 ∧ cell.tile._unit_owner_id = none ∧
    cell.tile.owner = 0#i32 ∧ cell.tile.ruling_city_coords = none
  pos : BoardConstruction.Canonical p.width k cell.tile.coords
  readback : ∃ plot, p.read f k = ok plot ∧ cell.tile.terrain_type = plot.ground ∧
    v2.contents plot.feature = ok (cell.building, cell.item)

def Drawn (p : v2.Plan) (f : Fields) (cells : List LayoutWrites.Cell) :=
  (cells.length : Int) = p.area.val ∧ ∀ k cell, Key p k → cells[k.val.toNat]? = some cell → Projection p f k cell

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

private theorem default_tile :
    TileState.Insts.CoreDefaultDefault.default ⦃ t =>
      t.capital_of = 0#i32 ∧ t._unit_owner_id = none ∧ t.owner = 0#i32 ∧ t.ruling_city_coords = none ⦄ := by
  simp only [TileState.Insts.CoreDefaultDefault.default,
    coords.Coords.Insts.CoreDefaultDefault.default, tile_sets.PlayerIdSet.Insts.CoreDefaultDefault.default,
    tile_sets.TileEffects.Insts.CoreDefaultDefault.default, bind_ok, WP.spec_ok, and_self]

theorem contents_total (f : Feature) : v2.contents f ⦃ _ => True ⦄ := by
  cases f <;> simp only [v2.contents, StructureState.Insts.CoreDefaultDefault.default,
    StructureType.Insts.CoreDefaultDefault.default, bind_ok, WP.spec_ok]

private theorem climate_total (plot : Plot) :
    (match plot.ground with
    | .None => tribe_to_climate plot.climate
    | .Water => ok .Nature
    | .Ocean => tribe_to_climate plot.climate
    | .Field => tribe_to_climate plot.climate
    | .Mountain => tribe_to_climate plot.climate
    | .Forest => tribe_to_climate plot.climate
    | .Ice => tribe_to_climate plot.climate
    | .Wetland => tribe_to_climate plot.climate
    | .Mangrove => tribe_to_climate plot.climate
    | .Fog => tribe_to_climate plot.climate) ⦃ _ => True ⦄ := by
  cases plot.ground
  all_goals
    first
    | exact (WP.spec_ok _).mpr trivial
    | generalize plot.climate = tribe
      cases tribe <;> exact (WP.spec_ok _).mpr trivial

private def RowsOK (p : Plan) (f : Fields) (cells : List LayoutWrites.Cell) :=
  ∀ k cell, Key p k → cells[k.val.toNat]? = some cell → Projection p f k cell

private theorem append_projection (p : Plan) (f : Fields) (cells : List LayoutWrites.Cell)
    (j : I32) (cell : LayoutWrites.Cell) (size : (cells.length : Int) = j.val)
    (old : RowsOK p f cells) (fresh : Projection p f j cell) :
    RowsOK p f (cells ++ [cell]) := by
  intro k row hk hit
  by_cases h : k.val.toNat < cells.length
  · rw [List.getElem?_append_left h] at hit
    exact old k row hk hit
  · rw [List.getElem?_append_right (by omega : cells.length ≤ k.val.toNat),
      List.getElem?_singleton] at hit
    split at hit
    · rename_i same
      have key : k = j := IScalar.eq_of_val_eq (by have := hk.1; omega)
      have yep : cell = row := Option.some.inj hit
      simpa only [← key, yep] using fresh
    · contradiction

theorem paint_total (p : v2.Plan) (hp : Bounds p) (f : Fields) (l : board.Layout)
    (h : LayoutWrites.Encodes l []) :
    Plan.finish_loop p.width p.area p.last p.homes p.capitals p.symmetric p.lights f l 0#i32
      ⦃ z => ∃ cells, LayoutWrites.Encodes z cells ∧ Drawn p f cells ⦄ := by
  obtain ⟨areaLo, areaHi⟩ := hp.size
  let stateInv (state : board.Layout × I32) :=
    let (layout, index) := state
    0 ≤ index.val ∧ index.val ≤ p.area.val ∧ ∃ cells,
      LayoutWrites.Encodes layout cells ∧ (cells.length : Int) = index.val ∧ RowsOK p f cells
  unfold Plan.finish_loop
  refine loop.spec_decr_nat (fun (state : board.Layout × I32) => (p.area.val - state.2.val).toNat)
    stateInv _ _ _ ?_ ?_
  · rintro ⟨layout, index⟩ ⟨lo, up, cells, enc, size, rows⟩
    unfold Plan.finish_loop.body
    by_cases hlt : index.val < p.area.val
    · have step : index < p.area := by exact (IScalar.lt_equiv _ _).mpr hlt
      have key : Key p index := ⟨lo, hlt⟩
      obtain ⟨plot, hit, _⟩ := QuotaProof.returns (read_total p hp f index key)
      simp only [step, ite_true, hit, bind_ok]
      apply WP.spec_bind (coords_total p hp index key)
      intro xy hxy
      apply WP.spec_bind (climate_total plot)
      intro climate _
      apply WP.spec_bind default_tile
      intro blank hblank
      obtain ⟨⟨building, item⟩, hc, _⟩ := QuotaProof.returns (contents_total plot.feature)
      simp only [hc, bind_ok]
      let cell : LayoutWrites.Cell :=
        ⟨{ blank with coords := xy, terrain_type := plot.ground, climate := climate }, building, item⟩
      have cell_proj : Projection p f index cell :=
        ⟨hblank, hxy, ⟨plot, hit, rfl, hc⟩⟩
      have small : cells.length < 900 := by omega
      apply WP.spec_bind (LayoutWrites.push_exact layout cells cell enc small)
      intro next hnext
      simp only [lift, bind_ok, WP.spec_ok]
      change stateInv (next, I32.wrapping_add index 1#i32) ∧ _
      have hstep := succ_key p hp index key
      refine ⟨⟨by omega, by omega, cells ++ [cell], hnext, ?_, ?_⟩, ?_⟩
      · simp only [List.length_append, List.length_singleton, hstep]
        omega
      · exact append_projection p f cells index cell size rows cell_proj
      · change (p.area.val - (I32.wrapping_add index 1#i32).val).toNat < (p.area.val - index.val).toNat
        omega
    · have stop : ¬ index < p.area := by exact fun test => hlt ((IScalar.lt_equiv _ _).mp test)
      simp only [stop, ite_false, WP.spec_ok]
      exact ⟨cells, enc, ⟨by omega, rows⟩⟩
  · exact ⟨by decide, by change 0 ≤ p.area.val; omega, [], h, rfl, by simp [RowsOK]⟩

#print axioms coords_total
#print axioms paint_total

end V2
