import RuinTargetProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish.mapgen VillageWrites VillageArithmetic

namespace RuinPass

def preservesSettledTiles (initial current : Slice GenTile) (settlements : Slice I32) : Prop :=
  current.length = initial.length ∧
    ∀ cell : Fin settlements.length, 0 < (settlements.val[cell.val]'cell.isLt).val →
      current.val[cell.val]? = initial.val[cell.val]?

theorem place_preserves_non_tag_and_settled {Draw Neighbors Tag : Type}
    (drawInst : core.ops.function.FnMut Draw I32 I32)
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × Slice I32 × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (tileCount ruinCount waterLimit : I32)
    (draw : Draw) (neighbors : Neighbors) (tagState : Tag) (drawValid : Draw → Prop)
    (hmap : (map.length : Int) = tileCount.val) (hsettlements : (settlements.length : Int) = tileCount.val)
    (hvalid : drawValid draw)
    (hdraw : ∀ rng, drawValid rng → drawInst.call_mut rng tileCount ⦃ r =>
      (0 ≤ r.1.val ∧ r.1.val < tileCount.val) ∧ drawValid r.2 ⦄)
    (hneighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < tileCount.val → neighborsInst.call neighbors (current, settlements, index) ⦃ _ => True ⦄)
    (htag : tagInst.call tagState () ⦃ _ => True ⦄) :
    ruins.place drawInst neighborsInst tagInst map settlements tileCount ruinCount
      waterLimit draw neighbors tagState ⦃ result =>
      preservesSettledTiles map result.1 settlements ∧ GenTileFrame.nonTag map result.1 ∧ drawValid result.2 ⦄ := by
  let stateInv (state : Slice GenTile × Draw × I32 × I32 × I32) : Prop :=
    let (current, rng, attempted, placed, water) := state
    preservesSettledTiles map current settlements ∧ GenTileFrame.nonTag map current ∧ drawValid rng ∧
      0 ≤ water.val ∧ water.val ≤ placed.val ∧ placed.val ≤ attempted.val ∧ attempted.val ≤ 2000
  unfold ruins.place ruins.place_loop
  refine loop.spec_decr_nat
    (fun (state : Slice GenTile × Draw × I32 × I32 × I32) => (2000 - state.2.2.1.val).toNat)
    stateInv _ _ _ ?_ ?_
  · rintro ⟨current, rng, attempted, placed, water⟩ ⟨hcurrent, fields, hrng, hwater, hwplaced, hplaced, hattempted⟩
    unfold ruins.place_loop.body
    by_cases hmore : attempted.val < 2000
    · have hmore' : attempted < 2000#i32 := by simpa [IScalar.lt_equiv] using hmore
      simp only [hmore', ite_true]
      by_cases hneeded : placed < ruinCount
      · simp only [hneeded, ite_true]
        apply WP.spec_bind (hdraw rng hrng)
        rintro ⟨index, nextRng⟩ ⟨⟨hpos, hupp⟩, hnextRng⟩
        change 0 ≤ index.val at hpos
        change index.val < tileCount.val at hupp
        have hlength := hcurrent.1
        have hidxMap : Position index < current.length := by unfold Position; omega
        have hidxSettlements : Position index < settlements.length := by unfold Position; omega
        apply WP.spec_bind (RuinTarget.try_place_preserves_non_tag_and_positive neighborsInst
          tagInst current settlements index (water < waterLimit) neighbors tagState
          hpos hidxMap hidxSettlements (hneighbors current index hlength hpos hupp) htag)
        rintro ⟨outcome, nextMap⟩ ⟨hnextLength, hnextTiles, nextFields⟩
        dsimp only at hnextLength hnextTiles nextFields ⊢
        have hnext : preservesSettledTiles map nextMap settlements := by
          refine ⟨hnextLength.trans hlength, fun cell hcell => ?_⟩
          exact (hnextTiles cell hcell).trans (hcurrent.2 cell hcell)
        let countStep (wrap : Bool) : Result (Slice GenTile × Draw × I32 × I32) := match outcome with
          | none => ok (nextMap, nextRng, placed, water)
          | some isWater => do
            let nextPlaced ← addBy wrap placed 1#i32
            let nextWater ← if isWater then addBy wrap water 1#i32 else ok water
            ok (nextMap, nextRng, nextPlaced, nextWater)
        have hcounts (wrap : Bool) : countStep wrap ⦃ r =>
            r.1 = nextMap ∧ r.2.1 = nextRng ∧ 0 ≤ r.2.2.2.val ∧
            r.2.2.2.val ≤ r.2.2.1.val ∧ r.2.2.1.val ≤ attempted.val + 1 ⦄ := by
          unfold countStep
          cases outcome with
          | none =>
            apply (WP.spec_ok _).mpr
            refine ⟨rfl, rfl, hwater, hwplaced, ?_⟩
            change placed.val ≤ attempted.val + 1
            omega
          | some isWater =>
            apply WP.spec_bind (add_wp wrap (x := placed) (y := 1#i32) (by scalar_tac) (by scalar_tac))
            intro nextPlaced hinc
            have hinc' : nextPlaced.val = placed.val + 1 := by scalar_tac
            cases isWater
            · have hkeep : ok water ⦃ x => x = water ⦄ := (WP.spec_ok _).mpr rfl
              apply WP.spec_bind hkeep
              intro nextWater hwaterEq
              subst nextWater
              apply (WP.spec_ok _).mpr
              refine ⟨rfl, rfl, hwater, ?_, ?_⟩
              · change water.val ≤ nextPlaced.val
                omega
              · change nextPlaced.val ≤ attempted.val + 1
                omega
            · apply WP.spec_bind (add_wp wrap (x := water) (y := 1#i32) (by scalar_tac) (by scalar_tac))
              intro nextWater hincWater
              have hincWater' : nextWater.val = water.val + 1 := by scalar_tac
              apply (WP.spec_ok _).mpr
              refine ⟨rfl, rfl, ?_, ?_, ?_⟩
              · change 0 ≤ nextWater.val
                omega
              · change nextWater.val ≤ nextPlaced.val
                omega
              · change nextPlaced.val ≤ attempted.val + 1
                omega
        first
        | refine WP.spec_bind (hcounts false) ?_
        | refine WP.spec_bind (hcounts true) ?_
        rintro ⟨afterMap, afterRng, nextPlaced, nextWater⟩ ⟨hm, hd, hw, hwp, hp⟩
        change afterMap = nextMap at hm
        change afterRng = nextRng at hd
        subst afterMap
        subst afterRng
        change 0 ≤ nextWater.val at hw
        change nextWater.val ≤ nextPlaced.val at hwp
        change nextPlaced.val ≤ attempted.val + 1 at hp
        let advance (wrap : Bool) := do
          let nextAttempted ← addBy wrap attempted 1#i32
          ok (ControlFlow.cont (β := Slice GenTile × Draw)
            (nextMap, nextRng, nextAttempted, nextPlaced, nextWater))
        first
        | change advance false ⦃ _ ⦄
        | change advance true ⦃ _ ⦄
        first
        | refine WP.spec_bind (add_wp false (x := attempted) (y := 1#i32) (by scalar_tac) (by scalar_tac)) ?_
        | refine WP.spec_bind (add_wp true (x := attempted) (y := 1#i32) (by scalar_tac) (by scalar_tac)) ?_
        intro nextAttempted hinc
        have hinc' : nextAttempted.val = attempted.val + 1 := by scalar_tac
        apply (WP.spec_ok _).mpr
        refine ⟨⟨hnext, fun pos => (nextFields pos).trans (fields pos), hnextRng, hw, hwp, by omega, by omega⟩, ?_⟩
        change (2000 - nextAttempted.val).toNat < (2000 - attempted.val).toNat
        omega
      · simp [hneeded, WP.spec_ok, hcurrent, fields, hrng]
    · have hmore' : ¬ attempted < 2000#i32 := by simpa [IScalar.lt_equiv] using hmore
      simp [hmore', WP.spec_ok, hcurrent, fields, hrng]
  · exact ⟨⟨rfl, fun _ _ => rfl⟩, fun _ => rfl, hvalid, by decide, le_refl _, le_refl _, by decide⟩

theorem place_preserves_settled_tiles {Draw Neighbors Tag : Type}
    (drawInst : core.ops.function.FnMut Draw I32 I32)
    (neighborsInst : core.ops.function.Fn Neighbors (Slice GenTile × Slice I32 × I32) Bool)
    (tagInst : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (settlements : Slice I32) (tileCount ruinCount waterLimit : I32)
    (draw : Draw) (neighbors : Neighbors) (tagState : Tag) (drawValid : Draw → Prop)
    (hmap : (map.length : Int) = tileCount.val) (hsettlements : (settlements.length : Int) = tileCount.val)
    (hvalid : drawValid draw)
    (hdraw : ∀ rng, drawValid rng → drawInst.call_mut rng tileCount ⦃ r =>
      (0 ≤ r.1.val ∧ r.1.val < tileCount.val) ∧ drawValid r.2 ⦄)
    (hneighbors : ∀ current index, current.length = map.length → 0 ≤ index.val →
      index.val < tileCount.val → neighborsInst.call neighbors (current, settlements, index) ⦃ _ => True ⦄)
    (htag : tagInst.call tagState () ⦃ _ => True ⦄) :
    ruins.place drawInst neighborsInst tagInst map settlements tileCount ruinCount
      waterLimit draw neighbors tagState ⦃ result =>
      preservesSettledTiles map result.1 settlements ∧ drawValid result.2 ⦄ := by
  apply WP.spec_mono (place_preserves_non_tag_and_settled drawInst neighborsInst tagInst map settlements
    tileCount ruinCount waterLimit draw neighbors tagState drawValid hmap hsettlements hvalid hdraw hneighbors htag)
  rintro _ ⟨settledTiles, _, validDone⟩
  exact ⟨settledTiles, validDone⟩

#print axioms place_preserves_settled_tiles
#print axioms place_preserves_non_tag_and_settled

end RuinPass
