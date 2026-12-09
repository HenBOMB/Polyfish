import VillagePruningProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish.mapgen.placement polyfish.types PolyfishVillagePruning
open VillageArithmetic

namespace VillageEligibility

def terrainPolicy (profile : MapgenProfile) (terrain : TerrainType) : Bool :=
  match profile, terrain with
  | .Legacy, .Mountain => false
  | .Legacy, _ => true
  | _, .Field | _, .Forest => true
  | _, _ => false

def edgeDistance (index width : Int) : Int :=
  let x := index % width
  let y := index / width
  min (min (min x y) (width - 1 - x)) (width - 1 - y)

def edgePolicy (profile : MapgenProfile) (edge : Int) : Bool :=
  match profile with
  | .Legacy | .DrylandsSpacing => decide (2 ≤ edge ∧ edge ≠ 3)
  | .DrylandsEdge | .DenseDrylands => decide (1 ≤ edge)

def threshold (profile : MapgenProfile) (capital : Bool) : Int :=
  if capital then 3 else spacing profile

private theorem widthSquared (width : I32) (hw : 0 < width.val ∧ width.val ≤ 30) :
    width.val * width.val ≤ 900 := by
  nlinarith [mul_nonneg (by omega : 0 ≤ width.val) (by omega : 0 ≤ 30 - width.val)]

private def legacyPolicy : MapgenProfile → Bool
  | .Legacy => true
  | _ => false

private theorem legacy_exact (profile : MapgenProfile) :
    MapgenProfile.is_legacy profile = .ok (legacyPolicy profile) := by
  cases profile <;> simp [legacyPolicy, MapgenProfile.is_legacy,
    MapgenProfile.Insts.CoreCmpPartialEqMapgenProfile.eq, MapgenProfile.read_discriminant, IScalar.ofInt_val_eq]

private theorem terrain_exact (profile : MapgenProfile) (terrain : TerrainType) :
    (if legacyPolicy profile then
       core.cmp.PartialEq.ne.trait_default TerrainType.Insts.CoreCmpPartialEqTerrainType terrain .Mountain
     else village_terrain_allows terrain) = .ok (terrainPolicy profile terrain) := by
  cases profile <;> cases terrain <;>
    simp [legacyPolicy, TerrainType.Insts.CoreCmpPartialEqTerrainType.eq,
      TerrainType.read_discriminant, core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default,
      village_terrain_allows, terrainPolicy]

theorem edge_exact (profile : MapgenProfile) (index width : I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hi : on_board width index) :
    MapgenProfile.village_edge_allows profile index width ⦃ result =>
      result = edgePolicy profile (edgeDistance index.val width.val) ⦄ := by
  have hnz : width.val ≠ 0 := by omega
  unfold MapgenProfile.village_edge_allows
  apply WP.spec_bind (I32.rem_spec index hnz)
  intro x hx
  rw [Int.tmod_eq_emod_of_nonneg hi.1] at hx
  have hxb : 0 ≤ x.val ∧ x.val < width.val := by
    rw [hx]
    exact ⟨Int.emod_nonneg _ hnz, Int.emod_lt_of_pos _ hw.1⟩
  apply WP.spec_bind (I32.div_spec (x := index) (y := width) hnz (by omega))
  intro y hy
  rw [Int.tdiv_eq_ediv_of_nonneg hi.1] at hy
  have hyb : 0 ≤ y.val ∧ y.val < width.val := by
    rw [hy]
    exact ⟨Int.ediv_nonneg hi.1 (by omega), Int.ediv_lt_of_lt_mul hw.1 hi.2⟩
  let rest (dx dy : I32) : Result Bool :=
    let edge := core.cmp.impls.OrdI32.min (core.cmp.impls.OrdI32.min (core.cmp.impls.OrdI32.min x y) dx) dy
    match profile with
    | .Legacy => if edge ≥ 2#i32 then ok (edge != 3#i32) else ok false
    | .DrylandsEdge => ok (edge ≥ 1#i32)
    | .DrylandsSpacing => if edge ≥ 2#i32 then ok (edge != 3#i32) else ok false
    | .DenseDrylands => ok (edge ≥ 1#i32)
  have policy (dx dy : I32) (hdx : dx.val = width.val - 1 - x.val)
      (hdy : dy.val = width.val - 1 - y.val) :
      rest dx dy ⦃ result => result = edgePolicy profile (edgeDistance index.val width.val) ⦄ := by
    unfold rest
    let edge := core.cmp.impls.OrdI32.min (core.cmp.impls.OrdI32.min (core.cmp.impls.OrdI32.min x y) dx) dy
    have heq : edge.val = edgeDistance index.val width.val := by
      simp [edge, edgeDistance, hx, hy, hdx, hdy]
    change (match profile with
      | .Legacy => if edge ≥ 2#i32 then ok (edge != 3#i32) else ok false
      | .DrylandsEdge => ok (edge ≥ 1#i32)
      | .DrylandsSpacing => if edge ≥ 2#i32 then ok (edge != 3#i32) else ok false
      | .DenseDrylands => ok (edge ≥ 1#i32)) ⦃ result =>
        result = edgePolicy profile (edgeDistance index.val width.val) ⦄
    rw [← heq]
    cases profile <;> by_cases h : 2 ≤ edge.val <;>
      simp [IScalar.le_equiv, h, edgePolicy, WP.spec_ok] <;>
      rw [Bool.eq_iff_iff] <;> simp [bne_iff_ne, IScalar.eq_equiv]
  have hone : (1#i32 : I32).val = 1 := by decide
  have hlo : I32.min ≤ width.val - (1#i32).val := by rw [I32.min_eq, hone]; omega
  have hhi : width.val - (1#i32).val ≤ I32.max := by rw [I32.max_eq, hone]; omega
  simp only [lift, bind_ok]
  first
  | apply WP.spec_bind (I32.sub_spec hlo hhi)
    intro bound hbound
    rw [hone] at hbound
    apply WP.spec_bind (I32.sub_spec (x := bound) (y := x)
      (by rw [I32.min_eq]; omega) (by rw [I32.max_eq]; omega))
    intro dx hdx
    apply WP.spec_bind (I32.sub_spec (x := bound) (y := y)
      (by rw [I32.min_eq]; omega) (by rw [I32.max_eq]; omega))
    intro dy hdy
    exact policy dx dy (by omega) (by omega)
    done
  | let bound := I32.wrapping_sub width 1#i32
    have hbound : bound.val = width.val - 1 := by
      unfold bound
      rw [sub_val hlo hhi, hone]
    let dx := I32.wrapping_sub bound x
    let dy := I32.wrapping_sub bound y
    have hdx : dx.val = bound.val - x.val :=
      sub_val (by rw [I32.min_eq]; omega) (by rw [I32.max_eq]; omega)
    have hdy : dy.val = bound.val - y.val :=
      sub_val (by rw [I32.min_eq]; omega) (by rw [I32.max_eq]; omega)
    exact policy dx dy (by omega) (by omega)

theorem blocks_exact (profile : MapgenProfile) (index settlement width : I32) (capital : Bool)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hi : on_board width index) (hs : on_board width settlement) :
    MapgenProfile.blocks_village profile index settlement width capital ⦃ blocked =>
      blocked = decide (distance index.val settlement.val width.val < threshold profile capital) ⦄ := by
  unfold MapgenProfile.blocks_village
  apply WP.spec_bind (distance_spec index settlement width hw hi hs)
  intro d hd
  cases profile <;> cases capital <;>
    simp [MapgenProfile.relaxes_village_spacing, village_spacing.blocks_village_at_distance,
      village_spacing.required_spacing, hd, threshold, spacing, WP.spec_ok, IScalar.lt_equiv]

def clearAt (profile : MapgenProfile) (index width : I32) (settlements : Slice I32)
    (j : Fin settlements.length) : Prop :=
  let status := settlements.val[j.val]'j.isLt
  status = 0#i32 ∨ threshold profile (status = 2#i32) ≤ distance index.val (Int.ofNat j.val) width.val

def clearance (profile : MapgenProfile) (index width : I32) (settlements : Slice I32) : Prop :=
  ∀ j, clearAt profile index width settlements j

set_option linter.unusedTactic false in
set_option linter.unreachableTactic false in
theorem clearance_exact (profile : MapgenProfile) (index width : I32) (settlements : Slice I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hi : on_board width index)
    (hsize : (settlements.length : Int) = width.val * width.val) :
    MapgenProfile.village_clearance_allows profile index width settlements ⦃ ok =>
      ok = true ↔ clearance profile index width settlements ⦄ := by
  let inv (n : Usize) := n.val ≤ settlements.length ∧
    ∀ j : Fin settlements.length, j.val < n.val → clearAt profile index width settlements j
  let post (b : Bool) := b = true ↔ clearance profile index width settlements
  unfold MapgenProfile.village_clearance_allows MapgenProfile.village_clearance_allows_loop
  refine loop.spec_decr_nat (fun n : Usize => settlements.length - n.val) inv post _ _ ?_ (by simp [inv])
  intro n hn
  obtain ⟨hpos, hseen⟩ := hn
  unfold MapgenProfile.village_clearance_allows_loop.body
  by_cases hn' : n.val < settlements.length
  · have hcondition : n < settlements.len := by simpa [UScalar.lt_equiv, Slice.len_val] using hn'
    simp only [hcondition, ite_true]
    apply WP.spec_bind (Slice.index_usize_spec settlements n hn')
    intro status hstatus
    let current : Fin settlements.length := ⟨n.val, hn'⟩
    have hcurrent : status = settlements.val[current.val]'current.isLt := hstatus
    have hsafe : n.val + (1#usize).val ≤ Usize.max := by
      have hlen : settlements.length ≤ Usize.max := settlements.length_ineq
      change n.val + 1 ≤ Usize.max
      omega
    have advance (hclear : clearAt profile index width settlements current)
        (n' : Usize) (heq : n'.val = n.val + 1) :
        inv n' ∧ settlements.length - n'.val < settlements.length - n.val := by
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      intro j hj
      by_cases hj' : j.val < n.val
      · exact hseen j hj'
      · have heqCurrent : j = current := Fin.ext (by change j.val = n.val; omega)
        exact heqCurrent ▸ hclear
    by_cases hz : status = 0#i32
    · have hclear : clearAt profile index width settlements current := Or.inl (hcurrent ▸ hz)
      simp only [hz, bne_self_eq_false, Bool.false_eq_true, ite_false]
      first
      | apply WP.spec_bind (bump_wp false hsafe)
        intro n' heq
        exact (WP.spec_ok _).mpr (advance hclear n' heq)
      | simpa only [lift, bind_ok, WP.spec_ok] using advance hclear _ (bump_val hsafe)
    · have hstatusCast : (UScalar.hcast .I32 n).val = (n.val : Int) := by
        have hwidth := widthSquared width hw
        have hfit : (n.val : Int) ≤ IScalar.max .I32 := by rw [IScalar.max_I32_eq]; omega
        simpa only [lift, WP.spec_ok] using UScalar.hcast_inBounds_spec .I32 n hfit
      have hindex : on_board width (UScalar.hcast .I32 n) := by
        unfold on_board
        rw [hstatusCast, ← hsize]
        exact ⟨by omega, by omega⟩
      simp only [bne_iff_ne.mpr hz, ite_true, lift, bind_ok]
      first
      | change (do
          let b ← MapgenProfile.blocks_village profile index (UScalar.hcast .I32 n) width (status = 2#i32)
          if b then ok (ControlFlow.done (α := Usize) false)
          else
            let n' ← n + 1#usize
            ok (ControlFlow.cont (β := Bool) n')) ⦃ _ ⦄
      | change (do
          let b ← MapgenProfile.blocks_village profile index (UScalar.hcast .I32 n) width (status = 2#i32)
          if b then ok (ControlFlow.done (α := Usize) false)
          else ok (ControlFlow.cont (β := Bool) (Usize.wrapping_add n 1#usize))) ⦃ _ ⦄
      apply WP.spec_bind (blocks_exact profile index (UScalar.hcast .I32 n) width (status = 2#i32) hw hi hindex)
      intro blocked hblocked
      rw [hstatusCast] at hblocked
      by_cases hnear : distance index.val (n.val : Int) width.val < threshold profile (status = 2#i32)
      · have hblocked' : blocked = true := by simpa only [hnear, decide_true] using hblocked
        simp only [hblocked', ite_true, WP.spec_ok, post, Bool.false_eq_true, false_iff]
        intro hclear
        obtain hzero | hclear' := hclear current
        · exact hz (hcurrent.trans hzero)
        · rw [← hcurrent] at hclear'
          exact (not_le_of_gt hnear) hclear'
      · have hblocked' : blocked = false := by simpa only [hnear, decide_false] using hblocked
        have hclear : clearAt profile index width settlements current := by
          right
          rw [← hcurrent]
          exact le_of_not_gt hnear
        simp only [hblocked', Bool.false_eq_true, ite_false]
        first
        | apply WP.spec_bind (bump_wp false hsafe)
          intro n' heq
          exact (WP.spec_ok _).mpr (advance hclear n' heq)
        | simpa only [bump, ite_true, bind_ok, WP.spec_ok] using advance hclear _ (bump_val hsafe)
  · have hcondition : ¬ n < settlements.len := by simpa [UScalar.lt_equiv, Slice.len_val] using hn'
    simp only [hcondition, ite_false, WP.spec_ok, post, true_iff]
    intro j
    exact hseen j (by have := j.isLt; omega)

def eligible (profile : MapgenProfile) (index width : I32) (terrain : TerrainType) (is_land : Bool)
    (settlements : Slice I32) : Prop :=
  is_land = true ∧ settlements.val[index.val.toNat]? = some 0#i32 ∧ terrainPolicy profile terrain = true ∧
    edgePolicy profile (edgeDistance index.val width.val) = true ∧ clearance profile index width settlements

theorem candidate_exact (profile : MapgenProfile) (index width : I32) (terrain : TerrainType) (is_land : Bool)
    (settlements : Slice I32) (hw : 0 < width.val ∧ width.val ≤ 30) (hi : on_board width index)
    (hsize : (settlements.length : Int) = width.val * width.val) :
    MapgenProfile.village_candidate_allows profile index width terrain is_land settlements ⦃ result =>
      result = true ↔ eligible profile index width terrain is_land settlements ⦄ := by
  unfold MapgenProfile.village_candidate_allows
  simp only [legacy_exact, bind_ok, terrain_exact]
  cases is_land
  · simp [WP.spec_ok, eligible]
  · simp only [ite_true, lift, bind_ok]
    have hcap := widthSquared width hw
    have hi0 := hi.1
    have hil := hi.2
    have hcast : (IScalar.hcast .Usize index).val = index.val.toNat := by
      have hfit : index.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
      have heq : ((IScalar.hcast .Usize index).val : Int) = index.val := by
        simpa only [lift, WP.spec_ok] using IScalar.hcast_inBounds_spec .Usize index ⟨hi0, hfit⟩
      omega
    have hvalid : (IScalar.hcast .Usize index).val < settlements.length := by omega
    apply WP.spec_bind (Slice.index_usize_spec settlements (IScalar.hcast .Usize index) hvalid)
    intro status hstatus
    have hlook : settlements.val[index.val.toNat]? = some status := by
      rw [← hcast, List.getElem?_eq_getElem hvalid, hstatus]
    by_cases hz : status = 0#i32
    · simp only [hz, ite_true]
      cases ht : terrainPolicy profile terrain
      · simp [ht, hlook, eligible, WP.spec_ok]
      · simp only [ite_true]
        apply WP.spec_bind (edge_exact profile index width hw hi)
        intro permits hp
        rw [hp]
        cases he : edgePolicy profile (edgeDistance index.val width.val)
        · simp [he, hlook, eligible, WP.spec_ok]
        · simp only [ite_true]
          apply WP.spec_mono (clearance_exact profile index width settlements hw hi hsize)
          intro result hresult
          simpa [eligible, hlook, hz, ht, he] using hresult
    · simp [hz, hlook, eligible, WP.spec_ok]

theorem candidate_matches_callback (profile : MapgenProfile) (index width : I32) (terrain : TerrainType)
    (is_land accepted : Bool) (settlements : Slice I32) (hw : 0 < width.val ∧ width.val ≤ 30)
    (hi : on_board width index) (hsize : (settlements.length : Int) = width.val * width.val)
    (hpolicy : accepted = true ↔ eligible profile index width terrain is_land settlements) :
    MapgenProfile.village_candidate_allows profile index width terrain is_land settlements = .ok accepted := by
  have h := candidate_exact profile index width terrain is_land settlements hw hi hsize
  generalize MapgenProfile.village_candidate_allows profile index width terrain is_land settlements = result at h ⊢
  cases result using Result.cases with
  | ret b => exact congrArg Result.ok (Bool.eq_iff_iff.mpr (((WP.spec_ok b).mp h).trans hpolicy.symm))
  | vis effect k => simp at h
  | div => simp at h

#print axioms edge_exact
#print axioms blocks_exact
#print axioms clearance_exact
#print axioms candidate_exact
#print axioms candidate_matches_callback

end VillageEligibility
