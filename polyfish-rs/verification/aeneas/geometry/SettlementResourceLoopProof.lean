import CapturedSettlementResourceLoop
import SettlementResourceProof
import EarlyResourceCarry

open Aeneas Aeneas.Std Result
open polyfish polyfish.dotnet_rng polyfish.mapgen PolyfishGeometry PolyfishRandom
open ResourceWiring

set_option backward.do.legacy true

namespace SettlementResourceLoop

abbrev State := Slice GenTile × DotNetRandom
abbrev VisitCenter := Slice GenTile → I32 → I32 → DotNetRandom → Result State

def representableTags (map : Slice GenTile) : Prop :=
  ∀ tile ∈ map.val, ∀ value, tile.above = some value → (stringBytes value).length ≤ Usize.max

def centerTribe (map : Slice GenTile) (center : I32) : types.TribeType :=
  core.option.Option.unwrap_or (map.val[center.val.toNat]?.bind GenTile.tribe_affinity) .Luxidoor

theorem prepare_center_exact (map : Slice GenTile) (center width : I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hc : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val) (htags : representableTags map) :
    settlement_resources.prepare_center map center width ⦃ r =>
      r.1 = centerTribe map center ∧ settlement_resources.primary_resource r.1 = ok r.2.1 ∧
        r.2.2.val = ResourceChooserWiring.preparedCount map center width r.2.1 ∧ r.2.2.val ≤ 9 ⦄ := by
  unfold settlement_resources.prepare_center
  have hmax : center.val ≤ (UScalar.max .Usize : Int) := by scalar_tac
  apply WP.spec_bind (IScalar.hcast_inBounds_spec .Usize center ⟨hc.1, hmax⟩)
  intro index hindex
  have hva : index.val = center.val.toNat := by scalar_tac
  have hpos : index.val < map.length := by omega
  apply WP.spec_bind (Slice.index_usize_spec map index hpos)
  intro tile htile
  let tribe := core.option.Option.unwrap_or tile.tribe_affinity .Luxidoor
  have htribe : tribe = centerTribe map center := by
    unfold tribe centerTribe
    rw [← hva, List.getElem?_eq_getElem hpos, ← htile]
    rfl
  have hprimary : ∃ primary, settlement_resources.primary_resource tribe = ok primary := by
    cases tribe <;> simp [settlement_resources.primary_resource]
  obtain ⟨primary, hprimary⟩ := hprimary
  simp only [lift, bind_ok]
  change (do
    let primary ← settlement_resources.primary_resource tribe
    let count ← resource_chooser.prepare map center width primary
    ok (tribe, primary, count)) ⦃ _ ⦄
  rw [hprimary, bind_ok]
  apply WP.spec_bind (ResourceChooserWiring.prepare_exact map center width primary hw hc hmap htags)
  intro count ⟨hcount, hbound⟩
  exact (WP.spec_ok _).mpr ⟨htribe, hprimary, hcount, hbound⟩

def orderedVisits (visit : VisitCenter) (width : I32) : List I32 → State → Result State
  | [], state => ok state
  | center :: rest, state => do
    let updated ← visit state.1 center width state.2
    orderedVisits visit width rest updated

private theorem orderedVisits_append (visit : VisitCenter) (width : I32) (first next : List I32) (state : State) :
    orderedVisits visit width (first ++ next) state = (do
      let updated ← orderedVisits visit width first state
      orderedVisits visit width next updated) := by
  induction first generalizing state with
  | nil => simp [orderedVisits, bind_ok]
  | cons center rest ih => simp [orderedVisits, ih, Aeneas.Std.bind_assoc]

private theorem center_in_bounds (settlements : Slice I32) (center : I32)
    (member : center.val ∈ SettlementCenters.positiveCenters settlements) :
    0 ≤ center.val ∧ center.val < (settlements.length : Int) := by
  unfold SettlementCenters.positiveCenters at member
  obtain ⟨index, inFilter, value⟩ := List.mem_map.mp member
  have inRange := (List.mem_filter.mp inFilter).1
  rw [List.mem_range] at inRange
  have hval : center.val = (index : Int) := value.symm
  omega

theorem visit_all_ordered (visit : VisitCenter) (map : Slice GenTile) (settlements : Slice I32)
    (tileCount width : I32) (rng : DotNetRandom) (inv : State → Prop)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hsettlements : (settlements.length : Int) = tileCount.val) (hinitial : inv (map, rng))
    (hvisit : ∀ state center, inv state → center.val ∈ SettlementCenters.positiveCenters settlements →
      0 ≤ center.val → center.val < tileCount.val →
      ∃ output, visit state.1 center width state.2 = ok output ∧ inv output) :
    settlement_resources.visit_all visit map settlements tileCount width rng ⦃ output =>
      inv output ∧ ∃ centers : List I32,
        centers.map IScalar.val = SettlementCenters.positiveCenters settlements ∧
          orderedVisits visit width centers (map, rng) = ok output ⦄ := by
  have hcount : 0 ≤ tileCount.val ∧ tileCount.val ≤ 900 := by rw [htiles]; constructor <;> nlinarith [hw.1, hw.2]
  unfold settlement_resources.visit_all
  apply WP.spec_bind (SettlementCenters.collect_exact tileCount settlements hcount hsettlements)
  intro centers hcenters
  let stateInv (state : Slice GenTile × DotNetRandom × Usize) : Prop :=
    inv (state.1, state.2.1) ∧ state.2.2.val ≤ centers.length ∧
      orderedVisits visit width (centers.val.take state.2.2.val) (map, rng) = ok (state.1, state.2.1)
  unfold settlement_resources.visit_all_loop
  refine loop.spec_decr_nat
    (fun (state : Slice GenTile × DotNetRandom × Usize) => centers.length - state.2.2.val)
    stateInv _ _ _ ?_ ?_
  · rintro ⟨board, current, slot⟩ ⟨hcurrent, hlimit, hprefix⟩
    change inv (board, current) at hcurrent
    change slot.val ≤ centers.length at hlimit
    change orderedVisits visit width (centers.val.take slot.val) (map, rng) = ok (board, current) at hprefix
    unfold settlement_resources.visit_all_loop.body
    by_cases hmore : slot.val < centers.length
    · have hcondition : slot < centers.len := by simpa [UScalar.lt_equiv] using hmore
      simp only [hcondition, ite_true, alloc.vec.Vec.index_slice_index]
      change (do
        let center ← alloc.vec.Vec.index_usize centers slot
        let (after, updated) ← visit board center width current
        let nextSlot ← lift (Usize.wrapping_add slot 1#usize)
        ok (ControlFlow.cont (β := State) (after, updated, nextSlot))) ⦃ _ ⦄
      apply WP.spec_bind (alloc.vec.Vec.index_usize_spec centers slot hmore)
      intro center hcenter
      have hmember : center.val ∈ SettlementCenters.positiveCenters settlements := by
        rw [← hcenters]
        apply List.mem_map_of_mem
        rw [hcenter]
        exact List.getElem_mem _
      obtain ⟨hlo, hhi⟩ := center_in_bounds settlements center hmember
      obtain ⟨⟨after, updated⟩, hresult, hinv⟩ :=
        hvisit (board, current) center hcurrent hmember hlo (hsettlements ▸ hhi)
      change visit board center width current = ok (after, updated) at hresult
      simp only [hresult, bind_ok, lift]
      have hbound := centers.len.hSize
      have hslot : (Usize.wrapping_add slot 1#usize).val = slot.val + 1 := by
        rw [Usize.wrapping_add_val_eq]
        exact Nat.mod_eq_of_lt (by scalar_tac)
      apply (WP.spec_ok _).mpr
      refine ⟨⟨hinv, by rw [hslot]; omega, ?_⟩, ?_⟩
      · change orderedVisits visit width (centers.val.take (Usize.wrapping_add slot 1#usize).val)
            (map, rng) = ok (after, updated)
        rw [hslot, List.take_succ_eq_append_getElem hmore, ← hcenter, orderedVisits_append, hprefix, bind_ok]
        simp [orderedVisits, hresult]
      · change centers.length - (Usize.wrapping_add slot 1#usize).val < centers.length - slot.val
        rw [hslot]
        omega
    · have hcondition : ¬ slot < centers.len := by simpa [UScalar.lt_equiv] using hmore
      have heq : slot.val = centers.length := by omega
      simp only [hcondition, ite_false, WP.spec_ok]
      exact ⟨hcurrent, centers.val, hcenters, by simpa [heq, alloc.vec.Vec.length] using hprefix⟩
  · simp [stateInv, hinitial, orderedVisits]

theorem visit_all_no_centers (visit : VisitCenter) (map : Slice GenTile) (settlements : Slice I32)
    (tileCount width : I32) (rng : DotNetRandom)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hsettlements : (settlements.length : Int) = tileCount.val)
    (hempty : SettlementCenters.positiveCenters settlements = []) :
    settlement_resources.visit_all visit map settlements tileCount width rng ⦃ r => r = (map, rng) ⦄ := by
  apply WP.spec_mono (visit_all_ordered visit map settlements tileCount width rng (fun _ => True)
    hw htiles hsettlements trivial ?_)
  · rintro output ⟨_, centers, orders, result⟩
    have hcenters : centers = [] := by simpa [hempty] using orders
    simpa [hcenters, orderedVisits] using result.symm
  · intro _ _ _ member _ _
    simp [hempty] at member

def allowedTag (value : String) : Prop := value ∈ ["fruit", "crop", "spores", "game", "metal", "fish"]

structure ChoiceState where
  rng : DotNetRandom
  count : Usize
  tribe : types.TribeType
  primary : Str

def choiceValid (state : ChoiceState) : Prop := Valid state.rng ∧ state.count.val ≤ 9

def chooseStep (state : ChoiceState) (args : Bool × types.TerrainType) : Result (Option String × ChoiceState) := do
  let (tag, rng, count) ← resource_chooser.choose state.rng state.count state.tribe state.primary args.1 args.2
  ok (tag, {state with rng := rng, count := count})

def chooseInst : core.ops.function.FnMut ChoiceState (Bool × types.TerrainType) (Option String) where
  FnOnceInst := { call_once := fun state args => Prod.fst <$> chooseStep state args }
  call_mut := chooseStep

private theorem choose_preserves (state : ChoiceState) (inner : Bool) (terrain : types.TerrainType)
    (valid : choiceValid state) :
    chooseInst.call_mut state (inner, terrain) ⦃ r => choiceValid r.2 ∧
      ∀ value, r.1 = some value → allowedTag value ⦄ := by
  unfold chooseInst chooseStep
  apply WP.spec_bind (ResourceChooserWiring.choose_carry state.rng state.count state.tribe state.primary inner terrain valid.1)
  rintro ⟨tag, rng, count⟩ ⟨hcount, hvalid, htag⟩
  exact (WP.spec_ok _).mpr ⟨⟨hvalid, hcount.trans (by have := valid.2; omega)⟩, htag⟩

def modeledVisitCenter (map : Slice GenTile) (center width : I32) (rng : DotNetRandom) : Result State := do
  let (tribe, primary, count) ← settlement_resources.prepare_center map center width
  let (after, state) ← resources.visit_settlement chooseInst map center width ⟨rng, count, tribe, primary⟩
  ok (after, state.rng)

def prepareChoice (width : I32) (map : Slice GenTile) (center : I32) (rng : DotNetRandom) : Result ChoiceState := do
  let (tribe, primary, count) ← settlement_resources.prepare_center map center width
  ok ⟨rng, count, tribe, primary⟩

theorem orderedVisits_earlyResource (centers : List I32) (width : I32) (state : State) :
    orderedVisits modeledVisitCenter width centers state =
      EarlyResourceCarry.runJobs (EarlyResourceCarry.visitStep chooseInst (prepareChoice width) ChoiceState.rng width)
        centers state := by
  induction centers generalizing state with
  | nil => rfl
  | cons center tail ih =>
    have same : modeledVisitCenter state.1 center width state.2 =
        EarlyResourceCarry.visitStep chooseInst (prepareChoice width) ChoiceState.rng width center state := by
      unfold modeledVisitCenter EarlyResourceCarry.visitStep prepareChoice
      rw [Aeneas.Std.bind_assoc]
      apply congrArg (Aeneas.Std.bind (settlement_resources.prepare_center state.1 center width))
      funext ⟨tribe, primary, count⟩
      let choice : ChoiceState := ⟨state.2, count, tribe, primary⟩
      change (_ : Result State) = Aeneas.Std.bind (ok choice) _
      rw [bind_ok]
      rfl
    simp [orderedVisits, EarlyResourceCarry.runJobs, same, ih]

def unchangedFields (before after : Slice GenTile) : Prop :=
  ∀ pos, after.val[pos]?.map ResourceVisit.withoutTag = before.val[pos]?.map ResourceVisit.withoutTag ∧
    (ResourceVisit.occupiedAt before pos → after.val[pos]? = before.val[pos]?)

private theorem unchangedFields_refl (map : Slice GenTile) : unchangedFields map map :=
  fun _ => ⟨rfl, fun _ => rfl⟩

private theorem unchangedFields_trans {before middle after : Slice GenTile}
    (first : unchangedFields before middle) (second : unchangedFields middle after) : unchangedFields before after := by
  intro pos
  refine ⟨(second pos).1.trans (first pos).1, ?_⟩
  intro occupied
  have same := (first pos).2 occupied
  obtain ⟨tile, atPos, tagged⟩ := occupied
  exact ((second pos).2 ⟨tile, same.trans atPos, tagged⟩).trans same

theorem modeled_center_carry (map : Slice GenTile) (center width : I32) (rng : DotNetRandom)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hc : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val) (htags : representableTags map) (valid : Valid rng) :
    modeledVisitCenter map center width rng ⦃ output =>
      output.1.length = map.length ∧ Valid output.2 ∧ ResourceVisit.tagsFrom map output.1 allowedTag ∧
        unchangedFields map output.1 ⦄ := by
  unfold modeledVisitCenter
  apply WP.spec_bind (prepare_center_exact map center width hw hc hmap htags)
  rintro ⟨tribe, primary, count⟩ ⟨_, _, _, hcount⟩
  apply WP.spec_bind (SettlementResource.visit_settlement_preserves_and_tags chooseInst map center width
    ⟨rng, count, tribe, primary⟩ choiceValid allowedTag hw hc hmap ⟨valid, hcount⟩ choose_preserves)
  rintro ⟨after, current⟩ ⟨hlen, hvalid, houtTags, hfields⟩
  exact (WP.spec_ok _).mpr ⟨hlen, hvalid.1, houtTags, hfields⟩

private theorem allowedTag_representable (value : String) (allowed : allowedTag value) :
    (stringBytes value).length ≤ Usize.max := by
  simp only [allowedTag, List.mem_cons, List.not_mem_nil, or_false] at allowed
  rcases allowed with rfl | rfl | rfl | rfl | rfl | rfl <;>
    exact Nat.le_trans (by decide +kernel : _ ≤ 6) (by scalar_tac)

private theorem tagsFrom_representable {before after : Slice GenTile}
    (initial : representableTags before) (draws : ResourceVisit.tagsFrom before after allowedTag) :
    representableTags after := by
  intro tile member value htag
  obtain ⟨pos, atPos⟩ := List.getElem?_of_mem member
  rcases draws pos tile atPos value htag with beforeTag | allowed
  · cases h : before.val[pos]? with
    | none => simp [h] at beforeTag
    | some earlier => exact initial earlier (List.mem_of_getElem? h) value (by simpa [h] using beforeTag)
  · exact allowedTag_representable value allowed

theorem visit_all_modeled_carry (visit : VisitCenter) (map : Slice GenTile) (settlements : Slice I32)
    (tileCount width : I32) (rng : DotNetRandom) (valid : Valid rng)
    (hw : 0 < width.val ∧ width.val ≤ 30) (htiles : tileCount.val = width.val * width.val)
    (hsettlements : (settlements.length : Int) = tileCount.val)
    (hmap : (map.length : Int) = tileCount.val) (htags : representableTags map)
    (hbridge : ∀ board center state, (board.length : Int) = tileCount.val → representableTags board → Valid state →
      0 ≤ center.val → center.val < tileCount.val → visit board center width state = modeledVisitCenter board center width state) :
    settlement_resources.visit_all visit map settlements tileCount width rng ⦃ output =>
      output.1.length = map.length ∧ Valid output.2 ∧ ResourceVisit.tagsFrom map output.1 allowedTag ∧
        unchangedFields map output.1 ∧ ∃ centers : List I32,
          centers.map IScalar.val = SettlementCenters.positiveCenters settlements ∧
            orderedVisits visit width centers (map, rng) = ok output ⦄ := by
  let carried (state : State) : Prop := state.1.length = map.length ∧ Valid state.2 ∧
    ResourceVisit.tagsFrom map state.1 allowedTag ∧ unchangedFields map state.1
  apply WP.spec_mono (visit_all_ordered visit map settlements tileCount width rng carried hw htiles hsettlements
    ⟨rfl, valid, ResourceVisit.tagsFrom_refl map allowedTag, unchangedFields_refl map⟩ ?_)
  · rintro output ⟨⟨hlen, hvalid, hwrites, hunchanged⟩, order⟩
    exact ⟨hlen, hvalid, hwrites, hunchanged, order⟩
  · rintro ⟨board, state⟩ center ⟨hlen, hvalid, hwrites, hunchanged⟩ _ hlo hhi
    have hcurMap : (board.length : Int) = tileCount.val := by rw [hlen, hmap]
    have hcurTags := tagsFrom_representable htags hwrites
    have step := modeled_center_carry board center width state hw ⟨hlo, htiles ▸ hhi⟩
      (hcurMap.trans htiles) hcurTags hvalid
    rw [hbridge board center state hcurMap hcurTags hvalid hlo hhi]
    generalize h : modeledVisitCenter board center width state = outcome at step ⊢
    cases outcome using Result.cases with
    | ret after =>
      have ⟨hnewLen, hnewValid, hnewTags, hnewFields⟩ := (WP.spec_ok _).mp step
      exact ⟨after, rfl, hnewLen.trans hlen, hnewValid, ResourceVisit.tagsFrom_trans hwrites hnewTags,
        unchangedFields_trans hunchanged hnewFields⟩
    | vis effect k => simp at step
    | div => simp at step

#print axioms visit_all_ordered
#print axioms visit_all_no_centers
#print axioms prepare_center_exact
#print axioms modeled_center_carry
#print axioms orderedVisits_earlyResource
#print axioms visit_all_modeled_carry

end SettlementResourceLoop
