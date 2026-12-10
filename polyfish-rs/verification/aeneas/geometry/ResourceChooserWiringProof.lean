import CapturedChooserWiring

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.mapgen.resource_chooser PolyfishGeometry
open polyfish.dotnet_rng PolyfishRandom
open ResourceWiring

set_option backward.do.legacy true

namespace ResourceChooserWiring

def farmKind : types.TribeType → types.ResourceType
  | .Cymanti => .Spores
  | _ => .Crop

def countWhen (primary key : Str) (inner : Bool) : Bool :=
  inner && decide (primary = key)

def expectedPlan (tribe : types.TribeType) (primary : Str) (inner : Bool) : types.TerrainType → RollPlan
  | .Field => .Field (farmKind tribe) (countWhen primary (toStr "fruit") inner)
      (countWhen primary (if tribe matches .Cymanti then toStr "spores" else toStr "crop") inner)
  | .Forest => .Game (countWhen primary (toStr "game") inner)
  | .Mountain => .Metal
  | .Water => .Fish (countWhen primary (toStr "fish") inner)
  | _ => .Skip

private theorem counted_exact (primary tag : Str) (inner : Bool) :
    counted primary tag inner = ok (countWhen primary tag inner) := by
  by_cases h : primary = tag <;>
    simp [counted, countWhen, h, polyfish.Str.Insts.CoreCmpPartialEqStr.eq, bind_ok]

theorem plan_exact (tribe : types.TribeType) (primary : Str) (inner : Bool) (terrain : types.TerrainType) :
    plan tribe primary inner terrain = ok (expectedPlan tribe primary inner terrain) := by
  cases terrain <;> cases tribe <;>
    simp [plan, expectedPlan, farmKind, farm_key, counted_exact, bind_ok]

def matchesBytes (primary : Str) (tag : Option String) : Bool :=
  tag.any fun value => decide (stringBytes value = primary.val)

private theorem asStr_exact (value : String) (hlen : (stringBytes value).length ≤ Usize.max) :
    asStr value = @ok Str (Slice.from (stringBytes value) hlen) := by
  simp [asStr, hlen]

theorem matches_primary_exact (tag : Option String) (primary : Str)
    (hbytes : ∀ value, tag = some value → (stringBytes value).length ≤ Usize.max) :
    matches_primary tag primary = ok (matchesBytes primary tag) := by
  cases tag with
  | none => rfl
  | some value =>
    change Aeneas.Std.bind (asStr value) (fun s => ok (decide (s = primary))) =
      ok (decide (stringBytes value = primary.val))
    rw [asStr_exact value (hbytes value rfl)]
    erw [bind_ok]
    apply congrArg ok
    rw [decide_eq_decide]
    change (Slice.from (stringBytes value) _ : Slice U8) = (primary : Slice U8) ↔ _
    erw [Slice.eq_iff, Slice.from_val]

def preparedCount (map : Slice GenTile) (center width : I32) (primary : Str) : Nat :=
  if primary.val.isEmpty then 0 else
    ((squareSites center.val 1 width.val).filter fun index =>
      map.val[index.toNat]?.any fun tile => matchesBytes primary tile.above).length

theorem prepare_exact (map : Slice GenTile) (center width : I32) (primary : Str)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hc : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hstrings : ∀ tile ∈ map.val, ∀ value, tile.above = some value → (stringBytes value).length ≤ Usize.max) :
    prepare map center width primary ⦃ count => count.val = preparedCount map center width primary ∧ count.val ≤ 9 ⦄ := by
  unfold prepare polyfish.core.str.Str.is_empty preparedCount
  simp only [bind_ok]
  by_cases hempty : primary.val.isEmpty
  · simp [hempty, WP.spec_ok]
  · simp only [hempty, Bool.false_eq_true, ite_false]
    apply WP.spec_bind (square_indices_correct center 1#i32 width hw (by decide) hc)
    intro sites hs
    have hr : (1#i32 : I32).val = 1 := by decide
    have hlen : sites.length ≤ 9 := by
      have hlen := congrArg List.length hs
      simp only [List.length_map] at hlen
      have hbound := length_square_le center.val (1#i32 : I32).val width.val
      rw [hr] at hbound
      exact hlen.trans_le hbound
    have hindices : ∀ index ∈ sites.slice.val, 0 ≤ index.val ∧ index.val.toNat < map.length := by
      intro index hmember
      have hsite : index.val ∈ squareSites center.val (1#i32 : I32).val width.val := by
        rw [← hs]
        exact List.mem_map_of_mem hmember
      have hbound := squareSites_index_in_bounds center.val (1#i32 : I32).val width.val index.val
        hw.1 (by decide) hsite
      exact ⟨hbound.1, by omega⟩
    have hderef : sites.deref = sites.slice := Slice.ext _ _ (Slice.from_val _ _)
    rw [hderef]
    apply WP.spec_mono (ResourcePreparation.count_exact_on_map
      prepare.closure.Insts.CoreOpsFunctionFnTupleShared3OptionStringBool map sites.slice primary
      (matchesBytes primary) hindices (fun tile member => matches_primary_exact tile.above primary
        (hstrings tile member)))
    intro count ⟨hcount, hbound⟩
    refine ⟨?_, hbound.trans hlen⟩
    rw [hcount]
    unfold ResourcePreparation.matchingPrefix
    simp only [Slice.length, List.take_length]
    rw [← hr, ← hs, List.filter_map, List.length_map]
    rfl

private theorem own_bytes (value : String) (hlen : (stringBytes value).length ≤ Usize.max)
    (hdecode : decodeBytes (stringBytes value) = some value) :
    (do let borrowed ← borrowTag (some value); own borrowed) = ok (some value) := by
  have hborrow : borrowTag (some value) = @ok (Option Str) (some (Slice.from (stringBytes value) hlen)) := by
    change Aeneas.Std.bind (asStr value) (fun bytes => ok (some bytes)) = _
    rw [asStr_exact value hlen]
    erw [bind_ok]
  change Aeneas.Std.bind (borrowTag (some value)) own = _
  rw [hborrow, bind_ok]
  change Aeneas.Std.bind (fromStr (Slice.from (stringBytes value) hlen)) (fun s => ok (some s)) = _
  have hfrom : fromStr (Slice.from (stringBytes value) hlen) = ok value := by
    simp [fromStr, Slice.from_val, hdecode]
  rw [hfrom, bind_ok]

theorem own_borrowed_resource (tag : Option String) (htags : ResourceChoice.resourceTag tag) :
    (do let borrowed ← borrowTag tag; own borrowed) = ok tag := by
  cases tag with
  | none => simp [borrowTag, own, bind_ok]
  | some value =>
    have members := htags value rfl
    simp only [List.mem_cons, List.not_mem_nil, or_false] at members
    rcases members with rfl | rfl | rfl | rfl | rfl | rfl <;>
      apply own_bytes <;> first
      | exact Nat.le_trans (by decide +kernel : _ ≤ 6) (by scalar_tac)
      | decide +kernel

private theorem fromStr_crop : fromStr (toStr "crop") = ok "crop" := by
  have h : decodeBytes (toStr "crop").val = some "crop" := by decide +kernel
  simp [fromStr, h]

private theorem fromStr_spores : fromStr (toStr "spores") = ok "spores" := by
  have h : decodeBytes (toStr "spores").val = some "spores" := by decide +kernel
  simp [fromStr, h]

private theorem fromStr_game : fromStr (toStr "game") = ok "game" := by
  have h : decodeBytes (toStr "game").val = some "game" := by decide +kernel
  simp [fromStr, h]

private theorem fromStr_metal : fromStr (toStr "metal") = ok "metal" := by
  have h : decodeBytes (toStr "metal").val = some "metal" := by decide +kernel
  simp [fromStr, h]

private theorem fromStr_fish : fromStr (toStr "fish") = ok "fish" := by
  have h : decodeBytes (toStr "fish").val = some "fish" := by decide +kernel
  simp [fromStr, h]

def farmNameOf : types.ResourceType → String
  | .Spores => "spores"
  | _ => "crop"

private theorem decoded_farm_key (farm : types.ResourceType) :
    ∃ key, farm_key farm = ok key ∧ fromStr key = ok (farmNameOf farm) := by
  cases farm <;> simp [farm_key, farmNameOf, fromStr_crop, fromStr_spores]

abbrev ChoiceOutcome := Option String × DotNetRandom × Usize

def finish (tag : Option String) (rng : DotNetRandom) (count : Usize) : Result ChoiceOutcome := do
  let bytes ← borrowTag tag
  let result ← own bytes
  ok (result, rng, count)

def finishRoll (result : ResourceChoice.Outcome) : Result ChoiceOutcome :=
  finish result.1.1 result.2 (countUsize result.1.2)

private theorem finish_wiring (rolled : Option String × UInt64) (rng : DotNetRandom)
    (writeCount : Usize → Usize) :
    (do
      let (tag, count) ← (do
        let (tag, count) := rolled
        let tag ← borrowTag tag
        ok (tag, countUsize count))
      let result ← own tag
      ok (result, rng, writeCount count)) =
    finish rolled.1 rng (writeCount (countUsize rolled.2)) := by
  rcases rolled with ⟨tag, count⟩
  unfold finish
  change Aeneas.Std.bind (Aeneas.Std.bind (borrowTag tag) (fun bytes => ok (bytes, countUsize count)))
      (fun p => Aeneas.Std.bind (own p.1) (fun result => ok (result, rng, writeCount p.2))) = _
  rw [Aeneas.Std.bind_assoc]
  apply congrArg (Aeneas.Std.bind (borrowTag tag))
  funext bytes
  rw [bind_ok]

def runPlan (rng : DotNetRandom) (count : Usize) (tribe : types.TribeType) (inner : Bool) :
    RollPlan → Result ChoiceOutcome
  | .Field farm countFruit countFarm => do
    let result ← ResourceChoice.drawField tribe inner farm (farmNameOf farm) (count64 count) countFruit countFarm rng
    finishRoll result
  | .Game countGame => do
    let chance ← ResourceProbability.chance .Game tribe inner
    let result ← ResourceChoice.drawSingle chance "game" (count64 count) countGame rng
    finishRoll result
  | .Metal => do
    let (sample, next) ← PolyfishNextFloat.nextFloatModel rng
    let chance ← ResourceProbability.chance .Metal tribe inner
    let result := CapturedResourceRolls.single sample chance "metal" (count64 count) false
    finish result.1 next count
  | .Fish countFish => do
    let chance ← ResourceProbability.chance .Fish tribe inner
    let result ← ResourceChoice.drawSingle chance "fish" (count64 count) countFish rng
    finishRoll result
  | .Skip => ok (none, rng, count)

theorem choose_wiring (rng : DotNetRandom) (count : Usize) (tribe : types.TribeType) (primary : Str)
    (inner : Bool) (terrain : types.TerrainType) :
    choose rng count tribe primary inner terrain = runPlan rng count tribe inner (expectedPlan tribe primary inner terrain) := by
  unfold choose
  rw [plan_exact, bind_ok]
  generalize route_eq : expectedPlan tribe primary inner terrain = route
  cases route with
  | Field farm countFruit countFarm =>
    obtain ⟨key, hkey, hdecode⟩ := decoded_farm_key farm
    simp [runPlan, finishRoll, finish, ResourceChoice.drawField, ResourceChoice.drawOutcome, hkey, hdecode,
      mapgen.resource_probability.chance, mapgen.resource_probability.capped, dotnet_rng.DotNetRandom.next_float,
      mapgen.resource_rolls.field, bind_ok, Aeneas.Std.bind_assoc]
    apply congrArg (Aeneas.Std.bind _)
    funext fruit
    apply congrArg (Aeneas.Std.bind _)
    funext farmProbability
    apply congrArg (Aeneas.Std.bind _)
    funext ⟨sample, next⟩
    simpa [finish, bind_ok] using finish_wiring _ next id
  | Game countGame | Fish countGame =>
    simp [runPlan, finishRoll, finish, ResourceChoice.drawSingle, ResourceChoice.drawOutcome,
      mapgen.resource_probability.chance, mapgen.resource_probability.capped, dotnet_rng.DotNetRandom.next_float,
      mapgen.resource_rolls.single, fromStr_game, fromStr_fish, bind_ok, Aeneas.Std.bind_assoc]
    apply congrArg (Aeneas.Std.bind _)
    funext threshold
    apply congrArg (Aeneas.Std.bind _)
    funext ⟨sample, next⟩
    simpa [finish, bind_ok] using finish_wiring _ next id
  | Metal =>
    simp [runPlan, finish, mapgen.resource_probability.chance, dotnet_rng.DotNetRandom.next_float,
      mapgen.resource_rolls.single, fromStr_metal, bind_ok]
    apply congrArg (Aeneas.Std.bind _)
    funext ⟨sample, next⟩
    apply congrArg (Aeneas.Std.bind _)
    funext threshold
    simpa [finish, bind_ok] using finish_wiring _ next (fun _ => count)
  | Skip => rfl

def carried (initial : Usize) (result : ChoiceOutcome) : Prop :=
  result.2.2.val ≤ max 3 initial.val ∧ Valid result.2.1 ∧ ResourceChoice.resourceTag result.1

private theorem finish_carry (tag : Option String) (rng : DotNetRandom) (count initial : Usize)
    (hcount : count.val ≤ max 3 initial.val) (hvalid : Valid rng) (htag : ResourceChoice.resourceTag tag) :
    finish tag rng count ⦃ carried initial ⦄ := by
  unfold finish
  rw [← Aeneas.Std.bind_assoc, own_borrowed_resource tag htag, bind_ok]
  exact (WP.spec_ok _).mpr ⟨hcount, hvalid, htag⟩

private theorem finishRoll_carry (result : ResourceChoice.Outcome) (initial : Usize)
    (hcount : result.1.2.toNat ≤ max 3 (count64 initial).toNat)
    (hvalid : Valid result.2) (htag : ResourceChoice.resourceTag result.1.1) :
    finishRoll result ⦃ carried initial ⦄ := by
  have hcountIn : (count64 initial).toNat ≤ initial.val := UInt64.toNat_ofNat_le
  have hcountOut : (countUsize result.1.2).val ≤ result.1.2.toNat := by
    exact Nat.mod_le _ _
  exact finish_carry _ _ _ initial (by omega) hvalid htag

theorem choose_carry (rng : DotNetRandom) (count : Usize) (tribe : types.TribeType) (primary : Str)
    (inner : Bool) (terrain : types.TerrainType) (valid : Valid rng) :
    choose rng count tribe primary inner terrain ⦃ carried count ⦄ := by
  rw [choose_wiring]
  generalize expectedPlan tribe primary inner terrain = route
  cases route with
  | Field farm countFruit countFarm =>
    have htag : farmNameOf farm = "crop" ∨ farmNameOf farm = "spores" := by cases farm <;> simp [farmNameOf]
    unfold runPlan
    apply WP.spec_bind (ResourceChoice.field_carry tribe inner farm (farmNameOf farm)
      (count64 count) countFruit countFarm rng valid htag)
    rintro result ⟨hcount, hvalid, htag⟩
    exact finishRoll_carry result count hcount hvalid htag
  | Game countGame | Fish countGame =>
    unfold runPlan
    apply WP.spec_bind (ResourceProbability.probability_nonnegative_finite _ tribe inner)
    intro chance _
    apply WP.spec_bind (ResourceChoice.single_carry chance _ (count64 count) countGame rng valid (by simp))
    rintro result ⟨hcount, hvalid, htag⟩
    exact finishRoll_carry result count hcount hvalid htag
  | Metal =>
    unfold runPlan
    apply WP.spec_bind (ResourceSample.next_float_nonnegative_finite rng valid)
    rintro ⟨sample, next⟩ ⟨_, hvalid⟩
    apply WP.spec_bind (ResourceProbability.probability_nonnegative_finite .Metal tribe inner)
    intro chance _
    apply finish_carry _ next count count (Nat.le_max_right ..) hvalid
    unfold CapturedResourceRolls.single
    split <;> simp [ResourceChoice.resourceTag, CapturedResourceRolls.selected]
  | Skip =>
    exact (WP.spec_ok _).mpr ⟨Nat.le_max_right .., valid, by simp [ResourceChoice.resourceTag]⟩

theorem choose_skips (rng : DotNetRandom) (count : Usize) (tribe : types.TribeType) (primary : Str)
    (inner : Bool) (terrain : types.TerrainType) (skip : expectedPlan tribe primary inner terrain = .Skip) :
    choose rng count tribe primary inner terrain = ok (none, rng, count) := by
  rw [choose_wiring, skip]
  rfl

theorem prepare_then_choose (map : Slice GenTile) (center width : I32) (tribe : types.TribeType) (primary : Str)
    (inner : Bool) (terrain : types.TerrainType) (rng : DotNetRandom) (valid : Valid rng)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hc : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hstrings : ∀ tile ∈ map.val, ∀ value, tile.above = some value → (stringBytes value).length ≤ Usize.max) :
    (do
      let count ← prepare map center width primary
      choose rng count tribe primary inner terrain) ⦃ result =>
        result.2.2.val ≤ 9 ∧ Valid result.2.1 ∧ ResourceChoice.resourceTag result.1 ⦄ := by
  apply WP.spec_bind (prepare_exact map center width primary hw hc hmap hstrings)
  rintro count ⟨_, hcount⟩
  apply WP.spec_mono (choose_carry rng count tribe primary inner terrain valid)
  rintro result ⟨bound, hvalid, htag⟩
  exact ⟨bound.trans (by omega), hvalid, htag⟩

#print axioms plan_exact
#print axioms matches_primary_exact
#print axioms prepare_exact
#print axioms own_borrowed_resource
#print axioms choose_wiring
#print axioms choose_carry
#print axioms choose_skips
#print axioms prepare_then_choose

end ResourceChooserWiring
