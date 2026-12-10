import ResourceProbabilityProof
import ResourceSampleProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.dotnet_rng PolyfishRandom
open ResourceProbability (capped)

namespace ResourceChoice

abbrev Outcome := (Option String × UInt64) × DotNetRandom

def resourceTag (tag : Option String) : Prop :=
  ∀ value, tag = some value → value ∈ ["fruit", "crop", "spores", "game", "metal", "fish"]

theorem resource_tags_exclude_settlements {tag : Option String} (h : resourceTag tag) :
    tag ≠ some "village" ∧ tag ≠ some "capital" := by
  constructor
  · intro equality
    exact (by decide : "village" ∉ ["fruit", "crop", "spores", "game", "metal", "fish"]) (h "village" equality)
  · intro equality
    exact (by decide : "capital" ∉ ["fruit", "crop", "spores", "game", "metal", "fish"]) (h "capital" equality)

def drawOutcome (rng : DotNetRandom) (roll : Float32.Model → Option String × UInt64) : Result Outcome := do
  let (sample, next) ← PolyfishNextFloat.nextFloatModel rng
  ok (roll sample, next)

def drawField (tribe : types.TribeType) (inner : Bool) (farm : types.ResourceType) (farmTag : String)
    (count : UInt64) (countFruit countFarm : Bool) (rng : DotNetRandom) : Result Outcome := do
  let fruit ← ResourceProbability.chance .Fruit tribe inner
  let farmProbability ← ResourceProbability.chance farm tribe inner
  drawOutcome rng fun sample => CapturedResourceRolls.field sample (capped fruit count countFruit)
    (capped farmProbability count countFarm) farmTag count countFruit countFarm

def drawSingle (probability : Float32.Model) (tag : String) (count : UInt64) (countTag : Bool)
    (rng : DotNetRandom) : Result Outcome :=
  drawOutcome rng fun sample => CapturedResourceRolls.single sample (capped probability count countTag) tag count countTag

private theorem capped_zero (chance : Float32.Model) (count : UInt64) (countTag : Bool)
    (hcount : 3 ≤ count.toNat) (hflag : countTag = true) :
    capped chance count countTag = ResourceRoll.positiveZero := by
  simp [capped, hcount, hflag, ResourceRoll.positiveZero]

private theorem capped_member (chance : Float32.Model) (count : UInt64) (countTag : Bool)
    (hchance : chance ∈ ResourceRoll.fruitThresholds) :
    capped chance count countTag ∈ ResourceRoll.fruitThresholds := by
  unfold capped
  split
  · exact List.mem_cons_self ..
  · exact hchance

-- The typed lookup translates from Rust. This lemma establishes its termination separately
-- from the assumptions connecting the generator's resource selection to the lookup inputs.
private theorem chance_total (resource : types.ResourceType) (tribe : types.TribeType) (inner : Bool) :
    ResourceProbability.chance resource tribe inner ⦃ _ => True ⦄ := by
  cases resource <;> cases tribe <;> cases inner <;>
    simp [ResourceProbability.chance, mapgen.resource_probability.factor_bits, WP.spec_ok]

private theorem chance_returns (resource : types.ResourceType) (tribe : types.TribeType) (inner : Bool) :
    ∃ probability, ResourceProbability.chance resource tribe inner = ok probability := by
  have total := chance_total resource tribe inner
  generalize h : ResourceProbability.chance resource tribe inner = result at total ⊢
  cases result using Result.cases with
  | ret probability => exact ⟨probability, rfl⟩
  | vis effect k => simp at total
  | div => simp at total

private theorem field_resource_tag (sample fruit farm : Float32.Model) (tag : String) (count : UInt64)
    (countFruit countFarm : Bool) (htag : tag = "crop" ∨ tag = "spores") :
    resourceTag (CapturedResourceRolls.field sample fruit farm tag count countFruit countFarm).1 := by
  unfold CapturedResourceRolls.field
  rcases htag with rfl | rfl <;> split <;> simp [resourceTag, CapturedResourceRolls.selected] <;> split <;> simp

private theorem single_resource_tag (sample threshold : Float32.Model) (tag : String) (count : UInt64)
    (countTag : Bool) (htag : tag = "game" ∨ tag = "metal" ∨ tag = "fish") :
    resourceTag (CapturedResourceRolls.single sample threshold tag count countTag).1 := by
  unfold CapturedResourceRolls.single
  rcases htag with rfl | rfl | rfl <;> split <;> simp [resourceTag, CapturedResourceRolls.selected]

theorem field_carry (tribe : types.TribeType) (inner : Bool) (farm : types.ResourceType) (farmTag : String)
    (count : UInt64) (countFruit countFarm : Bool) (rng : DotNetRandom) (valid : Valid rng)
    (htag : farmTag = "crop" ∨ farmTag = "spores") :
    drawField tribe inner farm farmTag count countFruit countFarm rng ⦃ result =>
      result.1.2.toNat ≤ max 3 count.toNat ∧ Valid result.2 ∧ resourceTag result.1.1 ⦄ := by
  unfold drawField
  apply WP.spec_bind (ResourceProbability.fruit_threshold tribe inner)
  intro fruit hfruit
  apply WP.spec_bind (chance_total farm tribe inner)
  intro farmProbability _
  unfold drawOutcome
  apply WP.spec_bind (ResourceSample.next_float_nonnegative_finite rng valid)
  rintro ⟨sample, next⟩ ⟨hsample, hvalid⟩
  apply (WP.spec_ok _).mpr
  exact ⟨ResourceRoll.field_primary_cap sample (capped fruit count countFruit)
    (capped farmProbability count countFarm) farmTag count countFruit countFarm hsample
    (capped_member fruit count countFruit hfruit) (capped_zero fruit count countFruit)
    (capped_zero farmProbability count countFarm), hvalid, field_resource_tag sample (capped fruit count countFruit)
      (capped farmProbability count countFarm) farmTag count countFruit countFarm htag⟩

theorem single_carry (probability : Float32.Model) (tag : String) (count : UInt64) (countTag : Bool)
    (rng : DotNetRandom) (valid : Valid rng) (htag : tag = "game" ∨ tag = "metal" ∨ tag = "fish") :
    drawSingle probability tag count countTag rng ⦃ result =>
      result.1.2.toNat ≤ max 3 count.toNat ∧ Valid result.2 ∧ resourceTag result.1.1 ⦄ := by
  unfold drawSingle drawOutcome
  apply WP.spec_bind (ResourceSample.next_float_nonnegative_finite rng valid)
  rintro ⟨sample, next⟩ ⟨hsample, hvalid⟩
  apply (WP.spec_ok _).mpr
  exact ⟨ResourceRoll.single_primary_cap sample (capped probability count countTag) tag count countTag
    hsample (capped_zero probability count countTag), hvalid,
    single_resource_tag sample (capped probability count countTag) tag count countTag htag⟩

theorem draw_outcome_state (rng : DotNetRandom) (roll : Float32.Model → Option String × UInt64) :
    (do let (_, state) ← drawOutcome rng roll; ok state) =
      (do let (_, state) ← rng.internal_sample; ok state) := by
  rw [← PolyfishNextFloat.exact_state_projection rng]
  unfold drawOutcome
  simp only [bind_tc_eq, Aeneas.Std.bind_assoc]
  apply congrArg (Aeneas.Std.bind (PolyfishNextFloat.nextFloatModel rng))
  funext ⟨sample, next⟩
  change (do let pair ← ok (roll sample, next); ok pair.2) = ok next
  rw [bind_ok]

theorem field_state (tribe : types.TribeType) (inner : Bool) (farm : types.ResourceType) (farmTag : String)
    (count : UInt64) (countFruit countFarm : Bool) (rng : DotNetRandom) :
    (do let (_, state) ← drawField tribe inner farm farmTag count countFruit countFarm rng; ok state) =
      (do let (_, state) ← rng.internal_sample; ok state) := by
  obtain ⟨fruit, hfruit⟩ := chance_returns .Fruit tribe inner
  obtain ⟨farmProbability, hfarm⟩ := chance_returns farm tribe inner
  unfold drawField
  rw [hfruit, bind_ok, hfarm, bind_ok]
  exact draw_outcome_state rng _

#print axioms field_carry
#print axioms single_carry
#print axioms draw_outcome_state
#print axioms field_state
#print axioms resource_tags_exclude_settlements

end ResourceChoice
