import ResourcePreparationProof
import ResourceChoiceProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.dotnet_rng polyfish.mapgen PolyfishRandom

namespace PreparedField

def draw {Match : Type} (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (map : Slice GenTile) (center width : I32) (matcher : Match)
    (tribe : types.TribeType) (inner : Bool) (farm : types.ResourceType) (farmTag : String)
    (countFruit countFarm : Bool) (rng : DotNetRandom) : Result ResourceChoice.Outcome := do
  let sites ← functions.get_square_indices center 1#i32 width
  let count ← resource_preparation.count_matching matchInst map sites.slice matcher
  ResourceChoice.drawField tribe inner farm farmTag (UInt64.ofNat count.val) countFruit countFarm rng

theorem draw_carry {Match : Type} (matchInst : core.ops.function.Fn Match (Option String) Bool)
    (map : Slice GenTile) (center width : I32) (matcher : Match) (predicate : Option String → Bool)
    (tribe : types.TribeType) (inner : Bool) (farm : types.ResourceType) (farmTag : String)
    (countFruit countFarm : Bool) (rng : DotNetRandom)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hc : 0 ≤ center.val ∧ center.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val)
    (hmatch : ∀ tag, matchInst.call matcher tag = ok (predicate tag)) (valid : Valid rng)
    (htag : farmTag = "crop" ∨ farmTag = "spores") :
    draw matchInst map center width matcher tribe inner farm farmTag countFruit countFarm rng ⦃ result =>
      result.1.2.toNat ≤ 9 ∧ Valid result.2 ∧ ResourceChoice.resourceTag result.1.1 ⦄ := by
  unfold draw
  rw [← Aeneas.Std.bind_assoc]
  apply WP.spec_bind (ResourcePreparation.radius_one_count matchInst map center width matcher predicate hw hc hmap hmatch)
  intro count hcount
  apply WP.spec_mono (ResourceChoice.field_carry tribe inner farm farmTag (UInt64.ofNat count.val)
    countFruit countFarm rng valid htag)
  intro result ⟨hb, hv, hs⟩
  have hval : (UInt64.ofNat count.val).toNat = count.val := by
    simp
    omega
  rw [hval] at hb
  exact ⟨hb.trans (by omega), hv, hs⟩

#print axioms draw_carry

end PreparedField
