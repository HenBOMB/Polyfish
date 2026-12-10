import GeometryUniversal
import OuterVillageRng
import StartingResourceSquareProof

open Aeneas Aeneas.Std Result
open polyfish.dotnet_rng polyfish.mapgen PolyfishGeometry PolyfishRandom

namespace StartingResources

private def productionDraw : core.ops.function.FnMut DotNetRandom Usize Usize where
  FnOnceInst := {call_once := fun rng len => Prod.fst <$> OuterVillage.nextIndex rng len}
  call_mut := OuterVillage.nextIndex

theorem radius_one_seeded {Tag : Type} (makeTag : core.ops.function.Fn Tag Unit String)
    (map : Slice GenTile) (capital width needed : I32) (terrain : polyfish.types.TerrainType)
    (rng : DotNetRandom) (tagState : Tag) (hvalid : Valid rng)
    (htag : makeTag.call tagState () ⦃ _ => True ⦄)
    (hw : 0 < width.val ∧ width.val ≤ 30)
    (hcapital : 0 ≤ capital.val ∧ capital.val < width.val * width.val)
    (hmap : (map.length : Int) = width.val * width.val) :
    (do
      let square ← polyfish.functions.get_square_indices capital 1#i32 width
      starting_resources.place_drylands_from_square productionDraw makeTag map square.slice
        capital needed terrain rng tagState) ⦃ result =>
      result.1.length = map.length ∧
      (∀ pos, (((pos : Nat) : Int) ∉ squareSites capital.val 1 width.val ∨ pos = capital.val.toNat ∨
          ∃ tile, map.val[pos]? = some tile ∧ tile.above.isSome) →
        result.1.val[pos]? = map.val[pos]?) ∧ Valid result.2 ⦄ := by
  apply WP.spec_bind (square_indices_correct capital 1#i32 width hw (by decide) hcapital)
  intro square hsites
  change square.val.map IScalar.val = squareSites capital.val 1 width.val at hsites
  have hindices : ∀ index ∈ square.val, 0 ≤ index.val ∧ index.val.toNat < map.length := by
    intro index hmem
    have hs : index.val ∈ squareSites capital.val 1 width.val := hsites ▸ List.mem_map_of_mem hmem
    have hb := squareSites_index_in_bounds capital.val 1 width.val index.val hw.1 (by decide) hs
    omega
  have hsize : square.slice.length ≤ 900 := by
    have hwidth : width.val * width.val ≤ (30 : Int) * 30 := mul_le_mul hw.2 hw.2 (by omega) (by decide)
    have hsorted := squareSites_sorted capital.val 1 width.val hw.1
    have hdistinct : (squareSites capital.val 1 width.val).Nodup := hsorted.imp (fun h => ne_of_lt h)
    have hsubset : squareSites capital.val 1 width.val ⊆ (List.range 900).map Int.ofNat := by
      intro index hmem
      have hb := squareSites_index_in_bounds capital.val 1 width.val index hw.1 (by decide) hmem
      exact List.mem_map.mpr ⟨index.toNat, List.mem_range.mpr (by omega), Int.toNat_of_nonneg hb.1⟩
    have hlength := congrArg List.length hsites
    simp only [List.length_map] at hlength
    change square.val.length ≤ 900
    rw [hlength]
    simpa only [List.length_map, List.length_range] using hdistinct.length_le_of_subset hsubset
  apply WP.spec_mono (square_preserves_tagged_and_capital productionDraw makeTag map square.slice
    capital needed terrain rng tagState Valid hsize hvalid OuterVillage.nextIndex_valid htag hindices hcapital.1)
  rintro ⟨updated, next⟩ ⟨hframe, hcenter, hnext⟩
  refine ⟨hframe.1, ?_, hnext⟩
  intro pos hprotected
  obtain houtside | hcenterPos | htagged := hprotected
  · apply hframe.2
    left
    intro hmem
    obtain ⟨index, hindex, hpos⟩ := List.mem_map.mp hmem
    have hs : index.val ∈ squareSites capital.val 1 width.val := hsites ▸ List.mem_map_of_mem hindex
    change index.val.toNat = pos at hpos
    have hindexNonneg := (hindices index hindex).1
    have hint : (pos : Int) = index.val := hpos ▸ Int.toNat_of_nonneg hindexNonneg
    exact houtside (hint ▸ hs)
  · exact hcenterPos ▸ hcenter
  · exact hframe.2 _ (Or.inr htagged)

#print axioms radius_one_seeded

end StartingResources
