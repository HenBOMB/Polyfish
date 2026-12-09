import VillagePruning

open Aeneas Aeneas.Std Result

namespace PrimaryResource

private theorem toStr_length (s : String) (h : s.toByteArray.size ≤ U32.max) :
    (toStr s h).length = s.toByteArray.size := by
  simp [toStr, Slice.length, ByteArray.length_toList]

theorem primary_resource_excludes_settlement_tags (tribe : polyfish.types.TribeType) :
    polyfish.mapgen.primary_resource tribe ⦃ tag =>
      tag ≠ toStr "village" ∧ tag ≠ toStr "capital" ⦄ := by
  have hlen : polyfish.mapgen.primary_resource tribe ⦃ tag => tag.length < 7 ⦄ := by
    cases tribe <;> simp only [polyfish.mapgen.primary_resource, WP.spec_ok, toStr_length] <;> decide +kernel
  apply WP.spec_mono hlen
  intro tag htag
  have hv : (toStr "village").length = 7 := by rw [toStr_length]; decide +kernel
  have hc : (toStr "capital").length = 7 := by rw [toStr_length]; decide +kernel
  exact ⟨fun h => by rw [h, hv] at htag; omega, fun h => by rw [h, hc] at htag; omega⟩

#print axioms primary_resource_excludes_settlement_tags

end PrimaryResource
