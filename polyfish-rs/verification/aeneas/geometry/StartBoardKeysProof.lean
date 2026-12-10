import StartBoardProof

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.types
open CapitalWritesProof

namespace StartBoardKeys

def storedKeys (tiles : List GenTile) : List Int :=
  tiles.map (fun tile => tile.idx.val)

theorem stamp_keeps_keys (assignments : List (I32 × TribeType)) (tiles : List GenTile) :
    storedKeys (writeTiles assignments tiles) = storedKeys tiles := by
  induction assignments generalizing tiles with
  | nil => rfl
  | cons assignment rest ih =>
    change storedKeys (writeTiles rest
      (tiles.modify assignment.1.val.toNat (capitalTile assignment.2))) = storedKeys tiles
    rw [ih]
    apply List.ext_getElem?
    intro pos
    unfold storedKeys
    simp only [List.getElem?_map]
    by_cases h : pos = assignment.1.val.toNat
    · subst pos
      rw [List.getElem?_modify_eq]
      cases tiles[assignment.1.val.toNat]? <;> rfl
    · rw [List.getElem?_modify_ne _ _ (Ne.symm h)]

theorem initialized_keys {S : Type} (draw : QuadrantSelectProof.DrawInst S) (valid : S → Prop)
    (size : MapSize) (tribes : Slice TribeType) (initial : S) (r : start_board.InitialBoard × S)
    (initialized : StartBoardProof.initialized draw valid size tribes initial r) :
    storedKeys r.1.map.val = InitialBoardProof.rowMajor r.1.map.length := by
  rcases r with ⟨board, rng⟩
  obtain ⟨_, _, _, _, original, land, originalOk, mapLength, _, stamp, _, _⟩ := initialized
  have originalProof := InitialBoardProof.initial_board_exact size
  rw [originalOk, WP.spec_ok] at originalProof
  obtain ⟨_, _, _, _, originalLength, keys, _, _⟩ := originalProof
  change storedKeys board.map.val = InitialBoardProof.rowMajor board.map.length
  rw [stamp, stamp_keeps_keys, mapLength, originalLength]
  exact keys.1

theorem initialized_from_seed_keys {T : Type} (tag : StartBoardProof.TagInst T)
    (size : MapSize) (tribes : Slice TribeType) (seed : I64) (tagState : T)
    (htribes : tribes.length = 2) (htag : tag.call tagState () = ok "capital") :
    StartBoardProof.initializeFromSeed tag size tribes seed tagState
      ⦃ r => storedKeys r.1.map.val = InitialBoardProof.rowMajor r.1.map.length ⦄ := by
  apply WP.spec_mono (StartBoardProof.initializeFromSeed_exact tag size tribes seed tagState htribes htag)
  rintro r ⟨_, rng, _, _, _, initialized⟩
  exact initialized_keys _ _ _ _ rng r initialized

#print axioms initialized_from_seed_keys

end StartBoardKeys
