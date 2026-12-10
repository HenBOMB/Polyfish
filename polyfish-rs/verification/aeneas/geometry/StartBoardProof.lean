import InitialBoardProof
import CapitalWritesProof
import QuadrantSelectProof
import QuadrantSelectRng

open Aeneas Aeneas.Std Result
open polyfish polyfish.mapgen polyfish.types
open CapitalBinding CapitalAxisBinding QuadrantSelectProof QuadrantSelectRng
open CapitalWritesProof

namespace StartBoardProof

abbrev TagInst (T : Type) := core.ops.function.Fn T Unit String

theorem rng_seed_exact (seed : I64) :
    start_board.rng_seed seed ⦃ r => r.val = seed.val.bmod 4294967296 ⦄ := by
  unfold start_board.rng_seed
  rw [WP.spec_ok, IScalar.cast_val_eq]
  rfl

def kindOf : MapSize → Fin 6
  | .Tiny => 0 | .Small => 1 | .Normal => 2 | .Large => 3 | .Huge => 4 | .Massive => 5

private theorem sizeEq (size : MapSize) : InitialBoardProof.width size = i32 (CapitalContract.width (kindOf size)) := by
  cases size <;> decide

private theorem asSuccess {α : Type} {result : Result α} {P : α → Prop} (proof : result ⦃ P ⦄) :
    ∃ r, result = ok r ∧ P r := by
  cases result using Result.cases with
  | ret r => exact ⟨r, rfl, (WP.spec_ok r).mp proof⟩
  | vis effect k => simp at proof
  | div => simp at proof

def initialized {S : Type} (draw : DrawInst S) (valid : S → Prop) (mapSize : MapSize)
    (tribes : Slice TribeType) (initial : S) (result : start_board.InitialBoard × S) : Prop :=
  let (board, after) := result
  board.size = InitialBoardProof.width mapSize ∧
    board.tile_count.val = board.size.val * board.size.val ∧
    quadrant_capitals.select draw board.size tribes.len initial = ok (board.capital_cells, after) ∧
    selectorResult (kindOf mapSize) valid (board.capital_cells, after) ∧
    ∃ originalMap originalLand,
      board_init.initial_board mapSize = ok (board.size, board.tile_count, originalMap, originalLand) ∧
      board.map.length = originalMap.length ∧ board.is_land.length = originalLand.length ∧
      board.map.val = writeTiles (board.capital_cells.val.zip tribes.val) originalMap.val ∧
      board.is_land.val = writeFlag board.capital_cells.val originalLand.val true ∧
      board.village_map.val = writeFlag board.capital_cells.val (List.replicate board.tile_count.val.toNat 0#i32) 2#i32

theorem initialize_drylands_duel {S T : Type} (draw : DrawInst S) (tag : TagInst T)
    (valid : S → Prop) (hdraw : drawContract draw valid) (mapSize : MapSize)
    (tribes : Slice TribeType) (initial : S) (tagState : T) (htribes : tribes.length = 2)
    (hvalid : valid initial) (htag : tag.call tagState () = ok "capital") :
    start_board.initialize draw tag mapSize .Drylands tribes initial tagState ⦃ initialized draw valid mapSize tribes initial ⦄ := by
  unfold start_board.initialize
  obtain ⟨⟨size, count, map, land⟩, hinit, ⟨hsize, hlo, hhi, hcount, hmap, _, _, hland⟩⟩ :=
    asSuccess (InitialBoardProof.initial_board_exact mapSize)
  rw [hinit]
  simp only [bind_ok, ite_true, Std.bind_assoc]
  have sizeModel : size = i32 (CapitalContract.width (kindOf mapSize)) := hsize.trans (sizeEq mapSize)
  have nPlayers : tribes.len = 2#usize := by
    apply UScalar.eq_of_val_eq
    exact htribes
  have hselProof : quadrant_capitals.select draw size tribes.len initial ⦃ selectorResult (kindOf mapSize) valid ⦄ := by
    rw [sizeModel, nPlayers]
    exact select_two draw valid hdraw (kindOf mapSize) initial hvalid
  obtain ⟨⟨capitals, after⟩, hs, hSelected⟩ := asSuccess hselProof
  change (do
    let selected ← quadrant_capitals.select draw size tribes.len initial
    let (rng, tiles, landFlags, cells) ← (do
      let (cells, rng) := selected
      let (mapSlice, writeMap) ← lift map.deref_mut
      let (landSlice, writeLand) ← lift land.deref_mut
      let (tiles, flags) ← capital_writes.stamp_capitals tag cells.deref tribes mapSlice landSlice tagState
      ok (rng, writeMap tiles, writeLand flags, cells))
    let settlements ← board_init.empty_settlements count
    let (settlementSlice, writeSettlements) ← lift settlements.deref_mut
    let marked ← capital_writes.mark_capitals cells.deref settlementSlice
    ok (start_board.InitialBoard.mk size count tiles landFlags cells (writeSettlements marked), rng)) ⦃
      initialized draw valid mapSize tribes initial ⦄
  simp only [hs, bind_ok]
  have htiles : 0 ≤ count.val ∧ count.val ≤ 900 := by
    rw [hcount]
    constructor
    · exact mul_nonneg (by omega) (by omega)
    · nlinarith [mul_nonneg (by omega : 0 ≤ 30 - size.val) (by omega : 0 ≤ size.val)]
  have cpos : ∀ index ∈ capitals.val, 0 ≤ index.val ∧ index.val.toNat < count.val.toNat := by
    obtain ⟨_, first, second, q1, q2, hcaps, _, c1, c2⟩ := hSelected
    intro index hIndex
    rw [hcaps, List.mem_cons, List.mem_singleton] at hIndex
    obtain rfl | rfl := hIndex
    · have h := c1.1
      unfold QuadrantScoreProof.indexInBoard at h
      rw [← sizeModel, ← hcount] at h
      omega
    · have h := c2.1
      unfold QuadrantScoreProof.indexInBoard at h
      rw [← sizeModel, ← hcount] at h
      omega
  have hcapCount : capitals.val.length = 2 := by
    obtain ⟨_, first, second, q1, q2, hcaps, _, _, _⟩ := hSelected
    simp [hcaps]
  have hcapSlice : capitals.deref.val = capitals.val := Slice.from_val _ _
  have hmapSlice : map.deref_mut.1.val = map.val := rfl
  have hlandSlice : land.deref_mut.1.val = land.val := rfl
  have stampInput : ∀ index ∈ capitals.deref.val,
      0 ≤ index.val ∧ index.val.toNat < map.deref_mut.1.length ∧ index.val.toNat < land.deref_mut.1.length := by
    intro index hi
    rw [hcapSlice] at hi
    have h := cpos index hi
    change 0 ≤ index.val ∧ index.val.toNat < map.length ∧ index.val.toNat < land.length
    rw [hmap, hland]
    exact ⟨h.1, h.2, h.2⟩
  have stampTribes : capitals.deref.length ≤ tribes.length := by
    change capitals.deref.val.length ≤ tribes.length
    rw [hcapSlice, hcapCount, htribes]
  change (do
    let (rng, tiles, landFlags, cells) ← (do
      let (mapSlice, writeMap) ← lift map.deref_mut
      let (landSlice, writeLand) ← lift land.deref_mut
      let (tiles, flags) ← capital_writes.stamp_capitals tag capitals.deref tribes mapSlice landSlice tagState
      ok (after, writeMap tiles, writeLand flags, capitals))
    let settlements ← board_init.empty_settlements count
    let (settlementSlice, writeSettlements) ← lift settlements.deref_mut
    let marked ← capital_writes.mark_capitals cells.deref settlementSlice
    ok (start_board.InitialBoard.mk size count tiles landFlags cells (writeSettlements marked), rng)) ⦃
      initialized draw valid mapSize tribes initial ⦄
  simp only [lift, bind_ok]
  change (do
    let (rng, tiles, landFlags, cells) ← (do
      let (tiles, flags) ← capital_writes.stamp_capitals tag capitals.deref tribes
        map.deref_mut.1 land.deref_mut.1 tagState
      ok (after, map.deref_mut.2 tiles, land.deref_mut.2 flags, capitals))
    let settlements ← board_init.empty_settlements count
    let marked ← capital_writes.mark_capitals cells.deref settlements.deref_mut.1
    ok (start_board.InitialBoard.mk size count tiles landFlags cells (settlements.deref_mut.2 marked), rng)) ⦃
      initialized draw valid mapSize tribes initial ⦄
  simp only [Std.bind_assoc]
  apply WP.spec_bind (stamp_capitals_exact tag capitals.deref tribes map.deref_mut.1 land.deref_mut.1
    tagState stampTribes stampInput htag)
  rintro ⟨stampedMap, stampedLand⟩ ⟨mapLen, landLen, mapWrite, landWrite⟩
  change (do
    let (rng, tiles, landFlags, cells) ←
      ok (after, map.deref_mut.2 stampedMap, land.deref_mut.2 stampedLand, capitals)
    let settlements ← board_init.empty_settlements count
    let marked ← capital_writes.mark_capitals cells.deref settlements.deref_mut.1
    ok (start_board.InitialBoard.mk size count tiles landFlags cells (settlements.deref_mut.2 marked), rng)) ⦃
      initialized draw valid mapSize tribes initial ⦄
  simp only [bind_ok]
  change (do
    let settlements ← board_init.empty_settlements count
    let marked ← capital_writes.mark_capitals capitals.deref settlements.deref_mut.1
    ok (start_board.InitialBoard.mk size count (map.deref_mut.2 stampedMap) (land.deref_mut.2 stampedLand)
      capitals (settlements.deref_mut.2 marked), after)) ⦃ initialized draw valid mapSize tribes initial ⦄
  apply WP.spec_bind (InitialBoardProof.empty_settlements_exact count htiles)
  intro settlements ⟨hEmpty, hLen⟩
  have markInput : ∀ index ∈ capitals.deref.val, 0 ≤ index.val ∧ index.val.toNat < settlements.deref_mut.1.length := by
    intro index hi
    rw [hcapSlice] at hi
    change 0 ≤ index.val ∧ index.val.toNat < settlements.length
    rw [hLen]
    exact cpos index hi
  apply WP.spec_bind (mark_capitals_exact capitals.deref settlements.deref_mut.1 markInput)
  intro marked ⟨_, marks⟩
  simp only [WP.spec_ok]
  refine ⟨hsize, hcount, hs, hSelected, map, land, hinit, mapLen, landLen, ?_, ?_, ?_⟩
  · change stampedMap.val = _
    rw [mapWrite, hcapSlice, hmapSlice]
  · change stampedLand.val = _
    rw [landWrite, hcapSlice, hlandSlice]
  · change marked.val = _
    change marked.val = writeFlag capitals.deref.val settlements.val 2#i32 at marks
    rw [marks, hcapSlice, hEmpty]

#print axioms rng_seed_exact
#print axioms initialize_drylands_duel

def initializeFromSeed {T : Type} (tag : TagInst T) (size : MapSize) (tribes : Slice TribeType)
    (seed : I64) (tagState : T) : Result (start_board.InitialBoard × polyfish.dotnet_rng.DotNetRandom) := do
  let seed32 ← start_board.rng_seed seed
  let rng ← polyfish.dotnet_rng.DotNetRandom.new seed32
  start_board.initialize rangeDraw tag size .Drylands tribes rng tagState

theorem initializeFromSeed_exact {T : Type} (tag : TagInst T) (size : MapSize) (tribes : Slice TribeType)
    (seed : I64) (tagState : T) (htribes : tribes.length = 2) (htag : tag.call tagState () = ok "capital") :
    initializeFromSeed tag size tribes seed tagState ⦃ r =>
      ∃ seed32 rng, start_board.rng_seed seed = ok seed32 ∧
          seed32.val = seed.val.bmod 4294967296 ∧ polyfish.dotnet_rng.DotNetRandom.new seed32 = ok rng ∧
          initialized rangeDraw PolyfishRandom.Valid size tribes rng r ⦄ := by
  have contract : drawContract rangeDraw PolyfishRandom.Valid := by
    intro state lo hi valid ordered
    exact PolyfishBinary64.nextRange_positive state valid lo hi ordered
  obtain ⟨seed32, hseed, hresidue⟩ := asSuccess (rng_seed_exact seed)
  obtain ⟨rng, hnew, hvalid⟩ := asSuccess (PolyfishRandom.new_valid seed32)
  unfold initializeFromSeed
  simp only [hseed, hnew, bind_ok]
  apply WP.spec_mono (initialize_drylands_duel rangeDraw tag PolyfishRandom.Valid contract size tribes rng
    tagState htribes hvalid htag)
  intro r hr
  exact ⟨seed32, rng, rfl, hresidue, hnew, hr⟩

#print axioms initializeFromSeed_exact

end StartBoardProof
