import BoardSeats
import SearchProof
import LayoutWrites

open Aeneas Aeneas.Std Result
open polyfish polyfish.states polyfish.types polyfish.mapgen polyfish.mapgen.players
open QuotaProof TerritoryProof BoardSeats LayoutWrites PolyfishGeometry

namespace BoardConstruction
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

abbrev Capitals := Slice coords.Coords

def Home (w : I32) (caps : Capitals) (i : Nat) (cap : coords.Coords) (k : I32) :=
  on_board w k ∧ k.val ∈ squareSites cap.idx.val 1 w.val ∧
    ∀ j (hj : j < caps.val.length), k.val ∈ squareSites caps.val[j].idx.val 1 w.val → i = j

def Resource (cells : List Cell) (w : I32) (caps : Capitals) (i : Nat)
    (cap : coords.Coords) (tribe : TribeType) (k : I32) :=
  Home w caps i cap k ∧ cap.idx ≠ k ∧ distance cap.idx.val k.val w.val = 1 ∧
  ∃ cell item, cells[k.val.toNat]? = some cell ∧ cell.item = some item ∧ cell.building = none ∧
    required tribe = some (cell.tile.terrain_type, item.resource_type)

def Reserved (cells : List Cell) (w : I32) (caps : Capitals) (i : Nat)
    (cap : coords.Coords) (tribe : TribeType) :=
  Home w caps i cap cap.idx ∧
  (∃ cell building, cells[cap.idx.val.toNat]? = some cell ∧ cell.tile.coords = cap ∧
    cell.tile.terrain_type = .Field ∧ cell.building = some building ∧ building.structure_type = .Village) ∧
  (required tribe ≠ none → ∃ a, Resource cells w caps i cap tribe a ∧
    (tribe ≠ .Zebasi → ∃ b, a ≠ b ∧ Resource cells w caps i cap tribe b))

def Canonical (w k : I32) (c : coords.Coords) :=
  c.idx = k ∧ c.x.val = k.val % w.val ∧ c.y.val = k.val / w.val

structure Valid (cfg : MapGenSettings) (w : I32) (cells : List Cell) (caps : Capitals) : Prop where
  width : cfg.size.get_size = ok w
  count : cfg.tribes.val.length ≤ 6
  len : caps.val.length = cfg.tribes.val.length
  area : (cells.length : Int) = w.val * w.val
  neutral : ∀ cell ∈ cells, cell.tile.capital_of = 0#i32 ∧ cell.tile._unit_owner_id = none ∧
    cell.tile.owner = 0#i32 ∧ cell.tile.ruling_city_coords = none
  positions : ∀ k cell, on_board w k → cells[k.val.toNat]? = some cell → Canonical w k cell.tile.coords
  separate : ∀ i (hi : i < caps.val.length) j (hj : j < caps.val.length) k,
    k ∈ squareSites caps.val[i].idx.val 1 w.val → k ∈ squareSites caps.val[j].idx.val 1 w.val → i = j
  starts : ∀ i (hi : i < cfg.tribes.val.length) (hc : i < caps.val.length),
    Reserved cells w caps i caps.val[i] cfg.tribes.val[i]

def InCity (b : GameState) (p : I32) (t : TribeType) (cap : coords.Coords) (city : CityState) (k : I32) :=
  Site b p t cap.idx k ∧ k.val ∈ city._territory.val.map IScalar.val ∧
    ∃ tile, board_tiles.BoardTiles.get b.tiles k = ok (some tile) ∧ tile.ruling_city_coords = some cap

def OwnsSquare (b : GameState) (pid : I32) (cap : coords.Coords) (city : CityState) :=
  city._territory.val.map IScalar.val = squareSites cap.idx.val 1 b.settings.size.val ∧
  ∀ k ∈ city._territory.val, on_board b.settings.size k ∧
    ∃ tile, board_tiles.BoardTiles.get b.tiles k = ok (some tile) ∧
      tile.owner = pid ∧ tile.ruling_city_coords = some cap

def Started (b : GameState) (pid : I32) (t : TribeType) (cap : coords.Coords) :=
  ∃ player city tile building,
    board_tribes.BoardTribes.get b.tribes pid = ok (some player) ∧
    player.id = pid ∧ player.tribe_type = t ∧ player.starting_tile_coords = cap ∧ UnitAt t pid cap player ∧
    player.cities.val = [city] ∧ city.owner = pid ∧ city.idx = cap.idx ∧
    Canonical b.settings.size cap.idx cap ∧ OwnsSquare b pid cap city ∧
    board_tiles.BoardTiles.get b.tiles cap.idx = ok (some tile) ∧ tile.coords = cap ∧
    tile.capital_of = pid ∧ tile.owner = pid ∧ tile.ruling_city_coords = some cap ∧
    tile._unit_owner_id = some pid ∧ tile.terrain_type = .Field ∧
    board_structures.BoardStructures.get b.structures cap.idx = ok (some (some building)) ∧
    building.structure_type = .Village ∧
    (required t ≠ none → ∃ a, InCity b pid t cap city a ∧
      (t ≠ .Zebasi → ∃ second, a ≠ second ∧ InCity b pid t cap city second))

def Complete (cfg : MapGenSettings) (caps : Capitals) (b : GameState) :=
  Quotas cfg b ∧ (alloc.vec.Vec.val b.tribes).length = cfg.tribes.val.length ∧
    ∀ i (hi : i < cfg.tribes.val.length) (hc : i < caps.val.length),
      ∃ pid : I32, pid.val = (i : Int) + 1 ∧ Started b pid cfg.tribes.val[i] caps.val[i]

variable {cfg : MapGenSettings} {w : I32} {cells : List Cell} {caps : Capitals}
  {layout : board.Layout} {profile : placement.MapgenProfile} {sym : Bool} {p : Prepared}

private theorem widths (h : Valid cfg w cells caps) : 0 < w.val ∧ w.val ≤ 30 := by
  have width := h.width
  cases hs : cfg.size <;> rw [hs] at width <;> simp [MapSize.get_size] at width <;> rw [← width] <;> decide

private theorem centered (_h : Valid cfg w cells caps)
    (a : Loaded cfg profile layout caps sym w p) (j : Nat) (hj : j < p.seats.val.length)
    (hc : j < caps.val.length) : p.seats.val[j].capital = caps.val[j] := by
  exact (a.seats j hj (by simp [alloc.vec.Vec.deref, ← a.size, hj]) hc).1

private theorem ready (h : Valid cfg w cells caps) (encoded : Encodes layout cells)
    (a : Loaded cfg profile layout caps sym w p) : Ready p cfg.tribes.deref layout.tiles := by
  have ts : cfg.tribes.deref.val = cfg.tribes.val := by simp [alloc.vec.Vec.deref]
  refine ⟨by rw [ts]; exact h.count, by rw [ts]; exact a.size, by rw [a.width]; exact widths h,
    a.indexed, by rw [size encoded, a.width]; exact h.area, major encoded, ?_⟩
  intro s hs
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hs
  have hi' : i < cfg.tribes.val.length := by rwa [← a.size]
  have hc : i < caps.val.length := by rwa [h.len]
  rw [a.width, centered h a i hi hc]
  exact (h.starts i hi' hc).1.1

private theorem protected_key (h : Valid cfg w cells caps)
    (a : Loaded cfg profile layout caps sym w p)
    {i : Nat} (hi : i < p.seats.val.length) (hc : i < caps.val.length)
    {k : I32} (inside : Home w caps i caps.val[i] k) : Protected p i p.seats.val[i] k := by
  constructor
  · rw [square, a.width, centered h a i hi hc]
    exact inside.2.1
  intro j hj mem
  have hj' : j < caps.val.length := by rwa [h.len, ← a.size]
  rw [square, a.width, centered h a j hj hj'] at mem
  exact inside.2.2 j hj' mem

private theorem bounded (h : Valid cfg w cells caps) {k : I32} (hk : on_board w k) :
    0 ≤ k.val ∧ k.val ≤ 900 := by
  obtain ⟨lo, hi⟩ := widths h
  exact ⟨hk.1, by nlinarith [hk.2]⟩

private theorem start_readback (h : Valid cfg w cells caps) (encoded : Encodes layout cells)
    (a : Loaded cfg profile layout caps sym w p) {b : GameState}
    (finished : Finished p layout.tiles cfg.tribes.deref b)
    (i : Nat) (hi : i < cfg.tribes.val.length) (hc : i < caps.val.length) :
    ∃ pid : I32, pid.val = (i : Int) + 1 ∧ Started b pid cfg.tribes.val[i] caps.val[i] ∧
      HasStart b pid cfg.tribes.val[i] := by
  have ts : cfg.tribes.deref.val = cfg.tribes.val := by simp [alloc.vec.Vec.deref]
  have ht : i < cfg.tribes.deref.val.length := by rwa [ts]
  have fit : i < p.seats.val.length := by rwa [a.size]
  obtain ⟨frame, _, _, entries⟩ := finished
  obtain ⟨pid, id, recorded, ⟨player, city, lookup, start, kept, cities, territory⟩, writes⟩ :=
    entries i ht fit
  obtain ⟨center, expected, number, unit⟩ := a.seats i fit ht hc
  have eq : expected = pid := IScalar.eq_of_val_eq (number.trans id.symm)
  subst expected
  have width : b.settings.size = w := by rw [frame]; exact a.width
  have centerEq : p.seats.val[i].capital = caps.val[i] := center
  simp only [ts, centerEq] at recorded start writes unit
  have recd := recorded
  obtain ⟨other, town, find, owner, tribe, _, one, townIdx, townOwner⟩ := recd
  have same : other = player := by simpa using find.symm.trans lookup
  subst other
  have sameCity : town = city := by simpa using one.symm.trans cities
  subst town
  have army : UnitAt cfg.tribes.val[i] pid caps.val[i] player := by
    unfold UnitAt at unit ⊢
    rw [kept]
    exact unit
  obtain ⟨atHome, ⟨cell, building, hit, coords, field, built, village⟩, quotas⟩ := h.starts i hi hc
  have position := h.positions _ _ atHome.1 hit
  rw [coords, ← width] at position
  have all : OwnsSquare b pid caps.val[i] city := by
    have area := territory
    rw [square, a.width, centerEq] at area
    rw [OwnsSquare, width]
    refine ⟨area, ?_⟩
    intro k mem
    have inSquare : k.val ∈ squareSites caps.val[i].idx.val 1 w.val := by
      rw [← area]
      exact List.mem_map_of_mem mem
    have bounds : on_board w k :=
      squareSites_index_in_bounds _ _ _ _ (widths h).1 (by decide : (0 : Int) ≤ 1) inSquare
    have specific : Home w caps i caps.val[i] k :=
      ⟨bounds, inSquare, fun j hj => h.separate i hc j hj _ inSquare⟩
    have fits : k.val.toNat < cells.length := by
      obtain ⟨lo, hi⟩ := bounds
      have := h.area
      omega
    obtain ⟨out, read, own, _, _, _, ruler, _⟩ := writes k _
      (protected_key h a fit hc specific) (at_cell encoded k _ (List.getElem?_eq_getElem fits))
    exact ⟨bounds, out, read, own, ruler⟩
  obtain ⟨tile, tileAt, owns, land, marker, loc, ruler, markerUnit⟩ :=
    writes _ _ (protected_key h a fit hc atHome) (at_cell encoded _ _ hit)
  simp only [ite_true, coords, field] at marker loc land markerUnit
  have structureAt : board_structures.BoardStructures.get b.structures caps.val[i].idx =
      ok (some (some building)) := by
    have read := structure_read encoded _ _ (bounded h atHome.1) hit
    rw [built] at read
    have st : b.structures = p.board.structures := by rw [frame]
    rw [st, a.structures]
    exact read
  have site (k : I32) (resource : Resource cells w caps i caps.val[i] cfg.tribes.val[i] k) :
      InCity b pid cfg.tribes.val[i] caps.val[i] city k := by
    obtain ⟨inside, ne, near, row, item, found, stored, _, wanted⟩ := resource
    obtain ⟨t, ht, own, terrain, mark, _, cityAt, _⟩ :=
      writes k _ (protected_key h a fit hc inside) (at_cell encoded k row found)
    have neutral := (h.neutral row (List.mem_of_getElem? found)).1
    have read := resource_read encoded k row (bounded h inside.1) found
    rw [stored] at read
    have res : b.resources = p.board.resources := by rw [frame]
    refine ⟨⟨by rw [width]; exact inside.1, by rw [width]; exact near,
      t, item, ht, own, ?_, ?_, ?_⟩, ?_, t, ht, cityAt⟩
    · rw [mark, ite_eq_right (Ne.symm ne), neutral]
    · rw [res, a.resources]
      exact read
    · rwa [terrain]
    · rw [territory, square, a.width, centerEq]
      exact inside.2.1
  refine ⟨pid, id, ⟨player, city, tile, building, lookup, owner, tribe, start, army, cities,
    townOwner, townIdx, position, all, tileAt, loc, marker, owns, ruler, markerUnit, land, structureAt, village, ?_⟩,
    caps.val[i].idx, tile, recorded, by rw [width]; exact atHome.1, tileAt, marker, owns, ?_⟩
  · intro need
    obtain ⟨k, first, second⟩ := quotas need
    refine ⟨k, site k first, fun two => ?_⟩
    obtain ⟨l, different, next⟩ := second two
    exact ⟨l, different, site l next⟩
  · intro need
    obtain ⟨k, first, second⟩ := quotas need
    refine ⟨k, (site k first).1, fun two => ?_⟩
    obtain ⟨l, different, next⟩ := second two
    exact ⟨l, different, (site l next).1⟩

def NoExtras (caps : Capitals) (w : I32) (b : GameState) : Prop :=
  ∀ k, on_board w k → ∃ tile, board_tiles.BoardTiles.get b.tiles k = ok (some tile) ∧
    Canonical w k tile.coords ∧
    ((∀ c ∈ caps.val, k ≠ c.idx) → tile.capital_of = 0#i32 ∧ tile._unit_owner_id = none) ∧
    ((∀ c ∈ caps.val, k.val ∉ squareSites c.idx.val 1 w.val) →
      tile.owner = 0#i32 ∧ tile.ruling_city_coords = none)

def Readback (cells : List Cell) (w : I32) (b : GameState) :=
  ∀ k cell, on_board w k → cells[k.val.toNat]? = some cell →
    board_structures.BoardStructures.get b.structures k = ok (cell.building.map some) ∧
    board_resources.BoardResources.get b.resources k = ok (cell.item.map some) ∧
    ∃ tile, board_tiles.BoardTiles.get b.tiles k = ok (some tile) ∧
      tile.terrain_type = cell.tile.terrain_type ∧ tile.effects = cell.tile.effects

private theorem as_caps (h : Valid cfg w cells caps)
    (a : Loaded cfg profile layout caps sym w p) (s : Seat) (mem : s ∈ p.seats.val) :
    s.capital ∈ caps.val := by
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp mem
  have hc : j < caps.val.length := by rwa [h.len, ← a.size]
  rw [centered h a j hj hc]
  exact List.getElem_mem hc

theorem distinct (h : Valid cfg w cells caps) (i j : Nat)
    (hi : i < caps.val.length) (hj : j < caps.val.length)
    (same : caps.val[i].idx = caps.val[j].idx) : i = j := by
  have own := (h.starts i (by rwa [← h.len]) hi).1
  apply own.2.2 j hj
  rw [same]
  exact (h.starts j (by rwa [← h.len]) hj).1.2.1

theorem assemble_total (h : Valid cfg w cells caps) (encoded : Encodes layout cells)
    (profile : placement.MapgenProfile) (sym : Bool) :
    (do let prep ← board.prepare cfg profile layout caps sym
        players.finish prep cfg.tribes.deref)
      ⦃ b => Complete cfg caps b ∧ NoExtras caps w b ∧ Readback cells w b ⦄ := by
  apply WP.spec_bind (prepare_total cfg profile layout caps sym w h.width h.count h.len)
  intro prep a
  have okInput := ready h encoded a
  obtain ⟨b, run, finished⟩ := returns (finish_players prep _ _ okInput)
  have extras := no_extra_capitals prep _ _ okInput
  rw [run, WP.spec_ok] at extras ⊢
  have width : b.settings.size = w := by rw [finished.1]; exact a.width
  have ts : cfg.tribes.deref.val = cfg.tribes.val := by simp [alloc.vec.Vec.deref]
  have starts := start_readback h encoded a finished
  refine ⟨⟨⟨by rw [width]; exact h.width, ?_⟩, by rw [← ts]; exact finished.2.1, ?_⟩, ?_, ?_⟩
  · intro i hi
    obtain ⟨pid, id, _, good⟩ := starts i hi (by rwa [h.len])
    exact ⟨pid, id, good⟩
  · intro i hi hc
    obtain ⟨pid, id, good, _⟩ := starts i hi hc
    exact ⟨pid, id, good⟩
  · intro k inside
    have fit : k.val.toNat < cells.length := by
      obtain ⟨lo, hi⟩ := inside
      have := h.area
      omega
    have hit := List.getElem?_eq_getElem fit
    obtain ⟨tile, read, coords, _, _, markers, outside⟩ :=
      extras k (by rwa [a.width]) _ (at_cell encoded k _ hit)
    obtain ⟨cap, unit, owner, ruler⟩ := h.neutral _ (List.getElem_mem fit)
    refine ⟨tile, read, coords.symm ▸ h.positions _ _ inside hit, ?_, ?_⟩
    · intro vacant
      obtain ⟨mc, mu⟩ := markers (fun s mem => vacant _ (as_caps h a s mem))
      exact ⟨mc.trans cap, mu.trans unit⟩
    · intro vacant
      rw [outside (by
        intro s mem
        rw [square, a.width]
        exact vacant _ (as_caps h a s mem))]
      exact ⟨owner, ruler⟩
  · intro k cell inside hit
    have structures : b.structures = prep.board.structures := by rw [finished.1]
    have resources : b.resources = prep.board.resources := by rw [finished.1]
    rw [structures, resources, a.structures, a.resources]
    obtain ⟨tile, read, _, terrain, fx, _, _⟩ :=
      extras k (by rwa [a.width]) _ (at_cell encoded k cell hit)
    exact ⟨structure_read encoded k cell (bounded h inside) hit,
      resource_read encoded k cell (bounded h inside) hit, tile, read, terrain, fx⟩

private def emit (acc : Result board.Layout) (c : Cell) : Result board.Layout := do
  let layout ← acc
  board.Layout.push layout c.tile c.building c.item

def write (count : Usize) (cells : List Cell) :=
  cells.foldl emit (board.Layout.new count)

private theorem write_total (count : Usize) (fits : count.val ≤ 900)
    (cells : List Cell) (bound : cells.length ≤ 900) :
    write count cells ⦃ layout => Encodes layout cells ⦄ := by
  induction cells using List.reverseRecOn with
  | nil => exact new_exact count fits
  | append_singleton cells cell ih =>
    simp only [List.length_append, List.length_singleton] at bound
    simp only [write, List.foldl_append, List.foldl_cons, List.foldl_nil]
    unfold emit
    apply WP.spec_bind (ih (by omega))
    intro layout encoded
    exact push_exact layout cells cell encoded (by omega)

theorem from_cells (h : Valid cfg w cells caps)
    (profile : placement.MapgenProfile) (sym : Bool) (capacity : Usize)
    (length : capacity.val = cells.length) :
    (do let layout ← write capacity cells
        let prep ← board.prepare cfg profile layout caps sym
        players.finish prep cfg.tribes.deref)
      ⦃ b => Complete cfg caps b ∧ NoExtras caps w b ∧ Readback cells w b ⦄ := by
  have bound : cells.length ≤ 900 := by
    obtain ⟨lo, hi⟩ := widths h
    have : (cells.length : Int) ≤ 900 := by rw [h.area]; nlinarith
    omega
  apply WP.spec_bind (write_total capacity (by rwa [length]) cells bound)
  exact fun _ ok => assemble_total h ok profile sym

#print axioms distinct
#print axioms assemble_total
#print axioms from_cells

end BoardConstruction
