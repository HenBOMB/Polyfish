import Quota

open Aeneas Aeneas.Std Result ControlFlow Error
open polyfish polyfish.states polyfish.mapgen polyfish.mapgen.quota polyfish.types
namespace QuotaProof
set_option maxHeartbeats 1000000
set_option maxRecDepth 4000

abbrev subBy (wrap : Bool) (x y : I32) : Result I32 :=
  if wrap then ok (I32.wrapping_sub x y) else x - y
theorem sub_val {x y : I32}
    (lo : I32.min ≤ x.val - y.val) (hi : x.val - y.val ≤ I32.max) :
    (I32.wrapping_sub x y).val = x.val - y.val := by
  rw [I32.wrapping_sub_val_eq]
  apply Int.bmod_eq_of_le <;> scalar_tac

theorem sub_wp (wrap : Bool) {x y : I32}
    (lo : I32.min ≤ x.val - y.val) (hi : x.val - y.val ≤ I32.max) :
    subBy wrap x y ⦃ r => r.val = x.val - y.val ⦄ := by
  cases wrap
  · exact I32.sub_spec lo hi
  · simpa only [subBy, ite_true, WP.spec_ok] using sub_val lo hi

def distance (a b width : Int) : Int :=
  max |a % width - b % width| |a / width - b / width|

def on_board (width candidate : I32) : Prop :=
  0 ≤ candidate.val ∧ candidate.val < width.val * width.val

private theorem abs_spec (x : I32) (hx : -30 ≤ x.val) :
    polyfish.functions.get_chebyshev_distance.abs x ⦃ r => r.val = |x.val| ⦄ := by
  unfold polyfish.functions.get_chebyshev_distance.abs
  by_cases hn : x.val < 0
  · have hlt : x < 0#i32 := by simpa [IScalar.lt_equiv] using hn
    simp only [hlt, ite_true, abs_of_neg hn]
    have lo : I32.min ≤ (0#i32).val - x.val := by scalar_tac
    have hi : (0#i32).val - x.val ≤ I32.max := by scalar_tac
    have hneg (wrap : Bool) : subBy wrap 0#i32 x ⦃ r => r.val = -x.val ⦄ := by
      apply WP.spec_mono (sub_wp wrap lo hi)
      intro r hr
      rw [hr]
      scalar_tac
    exact hneg true
  · have hlt : ¬ x < 0#i32 := by simpa [IScalar.lt_equiv] using hn
    simp [hlt, abs_of_nonneg (by omega : 0 ≤ x.val), WP.spec_ok]

private theorem modulo_spec (a width : I32) (hw : 0 < width.val)
    (ha : on_board width a) :
    (a % width) ⦃ r => r.val = a.val % width.val ∧ 0 ≤ r.val ∧ r.val < width.val ⦄ := by
  have hnz : width.val ≠ 0 := by omega
  apply WP.spec_mono (I32.rem_spec a hnz)
  intro r hr
  rw [Int.tmod_eq_emod_of_nonneg ha.1] at hr
  exact ⟨hr, hr ▸ Int.emod_nonneg _ hnz, hr ▸ Int.emod_lt_of_pos _ hw⟩

private theorem divide_spec (a width : I32) (hw : 0 < width.val)
    (ha : on_board width a) :
    (a / width) ⦃ r => r.val = a.val / width.val ∧ 0 ≤ r.val ∧ r.val < width.val ⦄ := by
  have hnz : width.val ≠ 0 := by omega
  apply WP.spec_mono (I32.div_spec (x := a) (y := width) hnz (by omega))
  intro r hr
  rw [Int.tdiv_eq_ediv_of_nonneg ha.1] at hr
  exact ⟨hr, hr ▸ Int.ediv_nonneg ha.1 (by omega), hr ▸ Int.ediv_lt_of_lt_mul hw ha.2⟩

theorem distance_spec (a b width : I32) (hw : 0 < width.val ∧ width.val ≤ 30)
    (ha : on_board width a) (hb : on_board width b) :
    polyfish.functions.get_chebyshev_distance a b width ⦃ r =>
      r.val = distance a.val b.val width.val ⦄ := by
  unfold polyfish.functions.get_chebyshev_distance
  apply WP.spec_bind (modulo_spec a width hw.1 ha)
  intro ax ⟨hax, haxlo, haxhi⟩
  apply WP.spec_bind (divide_spec a width hw.1 ha)
  intro ay ⟨hay, haylo, hayhi⟩
  apply WP.spec_bind (modulo_spec b width hw.1 hb)
  intro bx ⟨hbx, hbxlo, hbxhi⟩
  apply WP.spec_bind (divide_spec b width hw.1 hb)
  intro by' ⟨hby, hbylo, hbyhi⟩
  let rest (wrap : Bool) : Result I32 := do
    let dx ← subBy wrap ax bx
    let dx' ← polyfish.functions.get_chebyshev_distance.abs dx
    let dy ← subBy wrap ay by'
    let dy' ← polyfish.functions.get_chebyshev_distance.abs dy
    ok (core.cmp.impls.OrdI32.max dx' dy')
  suffices h : ∀ wrap, rest wrap ⦃ r => r.val = distance a.val b.val width.val ⦄ by
    first
    | simpa [rest, subBy, lift, bind_ok] using h false
    | simpa [rest, subBy, lift, bind_ok] using h true
  intro wrap
  unfold rest
  have dxlo : I32.min ≤ ax.val - bx.val := by rw [I32.min_eq]; omega
  have dxhi : ax.val - bx.val ≤ I32.max := by rw [I32.max_eq]; omega
  apply WP.spec_bind (sub_wp wrap dxlo dxhi)
  intro dx hdx
  apply WP.spec_bind (abs_spec dx (by omega))
  intro ax' hax'
  have dylo : I32.min ≤ ay.val - by'.val := by rw [I32.min_eq]; omega
  have dyhi : ay.val - by'.val ≤ I32.max := by rw [I32.max_eq]; omega
  apply WP.spec_bind (sub_wp wrap dylo dyhi)
  intro dy hdy
  apply WP.spec_bind (abs_spec dy (by omega))
  intro ay' hay'
  simp [WP.spec_ok, distance, hax', hay', hdx, hdy, hax, hbx, hay, hby]


def required : TribeType → Option (TerrainType × ResourceType)
  | .Imperius => some (.Field, .Fruit)
  | .Bardur | .Elyrion => some (.Forest, .Game)
  | .Kickoo | .Aquarion => some (.Water, .Fish)
  | .Zebasi => some (.Field, .Crop)
  | .Cymanti => some (.Field, .Spores)
  | _ => none

def Eligible (s : GameState) (pid : I32) (t : TribeType) (atIndex : I32) : Prop :=
  ∃ tile item, board_tiles.BoardTiles.get s.tiles atIndex = ok (some tile) ∧
    tile.owner = pid ∧ tile.capital_of = 0#i32 ∧
    board_resources.BoardResources.get s.resources atIndex = ok (some (some item)) ∧
    required t = some (tile.terrain_type, item.resource_type)

def Site (s : GameState) (pid : I32) (t : TribeType) (cap i : I32) : Prop :=
  on_board s.settings.size i ∧ distance cap.val i.val s.settings.size.val = 1 ∧ Eligible s pid t i

def Recorded (s : GameState) (pid : I32) (t : TribeType) (cap : I32) : Prop :=
  ∃ record city, board_tribes.BoardTribes.get s.tribes pid = ok (some record) ∧
    record.id = pid ∧ record.tribe_type = t ∧ record.starting_tile_coords.idx = cap ∧
    record.cities.val = [city] ∧ city.idx = cap ∧ city.owner = pid

def HasStart (s : GameState) (pid : I32) (t : TribeType) : Prop :=
  ∃ cap tile, Recorded s pid t cap ∧ on_board s.settings.size cap ∧
    board_tiles.BoardTiles.get s.tiles cap = ok (some tile) ∧
    tile.capital_of = pid ∧ tile.owner = pid ∧
    (required t ≠ none → ∃ a, Site s pid t cap a ∧
      (t ≠ .Zebasi → ∃ b, a ≠ b ∧ Site s pid t cap b))

def Quotas (cfg : MapGenSettings) (s : GameState) : Prop :=
  cfg.size.get_size = ok s.settings.size ∧
  ∀ (n : Nat) (hn : n < cfg.tribes.val.length),
    ∃ pid : I32, pid.val = (n : Int) + 1 ∧ HasStart s pid cfg.tribes.val[n]

theorem count_ok (cfg : MapGenSettings) (count : cfg.tribes.val.length ≤ 6) :
    validate_player_count cfg = ok (.Ok ()) := by
  have safe : ¬ cfg.tribes.len > 6#usize := by
    simp [GT.gt, UScalar.lt_equiv, count]
  simp only [validate_player_count, safe, ite_false]

theorem returns {α : Type} {m : Result α} {P : α → Prop} (h : WP.spec m P) :
    ∃ x, m = ok x ∧ P x := by
  cases m using Result.cases <;> simp_all [WP.spec_ok]

end QuotaProof
