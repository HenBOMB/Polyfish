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

private theorem unpack {α β : Type} {a : Result α} {f : α → Result β} {v : β}
    (h : (a >>= f) = ok v) : ∃ x, a = ok x ∧ f x = ok v := by
  cases a using Result.cases <;> simp_all

theorem width_sq (w : I32) (hw : 0 < w.val ∧ w.val ≤ 30) :
    (I32.wrapping_mul w w).val = w.val * w.val := by
  rw [I32.wrapping_mul_val_eq]
  have h : 0 ≤ w.val * w.val ∧ w.val * w.val ≤ 900 := by constructor <;> nlinarith
  apply Int.bmod_eq_of_le <;> scalar_tac


private theorem appropriate {t : TribeType} {land : TerrainType} {food : ResourceType}
    (h : compatible t land food = ok true) : required t = some (land, food) := by
  cases t <;> simp [compatible] at h
  all_goals cases land <;> simp_all [required]
  all_goals cases food <;> simp_all

private theorem site_ok {s : GameState} {pid index : I32} {t : TribeType}
    (h : matches_site s index pid t = ok true) : Eligible s pid t index := by
  unfold matches_site at h
  obtain ⟨_ | tile, ht, h⟩ := unpack h
  · simp at h
  simp only at h
  split at h
  · simp at h
  next owner =>
    split at h
    · simp at h
    next empty =>
      obtain ⟨_ | (_ | item), hr, h⟩ := unpack h
      · simp at h
      · simp at h
      exact ⟨tile, item, ht, by simpa [IScalar.eq_equiv] using owner, by simpa [IScalar.eq_equiv] using empty, hr, appropriate h⟩

private theorem neighbor_ok {s : GameState} {pid cap i : I32} {t : TribeType}
    (hw : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30)
    (hc : on_board s.settings.size cap)
    (h : neighbor s cap i pid t = ok true) : Site s pid t cap i := by
  simp only [neighbor, lift, bind_ok] at h
  split at h
  · next hlo =>
      split at h
      · next hhi =>
          have hi : on_board s.settings.size i := by
            constructor
            · simpa [GE.ge, IScalar.le_equiv] using hlo
            · simpa only [IScalar.lt_equiv, width_sq _ hw] using hhi
          obtain ⟨d, hd, h⟩ := unpack h
          split at h
          · next heq =>
              have hspec := distance_spec cap i s.settings.size hw hc hi
              rw [hd, WP.spec_ok, heq] at hspec
              exact ⟨hi, hspec.symm, site_ok h⟩
          · simp at h
      · simp at h
  · simp at h


private theorem pair_ok {s : GameState} {pid cap a b : I32} {t : TribeType}
    (hw : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30)
    (hc : on_board s.settings.size cap)
    (h : (if a != b then do
            let yes ← neighbor s cap a pid t
            if yes then neighbor s cap b pid t else ok false
          else ok false) = ok true) :
    ∃ x, Site s pid t cap x ∧ (t ≠ .Zebasi → ∃ y, x ≠ y ∧ Site s pid t cap y) := by
  split at h
  · next ne =>
    obtain ⟨yes, hyes, h⟩ := unpack h
    cases yes
    · simp at h
    · exact ⟨a, neighbor_ok hw hc hyes,
        fun _ => ⟨b, by simpa [IScalar.eq_equiv] using ne, neighbor_ok hw hc h⟩⟩
  · simp at h

set_option maxHeartbeats 5000000 in
private theorem same_tribe (a b : TribeType)
    (h : core.cmp.PartialEq.ne.trait_default TribeType.Insts.CoreCmpPartialEqTribeType a b =
      ok false) : a = b := by
  cases a <;> cases b <;>
    simp [TribeType.Insts.CoreCmpPartialEqTribeType.eq, TribeType.read_discriminant,
      core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default] at h ⊢

private theorem only_city (v : alloc.vec.Vec CityState) (c : CityState)
    (len : v.len.val = 1)
    (read : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice CityState) v 0#usize = ok c) :
    v.val = [c] := by
  have hv : v.val.length = 1 := by simpa [alloc.vec.Vec.len_val] using len
  have spec := alloc.vec.Vec.index_usize_spec v 0#usize (by simp [alloc.vec.Vec.length, hv])
  change v.index_usize 0#usize = ok c at read
  rw [read, WP.spec_ok] at spec
  rw [spec]
  apply List.ext_getElem
  · simpa using hv
  · intro i _ hi
    have zero : i = 0 := by simp at hi; omega
    subst i
    rfl

private theorem guard_false {c : Prop} [Decidable c] {rest : Result Bool}
    (h : (if c then ok false else rest) = ok true) : ¬c ∧ rest = ok true := by
  by_cases hc : c <;> simp_all

set_option maxHeartbeats 5000000 in
theorem seat_sound {s : GameState} {pid : I32} {t : TribeType}
    (hw : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30)
    (h : seat_ok s pid t = ok true) : HasStart s pid t := by
  unfold seat_ok at h
  obtain ⟨_ | record, hp, h⟩ := unpack h
  · simp at h
  change (if record.id != pid then ok false else _) = ok true at h
  obtain ⟨hid, h⟩ := guard_false h
  obtain ⟨diff, hd, h⟩ := unpack h
  cases diff
  case true => simp at h
  change (if record.cities.len != 1#usize then ok false else _) = ok true at h
  obtain ⟨hlen, h⟩ := guard_false h
  obtain ⟨city, read, h⟩ := unpack h
  obtain ⟨hidx, h⟩ := guard_false h
  obtain ⟨howner, h⟩ := guard_false h
  let cap := record.starting_tile_coords.idx
  have recorded : Recorded s pid t cap :=
    ⟨record, city, hp, by simpa [IScalar.eq_equiv] using hid,
     same_tribe _ _ hd, rfl, only_city _ _ (by simpa using hlen) read,
     by simpa [IScalar.eq_equiv, cap] using hidx, by simpa [IScalar.eq_equiv] using howner⟩
  obtain ⟨⟨a, b⟩, _, h⟩ := unpack h
  simp only [lift, bind_ok] at h
  change (if cap < 0#i32 then ok false else _) = ok true at h
  split at h
  · simp at h
  next lo =>
    obtain ⟨hi, h⟩ := guard_false h
    · have hc : on_board s.settings.size cap := by
        change ¬cap ≥ I32.wrapping_mul s.settings.size s.settings.size at hi
        simp only [GE.ge, IScalar.le_equiv, width_sq _ hw] at hi
        simp [IScalar.lt_equiv] at lo
        unfold on_board
        omega
      obtain ⟨_ | tile, ht, h⟩ := unpack h
      · simp at h
      simp only at h
      split at h
      · simp at h
      next marker =>
        split at h
        · simp at h
        next owner =>
          refine ⟨cap, tile, recorded, hc, ht, by simpa [IScalar.eq_equiv] using marker,
            by simpa [IScalar.eq_equiv] using owner, ?_⟩
          intro needs
          cases t <;> try exact False.elim (needs rfl)
          all_goals first
            | exact pair_ok (a := a) (b := b) hw hc h
            | exact ⟨a, neighbor_ok hw hc h, fun ne => False.elim (ne rfl)⟩


def Quotas (cfg : MapGenSettings) (s : GameState) : Prop :=
  cfg.size.get_size = ok s.settings.size ∧
  ∀ (n : Nat) (hn : n < cfg.tribes.val.length),
    ∃ pid : I32, pid.val = (n : Int) + 1 ∧ HasStart s pid cfg.tribes.val[n]

private theorem seats_sound (ts : Slice TribeType) (s : GameState)
    (hw : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30)
    (count : ts.length ≤ 6) (seat : Usize)
    (h : all_seats_loop ts s seat = ok true)
    (n : Nat) (hn : n < ts.val.length) (hle : seat.val ≤ n) :
    ∃ pid : I32, pid.val = (n : Int) + 1 ∧ HasStart s pid ts.val[n] := by
  have hin : seat.val < ts.length := Nat.lt_of_le_of_lt hle hn
  have guard : seat < ts.len := by simpa [UScalar.lt_equiv] using hin
  unfold all_seats_loop at h
  rw [Aeneas.Std.loop.eq_1] at h
  obtain ⟨flow, body, tail⟩ := unpack h
  simp only [all_seats_loop.body, guard, ite_true, lift, bind_ok] at body
  obtain ⟨t, read, body⟩ := unpack body
  obtain ⟨yes, passed, body⟩ := unpack body
  cases yes
  · simp at body
    subst flow
    simp at tail
  · simp only [ite_true] at body
    have heq := Slice.index_usize_spec ts seat hin
    rw [read, WP.spec_ok] at heq
    by_cases same : seat.val = n
    · subst n
      refine ⟨_, ?_, seat_sound hw (heq ▸ passed)⟩
      have hfit : (seat.val : Int) ≤ IScalar.max .I32 := by rw [IScalar.max_I32_eq]; omega
      have hc : (UScalar.hcast .I32 seat).val = (seat.val : Int) := by
        simpa only [lift, WP.spec_ok] using UScalar.hcast_inBounds_spec .I32 seat hfit
      rw [I32.wrapping_add_val_eq, hc]
      have one : (1#i32).val = 1 := by decide
      rw [one]
      apply Int.bmod_eq_of_le <;> omega
    · have hlen : ts.length < UScalar.size .Usize := ts.len.hSize
      have inc : (Usize.wrapping_add seat 1#usize).val = seat.val + 1 := by
        rw [Usize.wrapping_add_val_eq]
        exact Nat.mod_eq_of_lt (by scalar_tac)
      simp at body
      subst flow
      exact seats_sound ts s hw count (Usize.wrapping_add seat 1#usize) tail n hn (by omega)
termination_by n - seat.val
decreasing_by omega


theorem valid_sound {cfg : MapGenSettings} {s : GameState}
    (count : cfg.tribes.val.length ≤ 6)
    (h : valid cfg s = ok true) : Quotas cfg s := by
  unfold valid at h
  obtain ⟨width, size, h⟩ := unpack h
  split at h
  · simp at h
  next heq =>
    have eq : s.settings.size = width := by simpa [IScalar.eq_equiv] using heq
    subst width
    have hw : 0 < s.settings.size.val ∧ s.settings.size.val ≤ 30 := by
      cases hs : cfg.size <;> rw [hs] at size <;>
        simp [MapSize.get_size] at size <;> rw [← size] <;> decide
    refine ⟨size, ?_⟩
    have hs := seats_sound cfg.tribes.deref s hw (by simpa [alloc.vec.Vec.deref] using count) 0#usize h
    intro n hn
    simpa only [alloc.vec.Vec.deref, Slice.from_val] using hs n (by simpa [alloc.vec.Vec.deref] using hn) (Nat.zero_le _)

private theorem checked {cfg : MapGenSettings} {p : placement.MapgenProfile} {s : GameState}
    (count : cfg.tribes.val.length ≤ 6)
    (h : quota.generate cfg p = ok s) : Quotas cfg s := by
  unfold quota.generate at h
  obtain ⟨_, _, h⟩ := unpack h
  obtain ⟨starts, _, h⟩ := unpack h
  obtain ⟨candidate, _, h⟩ := unpack h
  have recovered (h : (do
      let board ← fallback cfg p starts
      let b ← valid cfg board
      massert b
      ok board) = ok s) : Quotas cfg s := by
    obtain ⟨fixed, _, h⟩ := unpack h
    obtain ⟨again, hv', h⟩ := unpack h
    cases again
    · simp [massert] at h
    · simp [massert] at h
      exact h ▸ valid_sound count hv'
  cases candidate with
  | none => exact recovered h
  | some candidate =>
    simp only [quota.select] at h
    obtain ⟨accepted, hv, h⟩ := unpack h
    cases accepted
    · exact recovered h
    · simp at h
      exact h ▸ valid_sound count hv

theorem count_ok (cfg : MapGenSettings) (count : cfg.tribes.val.length ≤ 6) :
    validate_player_count cfg = ok (.Ok ()) := by
  have safe : ¬ cfg.tribes.len > 6#usize := by
    simp [GT.gt, UScalar.lt_equiv, count]
  simp only [validate_player_count, safe, ite_false]

theorem generate_returns_quotas (cfg : MapGenSettings) (s : GameState)
    (count : cfg.tribes.val.length ≤ 6) (h : mapgen.generate cfg = ok s) : Quotas cfg s := by
  simp only [mapgen.generate, count_ok cfg count, bind_ok] at h
  exact checked count h

theorem simulator_returns_quotas (cfg : MapGenSettings) (s : GameState)
    (count : cfg.tribes.val.length ≤ 6)
    (h : generate_for_simulator cfg = ok s) : Quotas cfg s := by
  simp only [generate_for_simulator, count_ok cfg count, bind_ok] at h
  obtain ⟨_, _, h⟩ := unpack h
  obtain ⟨_, _, h⟩ := unpack h
  split at h
  · exact checked count h
  · exact generate_returns_quotas cfg s count h

theorem profile_returns_quotas (cfg : MapGenSettings) (p : placement.MapgenProfile) (s : GameState)
    (count : cfg.tribes.val.length ≤ 6)
    (h : generate_with_profile cfg p = ok (.Ok s)) : Quotas cfg s := by
  unfold generate_with_profile at h
  obtain ⟨r, _, h⟩ := unpack h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
  obtain ⟨_, _, h⟩ := unpack h
  obtain ⟨_, _, h⟩ := unpack h
  split at h
  · obtain ⟨gs, gen, h⟩ := unpack h
    simp at h
    exact h ▸ checked count gen
  · simp at h

#print axioms generate_returns_quotas
#print axioms simulator_returns_quotas
#print axioms profile_returns_quotas

end QuotaProof
