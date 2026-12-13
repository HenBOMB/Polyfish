import V2Surface

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.dotnet_rng

namespace V2
set_option maxHeartbeats 300000
set_option maxRecDepth 4000

private theorem rem_total (a b : I32) (hb : b.val ≠ 0) :
    (a % b) ⦃ _ => True ⦄ :=
  WP.spec_mono (I32.rem_spec a hb) (by simp)

private theorem div_total (a w : I32) (hw : 0 < w.val) :
    (a / w) ⦃ _ => True ⦄ :=
  WP.spec_mono (I32.div_spec (x := a) (y := w) (by omega) (by omega)) (by simp)

private theorem width_pos (p : Plan) (hp : Bounds p) : 0 < p.width.val := by
  have := hp.wide.1
  omega

private theorem abs_total (a : I32) :
    functions.get_chebyshev_distance.abs a ⦃ _ => True ⦄ := by
  unfold functions.get_chebyshev_distance.abs
  split <;> simp only [WP.spec_ok]

private theorem cheby_total (a b w : I32) (hw : 0 < w.val) :
    functions.get_chebyshev_distance a b w ⦃ _ => True ⦄ := by
  unfold functions.get_chebyshev_distance
  apply WP.spec_bind (rem_total a w (by omega))
  intro ax _
  apply WP.spec_bind (div_total a w hw)
  intro ay _
  apply WP.spec_bind (rem_total b w (by omega))
  intro bx _
  apply WP.spec_bind (div_total b w hw)
  intro by' _
  simp only [lift, bind_ok]
  apply WP.spec_bind (abs_total _)
  intro dx _
  apply WP.spec_bind (abs_total _)
  intro dy _
  simp only [WP.spec_ok]

private theorem edges_total (p : placement.MapgenProfile) (k w : I32) (hw : 0 < w.val) :
    p.village_edge_allows k w ⦃ _ => True ⦄ := by
  unfold placement.MapgenProfile.village_edge_allows
  apply WP.spec_bind (rem_total k w (by omega))
  intro x _
  apply WP.spec_bind (div_total k w hw)
  intro y _
  simp only [lift, bind_ok]
  cases p <;> dsimp only
  all_goals (try split)
  all_goals simp only [WP.spec_ok]

private theorem spacing_total (p : placement.MapgenProfile) (k s w : I32) (hw : 0 < w.val)
    (c : Bool) :
    p.blocks_village k s w c ⦃ _ => True ⦄ := by
  unfold placement.MapgenProfile.blocks_village
  apply WP.spec_bind (cheby_total k s w hw)
  intro d _
  cases p <;> cases c <;>
    simp [placement.MapgenProfile.relaxes_village_spacing,
      placement.village_spacing.blocks_village_at_distance,
      placement.village_spacing.required_spacing, WP.spec_ok]

private theorem climate_total (t : types.TribeType) (roll : I32) :
    v2.terrain.biome t roll ⦃ _ => True ⦄ := by
  cases t <;> simp only [v2.terrain.biome, bind_ok]
  all_goals
    change (if roll < _ then ok types.TerrainType.Mountain
      else if roll < _ then ok .Forest else ok .Field) ⦃ _ => True ⦄
    split
    · exact (WP.spec_ok _).mpr True.intro
    · split <;> exact (WP.spec_ok _).mpr True.intro

private theorem scan_init : 0 ≤ (0#i32).val := by decide

private theorem scan_key (p : Plan) (i : I32) (h : 0 ≤ i.val) (hlt : i < p.area) :
    Key p i := ⟨h, hlt⟩

private theorem scan_succ (p : Plan) (hp : Bounds p) (i : I32) (hi : Key p i) :
    0 ≤ (I32.wrapping_add i 1#i32).val ∧
      (p.area.val - (I32.wrapping_add i 1#i32).val).toNat < (p.area.val - i.val).toNat := by
  rw [succ_key p hp i hi]
  obtain ⟨_, _⟩ := hi
  omega

private theorem fields_index (p : Plan) (hp : Bounds p) (f : Fields) (k : I32) (hk : Key p k) :
    (IScalar.hcast .Usize k).val < f.length := by
  simpa only [Array.length_eq] using index_lt p hp k hk

private theorem array_index_total (p : Plan) (hp : Bounds p) (f : Fields)
    (k : I32) (hk : Key p k) :
    Array.index_usize f (IScalar.hcast .Usize k) ⦃ _ => True ⦄ :=
  WP.spec_mono (Array.index_usize_spec f _ (fields_index p hp f k hk)) (by simp)

private theorem village_write_total (f : Fields) (i : Usize) (hi : i.val < (900#usize).val) :
    (do
      let (plot, back) ← Array.index_mut_usize f i
      let f' := back { plot with ground := .Field }
      let (plot', back') ← Array.index_mut_usize f' i
      ok (back' { plot' with feature := .Village })) ⦃ _ => True ⦄ := by
  apply WP.spec_bind (Array.index_mut_usize_spec f i (by simpa only [Array.length_eq] using hi))
  rintro ⟨plot, back⟩ _
  apply WP.spec_bind (Array.index_mut_usize_spec _ i (by simpa only [Array.length_eq] using hi))
  rintro ⟨plot', back'⟩ _
  exact (WP.spec_ok _).mpr True.intro

private theorem can_ruin_scan (p : Plan) (hp : Bounds p) (f : Fields) (k : I32) :
    v2.terrain.Plan.can_ruin_loop0 p.width p.area p.last p.homes p.capitals p.symmetric p.lights p.kind f k 0#i32 ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.can_ruin_loop0
  refine loop.spec_decr_nat (fun (i : I32) => (p.area.val - i.val).toNat)
    (fun i => 0 ≤ i.val) _ _ _ ?_ scan_init
  intro i hi
  simp only [v2.terrain.Plan.can_ruin_loop0.body]
  by_cases hlt : i < p.area
  · simp only [hlt, ite_true]
    have hk := scan_key p i hi hlt
    have advance := scan_succ p hp i hk
    apply WP.spec_bind (cheby_total k i p.width (width_pos p hp))
    intro d _
    split
    · apply WP.spec_bind (read_total p hp f i hk)
      intro plot _
      cases plot.feature with
      | Empty => simpa only [bind_ok, Bool.false_eq_true, ite_false, lift, WP.spec_ok] using advance
      | Resource resource =>
        cases resource <;> simp only [bind_ok, Bool.false_eq_true, ite_false,
          ite_true, lift, WP.spec_ok] <;> exact advance
      | _ => simp only [bind_ok, ite_true, WP.spec_ok]
    · simpa only [lift, bind_ok, WP.spec_ok] using advance
  · simp only [hlt, ite_false, WP.spec_ok]

private theorem can_ruin_total (p : Plan) (hp : Bounds p) (f : Fields) (k : I32) (hk : Key p k) :
    v2.terrain.Plan.can_ruin p f k ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.can_ruin
  apply WP.spec_bind (slot_total p hp k hk)
  intro slot _
  split
  · exact (WP.spec_ok _).mpr True.intro
  · apply WP.spec_bind (read_total p hp f k hk)
    intro plot _
    cases plot.feature <;> simp only [bind_ok, Bool.false_eq_true, ite_false, ite_true, WP.spec_ok]
    simp only [lift, bind_ok]
    have scan := can_ruin_scan p hp f k
    split
    · split
      · apply WP.spec_bind (cheby_total k (I32.wrapping_sub p.last k) p.width (width_pos p hp))
        intro d _
        split
        · exact (WP.spec_ok _).mpr True.intro
        · exact scan
      · exact scan
    · exact scan

private theorem features_scan (p : Plan) (hp : Bounds p) (f : Fields) (o : Order)
    (ho : Good p o) (n w : I32) (starfish : Bool) :
    v2.terrain.Plan.features_loop p.width p.area p.last p.homes p.capitals p.symmetric p.lights
      p.kind f o n starfish w 0#i32 ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.features_loop
  refine loop.spec_decr_nat (fun (s : Fields × I32 × I32 × I32) => (p.area.val - s.2.2.2.val).toNat)
    (fun s => 0 ≤ s.2.2.2.val) _ _ _ ?_ scan_init
  rintro ⟨fields, remaining, water_left, i⟩ hi
  simp only [v2.terrain.Plan.features_loop.body]
  by_cases hlt : i < p.area
  · simp only [hlt, ite_true]
    split
    · have hk := scan_key p i hi hlt
      have advance := scan_succ p hp i hk
      apply WP.spec_bind (at_total p hp o i ho hk)
      intro key hkey
      apply WP.spec_bind (read_total p hp fields key hkey)
      intro plot _
      refine WP.spec_bind (Pₘ := fun _ : Bool => True) ?_ ?_
      · cases plot.ground <;> exact (WP.spec_ok _).mpr True.intro
      intro water _
      have allowed : v2.terrain.feature_allowed water starfish water_left ⦃ _ => True ⦄ := by
        unfold v2.terrain.feature_allowed
        split <;> exact (WP.spec_ok _).mpr True.intro
      apply WP.spec_bind allowed
      intro eligible _
      refine WP.spec_bind (Pₘ := fun _ : Fields × I32 × I32 => True) ?_ ?_
      · split
        · apply WP.spec_bind (can_ruin_total p hp fields key hkey)
          intro can _
          split
          · refine WP.spec_bind (Pₘ := fun _ : Feature => True) ?_ ?_
            · split <;> exact (WP.spec_ok _).mpr True.intro
            intro feature _
            simp only [lift, bind_ok]
            apply WP.spec_bind (Array.index_mut_usize_spec fields _ (fields_index p hp fields key hkey))
            rintro ⟨plot, back⟩ _
            split <;> simp only [bind_ok] <;> exact (WP.spec_ok _).mpr True.intro
          · exact (WP.spec_ok _).mpr True.intro
        · exact (WP.spec_ok _).mpr True.intro
      · rintro ⟨fields', n', w'⟩ _
        simp only [lift, bind_ok]
        change ok (cont (β := Fields) (fields', n', w', I32.wrapping_add i 1#i32)) ⦃ _ ⦄
        exact (WP.spec_ok _).mpr advance
    · simp only [WP.spec_ok]
  · simp only [hlt, ite_false, WP.spec_ok]

private theorem features_total (p : Plan) (hp : Bounds p) (f : Fields) (o : Order) (ho : Good p o)
    (n : I32) (starfish : Bool) : v2.terrain.Plan.features p f o n starfish ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.features
  refine WP.spec_bind (Pₘ := fun _ : I32 => True) ?_ ?_
  · split
    · exact div_total n 2#i32 (by decide)
    · exact (WP.spec_ok _).mpr True.intro
  intro remaining _
  refine WP.spec_bind (Pₘ := fun _ : I32 => True) ?_ ?_
  · split
    · exact (WP.spec_ok _).mpr True.intro
    · exact div_total remaining 3#i32 (by decide)
  intro water_left _
  exact features_scan p hp f o ho remaining water_left starfish

private theorem water_area_total (p : Plan) (hp : Bounds p) (f : Fields) :
    v2.terrain.Plan.water_area p f ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.water_area v2.terrain.Plan.water_area_loop
  refine loop.spec_decr_nat (fun (s : I32 × I32) => (p.area.val - s.2.val).toNat)
    (fun s => 0 ≤ s.2.val) _ _ _ ?_ scan_init
  rintro ⟨n, i⟩ hi
  simp only [v2.terrain.Plan.water_area_loop.body]
  by_cases hlt : i < p.area
  · simp only [hlt, ite_true]
    have hk := scan_key p i hi hlt
    have advance := scan_succ p hp i hk
    apply WP.spec_bind (read_total p hp f i hk)
    intro plot _
    cases plot.ground <;> simp only [bind_ok, Bool.false_eq_true, ite_false,
      ite_true, lift, WP.spec_ok] <;> exact advance
  · simp only [hlt, ite_false, WP.spec_ok]

theorem ruins_total (p : Plan) (hp : Bounds p) (f : Fields) (r : DotNetRandom) (h : PolyfishRandom.Valid r) :
    v2.terrain.Plan.ruins p f r ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold v2.terrain.Plan.ruins
  apply WP.spec_bind (draw_total p hp r h)
  rintro ⟨o, next⟩ ⟨ho, hnext⟩
  have budget : v2.terrain.ruin_budget p.width ⦃ _ => True ⦄ := by
    unfold v2.terrain.ruin_budget
    split <;> simp [WP.spec_ok]
  apply WP.spec_bind budget
  intro initial _
  apply WP.spec_bind (features_total p hp f o ho initial false)
  intro fields _
  refine WP.spec_bind (Pₘ := fun z : types.MapType × Bool => p.kind = z.1) ?_ ?_
  · cases p.kind <;> exact (WP.spec_ok _).mpr rfl
  rintro ⟨kind, dry⟩ same
  change p.kind = kind at same
  subst kind
  change (if dry then _ else _) ⦃ _ ⦄
  split
  · exact (WP.spec_ok _).mpr hnext
  · apply WP.spec_bind (water_area_total p hp fields)
    intro water _
    apply WP.spec_bind (div_total water 25#i32 (by decide))
    intro stars _
    apply WP.spec_bind (draw_total p hp next hnext)
    rintro ⟨order, next'⟩ ⟨horder, hnext'⟩
    apply WP.spec_bind (features_total p hp fields order horder stars true)
    intro fields' _
    exact (WP.spec_ok _).mpr hnext'

private theorem home_index_total (homes : alloc.vec.Vec Home) (i : Usize) (hi : i < homes.len) :
    alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Home) homes i ⦃ _ => True ⦄ := by
  have h : i.val < homes.length := by simpa only [UScalar.lt_equiv, alloc.vec.Vec.len_val] using hi
  exact WP.spec_mono (alloc.vec.Vec.index_usize_spec homes i h) (by simp)

private theorem home_succ (homes : alloc.vec.Vec Home) (i : Usize) (hi : i < homes.len) :
    homes.length - (Usize.wrapping_add i 1#usize).val < homes.length - i.val := by
  have h : i.val < homes.length := by simpa only [UScalar.lt_equiv, alloc.vec.Vec.len_val] using hi
  have fit : homes.length < UScalar.size .Usize := by
    simpa only [alloc.vec.Vec.len_val] using homes.len.hSize
  rw [Usize.wrapping_add_val_eq]
  change homes.length - (i.val + 1) % UScalar.size .Usize < homes.length - i.val
  rw [Nat.mod_eq_of_lt (by omega : i.val + 1 < UScalar.size .Usize)]
  omega

private theorem affinity_total (p : Plan) (hp : Bounds p) (k : I32) (r : DotNetRandom)
    (hr : PolyfishRandom.Valid r) :
    v2.terrain.Plan.affinity p k r ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold v2.terrain.Plan.affinity v2.terrain.Plan.affinity_loop
  refine loop.spec_decr_nat (fun (s : DotNetRandom × I32 × types.TribeType × Usize) =>
    p.homes.length - s.2.2.2.val) (fun s => PolyfishRandom.Valid s.1) _ _ _ ?_ hr
  rintro ⟨rng, best, climate, i⟩ valid
  unfold v2.terrain.Plan.affinity_loop.body
  by_cases hi : i < p.homes.len
  · simp only [hi, ite_true]
    apply WP.spec_bind (home_index_total p.homes i hi)
    intro home _
    apply WP.spec_bind (cheby_total k home.start.capital p.width (width_pos p hp))
    intro distance _
    apply WP.spec_bind (PolyfishRandom.internal_sample_bounds rng valid)
    rintro ⟨roll, rng'⟩ ⟨_, _, valid'⟩
    apply WP.spec_bind (rem_total roll 4#i32 (by decide))
    intro drift _
    simp only [lift, bind_ok]
    have hd := home_succ p.homes i hi
    split
    · simp only [bind_ok]
      change ok (cont (β := types.TribeType × DotNetRandom)
        (rng', I32.wrapping_add distance drift, home.tribe, Usize.wrapping_add i 1#usize)) ⦃ _ ⦄
      exact (WP.spec_ok _).mpr ⟨valid', hd⟩
    · simp only [bind_ok]
      change ok (cont (β := types.TribeType × DotNetRandom)
        (rng', best, climate, Usize.wrapping_add i 1#usize)) ⦃ _ ⦄
      exact (WP.spec_ok _).mpr ⟨valid', hd⟩
  · simpa only [hi, ite_false, WP.spec_ok] using valid

private theorem clear_total (p : Plan) (hp : Bounds p) (profile : placement.MapgenProfile)
    (k : I32) :
    v2.terrain.Plan.clear p profile k ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.clear v2.terrain.Plan.clear_loop
  refine loop.spec_decr_nat (fun i : Usize => p.homes.length - i.val)
    (fun _ => True) _ _ _ ?_ trivial
  intro i _
  unfold v2.terrain.Plan.clear_loop.body
  by_cases hi : i < p.homes.len
  · simp only [hi, ite_true]
    apply WP.spec_bind (home_index_total p.homes i hi)
    intro home _
    apply WP.spec_bind (spacing_total profile k home.start.capital p.width (width_pos p hp) true)
    intro blocks _
    split
    · exact (WP.spec_ok _).mpr True.intro
    · simp only [lift, bind_ok, WP.spec_ok]
      exact ⟨True.intro, home_succ p.homes i hi⟩
  · simp only [hi, ite_false, WP.spec_ok]

private theorem biomes_scan (p : Plan) (hp : Bounds p) (f : Fields) (r : DotNetRandom) (hr : PolyfishRandom.Valid r) :
    v2.terrain.Plan.biomes_loop p r f 0#i32 ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold v2.terrain.Plan.biomes_loop
  refine loop.spec_decr_nat (fun (s : DotNetRandom × Fields × I32) =>
    (p.area.val - s.2.2.val).toNat)
    (fun s => PolyfishRandom.Valid s.1 ∧ 0 ≤ s.2.2.val) _ _ _ ?_ ⟨hr, scan_init⟩
  rintro ⟨rng, fields, i⟩ ⟨valid, nonneg⟩
  unfold v2.terrain.Plan.biomes_loop.body
  by_cases hlt : i < p.area
  · simp only [hlt, ite_true]
    have hk := scan_key p i nonneg hlt
    have advance := scan_succ p hp i hk
    apply WP.spec_bind (slot_total p hp i hk)
    intro slot _
    refine WP.spec_bind (Pₘ := fun z : DotNetRandom × Fields =>
      PolyfishRandom.Valid z.1) ?_ ?_
    · split
      · apply WP.spec_bind (reserved_total p i)
        intro reserved _
        split
        · apply WP.spec_bind (affinity_total p hp i rng valid)
          rintro ⟨climate, next⟩ hnext
          apply WP.spec_bind (PolyfishRandom.internal_sample_bounds next hnext)
          rintro ⟨roll, next'⟩ ⟨_, _, hnext'⟩
          apply WP.spec_bind (rem_total roll 10000#i32 (by decide))
          intro chance _
          apply WP.spec_bind (climate_total climate chance)
          intro dry _
          apply WP.spec_bind (surface_total p hp i hk dry)
          intro ground _
          simp only [lift, bind_ok]
          refine WP.spec_bind (Pₘ := fun z : DotNetRandom × Feature =>
            PolyfishRandom.Valid z.1) ?_ ?_
          · repeat' first | split | simp only [bind_ok] | exact (WP.spec_ok _).mpr hnext'
          · rintro ⟨next'', feature⟩ hnext''
            apply WP.spec_bind (Array.update_spec fields _
              { ground, climate, feature } (fields_index p hp fields i hk))
            intro fields' _
            exact (WP.spec_ok _).mpr hnext''
        · exact (WP.spec_ok _).mpr valid
      · exact (WP.spec_ok _).mpr valid
    · rintro ⟨rng', fields'⟩ valid'
      simp only [lift, bind_ok]
      change ok (cont (β := Fields × DotNetRandom)
        (rng', fields', I32.wrapping_add i 1#i32)) ⦃ _ ⦄
      exact (WP.spec_ok _).mpr ⟨⟨valid', advance.1⟩, advance.2⟩
  · simpa only [hlt, ite_false, WP.spec_ok] using valid

theorem biomes_total (p : Plan) (hp : Bounds p) (r : DotNetRandom) (h : PolyfishRandom.Valid r) :
    v2.terrain.Plan.biomes p r ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold v2.terrain.Plan.biomes
  exact biomes_scan p hp _ r h

private theorem can_settle_scan (p : Plan) (hp : Bounds p) (f : Fields) (profile : placement.MapgenProfile)
    (k : I32) :
    v2.terrain.Plan.can_settle_loop0 p.width p.area p.last p.homes p.capitals p.symmetric
      p.lights p.kind f profile k 0#i32 ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.can_settle_loop0
  refine loop.spec_decr_nat (fun (i : I32) => (p.area.val - i.val).toNat)
    (fun i => 0 ≤ i.val) _ _ _ ?_ scan_init
  intro i hi
  simp only [v2.terrain.Plan.can_settle_loop0.body]
  by_cases hlt : i < p.area
  · simp only [hlt, ite_true]
    have hk := scan_key p i hi hlt
    have advance := scan_succ p hp i hk
    apply WP.spec_bind (slot_total p hp i hk)
    intro slot hslot
    simp only [lift, bind_ok]
    apply WP.spec_bind (array_index_total p hp f slot hslot)
    intro plot _
    cases plot.feature <;> simp only [bind_ok, Bool.false_eq_true, ite_false, ite_true, WP.spec_ok]
    all_goals (try exact advance)
    apply WP.spec_bind (spacing_total profile k i p.width (width_pos p hp) false)
    intro blocks _
    split
    · exact (WP.spec_ok _).mpr True.intro
    · simpa only [lift, bind_ok, WP.spec_ok] using advance
  · simp only [hlt, ite_false, WP.spec_ok]

private theorem settle_terrain_total (p : Plan) (hp : Bounds p) (f : Fields) (profile : placement.MapgenProfile)
    (k : I32) (hk : Key p k) (next : Result Bool) (hnext : next ⦃ _ => True ⦄) :
    (do
      let plot ← Array.index_usize f (IScalar.hcast .Usize k)
      let openGround ← match plot.ground with
        | .None => ok false
        | .Water => ok false
        | .Ocean => ok false
        | .Field => ok true
        | .Mountain => ok false
        | .Forest => ok true
        | .Ice => ok false
        | .Wetland => ok false
        | .Mangrove => ok false
        | .Fog => ok false
      if openGround then
        let clear ← v2.terrain.Plan.clear p profile k
        if clear then next else ok false
      else ok false) ⦃ _ => True ⦄ := by
  apply WP.spec_bind (array_index_total p hp f k hk)
  intro plot _
  refine WP.spec_bind (Pₘ := fun _ : Bool => True) ?_ ?_
  · cases plot.ground <;> exact (WP.spec_ok _).mpr True.intro
  intro openGround _
  split
  · apply WP.spec_bind (clear_total p hp profile k)
    intro clear _
    split
    · exact hnext
    · exact (WP.spec_ok _).mpr True.intro
  · exact (WP.spec_ok _).mpr True.intro

private theorem eligible_total (p : Plan) (hp : Bounds p) (profile : placement.MapgenProfile)
    (k : I32) (seeded : Bool) : v2.terrain.Plan.eligible p profile k seeded ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.eligible
  have position : coords.Coords.from_index k p.width ⦃ _ => True ⦄ := by
    unfold coords.Coords.from_index
    have hw := width_pos p hp
    apply WP.spec_bind (rem_total k p.width (by omega))
    intro x _
    apply WP.spec_bind (div_total k p.width hw)
    intro y _
    exact (WP.spec_ok _).mpr True.intro
  refine WP.spec_bind (Pₘ := fun z : types.MapType × Bool => p.kind = z.1) ?_ ?_
  · cases p.kind <;> exact (WP.spec_ok _).mpr rfl
  rintro ⟨kind, dry⟩ same
  change p.kind = kind at same
  subst kind
  change (if dry then _ else _) ⦃ _ ⦄
  split
  · exact edges_total profile k p.width (width_pos p hp)
  · apply WP.spec_bind position
    intro pos _
    simp only [lift, bind_ok]
    split
    · exact (WP.spec_ok _).mpr True.intro
    split
    · exact (WP.spec_ok _).mpr True.intro
    split
    · exact (WP.spec_ok _).mpr True.intro
    split
    · exact (WP.spec_ok _).mpr True.intro
    split
    · exact seeded_total p pos
    refine WP.spec_bind (Pₘ := fun _ : Bool => True) ?_ ?_
    · cases p.kind <;> exact (WP.spec_ok _).mpr True.intro
    · intro _ _
      exact (WP.spec_ok _).mpr True.intro

private theorem can_settle_total (p : Plan) (hp : Bounds p) (f : Fields) (profile : placement.MapgenProfile)
    (k : I32) (hk : Key p k) (seeded : Bool) :
    v2.terrain.Plan.can_settle p f profile k seeded ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.can_settle
  apply WP.spec_bind (slot_total p hp k hk)
  intro slot _
  split
  · exact (WP.spec_ok _).mpr True.intro
  · apply WP.spec_bind (eligible_total p hp profile k seeded)
    intro edge _
    split
    · apply WP.spec_bind (reserved_total p k)
      intro reserved _
      cases reserved with
      | some _ => exact (WP.spec_ok _).mpr True.intro
      | none =>
        simp only [core.option.Option.is_some, Option.isSome, Bool.false_eq_true, ite_false,
          lift, bind_ok]
        have hrest := settle_terrain_total p hp f profile k hk _ (can_settle_scan p hp f profile k)
        split
        · split
          · apply WP.spec_bind (spacing_total profile k (I32.wrapping_sub p.last k) p.width
              (width_pos p hp) false)
            intro blocks _
            split
            · exact (WP.spec_ok _).mpr True.intro
            · exact hrest
          · exact hrest
        · exact hrest
    · exact (WP.spec_ok _).mpr True.intro

private theorem pack_total (p : Plan) (hp : Bounds p) (f : Fields) (profile : placement.MapgenProfile)
    (o : Order) (ho : Good p o) (seeded : Bool) :
    v2.terrain.Plan.pack p f profile o seeded ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.pack v2.terrain.Plan.pack_loop
  refine loop.spec_decr_nat (fun (s : Fields × I32) => (p.area.val - s.2.val).toNat)
    (fun s => 0 ≤ s.2.val) _ _ _ ?_ scan_init
  rintro ⟨fields, i⟩ nonneg
  simp only [v2.terrain.Plan.pack_loop.body]
  by_cases hlt : i < p.area
  · simp only [hlt, ite_true]
    have hk := scan_key p i nonneg hlt
    have advance := scan_succ p hp i hk
    apply WP.spec_bind (at_total p hp o i ho hk)
    intro key hkey
    apply WP.spec_bind (can_settle_total p hp fields profile key hkey seeded)
    intro can _
    refine WP.spec_bind (Pₘ := fun _ : Fields => True) ?_ ?_
    · split
      · simpa only [lift, bind_ok] using village_write_total fields _ (index_lt p hp key hkey)
      · exact (WP.spec_ok _).mpr True.intro
    · intro fields' _
      simpa only [lift, bind_ok, WP.spec_ok] using advance
  · simp only [hlt, ite_false, WP.spec_ok]

theorem villages_total (p : Plan) (hp : Bounds p) (f : Fields) (profile : placement.MapgenProfile)
    (r : DotNetRandom) (h : PolyfishRandom.Valid r) :
    v2.terrain.Plan.villages p f profile r ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold v2.terrain.Plan.villages
  have sequential : Good p { offset := 0#i32, stride := 1#i32 } := by
    have := hp.size.1
    change 0 ≤ (0 : Int) ∧ 0 < p.area.val ∧ 1 ≤ (1 : Int) ∧ 1 ≤ (541 : Int)
    omega
  refine WP.spec_bind (Pₘ := fun z : types.MapType × Bool => p.kind = z.1) ?_ ?_
  · cases p.kind <;> exact (WP.spec_ok _).mpr rfl
  rintro ⟨kind, dry⟩ same
  change p.kind = kind at same
  subst kind
  refine WP.spec_bind (Pₘ := fun _ : Fields => True) ?_ ?_
  · split
    · exact (WP.spec_ok _).mpr True.intro
    · exact pack_total p hp f profile _ sequential true
  · intro fields _
    apply WP.spec_bind (draw_total p hp r h)
    rintro ⟨o, next⟩ ⟨ho, hnext⟩
    apply WP.spec_bind (pack_total p hp fields profile o ho false)
    intro fields' _
    exact (WP.spec_ok _).mpr hnext

#print axioms biomes_total
#print axioms villages_total
#print axioms ruins_total

end V2
