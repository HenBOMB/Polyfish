import TinyCore

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen polyfish.mapgen.v2 polyfish.dotnet_rng

namespace Tiny
set_option maxHeartbeats 300000
set_option maxRecDepth 4000

private theorem width11 : WIDTH = 11#i32 := by unfold WIDTH; rfl

private theorem rem_total (a b : I32) (hb : b.val ≠ 0) :
    (a % b) ⦃ _ => True ⦄ :=
  WP.spec_mono (I32.rem_spec a hb) (by simp)

private theorem div11_total (a : I32) :
    (a / WIDTH) ⦃ _ => True ⦄ := by
  apply WP.spec_mono (I32.div_spec (x := a) (y := WIDTH) _ _) <;>
    simp [width11]

private theorem rem11_total (a : I32) :
    (a % WIDTH) ⦃ _ => True ⦄ := rem_total a WIDTH (by rw [width11]; decide)

private theorem abs_total (a : I32) :
    functions.get_chebyshev_distance.abs a ⦃ _ => True ⦄ := by
  unfold functions.get_chebyshev_distance.abs
  split <;> simp only [WP.spec_ok]

private theorem cheby_total (a b : I32) :
    functions.get_chebyshev_distance a b WIDTH ⦃ _ => True ⦄ := by
  unfold functions.get_chebyshev_distance
  apply WP.spec_bind (rem11_total a)
  intro ax _
  apply WP.spec_bind (div11_total a)
  intro ay _
  apply WP.spec_bind (rem11_total b)
  intro bx _
  apply WP.spec_bind (div11_total b)
  intro by' _
  simp only [lift, bind_ok]
  apply WP.spec_bind (abs_total _)
  intro dx _
  apply WP.spec_bind (abs_total _)
  intro dy _
  simp only [WP.spec_ok]

private theorem edges_total (p : placement.MapgenProfile) (k : I32) :
    p.village_edge_allows k WIDTH ⦃ _ => True ⦄ := by
  unfold placement.MapgenProfile.village_edge_allows
  apply WP.spec_bind (rem11_total k)
  intro x _
  apply WP.spec_bind (div11_total k)
  intro y _
  simp only [lift, bind_ok]
  cases p <;> dsimp only
  all_goals (try split)
  all_goals simp only [WP.spec_ok]

private theorem spacing_total (p : placement.MapgenProfile) (k s : I32) (c : Bool) :
    p.blocks_village k s WIDTH c ⦃ _ => True ⦄ := by
  unfold placement.MapgenProfile.blocks_village
  apply WP.spec_bind (cheby_total k s)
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

private theorem scan_key (i : I32) (h : 0 ≤ i.val) (hlt : i < 121#i32) : Key i :=
  ⟨h, hlt⟩

private theorem scan_succ (i : I32) (hi : Key i) :
    0 ≤ (I32.wrapping_add i 1#i32).val ∧
      (121 - (I32.wrapping_add i 1#i32).val).toNat < (121 - i.val).toNat := by
  rw [succ_key i hi]
  obtain ⟨_, _⟩ := hi
  omega

private theorem fields_index (f : Fields) (k : I32) (hk : Key k) :
    (IScalar.hcast .Usize k).val < f.length := by
  simpa only [Array.length_eq] using index_lt k hk

private theorem array_index_total (f : Fields) (k : I32) (hk : Key k) :
    Array.index_usize f (IScalar.hcast .Usize k) ⦃ _ => True ⦄ :=
  WP.spec_mono (Array.index_usize_spec f _ (fields_index f k hk)) (by simp)

private theorem village_write_total (f : Fields) (i : Usize) (hi : i.val < (121#usize).val) :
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

private theorem can_ruin_scan (p : Plan) (f : Fields) (k : I32) :
    v2.terrain.Plan.can_ruin_loop p f k 0#i32 ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.can_ruin_loop
  refine loop.spec_decr_nat (fun (i : I32) => (121 - i.val).toNat)
    (fun i => 0 ≤ i.val) _ _ _ ?_ scan_init
  intro i hi
  simp only [v2.terrain.Plan.can_ruin_loop.body, area, bind_ok]
  by_cases hlt : i < 121#i32
  · simp only [hlt, ite_true]
    have hk := scan_key i hi hlt
    have advance := scan_succ i hk
    apply WP.spec_bind (cheby_total k i)
    intro d _
    split
    · apply WP.spec_bind (read_total p f i hk)
      intro plot _
      cases plot.feature <;> simp only [bind_ok, Bool.false_eq_true, ite_false,
        ite_true, lift, WP.spec_ok] <;> exact advance
    · simpa only [lift, bind_ok, WP.spec_ok] using advance
  · simp only [hlt, ite_false, WP.spec_ok]

private theorem can_ruin_total (p : Plan) (f : Fields) (k : I32) (hk : Key k) :
    v2.terrain.Plan.can_ruin p f k ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.can_ruin
  apply WP.spec_bind (slot_total p k hk)
  intro slot _
  split
  · exact (WP.spec_ok _).mpr True.intro
  · apply WP.spec_bind (read_total p f k hk)
    intro plot _
    cases plot.feature <;> simp only [bind_ok, Bool.false_eq_true, ite_false, ite_true, WP.spec_ok]
    exact can_ruin_scan p f k

private theorem ruins_scan (p : Plan) (f : Fields) (o : Order) (ho : Good o) (n : I32) :
    v2.terrain.Plan.ruins_loop p.first p.second p.symmetric p.lights f o 0#i32 n
      ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.ruins_loop
  refine loop.spec_decr_nat (fun (s : Fields × I32 × I32) => (121 - s.2.1.val).toNat)
    (fun s => 0 ≤ s.2.1.val) _ _ _ ?_ scan_init
  rintro ⟨fields, i, remaining⟩ hi
  simp only [v2.terrain.Plan.ruins_loop.body, area, bind_ok]
  by_cases hlt : i < 121#i32
  · simp only [hlt, ite_true]
    split
    · have hk := scan_key i hi hlt
      have advance := scan_succ i hk
      apply WP.spec_bind (at_total o i ho hk)
      intro key hkey
      apply WP.spec_bind (can_ruin_total p fields key hkey)
      intro can _
      refine WP.spec_bind (Pₘ := fun _ : Fields × I32 => True) ?_ ?_
      · split
        · simp only [lift, bind_ok]
          apply WP.spec_bind (Array.index_mut_usize_spec fields _ (fields_index fields key hkey))
          rintro ⟨plot, back⟩ _
          exact (WP.spec_ok _).mpr True.intro
        · exact (WP.spec_ok _).mpr True.intro
      · rintro ⟨fields', n'⟩ _
        simp only [lift, bind_ok]
        change ok (cont (β := Fields) (fields', I32.wrapping_add i 1#i32, n')) ⦃ _ ⦄
        exact (WP.spec_ok _).mpr advance
    · simp only [WP.spec_ok]
  · simp only [hlt, ite_false, WP.spec_ok]

theorem ruins_total (p : Plan) (f : Fields) (r : DotNetRandom) (h : PolyfishRandom.Valid r) :
    v2.terrain.Plan.ruins p f r ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold v2.terrain.Plan.ruins
  apply WP.spec_bind (draw_total r h)
  rintro ⟨o, next⟩ ⟨ho, hnext⟩
  have hn : (if p.symmetric then ok 2#i32 else ok 4#i32) ⦃ _ => True ⦄ := by
    split <;> exact (WP.spec_ok _).mpr True.intro
  apply WP.spec_bind hn
  intro n _
  apply WP.spec_bind (ruins_scan p f o ho n)
  intro fields _
  exact (WP.spec_ok _).mpr hnext

private theorem biomes_scan (p : Plan) (f : Fields) (r : DotNetRandom) (hr : PolyfishRandom.Valid r) :
    v2.terrain.Plan.biomes_loop p r f 0#i32 ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold v2.terrain.Plan.biomes_loop
  refine loop.spec_decr_nat (fun (s : Plan × DotNetRandom × Fields × I32) =>
    (121 - s.2.2.2.val).toNat)
    (fun s => PolyfishRandom.Valid s.2.1 ∧ 0 ≤ s.2.2.2.val) _ _ _ ?_ ⟨hr, scan_init⟩
  rintro ⟨plan, rng, fields, i⟩ ⟨valid, nonneg⟩
  simp only [v2.terrain.Plan.biomes_loop.body, area, bind_ok]
  by_cases hlt : i < 121#i32
  · simp only [hlt, ite_true]
    have hk := scan_key i nonneg hlt
    have advance := scan_succ i hk
    apply WP.spec_bind (slot_total plan i hk)
    intro slot _
    refine WP.spec_bind (Pₘ := fun z : Plan × DotNetRandom × Fields =>
      PolyfishRandom.Valid z.2.1) ?_ ?_
    · split
      · apply WP.spec_bind (reserved_total plan i)
        intro reserved _
        split
        · apply WP.spec_bind (cheby_total i plan.first.start.capital)
          intro a _
          apply WP.spec_bind (cheby_total i plan.second.start.capital)
          intro b _
          apply WP.spec_bind (PolyfishRandom.internal_sample_bounds rng valid)
          rintro ⟨roll, next⟩ ⟨_, _, hnext⟩
          apply WP.spec_bind (rem_total roll 4#i32 (by decide))
          intro drift _
          simp only [lift, bind_ok]
          refine WP.spec_bind (Pₘ := fun _ : types.TribeType => True) ?_ ?_
          · split <;> exact (WP.spec_ok _).mpr True.intro
          intro climate _
          apply WP.spec_bind (PolyfishRandom.internal_sample_bounds next hnext)
          rintro ⟨roll', next'⟩ ⟨_, _, hnext'⟩
          apply WP.spec_bind (rem_total roll' 10000#i32 (by decide))
          intro chance _
          apply WP.spec_bind (climate_total climate chance)
          intro ground _
          refine WP.spec_bind (Pₘ := fun z : DotNetRandom × Feature =>
            PolyfishRandom.Valid z.1) ?_ ?_
          · split
            · refine WP.spec_bind (Pₘ := fun _ : Bool => True) ?_ ?_
              · split <;> exact (WP.spec_ok _).mpr True.intro
              · intro corner _
                cases corner <;> simp only [Bool.false_eq_true, ite_false, ite_true,
                  bind_ok, WP.spec_ok] <;> exact hnext'
            · exact (WP.spec_ok _).mpr hnext'
          · rintro ⟨next'', feature⟩ hnext''
            apply WP.spec_bind (Array.update_spec fields _
              { ground, climate, feature } (fields_index fields i hk))
            intro fields' _
            exact (WP.spec_ok _).mpr hnext''
        · exact (WP.spec_ok _).mpr valid
      · exact (WP.spec_ok _).mpr valid
    · rintro ⟨plan', rng', fields'⟩ valid'
      simp only [lift, bind_ok]
      change ok (cont (β := Fields × DotNetRandom)
        (plan', rng', fields', I32.wrapping_add i 1#i32)) ⦃ _ ⦄
      exact (WP.spec_ok _).mpr ⟨⟨valid', advance.1⟩, advance.2⟩
  · simpa only [hlt, ite_false, WP.spec_ok] using valid

theorem biomes_total (p : Plan) (r : DotNetRandom) (h : PolyfishRandom.Valid r) :
    v2.terrain.Plan.biomes p r ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold v2.terrain.Plan.biomes
  exact biomes_scan p _ r h

private theorem can_settle_scan (p : Plan) (f : Fields) (profile : placement.MapgenProfile)
    (k : I32) :
    v2.terrain.Plan.can_settle_loop0 p.first.tribe p.first.start.capital p.first.start.first
      p.first.start.second p.first.start.terrain p.first.start.resource p.first.start.count
      p.second.tribe p.second.start.capital p.second.start.first p.second.start.second
      p.second.start.terrain p.second.start.resource p.second.start.count p.symmetric p.lights
      f profile k 0#i32 ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.can_settle_loop0
  refine loop.spec_decr_nat (fun (i : I32) => (121 - i.val).toNat)
    (fun i => 0 ≤ i.val) _ _ _ ?_ scan_init
  intro i hi
  simp only [v2.terrain.Plan.can_settle_loop0.body, area, bind_ok]
  by_cases hlt : i < 121#i32
  · simp only [hlt, ite_true]
    have hk := scan_key i hi hlt
    have advance := scan_succ i hk
    apply WP.spec_bind (slot_total p i hk)
    intro slot hslot
    simp only [lift, bind_ok]
    apply WP.spec_bind (array_index_total f slot hslot)
    intro plot _
    cases plot.feature <;> simp only [bind_ok, Bool.false_eq_true, ite_false, ite_true, WP.spec_ok]
    all_goals (try exact advance)
    apply WP.spec_bind (spacing_total profile k i false)
    intro blocks _
    split
    · exact (WP.spec_ok _).mpr True.intro
    · simpa only [lift, bind_ok, WP.spec_ok] using advance
  · simp only [hlt, ite_false, WP.spec_ok]

private theorem settle_terrain_total (p : Plan) (f : Fields) (profile : placement.MapgenProfile)
    (k : I32) (hk : Key k) (next : Result Bool) (hnext : next ⦃ _ => True ⦄) :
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
        let blocksFirst ← profile.blocks_village k p.first.start.capital WIDTH true
        if blocksFirst then ok false
        else
          let blocksSecond ← profile.blocks_village k p.second.start.capital WIDTH true
          if blocksSecond then ok false else next
      else ok false) ⦃ _ => True ⦄ := by
  apply WP.spec_bind (array_index_total f k hk)
  intro plot _
  refine WP.spec_bind (Pₘ := fun _ : Bool => True) ?_ ?_
  · cases plot.ground <;> exact (WP.spec_ok _).mpr True.intro
  intro openGround _
  split
  · apply WP.spec_bind (spacing_total profile k p.first.start.capital true)
    intro blocksFirst _
    split
    · exact (WP.spec_ok _).mpr True.intro
    · apply WP.spec_bind (spacing_total profile k p.second.start.capital true)
      intro blocksSecond _
      split
      · exact (WP.spec_ok _).mpr True.intro
      · exact hnext
  · exact (WP.spec_ok _).mpr True.intro

private theorem can_settle_total (p : Plan) (f : Fields) (profile : placement.MapgenProfile)
    (k : I32) (hk : Key k) :
    v2.terrain.Plan.can_settle p f profile k ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.can_settle
  apply WP.spec_bind (slot_total p k hk)
  intro slot _
  split
  · exact (WP.spec_ok _).mpr True.intro
  · apply WP.spec_bind (edges_total profile k)
    intro edge _
    split
    · apply WP.spec_bind (reserved_total p k)
      intro reserved _
      cases reserved with
      | some _ => exact (WP.spec_ok _).mpr True.intro
      | none =>
        simp only [core.option.Option.is_some, Option.isSome, Bool.false_eq_true, ite_false,
          lastKey, lift, bind_ok]
        have hrest := settle_terrain_total p f profile k hk _ (can_settle_scan p f profile k)
        split
        · split
          · apply WP.spec_bind (spacing_total profile k (I32.wrapping_sub 120#i32 k) false)
            intro blocks _
            split
            · exact (WP.spec_ok _).mpr True.intro
            · exact hrest
          · exact hrest
        · exact hrest
    · exact (WP.spec_ok _).mpr True.intro

private theorem villages_scan (p : Plan) (f : Fields) (profile : placement.MapgenProfile)
    (o : Order) (ho : Good o) :
    v2.terrain.Plan.villages_loop p f profile o 0#i32
      ⦃ _ => True ⦄ := by
  unfold v2.terrain.Plan.villages_loop
  refine loop.spec_decr_nat (fun (s : Fields × I32) => (121 - s.2.val).toNat)
    (fun s => 0 ≤ s.2.val) _ _ _ ?_ scan_init
  rintro ⟨fields, i⟩ nonneg
  simp only [v2.terrain.Plan.villages_loop.body, area, bind_ok]
  by_cases hlt : i < 121#i32
  · simp only [hlt, ite_true]
    have hk := scan_key i nonneg hlt
    have advance := scan_succ i hk
    apply WP.spec_bind (at_total o i ho hk)
    intro key hkey
    apply WP.spec_bind (can_settle_total p fields profile key hkey)
    intro can _
    refine WP.spec_bind (Pₘ := fun _ : Fields => True) ?_ ?_
    · split
      · simpa only [lift, bind_ok] using village_write_total fields _ (index_lt key hkey)
      · exact (WP.spec_ok _).mpr True.intro
    · intro fields' _
      simpa only [lift, bind_ok, WP.spec_ok] using advance
  · simp only [hlt, ite_false, WP.spec_ok]

theorem villages_total (p : Plan) (f : Fields) (profile : placement.MapgenProfile)
    (r : DotNetRandom) (h : PolyfishRandom.Valid r) :
    v2.terrain.Plan.villages p f profile r ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold v2.terrain.Plan.villages
  apply WP.spec_bind (draw_total r h)
  rintro ⟨o, next⟩ ⟨ho, hnext⟩
  apply WP.spec_bind (villages_scan p f profile o ho)
  intro fields _
  exact (WP.spec_ok _).mpr hnext

#print axioms biomes_total
#print axioms villages_total
#print axioms ruins_total

end Tiny
