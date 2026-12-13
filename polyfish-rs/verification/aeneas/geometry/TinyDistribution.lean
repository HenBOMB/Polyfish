import TinyCore
import QuotaProof

open Aeneas Aeneas.Std Result ControlFlow
open polyfish polyfish.mapgen polyfish.dotnet_rng polyfish.types

namespace Tiny
open v2
open v2.distribution

set_option maxHeartbeats 2000000

private theorem div_total (x : I32) {n : I32} (hn : 1 < n.val) :
    (x / n) ⦃ _ => True ⦄ := by
  exact WP.spec_mono (I32.div_spec (x := x) (y := n) (by omega) (by omega)) (fun _ _ => trivial)

private theorem rem_total (x : I32) {n : I32} (hn : 0 < n.val) :
    (x % n) ⦃ _ => True ⦄ := by
  exact WP.spec_mono (I32.rem_spec x (y := n) (by omega)) (fun _ _ => trivial)

private theorem chance_total (res : ResourceType) (tribe : TribeType) (inner : Bool) :
    chance res tribe inner ⦃ _ => True ⦄ := by
  unfold chance
  have hdiv (a : I32) := div_total a (n := 10#i32) (by decide)
  cases res <;> cases inner <;> simp only [Bool.false_eq_true, ite_false, ite_true, bind_ok, lift]
  all_goals first
    | exact hdiv _
    | cases tribe <;> simp only [bind_ok] <;> exact hdiv _

private theorem threshold_total (kind : ResourceType) (tribe : TribeType)
    (inner : Bool) (blocked : ResourceType) :
    threshold kind tribe inner blocked ⦃ _ => True ⦄ := by
  simp only [threshold, ResourceType.Insts.CoreCmpPartialEqResourceType.eq, bind_ok]
  split
  · exact (WP.spec_ok _).2 trivial
  · exact chance_total kind tribe inner

private theorem roll_total (ground : TerrainType) (tribe : TribeType) (inner : Bool)
    (blocked : ResourceType) (sample : I32) :
    roll ground tribe inner blocked sample ⦃ _ => True ⦄ := by
  unfold roll
  cases ground <;> try exact (WP.spec_ok _).2 trivial
  · apply WP.spec_bind (threshold_total .Fish tribe inner blocked)
    intro _ _
    split <;> exact (WP.spec_ok _).2 trivial
  · cases tribe <;> simp only [bind_ok, Bool.false_eq_true, ite_false, ite_true]
    all_goals
      apply WP.spec_bind (threshold_total .Fruit _ inner blocked)
      intro fruit _
      split
      · exact (WP.spec_ok _).2 trivial
      · apply WP.spec_bind (threshold_total _ _ inner blocked)
        intro farmChance _
        simp only [lift, bind_ok]
        split <;> exact (WP.spec_ok _).2 trivial
  · apply WP.spec_bind (threshold_total .Metal tribe inner blocked)
    intro _ _
    split <;> exact (WP.spec_ok _).2 trivial
  · apply WP.spec_bind (threshold_total .Game tribe inner blocked)
    intro _ _
    split <;> exact (WP.spec_ok _).2 trivial

private theorem primary_total (tribe : TribeType) :
    primary tribe ⦃ _ => True ⦄ := by
  cases tribe <;> exact (WP.spec_ok _).2 trivial

private theorem fallback_total (tribe : TribeType) :
    fallback tribe ⦃ _ => True ⦄ := by
  unfold fallback
  apply WP.spec_bind (primary_total tribe)
  intro resource _
  cases resource <;> exact (WP.spec_ok _).2 trivial

private theorem matches_total (f : Feature) (res : ResourceType) :
    matches_resource f res ⦃ _ => True ⦄ := by
  cases f <;> exact (WP.spec_ok _).2 trivial

private theorem terrain_eq_total (a b : TerrainType) :
    TerrainType.Insts.CoreCmpPartialEqTerrainType.eq a b ⦃ _ => True ⦄ :=
  (WP.spec_ok _).2 trivial

private theorem abs_total (x : I32) :
    functions.get_chebyshev_distance.abs x ⦃ _ => True ⦄ := by
  unfold functions.get_chebyshev_distance.abs
  split <;> exact (WP.spec_ok _).2 trivial

private theorem distance_total (a b : I32) :
    functions.get_chebyshev_distance a b WIDTH ⦃ _ => True ⦄ := by
  unfold functions.get_chebyshev_distance
  rw [WIDTH]
  apply WP.spec_bind (rem_total a (n := 11#i32) (by decide))
  intro ax _
  apply WP.spec_bind (div_total a (n := 11#i32) (by decide))
  intro ay _
  apply WP.spec_bind (rem_total b (n := 11#i32) (by decide))
  intro bx _
  apply WP.spec_bind (div_total b (n := 11#i32) (by decide))
  intro by' _
  simp only [lift, bind_ok]
  apply WP.spec_bind (abs_total _)
  intro dx _
  apply WP.spec_bind (abs_total _)
  intro dy _
  exact (WP.spec_ok _).2 trivial

private theorem distance_on_board (a b : I32) (ha : Key a) (hb : Key b) :
    functions.get_chebyshev_distance a b WIDTH ⦃ _ => True ⦄ := by
  have hw : 0 < WIDTH.val ∧ WIDTH.val ≤ 30 := by rw [WIDTH]; decide
  have hk (k : I32) (h : Key k) : QuotaProof.on_board WIDTH k := by
    unfold QuotaProof.on_board
    rw [WIDTH]
    exact h
  exact WP.spec_mono (QuotaProof.distance_spec a b WIDTH hw (hk a ha) (hk b hb))
    (fun _ _ => trivial)

private def steps_remaining (key : I32) : Nat := (121 - key.val).toNat

private theorem current_key (i : I32) (hl : 0 ≤ i.val) (hu : i < 121#i32) : Key i := by
  exact ⟨hl, (IScalar.lt_equiv i 121#i32).mp hu⟩

private theorem zero_key : 0 ≤ (0#i32).val := by decide

private theorem next_key (i : I32) (hi : Key i) :
    0 ≤ (I32.wrapping_add i 1#i32).val ∧ steps_remaining (I32.wrapping_add i 1#i32) < steps_remaining i := by
  have hn := succ_key i hi
  obtain ⟨hl, hu⟩ := hi
  unfold steps_remaining
  omega

private theorem index_mut_total (f : Fields) (k : I32) (hk : Key k) :
    f.index_mut_usize (IScalar.hcast .Usize k) ⦃ _ => True ⦄ := by
  refine WP.spec_mono (Std.Array.index_mut_usize_spec f _ (by simpa using index_lt k hk)) ?_
  intro _ _
  trivial

private theorem index_total (f : Fields) (k : I32) (hk : Key k) :
    f.index_usize (IScalar.hcast .Usize k) ⦃ _ => True ⦄ := by
  refine WP.spec_mono (Std.Array.index_usize_spec f _ (by simpa using index_lt k hk)) ?_
  intro _ _
  trivial

private theorem allowance_total (p : v2.Plan) (f : Fields) (center : I32)
    (kind : ResourceType) (hc : Key center) :
    distribution.Plan.allowance p f center kind ⦃ _ => True ⦄ := by
  simp only [distribution.Plan.allowance, lift, bind_ok, distribution.Plan.allowance_loop]
  refine loop.spec_decr_nat (fun z : I32 × I32 => steps_remaining z.2)
    (fun z => 0 ≤ z.2.val) _ _ _ ?_ zero_key
  rintro ⟨allowance, key⟩ hkey
  simp only [distribution.Plan.allowance_loop.body, area, bind_ok]
  by_cases hlt : key < 121#i32
  · simp only [hlt, ite_true]
    have hk := current_key key hkey hlt
    have hn := next_key key hk
    apply WP.spec_bind (distance_on_board center key hc hk)
    intro distance _
    refine WP.spec_bind (Pₘ := fun _ : I32 => True) ?_ ?_
    · split
      · apply WP.spec_bind (read_total p f key hk)
        intro plot _
        apply WP.spec_bind (matches_total plot.feature kind)
        intro _ _
        split <;> exact (WP.spec_ok _).2 trivial
      · exact (WP.spec_ok _).2 trivial
    · intro _ _
      simpa only [lift, bind_ok, WP.spec_ok] using hn
  · simp only [hlt, ite_false, WP.spec_ok]

private theorem pure_ite {α : Type} (c : Prop) [Decidable c] (a b : α) :
    (if c then ok a else ok b) ⦃ _ => True ⦄ := by
  split <;> exact (WP.spec_ok _).2 trivial

private theorem scatter_plot_total (p : v2.Plan) (fields : Fields) (rng : DotNetRandom)
    (left center key : I32) (tribe : TribeType) (radius : I32) (kind : ResourceType)
    (cost : I32) (hc : Key center) (hk : Key key) (hr : PolyfishRandom.Valid rng) :
    (do
      let distance ← functions.get_chebyshev_distance center key WIDTH
      if distance ≤ radius then
        let plot ← p.read fields key
        let empty ← match plot.feature with
          | Feature.Empty => ok true
          | Feature.Village => ok false
          | Feature.Resource _ => ok false
          | Feature.Ruin => ok false
          | Feature.Lighthouse => ok false
        if empty then
          let (raw, next) ← rng.internal_sample
          let sample ← raw % 1000#i32
          let blocked ← if left < cost then ok kind else ok ResourceType.None
          let feature ← roll plot.ground tribe (radius = 1#i32) blocked sample
          let matched ← matches_resource feature kind
          let left' ← if matched then ok (I32.wrapping_sub left cost) else ok left
          let slot ← p.slot key
          let (old, update) ← fields.index_mut_usize (IScalar.hcast .Usize slot)
          ok (update { old with feature := feature }, next, left')
        else ok (fields, rng, left)
      else ok (fields, rng, left))
      ⦃ z => PolyfishRandom.Valid z.2.1 ⦄ := by
  apply WP.spec_bind (distance_on_board center key hc hk)
  intro distance _
  by_cases hdist : distance ≤ radius
  · simp only [hdist, ite_true]
    apply WP.spec_bind (read_total p fields key hk)
    rintro ⟨ground, climate, current⟩ _
    cases current <;> simp only [bind_ok, Bool.false_eq_true, ite_false, ite_true, WP.spec_ok]
    · apply WP.spec_bind (PolyfishRandom.internal_sample_bounds rng hr)
      rintro ⟨sample, r'⟩ ⟨_, _, hr'⟩
      apply WP.spec_bind (rem_total sample (n := 1000#i32) (by decide))
      intro chance _
      apply WP.spec_bind (pure_ite (left < cost) kind ResourceType.None)
      intro blocked _
      apply WP.spec_bind (roll_total ground tribe (radius = 1#i32) blocked chance)
      intro feature _
      apply WP.spec_bind (matches_total feature kind)
      intro matched _
      apply WP.spec_bind (pure_ite (matched = true) (I32.wrapping_sub left cost) left)
      intro left' _
      apply WP.spec_bind (slot_total p key hk)
      intro slot hslot
      apply WP.spec_bind (index_mut_total fields slot hslot)
      rintro ⟨old, update⟩ _
      change (ok (update { old with feature := feature }, r', left')) ⦃ z => PolyfishRandom.Valid z.2.1 ⦄
      exact (WP.spec_ok _).2 hr'
    all_goals exact hr
  · simpa only [hdist, ite_false, WP.spec_ok] using hr

private theorem scatter_total (p : v2.Plan) (f : Fields) (r : DotNetRandom)
    (center : I32) (tribe : TribeType) (radius : I32) (hc : Key center)
    (h : PolyfishRandom.Valid r) :
    distribution.Plan.scatter p f r center tribe radius ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold distribution.Plan.scatter
  refine WP.spec_bind (Pₘ := fun _ : ResourceType => True) ?_ ?_
  · split
    · exact primary_total tribe
    · exact (WP.spec_ok _).2 trivial
  · intro kind _
    simp only [ResourceType.Insts.CoreCmpPartialEqResourceType.eq, bind_ok]
    refine WP.spec_bind (Pₘ := fun _ : I32 => True) ?_ ?_
    · split
      · exact (WP.spec_ok _).2 trivial
      · exact allowance_total p f center kind hc
    · intro allowance _
      unfold distribution.Plan.scatter_loop
      refine loop.spec_decr_nat (fun z : Fields × DotNetRandom × I32 × I32 => steps_remaining z.2.2.2)
        (fun z => PolyfishRandom.Valid z.2.1 ∧ 0 ≤ z.2.2.2.val) _ _ _ ?_ ⟨h, zero_key⟩
      rintro ⟨fields, rng, left, key⟩ ⟨hr, hkey⟩
      simp only [distribution.Plan.scatter_loop.body, area, lastKey, lift, bind_ok]
      by_cases hlt : key < 121#i32
      · simp only [hlt, ite_true]
        have hk := current_key key hkey hlt
        have hn := next_key key hk
        let mirror := I32.wrapping_sub 120#i32 key
        have hm : Key mirror := by
          unfold mirror Key
          rw [mirror_key key hk]
          obtain ⟨_, _⟩ := hk
          omega
        refine WP.spec_bind (Pₘ := fun _ : Bool => True) ?_ ?_
        · split
          · split
            · apply WP.spec_bind (distance_on_board center mirror hc hm)
              intro _ _
              exact (WP.spec_ok _).2 trivial
            · exact (WP.spec_ok _).2 trivial
          · exact (WP.spec_ok _).2 trivial
        · intro shared _
          refine WP.spec_bind (Pₘ := fun z : Fields × DotNetRandom × I32 => PolyfishRandom.Valid z.2.1) ?_ ?_
          · split
            · split
              · simp only [bind_ok]
                exact scatter_plot_total p fields rng left center key tribe radius kind 2#i32 hc hk hr
              · exact (WP.spec_ok _).2 hr
            · simp only [bind_ok]
              exact scatter_plot_total p fields rng left center key tribe radius kind 1#i32 hc hk hr
          · rintro ⟨f', r', left'⟩ hr'
            exact (WP.spec_ok _).2 ⟨⟨hr', hn.1⟩, hn.2⟩
      · simpa only [hlt, ite_false, WP.spec_ok] using hr

theorem resources_total (p : v2.Plan) (f : Fields) (r : DotNetRandom)
    (h : PolyfishRandom.Valid r) :
    v2.distribution.Plan.resources p f r ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold distribution.Plan.resources distribution.Plan.resources_loop
  refine loop.spec_decr_nat (fun z : Fields × DotNetRandom × I32 => steps_remaining z.2.2)
    (fun z => PolyfishRandom.Valid z.2.1 ∧ 0 ≤ z.2.2.val) _ _ _ ?_ ⟨h, zero_key⟩
  rintro ⟨fields, rng, key⟩ ⟨hr, hkey⟩
  simp only [distribution.Plan.resources_loop.body, area, bind_ok]
  by_cases hlt : key < 121#i32
  · simp only [hlt, ite_true]
    have hk := current_key key hkey hlt
    have hn := next_key key hk
    apply WP.spec_bind (read_total p fields key hk)
    rintro ⟨ground, climate, feature⟩ _
    apply WP.spec_bind (slot_total p key hk)
    intro slot _
    refine WP.spec_bind (Pₘ := fun z : Fields × DotNetRandom => PolyfishRandom.Valid z.2) ?_ ?_
    · by_cases hs : slot = key
      · simp only [hs, ite_true]
        cases feature <;> simp only [bind_ok, Bool.false_eq_true, ite_false, ite_true, WP.spec_ok]
        · exact hr
        · apply WP.spec_bind (scatter_total p fields rng key climate 1#i32 hk hr)
          rintro ⟨f', r'⟩ hr'
          exact scatter_total p f' r' key climate 2#i32 hk hr'
        all_goals exact hr
      · simpa only [hs, ite_false, WP.spec_ok] using hr
    · rintro ⟨f', r'⟩ hr'
      simp only [lift, bind_ok]
      exact (WP.spec_ok _).2 ⟨⟨hr', hn.1⟩, hn.2⟩
  · simpa only [hlt, ite_false, WP.spec_ok] using hr

private theorem score_total (p : v2.Plan) (f : Fields) (center : I32) :
    distribution.Plan.score p f center ⦃ _ => True ⦄ := by
  unfold distribution.Plan.score distribution.Plan.score_loop
  refine loop.spec_decr_nat (fun z : I32 × I32 => steps_remaining z.2)
    (fun z => 0 ≤ z.2.val) _ _ _ ?_ zero_key
  rintro ⟨score, key⟩ hkey
  simp only [distribution.Plan.score_loop.body, area, bind_ok]
  by_cases hlt : key < 121#i32
  · simp only [hlt, ite_true]
    have hk := current_key key hkey hlt
    have hn := next_key key hk
    apply WP.spec_bind (distance_total center key)
    intro distance _
    refine WP.spec_bind (Pₘ := fun _ : I32 => True) ?_ ?_
    · split
      · apply WP.spec_bind (read_total p f key hk)
        rintro ⟨ground, climate, feature⟩ _
        cases feature
        case Resource resource =>
          cases resource <;> cases ground <;>
            simp only [lift, bind_ok, Bool.false_eq_true, ite_false, ite_true, WP.spec_ok]
        all_goals
          cases ground <;>
            simp only [lift, bind_ok, Bool.false_eq_true, ite_false, ite_true, WP.spec_ok]
      · exact (WP.spec_ok _).2 trivial
    · intro _ _
      simpa only [lift, bind_ok, WP.spec_ok] using hn
  · simp only [hlt, ite_false, WP.spec_ok]

private theorem inject_total (p : v2.Plan) (f : Fields) (home : Home)
    (gap : I32) (order : Order) (ho : Good order) :
    distribution.Plan.inject p f home gap order ⦃ _ => True ⦄ := by
  unfold distribution.Plan.inject
  apply WP.spec_bind (fallback_total home.tribe)
  rintro ⟨resource, ground⟩ _
  unfold distribution.Plan.inject_loop
  refine loop.spec_decr_nat (fun z : Fields × I32 × I32 => steps_remaining z.2.2)
    (fun z => 0 ≤ z.2.2.val) _ _ _ ?_ zero_key
  rintro ⟨fields, g, step⟩ hstep
  simp only [distribution.Plan.inject_loop.body, area, bind_ok]
  by_cases hlt : step < 121#i32
  · simp only [hlt, ite_true]
    have hk := current_key step hstep hlt
    have hn := next_key step hk
    split
    · apply WP.spec_bind (at_total order step ho hk)
      intro key hkey
      apply WP.spec_bind (distance_total home.start.capital key)
      intro distance _
      refine WP.spec_bind (Pₘ := fun _ : Fields × I32 => True) ?_ ?_
      · split
        · apply WP.spec_bind (read_total p fields key hkey)
          rintro ⟨terrain, climate, feature⟩ _
          apply WP.spec_bind (terrain_eq_total terrain ground)
          intro b _
          split
          · cases feature <;> simp only [bind_ok, Bool.false_eq_true, ite_false, ite_true, WP.spec_ok]
            apply WP.spec_bind (slot_total p key hkey)
            intro slot hslot
            simp only [lift, bind_ok]
            apply WP.spec_bind (index_mut_total fields slot hslot)
            rintro ⟨_, _⟩ _
            exact (WP.spec_ok _).2 trivial
          · exact (WP.spec_ok _).2 trivial
        · exact (WP.spec_ok _).2 trivial
      · rintro ⟨_, _⟩ _
        simp only [lift, bind_ok]
        exact (WP.spec_ok _).2 hn
    · simp only [WP.spec_ok]
  · simp only [hlt, ite_false, WP.spec_ok]

private theorem trim_count_total (p : v2.Plan) (home : Home) (res : ResourceType) :
    distribution.Plan.trim_loop0 p home.start res mapgen.PRIMARY_RESOURCE_CAP 0#i32 ⦃ _ => True ⦄ := by
  unfold distribution.Plan.trim_loop0
  refine loop.spec_decr_nat (fun z : Usize × I32 => steps_remaining z.2)
    (fun z => 0 ≤ z.2.val) _ _ _ ?_ zero_key
  rintro ⟨remaining, key⟩ hkey
  simp only [distribution.Plan.trim_loop0.body, area, bind_ok]
  by_cases hlt : key < 121#i32
  · simp only [hlt, ite_true]
    have hk := current_key key hkey hlt
    have hn := next_key key hk
    apply WP.spec_bind (distance_total home.start.capital key)
    intro distance _
    refine WP.spec_bind (Pₘ := fun _ : Usize => True) ?_ ?_
    · split
      · apply WP.spec_bind (reserved_total p key)
        intro plot _
        cases plot with
        | none => exact (WP.spec_ok _).2 trivial
        | some plot =>
          apply WP.spec_bind (matches_total plot.feature res)
          intro _ _
          split <;> exact (WP.spec_ok _).2 trivial
      · exact (WP.spec_ok _).2 trivial
    · intro _ _
      simpa only [lift, bind_ok, WP.spec_ok] using hn
  · simp only [hlt, ite_false, WP.spec_ok]

private theorem trim_fields_total (p : v2.Plan) (f : Fields) (s : quota.reserve.Start)
    (order : Order) (kind : ResourceType) (remaining : Usize) (ho : Good order) :
    distribution.Plan.trim_loop1 p f s order kind remaining 0#i32 ⦃ _ => True ⦄ := by
  unfold distribution.Plan.trim_loop1
  refine loop.spec_decr_nat (fun z : Fields × Usize × I32 => steps_remaining z.2.2)
    (fun z => 0 ≤ z.2.2.val) _ _ _ ?_ zero_key
  rintro ⟨fields, n, step⟩ hstep
  simp only [distribution.Plan.trim_loop1.body, area, bind_ok]
  by_cases hlt : step < 121#i32
  · simp only [hlt, ite_true]
    have hk := current_key step hstep hlt
    have hn := next_key step hk
    apply WP.spec_bind (at_total order step ho hk)
    intro key hkey
    apply WP.spec_bind (distance_total s.capital key)
    intro distance _
    split
    · apply WP.spec_bind (reserved_total p key)
      intro reserved _
      split
      · apply WP.spec_bind (slot_total p key hkey)
        intro slot hslot
        simp only [lift, bind_ok]
        apply WP.spec_bind (index_total fields slot hslot)
        intro plot _
        apply WP.spec_bind (matches_total plot.feature kind)
        intro _ _
        split
        · split
          · apply WP.spec_bind (index_mut_total fields slot hslot)
            rintro ⟨_, _⟩ _
            exact (WP.spec_ok _).2 hn
          · simpa only [lift, bind_ok, WP.spec_ok] using hn
        · simpa only [lift, bind_ok, WP.spec_ok] using hn
      · simpa only [lift, bind_ok, WP.spec_ok] using hn
    · simpa only [lift, bind_ok, WP.spec_ok] using hn
  · simp only [hlt, ite_false, WP.spec_ok]

private theorem trim_total (p : v2.Plan) (f : Fields) (home : Home) (order : Order)
    (ho : Good order) :
    distribution.Plan.trim p f home order ⦃ _ => True ⦄ := by
  unfold distribution.Plan.trim
  apply WP.spec_bind (primary_total home.tribe)
  intro kind _
  apply WP.spec_bind (trim_count_total p home kind)
  rintro ⟨s, remaining⟩ _
  exact trim_fields_total p f s order kind remaining ho

theorem balance_total (p : v2.Plan) (f : Fields) (r : DotNetRandom)
    (h : PolyfishRandom.Valid r) :
    v2.distribution.Plan.balance p f r ⦃ z => PolyfishRandom.Valid z.2 ⦄ := by
  unfold distribution.Plan.balance
  apply WP.spec_bind (score_total p f p.first.start.capital)
  intro a _
  apply WP.spec_bind (score_total p f p.second.start.capital)
  intro b _
  simp only [lift, bind_ok]
  refine WP.spec_bind (Pₘ := fun z : Fields × DotNetRandom => PolyfishRandom.Valid z.2) ?_ ?_
  · split
    · apply WP.spec_bind (draw_total r h)
      rintro ⟨order, rng⟩ ⟨ho, hr⟩
      apply WP.spec_bind (inject_total p f p.first (I32.wrapping_sub b a) order ho)
      intro _ _
      simpa only [WP.spec_ok] using hr
    · split
      · apply WP.spec_bind (draw_total r h)
        rintro ⟨order, rng⟩ ⟨ho, hr⟩
        apply WP.spec_bind (inject_total p f p.second (I32.wrapping_sub a b) order ho)
        intro _ _
        simpa only [WP.spec_ok] using hr
      · simpa only [WP.spec_ok] using h
  · rintro ⟨fields, rng⟩ hr
    apply WP.spec_bind (draw_total rng hr)
    rintro ⟨order, rng₂⟩ ⟨ho, hr₂⟩
    apply WP.spec_bind (trim_total p fields p.first order ho)
    intro fields₂ _
    apply WP.spec_bind (draw_total rng₂ hr₂)
    rintro ⟨order₂, rng₃⟩ ⟨ho₂, hr₃⟩
    apply WP.spec_bind (trim_total p fields₂ p.second order₂ ho₂)
    intro fields₃ _
    simpa only [WP.spec_ok] using hr₃

#print axioms resources_total
#print axioms balance_total

end Tiny
