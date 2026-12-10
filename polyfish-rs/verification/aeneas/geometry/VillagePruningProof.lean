import VillagePruning

open Aeneas Aeneas.Std Result ControlFlow Error

namespace VillageArithmetic

abbrev subBy (wrap : Bool) (x y : I32) : Result I32 :=
  if wrap then ok (I32.wrapping_sub x y) else x - y

abbrev addBy (wrap : Bool) (x y : I32) : Result I32 :=
  if wrap then ok (I32.wrapping_add x y) else x + y

abbrev mulBy (wrap : Bool) (x y : I32) : Result I32 :=
  if wrap then ok (I32.wrapping_mul x y) else x * y

abbrev bump (wrap : Bool) (x : Usize) : Result Usize :=
  if wrap then ok (Usize.wrapping_add x 1#usize) else x + 1#usize

abbrev usizeSubBy (wrap : Bool) (x y : Usize) : Result Usize :=
  if wrap then ok (Usize.wrapping_sub x y) else x - y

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

theorem wrap_add_wp {x y : I32}
    (lo : I32.min ≤ x.val + y.val) (hi : x.val + y.val ≤ I32.max) :
    lift (I32.wrapping_add x y) ⦃ r => r.val = x.val + y.val ⦄ := by
  rw [lift, WP.spec_ok, I32.wrapping_add_val_eq]
  apply Int.bmod_eq_of_le <;> scalar_tac

theorem add_wp (wrap : Bool) {x y : I32}
    (lo : I32.min ≤ x.val + y.val) (hi : x.val + y.val ≤ I32.max) :
    addBy wrap x y ⦃ r => r.val = x.val + y.val ⦄ := by
  cases wrap
  · exact I32.add_spec lo hi
  · exact wrap_add_wp lo hi

theorem mul_wp (wrap : Bool) {x y : I32}
    (lo : I32.min ≤ x.val * y.val) (hi : x.val * y.val ≤ I32.max) :
    mulBy wrap x y ⦃ r => r.val = x.val * y.val ⦄ := by
  cases wrap
  · exact I32.mul_spec lo hi
  · simp only [mulBy, ite_true, WP.spec_ok, I32.wrapping_mul_val_eq]
    apply Int.bmod_eq_of_le <;> scalar_tac

theorem bump_val {x : Usize} (hi : x.val + (1#usize).val ≤ Usize.max) :
    (Usize.wrapping_add x 1#usize).val = x.val + (1#usize).val := by
  have lt : x.val + (1#usize).val < UScalar.size .Usize := by
    rw [Usize.max, Usize.numBits] at hi
    rw [UScalar.size]
    have : 0 < 2 ^ UScalarTy.Usize.numBits := by positivity
    omega
  rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt lt]

theorem bump_wp (wrap : Bool) {x : Usize} (hi : x.val + (1#usize).val ≤ Usize.max) :
    bump wrap x ⦃ r => r.val = x.val + (1#usize).val ⦄ := by
  cases wrap
  · exact Usize.add_spec hi
  · simpa only [bump, ite_true, WP.spec_ok] using bump_val hi

theorem usize_sub_wp (wrap : Bool) {x y : Usize} (h : y.val ≤ x.val) :
    usizeSubBy wrap x y ⦃ r => r.val = x.val - y.val ⦄ := by
  cases wrap
  · exact WP.spec_mono (Usize.sub_spec h) fun _ hz => hz.1
  · have hx := x.hSize
    have hy := y.hSize
    simp only [usizeSubBy, ite_true, WP.spec_ok, Usize.wrapping_sub_val_eq]
    rw [show x.val + (UScalar.size .Usize - y.val) =
      UScalar.size .Usize + (x.val - y.val) by omega, Nat.add_mod_left]
    exact Nat.mod_eq_of_lt (by omega)

end VillageArithmetic

namespace PolyfishVillagePruning

open VillageArithmetic

private abbrev Candidates := alloc.vec.Vec I32
private abbrev State := Candidates × Usize × Usize

private theorem take_set_at_end {α : Type} (xs : List α) (a : α) (i : Nat)
    (hi : i < xs.length) :
    (xs.set i a).take (i + 1) = xs.take i ++ [a] := by
  rw [List.take_succ_eq_append_getElem (by simpa using hi), List.getElem_set_self,
    List.take_set, List.set_eq_of_length_le (by simp)]

private def inv (original : Candidates) (predicate : I32 → Bool) (state : State) : Prop :=
  let (v, read, write) := state
  v.length = original.length ∧ read.val ≤ v.length ∧ write.val ≤ read.val ∧
    v.val.take write.val = (original.val.take read.val).filter predicate ∧
    v.val.drop read.val = original.val.drop read.val

private def retainStep {T : Type} (wrap : Bool) (inst : core.ops.function.Fn T I32 Bool)
    (keep : T) (v : Candidates) (read write : Usize) :
    Result (ControlFlow State (Candidates × Usize)) := do
  if read < v.len then
    let candidate ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice I32) v read
    let keepCandidate ← inst.call keep candidate
    let (updated, write') ←
      if keepCandidate then do
        let (_, setBack) ← alloc.vec.Vec.index_mut (core.slice.index.SliceIndexUsizeSlice I32) v write
        let next ← bump wrap write
        ok (setBack candidate, next)
      else ok (v, write)
    let read' ← bump wrap read
    ok (cont (updated, read', write'))
  else ok (done (v, write))

private theorem loop_spec {T : Type} (inst : core.ops.function.Fn T I32 Bool)
    (keep : T) (original : Candidates) (predicate : I32 → Bool)
    (hkeep : ∀ a ∈ original.val, inst.call keep a = .ok (predicate a)) :
    polyfish.mapgen.village_candidates.retain_loop inst original keep 0#usize 0#usize ⦃ r =>
      r.2.val ≤ r.1.length ∧ r.1.val.take r.2.val = original.val.filter predicate ⦄ := by
  unfold polyfish.mapgen.village_candidates.retain_loop
  refine loop.spec_decr_nat (fun (state : State) => original.length - state.2.1.val)
    (inv original predicate) _ _ _ ?_ (by simp [inv])
  rintro ⟨v, read, write⟩ ⟨hlen, hr, hw, hprefix, hsuffix⟩
  have hshape : ∃ wrap,
      polyfish.mapgen.village_candidates.retain_loop.body inst keep v read write =
        retainStep wrap inst keep v read write := by
    first
    | refine ⟨false, ?_⟩
      simp [polyfish.mapgen.village_candidates.retain_loop.body, retainStep, bump]
      done
    | refine ⟨true, ?_⟩
      simp [polyfish.mapgen.village_candidates.retain_loop.body, retainStep, bump, lift]
  obtain ⟨wrap, hshape⟩ := hshape
  change polyfish.mapgen.village_candidates.retain_loop.body inst keep v read write ⦃ _ => _ ⦄
  rw [hshape]
  unfold retainStep
  by_cases hread : read.val < v.length
  · have hwrite : write.val < v.length := by omega
    have hreadOriginal : read.val < original.length := by omega
    have hcurrent : v.val[read.val] = original.val[read.val] := by
      have h := congrArg List.head? hsuffix
      simpa only [List.head?_drop, List.getElem?_eq_getElem hread,
        List.getElem?_eq_getElem hreadOriginal, Option.some.injEq] using h
    have hmem : original.val[read.val] ∈ original.val := List.getElem_mem _
    have hmaxRead : read.val + (1#usize).val ≤ Usize.max := by
      have hlenMax : v.length ≤ Usize.max := v.len_ineq
      change read.val + 1 ≤ Usize.max
      omega
    have hmaxWrite : write.val + (1#usize).val ≤ Usize.max := by
      change write.val + 1 ≤ Usize.max
      change read.val + 1 ≤ Usize.max at hmaxRead
      omega
    have hcondition : read < v.len := by simpa [UScalar.lt_equiv] using hread
    simp only [hcondition, ite_true, alloc.vec.Vec.index_slice_index]
    apply WP.spec_bind (alloc.vec.Vec.index_usize_spec v read hread)
    intro a ha
    have hcall := hkeep original.val[read.val] hmem
    rw [ha, hcurrent, hcall]
    simp only [bind_ok]
    have hnextSuffix : v.val.drop (read.val + 1) = original.val.drop (read.val + 1) := by
      simpa only [List.drop_add_one_eq_tail_drop] using congrArg List.tail hsuffix
    have hnextPrefix : original.val.take (read.val + 1) =
        original.val.take read.val ++ [original.val[read.val]] :=
      List.take_succ_eq_append_getElem hreadOriginal
    cases hpred : predicate original.val[read.val]
    · simp only [Bool.false_eq_true, ite_false, bind_ok]
      apply WP.spec_bind (bump_wp wrap hmaxRead)
      intro read' hread'
      change read'.val = read.val + 1 at hread'
      simp only [WP.spec_ok, inv]
      refine ⟨⟨hlen, by omega, by omega, ?_, ?_⟩, ?_⟩
      · rw [hread', hnextPrefix, List.filter_append]
        simpa [hpred] using hprefix
      · simpa only [hread'] using hnextSuffix
      · omega
    · simp only [ite_true, alloc.vec.Vec.index_mut_slice_index]
      have hstep : (do
          let (_, setBack) ← v.index_mut_usize write
          let write' ← bump wrap write
          ok (setBack original.val[read.val], write')) ⦃ r =>
            r.1 = v.set write original.val[read.val] ∧ r.2.val = write.val + 1 ⦄ := by
        apply WP.spec_bind (alloc.vec.Vec.index_mut_usize_spec v write hwrite)
        rintro ⟨_, setBack⟩ ⟨_, hsetBack⟩
        subst setBack
        apply WP.spec_bind (bump_wp wrap hmaxWrite)
        intro write' hwrite'
        simp only [WP.spec_ok]
        exact ⟨True.intro, hwrite'⟩
      refine WP.spec_bind (k := fun (candidates', write') => do
        let read' ← bump wrap read
        ok (ControlFlow.cont (β := Candidates × Usize) (candidates', read', write'))) hstep ?_
      rintro ⟨v', write'⟩ ⟨hset, hwrite'⟩
      dsimp only at hset hwrite'
      subst v'
      apply WP.spec_bind (bump_wp wrap hmaxRead)
      intro read' hread'
      change read'.val = read.val + 1 at hread'
      simp only [WP.spec_ok, inv, alloc.vec.Vec.set_length, alloc.vec.Vec.set_val_eq]
      refine ⟨⟨hlen, by omega, by omega, ?_, ?_⟩, ?_⟩
      · rw [hwrite', take_set_at_end _ _ _ hwrite, hprefix, hread', hnextPrefix,
          List.filter_append]
        simp [hpred]
      · rw [hread', List.drop_set_of_lt (by omega), hnextSuffix]
      · omega
  · have hcondition : ¬ read < v.len := by simpa [UScalar.lt_equiv] using hread
    simp only [hcondition, ite_false, WP.spec_ok]
    refine ⟨by omega, ?_⟩
    have heq : original.length = read.val := by omega
    rw [hprefix, ← heq, List.take_length]

private theorem retain_exact {T : Type} (inst : core.ops.function.Fn T I32 Bool)
    (keep : T) (original : Candidates) (predicate : I32 → Bool)
    (hkeep : ∀ a ∈ original.val, inst.call keep a = .ok (predicate a)) :
    polyfish.mapgen.village_candidates.retain inst original keep ⦃ result =>
      result.val = original.val.filter predicate ⦄ := by
  unfold polyfish.mapgen.village_candidates.retain
  apply WP.spec_bind (loop_spec inst keep original predicate hkeep)
  rintro ⟨v, write⟩ ⟨hlen, hprefix⟩
  apply WP.spec_mono (alloc.vec.Vec.resize_spec _ _ _ _ rfl)
  intro result hresult
  dsimp only at hlen hprefix
  have hsub : write.val - v.val.length = 0 := Nat.sub_eq_zero_of_le hlen
  simpa [List.resize, hsub, hprefix] using hresult

private theorem retain_shrinks {T : Type} (inst : core.ops.function.Fn T I32 Bool)
    (keep : T) (original : Candidates) (predicate : I32 → Bool) (selected : I32)
    (hkeep : ∀ a ∈ original.val, inst.call keep a = .ok (predicate a))
    (hmember : selected ∈ original.val) (hreject : predicate selected = false) :
    polyfish.mapgen.village_candidates.retain inst original keep ⦃ result =>
      result.length < original.length ⦄ := by
  apply WP.spec_mono (retain_exact inst keep original predicate hkeep)
  intro r heq
  change r.val.length < original.val.length
  rw [heq]
  have hsub : (original.val.filter predicate).Sublist original.val := List.filter_sublist
  have hne : original.val.filter predicate ≠ original.val := by
    intro heq
    have ht := List.filter_eq_self.mp heq selected hmember
    simp [hreject] at ht
  exact lt_of_le_of_ne hsub.length_le (fun heq => hne (hsub.eq_of_length heq))

private abbrev Profile := polyfish.mapgen.placement.MapgenProfile
private abbrev prune := polyfish.mapgen.placement.MapgenProfile.prune_village_candidates
private abbrev closureInst :=
  polyfish.mapgen.placement.MapgenProfile.prune_village_candidates.closure.Insts.CoreOpsFunctionFnTupleI32Bool

def distance (a b width : Int) : Int :=
  max |a % width - b % width| |a / width - b / width|

def spacing : Profile → Int
  | .DrylandsSpacing | .DenseDrylands => 2
  | .Legacy | .DrylandsEdge => 3

def on_board (width candidate : I32) : Prop :=
  0 ≤ candidate.val ∧ candidate.val < width.val * width.val

def stays (profile : Profile) (selected width candidate : I32) : Bool :=
  decide (spacing profile ≤ distance candidate.val selected.val width.val)

private theorem decide_lt_complement (x y : Int) : decide (x < y) = !decide (y ≤ x) := by
  by_cases h : x < y
  · simp [h, show ¬ y ≤ x by omega]
  · simp [h, show y ≤ x by omega]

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
    first | exact hneg false | exact hneg true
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

private theorem closure_spec (profile : Profile) (selected width candidate : I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hs : on_board width selected)
    (hc : on_board width candidate) :
    closureInst.call (profile, selected, width) candidate =
      .ok (stays profile selected width candidate) := by
  have h : closureInst.call (profile, selected, width) candidate
      ⦃ b => b = stays profile selected width candidate ⦄ := by
    change (do
      let blocked ← polyfish.mapgen.placement.MapgenProfile.blocks_village
        profile candidate selected width false
      ok (!blocked)) ⦃ b => b = stays profile selected width candidate ⦄
    unfold polyfish.mapgen.placement.MapgenProfile.blocks_village
    simp only [Aeneas.Std.bind_assoc]
    apply WP.spec_bind (distance_spec candidate selected width hw hc hs)
    intro d hd
    cases profile <;> simp [polyfish.mapgen.placement.MapgenProfile.relaxes_village_spacing,
      polyfish.mapgen.placement.village_spacing.blocks_village_at_distance,
      polyfish.mapgen.placement.village_spacing.required_spacing, stays, spacing, WP.spec_ok,
      IScalar.lt_equiv, hd] <;> exact decide_lt_complement _ _
  generalize closureInst.call (profile, selected, width) candidate = result at h ⊢
  cases result using Result.cases with
  | ret b => exact congrArg Result.ok ((WP.spec_ok b).mp h)
  | vis effect k => simp at h
  | div => simp at h

theorem prune_exact (profile : Profile) (candidates : Candidates) (selected width : I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hs : on_board width selected)
    (hboard : ∀ a ∈ candidates.val, on_board width a) :
    prune profile candidates selected width ⦃ result =>
      result.val = candidates.val.filter (stays profile selected width) ⦄ := by
  unfold prune polyfish.mapgen.placement.MapgenProfile.prune_village_candidates
  exact retain_exact closureInst _ candidates _ fun a ha =>
    closure_spec profile selected width a hw hs (hboard a ha)

theorem prune_shrinks (profile : Profile) (candidates : Candidates) (selected width : I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) (hselected : selected ∈ candidates.val)
    (hboard : ∀ a ∈ candidates.val, on_board width a) :
    prune profile candidates selected width ⦃ result => result.length < candidates.length ⦄ := by
  unfold prune polyfish.mapgen.placement.MapgenProfile.prune_village_candidates
  apply retain_shrinks closureInst _ _ (stays profile selected width) selected
  · exact fun a ha => closure_spec profile selected width a hw (hboard selected hselected) (hboard a ha)
  · exact hselected
  · cases profile <;> simp [stays, spacing, distance]

inductive PruningTrace (profile : Profile) (width : I32) :
    Candidates → List I32 → Candidates → Prop where
  | stop (candidates : Candidates) : PruningTrace profile width candidates [] candidates
  | select {candidates next remaining : Candidates} {a : I32} {later : List I32}
      (member : a ∈ candidates.val)
      (pruning : prune profile candidates a width = .ok next)
      (rest : PruningTrace profile width next later remaining) :
      PruningTrace profile width candidates (a :: later) remaining

theorem pruning_trace (profile : Profile) (width : I32)
    (hw : 0 < width.val ∧ width.val ≤ 30) {candidates remaining : Candidates}
    {selections : List I32} (trace : PruningTrace profile width candidates selections remaining)
    (hboard : ∀ a ∈ candidates.val, on_board width a) :
    selections ⊆ candidates.val ∧
      selections.length + remaining.length ≤ candidates.length ∧
      selections.Pairwise (fun a b => spacing profile ≤ distance b.val a.val width.val) := by
  induction trace with
  | stop candidates => simp
  | @select candidates next remaining a later member pruning rest ih =>
    have hexact := prune_exact profile candidates a width hw (hboard a member) hboard
    have hshrinks := prune_shrinks profile candidates a width hw member hboard
    rw [pruning, WP.spec_ok] at hexact hshrinks
    have hmember : ∀ b ∈ next.val, b ∈ candidates.val ∧ stays profile a width b = true := by
      intro b hb
      rw [hexact, List.mem_filter] at hb
      exact hb
    obtain ⟨hlater, hbound, hspacing⟩ := ih (fun b hb => hboard b (hmember b hb).1)
    refine ⟨?_, ?_, List.pairwise_cons.mpr ⟨?_, hspacing⟩⟩
    · intro b hb
      rcases List.mem_cons.mp hb with rfl | hb
      · exact member
      · exact (hmember b (hlater hb)).1
    · simp only [List.length_cons]
      omega
    · intro b hb
      exact of_decide_eq_true (hmember b (hlater hb)).2

end PolyfishVillagePruning

#print axioms PolyfishVillagePruning.distance_spec
#print axioms PolyfishVillagePruning.prune_exact
#print axioms PolyfishVillagePruning.prune_shrinks
#print axioms PolyfishVillagePruning.pruning_trace
