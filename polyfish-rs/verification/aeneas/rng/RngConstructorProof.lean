import RngState

open Aeneas Aeneas.Std Result ControlFlow
open polyfish.dotnet_rng

namespace PolyfishRandom
open Arithmetic

private abbrev SeedArray := Std.Array I32 56#usize
private abbrev modulus : Int := 2147483647
private abbrev modulusWord : Nat := 4294967296
private abbrev seedBase : Int := 161803398
private abbrev Regular (x : Int) : Prop := 0 ≤ x ∧ x < modulus
private abbrev SeedOffset (x : Int) : Prop := seedBase - modulus ≤ x ∧ x ≤ seedBase

private theorem mbig_val : MBIG.val = modulus := by unfold MBIG; decide
private theorem mseed_val : MSEED.val = seedBase := by unfold MSEED; decide
private theorem mz_val : MZ.val = 0 := by unfold MZ; decide

private def mixedInt (x y : Int) : Int :=
  let word := (x - y).bmod modulusWord
  if word < 0 then word + modulus else word

private def mix (wrap : Bool) (x y : I32) : Result I32 := do
  let word ← lift (core.num.I32.wrapping_sub x y)
  if word < 0#i32 then iadd wrap word MBIG else ok word

private theorem mix_spec (wrap : Bool) (x y : I32) :
    mix wrap x y ⦃ z => z.val = mixedInt x.val y.val ⦄ := by
  unfold mix
  simp only [lift, bind_ok]
  generalize hw : core.num.I32.wrapping_sub x y = w
  have hwv : w.val = (x.val - y.val).bmod modulusWord := by
    rw [← hw, core.num.I32.wrapping_sub_val_eq]
    rfl
  change (if w.val < 0 then iadd wrap w MBIG else ok w) ⦃ z => _ ⦄
  by_cases hn : w.val < 0
  · rw [ite_eq_left hn]
    have hb : I32.min ≤ w.val + MBIG.val ∧ w.val + MBIG.val ≤ I32.max := by
      rw [mbig_val]
      have hlo : -(2147483648 : Int) ≤ w.val := by scalar_tac
      rw [I32.min_eq, I32.max_eq]
      change -(2147483648 : Int) ≤ w.val + 2147483647 ∧ w.val + 2147483647 ≤ 2147483647
      omega
    apply WP.spec_mono (iadd_spec wrap hb.1 hb.2)
    intro _ hv
    simp only [mixedInt, ← hwv, ite_eq_left hn, mbig_val] at hv ⊢
    exact hv
  · rw [ite_eq_right hn]
    simp [mixedInt, ← hwv, hn]

private theorem noWrap_mix (x y : Int) (hlo : -modulus ≤ x - y) (hhi : x - y < modulus) :
    Regular (mixedInt x y) ∧ (mixedInt x y) % modulus = (x - y) % modulus := by
  have hword : (x - y).bmod modulusWord = x - y := by
    apply Int.bmod_eq_of_le
    · change -(2147483648 : Int) ≤ x - y
      change -(2147483647 : Int) ≤ x - y at hlo
      omega
    · change x - y < (2147483648 : Int)
      change x - y < (2147483647 : Int) at hhi
      omega
  simp only [mixedInt, hword]
  split
  · constructor
    · constructor <;> omega
    · exact Int.add_emod_right _ _
  · constructor
    · constructor <;> omega
    · rfl

private theorem wrapped_case (d k : Int)
    (hl : -(2147483648 : Int) ≤ d + k * 4294967296) (hh : d + k * 4294967296 < 2147483648) :
    d.bmod 4294967296 = d + k * 4294967296 := by
  apply (Int.bmod_eq_iff (by decide : 0 < (4294967296 : Nat))).mpr
  refine ⟨hl, hh, k, ?_⟩
  change d + k * 4294967296 - d = 4294967296 * k
  omega

private theorem mix_slot24 (x t : Int) (hx : Regular x) (ht : SeedOffset t)
    (hne0 : x - t ≠ modulus) (hne1 : x - t ≠ modulus + 1) : Regular (mixedInt x t) := by
  change 0 ≤ x ∧ x < 2147483647 at hx
  change -1985680249 ≤ t ∧ t ≤ 161803398 at ht
  change x - t ≠ 2147483647 at hne0
  change x - t ≠ 2147483648 at hne1
  have hl : -(2147483647 : Int) ≤ x - t := by omega
  by_cases hh : x - t < 2147483647
  · exact (noWrap_mix x t hl hh).1
  · have hh' : 2147483649 ≤ x - t := by omega
    have hb : (x - t).bmod modulusWord = x - t - 4294967296 := by
      simpa [modulusWord, Int.sub_eq_add_neg] using wrapped_case (x - t) (-1) (by omega) (by omega)
    unfold mixedInt
    rw [hb]
    change 0 ≤ (if x - t - 4294967296 < 0 then x - t - 4294967296 + 2147483647 else _) ∧
      (if x - t - 4294967296 < 0 then x - t - 4294967296 + 2147483647 else _) < 2147483647
    split <;> constructor <;> omega

private theorem mix_slot55 (x t : Int) (hx : Regular x) (ht : SeedOffset t)
    (hne1 : t - x ≠ -(modulus + 1)) (hne2 : t - x ≠ -(modulus + 2)) : Regular (mixedInt t x) := by
  change 0 ≤ x ∧ x < 2147483647 at hx
  change -1985680249 ≤ t ∧ t ≤ 161803398 at ht
  change t - x ≠ -2147483648 at hne1
  change t - x ≠ -2147483649 at hne2
  have hh : t - x < (2147483647 : Int) := by omega
  by_cases hl : -(2147483647 : Int) ≤ t - x
  · exact (noWrap_mix t x hl hh).1
  · have hl' : t - x ≤ -(2147483650 : Int) := by omega
    have hb : (t - x).bmod modulusWord = t - x + 4294967296 := by
      simpa using wrapped_case (t - x) 1 (by omega) (by omega)
    unfold mixedInt
    rw [hb]
    change 0 ≤ (if t - x + 4294967296 < 0 then t - x + 4294967296 + 2147483647 else _) ∧
      (if t - x + 4294967296 < 0 then t - x + 4294967296 + 2147483647 else _) < 2147483647
    split <;> constructor <;> omega

private abbrev words (a : SeedArray) : List Int := a.val.map IScalar.val

private def fillInt : Nat → Nat → List Int → Int → Int → List Int
  | 0, _, a, _, _ => a
  | n + 1, i, a, x, y => fillInt n (i + 1) (a.set ((21 * i) % 55) y) y (mixedInt x y)

private def warmInt : Nat → Nat → List Int → List Int
  | 0, _, a => a
  | n + 1, i, a =>
    warmInt n (i + 1) (a.set i (mixedInt a[i]! a[1 + (i + 30) % 55]!))

private def warmRoundsInt : Nat → List Int → List Int
  | 0, a => a
  | n + 1, a => warmRoundsInt n (warmInt 55 1 a)

private def fillStep (wrap : Bool) (a : SeedArray) (x y : I32) (i : Usize) :
    Result (ControlFlow (SeedArray × I32 × I32 × Usize) SeedArray) := do
  if i < 55#usize then
    let prod ← umul wrap 21#usize i
    let j ← prod % 55#usize
    let updated ← Std.Array.update a j y
    let z ← mix wrap x y
    let next ← uadd wrap i 1#usize
    ok (cont (updated, y, z, next))
  else ok (done a)

private theorem fill_spec (a : SeedArray) (x y : I32) (index : Usize) (hb : index.val ≤ 55) :
    DotNetRandom.new_loop0 a x y index ⦃ r =>
      words r = fillInt (55 - index.val) index.val (words a) x.val y.val ⦄ := by
  let target := fillInt (55 - index.val) index.val (words a) x.val y.val
  let inv (q : SeedArray × I32 × I32 × Usize) :=
    q.2.2.2.val ≤ 55 ∧
      fillInt (55 - q.2.2.2.val) q.2.2.2.val (words q.1) q.2.1.val q.2.2.1.val = target
  unfold DotNetRandom.new_loop0
  refine loop.spec_decr_nat (fun q => 55 - q.2.2.2.val) inv
    (fun r => words r = target) _ (a, x, y, index) ?_ ⟨hb, rfl⟩
  rintro ⟨a, x, y, i⟩ ⟨hib, hinv⟩
  change i.val ≤ 55 at hib
  change fillInt (55 - i.val) i.val (words a) x.val y.val = target at hinv
  have hshape : ∃ wrap, DotNetRandom.new_loop0.body a x y i = fillStep wrap a x y i := by
    first
    | refine ⟨false, ?_⟩
      simp [DotNetRandom.new_loop0.body, fillStep, mix, umul, iadd, uadd]
      done
    | refine ⟨true, ?_⟩
      simp [DotNetRandom.new_loop0.body, fillStep, mix, umul, iadd, uadd, lift]
  obtain ⟨wrap, hshape⟩ := hshape
  simp only [hshape, fillStep]
  change (if i.val < 55 then _ else _) ⦃ _ => _ ⦄
  split
  · rename_i hi
    have hmul : (21#usize).val * i.val ≤ Usize.max := by
      change 21 * i.val ≤ Usize.max
      scalar_tac
    apply WP.spec_bind (umul_spec wrap hmul)
    intro prod hp
    change prod.val = 21 * i.val at hp
    apply WP.spec_bind (Usize.rem_spec prod (y := 55#usize) (by decide))
    intro j hj
    change j.val = prod.val % 55 at hj
    rw [hp] at hj
    have hjb : j.val < a.length := by
      have h := Nat.mod_lt (21 * i.val) (by decide : 0 < 55)
      have h' : j.val < 56 := by omega
      simpa using h'
    apply WP.spec_bind (Std.Array.update_spec _ j y hjb)
    intro updated ha
    have ha' : words updated = (words a).set ((21 * i.val) % 55) y.val := by simp [words, ha, hj]
    apply WP.spec_bind (mix_spec wrap x y)
    intro z hz
    have hadd : i.val + (1#usize).val ≤ Usize.max := by scalar_tac
    apply WP.spec_bind (uadd_spec wrap hadd)
    intro next hn
    change next.val = i.val + 1 at hn
    simp only [WP.spec_ok]
    refine ⟨⟨by change next.val ≤ _; omega, ?_⟩, by omega⟩
    change fillInt (55 - next.val) next.val (words updated) y.val z.val = target
    rw [hn, ha', hz, ← hinv, show 55 - i.val = (55 - (i.val + 1)) + 1 by omega, fillInt]
  · rename_i hi
    simp only [WP.spec_ok]
    simpa [show 55 - i.val = 0 by omega, fillInt] using hinv

private def warmStep (wrap : Bool) (a : SeedArray) (i : Usize) :
    Result (ControlFlow (SeedArray × Usize) SeedArray) := do
  if i < 56#usize then
    let offset ← uadd wrap i 30#usize
    let mod ← offset % 55#usize
    let j ← uadd wrap 1#usize mod
    let x ← Std.Array.index_usize a i
    let y ← Std.Array.index_usize a j
    let z ← mix wrap x y
    let updated ← Std.Array.update a i z
    let next ← uadd wrap i 1#usize
    ok (cont (updated, next))
  else ok (done a)

private theorem warm_spec (a : SeedArray) (index : Usize) (hb : 1 ≤ index.val ∧ index.val ≤ 56) :
    DotNetRandom.new_loop1_loop0 a index ⦃ r =>
      words r = warmInt (56 - index.val) index.val (words a) ⦄ := by
  let target := warmInt (56 - index.val) index.val (words a)
  let inv (q : SeedArray × Usize) :=
    (1 ≤ q.2.val ∧ q.2.val ≤ 56) ∧ warmInt (56 - q.2.val) q.2.val (words q.1) = target
  unfold DotNetRandom.new_loop1_loop0
  refine loop.spec_decr_nat (fun q => 56 - q.2.val) inv
    (fun r => words r = target) _ (a, index) ?_ ⟨hb, rfl⟩
  rintro ⟨a, i⟩ ⟨⟨hil, hib⟩, hinv⟩
  change 1 ≤ i.val at hil
  change i.val ≤ 56 at hib
  change warmInt (56 - i.val) i.val (words a) = target at hinv
  have hshape : ∃ wrap, DotNetRandom.new_loop1_loop0.body a i = warmStep wrap a i := by
    first
    | refine ⟨false, ?_⟩
      simp [DotNetRandom.new_loop1_loop0.body, warmStep, mix, iadd, uadd]
      done
    | refine ⟨true, ?_⟩
      simp [DotNetRandom.new_loop1_loop0.body, warmStep, mix, iadd, uadd, lift]
  obtain ⟨wrap, hshape⟩ := hshape
  simp only [hshape, warmStep]
  change (if i.val < 56 then _ else _) ⦃ _ => _ ⦄
  split
  · rename_i hi
    have hadd : i.val + (30#usize).val ≤ Usize.max := by scalar_tac
    apply WP.spec_bind (uadd_spec wrap hadd)
    intro offset ho
    change offset.val = i.val + 30 at ho
    apply WP.spec_bind (Usize.rem_spec offset (y := 55#usize) (by decide))
    intro mod hm
    change mod.val = offset.val % 55 at hm
    rw [ho] at hm
    have hmod : mod.val < 55 := by rw [hm]; exact Nat.mod_lt _ (by decide)
    have hadd' : (1#usize).val + mod.val ≤ Usize.max := by scalar_tac
    apply WP.spec_bind (uadd_spec wrap hadd')
    intro j hj
    change j.val = 1 + mod.val at hj
    rw [hm] at hj
    have hib' : i.val < a.length := by simpa using hi
    have hjb' : j.val < a.length := by
      have hjb : j.val < 56 := by omega
      simpa using hjb
    apply WP.spec_bind (Std.Array.index_usize_spec _ i hib')
    intro x hx
    apply WP.spec_bind (Std.Array.index_usize_spec _ j hjb')
    intro y hy
    have hx' : x.val = (words a)[i.val]! := by
      rw [hx]
      have h : i.val < a.val.length := by simpa using hib'
      have hm : i.val < (words a).length := by simpa [words] using h
      rw [getElem!_pos (words a) i.val hm]
      simp only [words, List.getElem_map]
    have hy' : y.val = (words a)[1 + (i.val + 30) % 55]! := by
      rw [← hj, hy]
      have h : j.val < a.val.length := by simpa using hjb'
      have hm : j.val < (words a).length := by simpa [words] using h
      rw [getElem!_pos (words a) j.val hm]
      simp only [words, List.getElem_map]
    apply WP.spec_bind (mix_spec wrap x y)
    intro z hz
    rw [hx', hy'] at hz
    apply WP.spec_bind (Std.Array.update_spec _ i z hib')
    intro updated ha
    have ha' : words updated = (words a).set i.val z.val := by simp [words, ha]
    have hnext : i.val + (1#usize).val ≤ Usize.max := by scalar_tac
    apply WP.spec_bind (uadd_spec wrap hnext)
    intro next hn
    change next.val = i.val + 1 at hn
    simp only [WP.spec_ok]
    refine ⟨⟨⟨by change _ ≤ next.val; omega, by change next.val ≤ _; omega⟩, ?_⟩,
      by omega⟩
    change warmInt (56 - next.val) next.val (words updated) = target
    rw [hn, ha', hz, ← hinv, show 56 - i.val = (56 - (i.val + 1)) + 1 by omega, warmInt]
  · rename_i hi
    simp only [WP.spec_ok]
    simpa [show 56 - i.val = 0 by omega, warmInt] using hinv

private def roundStep (wrap : Bool) (a : SeedArray) (i : Usize) :
    Result (ControlFlow (SeedArray × Usize) SeedArray) := do
  if i < 4#usize then
    let updated ← DotNetRandom.new_loop1_loop0 a 1#usize
    let next ← uadd wrap i 1#usize
    ok (cont (updated, next))
  else ok (done a)

private theorem rounds_spec (a : SeedArray) (round : Usize) (hb : round.val ≤ 4) :
    DotNetRandom.new_loop1 a round ⦃ r => words r = warmRoundsInt (4 - round.val) (words a) ⦄ := by
  let target := warmRoundsInt (4 - round.val) (words a)
  let inv (q : SeedArray × Usize) :=
    q.2.val ≤ 4 ∧ warmRoundsInt (4 - q.2.val) (words q.1) = target
  unfold DotNetRandom.new_loop1
  refine loop.spec_decr_nat (fun q => 4 - q.2.val) inv
    (fun r => words r = target) _ (a, round) ?_ ⟨hb, rfl⟩
  rintro ⟨a, i⟩ ⟨hib, hinv⟩
  change i.val ≤ 4 at hib
  change warmRoundsInt (4 - i.val) (words a) = target at hinv
  have hshape : ∃ wrap, DotNetRandom.new_loop1.body a i = roundStep wrap a i := by
    first
    | refine ⟨false, ?_⟩
      simp [DotNetRandom.new_loop1.body, roundStep, uadd]
      done
    | refine ⟨true, ?_⟩
      simp [DotNetRandom.new_loop1.body, roundStep, uadd, lift]
  obtain ⟨wrap, hshape⟩ := hshape
  simp only [hshape, roundStep]
  change (if i.val < 4 then _ else _) ⦃ _ => _ ⦄
  split
  · rename_i hi
    apply WP.spec_bind (warm_spec a 1#usize (by decide))
    intro updated hu
    change words updated = warmInt 55 1 (words a) at hu
    have hnext : i.val + (1#usize).val ≤ Usize.max := by scalar_tac
    apply WP.spec_bind (uadd_spec wrap hnext)
    intro next hn
    change next.val = i.val + 1 at hn
    simp only [WP.spec_ok]
    refine ⟨⟨by change next.val ≤ _; omega, ?_⟩, by omega⟩
    change warmRoundsInt (4 - next.val) (words updated) = target
    rw [hn, hu, ← hinv, show 4 - i.val = (4 - (i.val + 1)) + 1 by omega, warmRoundsInt]
  · rename_i hi
    simp only [WP.spec_ok]
    simpa [show 4 - i.val = 0 by omega, warmRoundsInt] using hinv

private def magnitude (seed : Int) : Int :=
  if seed = -2147483648 then 2147483647 else if seed < 0 then -seed else seed

private def subtraction (seed : I32) : Result I32 :=
  if seed = core.num.I32.MIN then ok core.num.I32.MAX
  else if seed < 0#i32 then ok (core.num.I32.wrapping_sub 0#i32 seed) else ok seed

theorem guarded_negation (seed : I32) (h : seed ≠ core.num.I32.MIN) :
    (-. seed) ⦃ r => r = core.num.I32.wrapping_sub 0#i32 seed ⦄ := by
  have hlo : I32.min ≤ (0#i32).val - seed.val := by scalar_tac
  have hm : core.num.I32.MIN.val = -(2147483648 : Int) := by
    unfold core.num.I32.MIN
    decide
  have hmin : seed.val ≠ IScalar.min .I32 := by
    intro hv
    apply h
    apply IScalar.eq_of_val_eq
    rw [hv, hm, IScalar.min_IScalarTy_I32_eq, I32.min_eq]
  have hhi : (0#i32).val - seed.val ≤ I32.max := by scalar_tac
  have hw := isub_spec true hlo hhi
  change (ok (core.num.I32.wrapping_sub 0#i32 seed)) ⦃ _ => _ ⦄ at hw
  rw [WP.spec_ok] at hw
  apply WP.spec_mono (HNeg.hNeg.step seed hmin)
  intro r hr
  apply IScalar.eq_of_val_eq
  rw [hr, hw]
  scalar_tac

private theorem subtraction_spec (seed : I32) :
    subtraction seed ⦃ r => r.val = magnitude seed.val ∧ 0 ≤ r.val ∧ r.val ≤ 2147483647 ⦄ := by
  have hmin : core.num.I32.MIN.val = -(2147483648 : Int) := by
    simp only [core.num.I32.MIN]
    decide
  have hmax : core.num.I32.MAX.val = (2147483647 : Int) := by
    simp only [core.num.I32.MAX]
    decide
  have hs0 : -(2147483648 : Int) ≤ seed.val := by scalar_tac
  have hs1 : seed.val ≤ (2147483647 : Int) := by scalar_tac
  unfold subtraction
  by_cases h : seed = core.num.I32.MIN
  · rw [ite_eq_left h]
    simp [magnitude, h, hmin, hmax]
  · rw [ite_eq_right h]
    have he : seed.val ≠ -(2147483648 : Int) := by
      intro h'
      exact h (IScalar.eq_of_val_eq (h'.trans hmin.symm))
    change (if seed.val < 0 then ok (core.num.I32.wrapping_sub 0#i32 seed) else ok seed) ⦃ r => _ ⦄
    by_cases hn : seed.val < 0
    · rw [ite_eq_left hn]
      have hlo : I32.min ≤ (0#i32).val - seed.val := by scalar_tac
      have hhi : (0#i32).val - seed.val ≤ I32.max := by scalar_tac
      apply WP.spec_mono (isub_spec true hlo hhi)
      intro r hr
      simp [magnitude, he, hn, hr]
      omega
    · rw [ite_eq_right hn]
      simp [magnitude, he, hn, hs1]
      omega

private def constructorInt (t : Int) : List Int :=
  warmRoundsInt 4 (fillInt 54 1 ((List.replicate 56 0).set 55 t) t 1)

private def constructorBody (wrap : Bool) (seed : I32) : Result DotNetRandom := do
  let sub ← subtraction seed
  let offset ← isub wrap MSEED sub
  let initial ← Std.Array.update (Std.Array.repeat 56#usize MZ) 55#usize offset
  let filled ← DotNetRandom.new_loop0 initial offset 1#i32 1#usize
  let final ← DotNetRandom.new_loop1 filled 0#usize
  ok { inext := 0#usize, inextp := 21#usize, seed_array := final }

set_option linter.unusedTactic false in
private theorem new_spec (seed : I32) :
    DotNetRandom.new seed ⦃ rng =>
      rng.inext.val = 0 ∧ rng.inextp.val = 21 ∧
      words rng.seed_array = constructorInt (seedBase - magnitude seed.val) ⦄ := by
  have hshape : ∃ wrap, DotNetRandom.new seed = constructorBody wrap seed := by
    first | exact ⟨false, rfl⟩ | exact ⟨true, rfl⟩
  obtain ⟨wrap, hshape⟩ := hshape
  rw [hshape]
  unfold constructorBody
  apply WP.spec_bind (subtraction_spec seed)
  intro sub ⟨hsub, hsub0, hsub1⟩
  have hdiff : I32.min ≤ MSEED.val - sub.val ∧ MSEED.val - sub.val ≤ I32.max := by
    rw [mseed_val, I32.min_eq, I32.max_eq]
    change -(2147483648 : Int) ≤ 161803398 - sub.val ∧ 161803398 - sub.val ≤ 2147483647
    omega
  apply WP.spec_bind (isub_spec wrap hdiff.1 hdiff.2)
  intro offset hoff
  rw [mseed_val, hsub] at hoff
  apply WP.spec_bind (Std.Array.update_spec _ 55#usize offset (by simp))
  intro initial hinit
  have hinit' : words initial = (List.replicate 56 0).set 55 offset.val := by
    simp [words, hinit, mz_val]
  apply WP.spec_bind (fill_spec initial offset 1#i32 1#usize (by decide))
  intro filled hf
  apply WP.spec_bind (rounds_spec filled 0#usize (by decide))
  intro final hfin
  simp [hf, hfin, hinit', hoff, constructorInt]

private theorem at_set {α : Type} [Inhabited α] (a : List α) (i j : Nat) (x : α) (hj : j < a.length) :
    (a.set i x)[j]! = if i = j then x else a[j]! := by
  have h' : j < (a.set i x).length := by simpa using hj
  rw [getElem!_pos (a.set i x) j h', List.getElem_set, getElem!_pos a j hj]

private abbrev Linear := Int × Int
private def Linear.eval (f : Linear) (x : Int) : Int := f.1 * x + f.2
private def Linear.sub (f g : Linear) : Linear := (f.1 - g.1, f.2 - g.2)
private theorem Linear.eval_sub (f g : Linear) (x : Int) :
    (f.sub g).eval x = f.eval x - g.eval x := by simp [Linear.eval, Linear.sub]; ring

private def fillLinear : Nat → Nat → List Linear → Linear → Linear → List Linear
  | 0, _, a, _, _ => a
  | n + 1, i, a, x, y => fillLinear n (i + 1) (a.set ((21 * i) % 55) y) y (x.sub y)

private abbrev congruent (a b : Int) : Prop := a % modulus = b % modulus
private def arrayCongruent (a : List Int) (b : List Linear) (t : Int) : Prop :=
  b.length = a.length ∧ ∀ j, j < a.length → congruent a[j]! (b[j]!.eval t)
private def filledBounds (a : List Int) (t : Int) : Prop :=
  a.length = 56 ∧ a[55]! = t ∧ ∀ j, j < 55 → Regular a[j]!

private theorem mixed_fill_regular (x y : Int) (hx : Regular x ∨ SeedOffset x ∧ y = 1)
    (hy : Regular y) : Regular (mixedInt x y) ∧ congruent (mixedInt x y) (x - y) := by
  apply noWrap_mix
  all_goals
    rcases hx with h | ⟨h, rfl⟩
    · change 0 ≤ x ∧ x < 2147483647 at h
      change 0 ≤ y ∧ y < 2147483647 at hy
      first | change -(2147483647 : Int) ≤ x - y | change x - y < (2147483647 : Int)
      omega
    · change -1985680249 ≤ x ∧ x ≤ 161803398 at h
      first | change -(2147483647 : Int) ≤ x - 1 | change x - 1 < (2147483647 : Int)
      omega

private theorem fillInt_properties (t : Int) (n i : Nat) (a : List Int) (b : List Linear)
    (x y : Int) (f g : Linear) (ha : filledBounds a t) (hab : arrayCongruent a b t)
    (hx : Regular x ∨ SeedOffset x ∧ y = 1) (hy : Regular y)
    (hxf : congruent x (f.eval t)) (hyg : congruent y (g.eval t)) :
    filledBounds (fillInt n i a x y) t ∧
      arrayCongruent (fillInt n i a x y) (fillLinear n i b f g) t := by
  induction n generalizing i a b x y f g with
  | zero => exact ⟨ha, hab⟩
  | succ n ih =>
    let j := (21 * i) % 55
    have hj : j < 55 := Nat.mod_lt _ (by decide)
    obtain ⟨hlen, h55, hslots⟩ := ha
    obtain ⟨hlen', hslots'⟩ := hab
    have hbound : filledBounds (a.set j y) t := by
      refine ⟨by simpa using hlen, ?_, ?_⟩
      · rw [at_set a j 55 y (by omega), ite_eq_right (by omega), h55]
      · intro k hk
        rw [at_set a j k y (by omega)]
        split <;> first | exact hy | exact hslots k hk
    have hmod : arrayCongruent (a.set j y) (b.set j g) t := by
      refine ⟨by simpa using hlen', ?_⟩
      intro k hk
      have hk' : k < a.length := by simpa using hk
      have hk'' : k < b.length := by omega
      rw [at_set a j k y hk', at_set b j k g hk'']
      by_cases he : j = k
      · simp only [ite_eq_left he]; exact hyg
      · simp only [ite_eq_right he]; exact hslots' k hk'
    obtain ⟨hz, hzmod⟩ := mixed_fill_regular x y hx hy
    have hzg : congruent (mixedInt x y) ((f.sub g).eval t) := by
      simp only [congruent] at hzmod hxf hyg ⊢
      rw [hzmod, Linear.eval_sub, Int.sub_emod x y, hxf, hyg, ← Int.sub_emod]
    exact ih (i + 1) (a.set j y) (b.set j g) y (mixedInt x y) g (f.sub g)
      hbound hmod (Or.inl hy) hz hyg hzg

private def startingList (t : Int) : List Int := (List.replicate 56 0).set 55 t
private def firstFill (t : Int) : List Int := fillInt 54 1 (startingList t) t 1
private def firstLinear : List Linear := fillLinear 54 1 ((List.replicate 56 (0, 0)).set 55 (1, 0))
  (1, 0) (0, 1)

private theorem firstFill_properties (t : Int) (ht : SeedOffset t) :
    filledBounds (firstFill t) t ∧ arrayCongruent (firstFill t) firstLinear t := by
  apply fillInt_properties
  · refine ⟨by simp [startingList], ?_, ?_⟩
    · simp [startingList]
    · intro j hj
      have hb : j < (List.replicate 56 (0 : Int)).length := by simp; omega
      rw [startingList, at_set _ 55 j t hb, ite_eq_right (by omega)]
      simp only [getElem!_pos (List.replicate 56 (0 : Int)) j hb, List.getElem_replicate]
      decide
  · refine ⟨by simp [startingList], ?_⟩
    intro j hj
    have hb : j < 56 := by simpa [startingList] using hj
    rw [startingList, at_set _ 55 j t (by simpa using hb), at_set _ 55 j (1, 0) (by simpa using hb)]
    by_cases he : 55 = j
    · simp [he, Linear.eval]
    · simp only [ite_eq_right he]
      have hn : j < (List.replicate 56 (0 : Int)).length := by simpa using hb
      have hm : j < (List.replicate 56 ((0, 0) : Linear)).length := by simpa using hb
      rw [getElem!_pos (List.replicate 56 (0 : Int)) j hn,
        getElem!_pos (List.replicate 56 ((0, 0) : Linear)) j hm]
      simp only [List.getElem_replicate, Linear.eval, Int.zero_mul, Int.add_zero]
  · exact Or.inr ⟨ht, rfl⟩
  · decide
  · simp [Linear.eval]
  · simp [Linear.eval]

private theorem congruent_sub {x y a b : Int} (hx : congruent x a) (hy : congruent y b) :
    congruent (x - y) (a - b) := by
  simp only [congruent] at hx hy ⊢
  rw [Int.sub_emod x y, hx, hy, ← Int.sub_emod]

private theorem regular_mix {x y : Int} (hx : Regular x) (hy : Regular y) :
    Regular (mixedInt x y) ∧ congruent (mixedInt x y) (x - y) :=
  mixed_fill_regular x y (Or.inl hx) hy

private theorem root_of_linear (a b inverse r t root : Int)
    (hinv : (inverse * a) % modulus = 1) (ht : SeedOffset t)
    (hrange : seedBase - modulus < root ∧ root < seedBase)
    (he : congruent (a * t + b) r) (hr : congruent (a * root + b) r) : t = root := by
  have h : congruent (a * t) (a * root) := by
    change (a * t + b) % modulus = r % modulus at he
    change (a * root + b) % modulus = r % modulus at hr
    exact (Int.emod_add_cancel_right b).mp (he.trans hr.symm)
  have recover (z : Int) : (inverse * ((a * z) % modulus)) % modulus = z % modulus := by
    rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod, ← Int.mul_assoc, Int.mul_emod, hinv, Int.one_mul,
      Int.emod_emod]
  have hmod := congrArg (fun x => (inverse * x) % modulus) h
  simp only [recover] at hmod
  change -1985680249 ≤ t ∧ t ≤ 161803398 at ht
  change -1985680249 < root ∧ root < 161803398 at hrange
  change t % 2147483647 = root % 2147483647 at hmod
  omega

private def Exceptional (t : Int) : Prop :=
  t = -1171354715 ∨ t = -1073741822 ∨ t = -452475753 ∨ t = -1073425010

private theorem exclusions_slot24 (x t : Int) (ht : SeedOffset t) (hn : ¬ Exceptional t)
    (hx : congruent x (-21 * t + 34)) : x - t ≠ modulus ∧ x - t ≠ modulus + 1 := by
  have h := congruent_sub hx (show congruent t t from rfl)
  have he : -21 * t + 34 - t = -22 * t + 34 := by omega
  rw [he] at h
  constructor
  · intro hm
    rw [hm] at h
    have hr := root_of_linear (-22) 34 97612893 modulus t (-1171354715) (by decide) ht
      (by decide) h.symm (by decide)
    exact hn (Or.inl hr)
  · intro hm
    rw [hm] at h
    have hr := root_of_linear (-22) 34 97612893 (modulus + 1) t (-1073741822) (by decide) ht
      (by decide) h.symm (by decide)
    exact hn (Or.inr (Or.inl hr))

private theorem exclusions_slot55 (x t : Int) (ht : SeedOffset t) (hn : ¬ Exceptional t)
    (hx : congruent x (1150029940 * t - 1860787531)) :
    t - x ≠ -(modulus + 1) ∧ t - x ≠ -(modulus + 2) := by
  have h := congruent_sub (show congruent t t from rfl) hx
  have he : t - (1150029940 * t - 1860787531) = -1150029939 * t + 1860787531 := by omega
  rw [he] at h
  constructor
  · intro hm
    rw [hm] at h
    have hr := root_of_linear (-1150029939) 1860787531 620949257 (-(modulus + 1)) t (-452475753)
      (by decide) ht (by decide) h.symm (by decide)
    exact hn (Or.inr (Or.inr (Or.inl hr)))
  · intro hm
    rw [hm] at h
    have hr := root_of_linear (-1150029939) 1860787531 620949257 (-(modulus + 2)) t (-1073425010)
      (by decide) ht (by decide) h.symm (by decide)
    exact hn (Or.inr (Or.inr (Or.inr hr)))

private theorem linear24 : firstLinear[24]! = (-21, 34) := by decide
private theorem linear7 : firstLinear[7]! = (-14930352, 24157817) := by decide
private theorem linear31 : firstLinear[31]! = (1134903170, -1836311903) := by decide
private theorem linear38 : firstLinear[38]! = (196418, -317811) := by decide

private def warmInv (i : Nat) (a : List Int) (t : Int) : Prop :=
  filledBounds a t ∧
  (∀ j, i ≤ j → j < 55 → congruent a[j]! (firstLinear[j]!.eval t)) ∧
  (7 < i → congruent a[7]! (-15126770 * t + 24475628)) ∧
  (31 < i → congruent a[31]! (1150029940 * t - 1860787531))

private theorem warm_first_prefix (n i : Nat) (a : List Int) (t : Int) (hi : 1 ≤ i)
    (hend : i + n = 55) (hinv : warmInv i a t) (ht : SeedOffset t) (hne : ¬ Exceptional t) :
    warmInv 55 (warmInt n i a) t := by
  induction n generalizing i a with
  | zero =>
    have he : i = 55 := by omega
    subst i
    exact hinv
  | succ n ih =>
    obtain ⟨⟨hlen, ht55, hslots⟩, hfuture, h7, h31⟩ := hinv
    let j := 1 + (i + 30) % 55
    let z := mixedInt a[i]! a[j]!
    have hib : i < 55 := by omega
    have hj : j ≤ 55 := by
      have hm := Nat.mod_lt (i + 30) (by decide : 0 < 55)
      dsimp [j]; omega
    have hz : Regular z := by
      have hx := hslots i hib
      by_cases hj55 : j = 55
      · have hi24 : i = 24 := by dsimp [j] at hj55; omega
        subst i
        have ha24 := hfuture 24 (by decide) (by decide)
        rw [linear24] at ha24
        change congruent a[24]! (-21 * t + 34) at ha24
        obtain ⟨hn0, hn1⟩ := exclusions_slot24 a[24]! t ht hne ha24
        dsimp only [z]
        rw [hj55, ht55]
        exact mix_slot24 _ _ hx ht hn0 hn1
      · exact (regular_mix hx (hslots j (by omega))).1
    have hs (k : Nat) (hk : k < 56) : (a.set i z)[k]! = if i = k then z else a[k]! :=
      at_set a i k z (by omega)
    have hnext : warmInv (i + 1) (a.set i z) t := by
      refine ⟨⟨by simpa using hlen, ?_, ?_⟩, ?_, ?_, ?_⟩
      · simpa [hs 55 (by decide), show i ≠ 55 by omega] using ht55
      · intro k hk
        rw [hs k (by omega)]
        split <;> first | exact hz | exact hslots k hk
      · intro k hik hk
        simpa [hs k (by omega), show i ≠ k by omega] using hfuture k (by omega) hk
      · intro hn
        by_cases he : i = 7
        · subst i
          have hj38 : j = 38 := by decide
          have ha7 := hfuture 7 (by decide) (by decide)
          have ha38 := hfuture 38 (by decide) (by decide)
          rw [linear7] at ha7
          rw [linear38] at ha38
          have hz' := (regular_mix (hslots 7 (by decide)) (hslots 38 (by decide))).2
          have hdiff := congruent_sub ha7 ha38
          have hcoef : Linear.eval (-14930352, 24157817) t -
              Linear.eval (196418, -317811) t = -15126770 * t + 24475628 := by
            simp [Linear.eval]; omega
          rw [hcoef] at hdiff
          rw [hs 7 (by decide), ite_eq_left rfl]
          simpa only [z, hj38] using hz'.trans hdiff
        · simpa [hs 7 (by decide), he] using h7 (by omega)
      · intro hn
        by_cases he : i = 31
        · subst i
          have hj7 : j = 7 := by decide
          have ha31 := hfuture 31 (by decide) (by decide)
          rw [linear31] at ha31
          have hz' := (regular_mix (hslots 31 (by decide)) (hslots 7 (by decide))).2
          have hdiff := congruent_sub ha31 (h7 (by decide))
          have hcoef : Linear.eval (1134903170, -1836311903) t -
              (-15126770 * t + 24475628) = 1150029940 * t - 1860787531 := by
            simp [Linear.eval]; omega
          rw [hcoef] at hdiff
          rw [hs 31 (by decide), ite_eq_left rfl]
          simpa only [z, hj7] using hz'.trans hdiff
        · simpa [hs 31 (by decide), he] using h31 (by omega)
    exact ih (i + 1) (a.set i z) (by omega) (by omega) hnext

private theorem warm_append (n m i : Nat) (a : List Int) :
    warmInt (n + m) i a = warmInt m (i + n) (warmInt n i a) := by
  induction n generalizing i a with
  | zero => simp [warmInt]
  | succ n ih => simp [Nat.succ_add, warmInt, ih, Nat.add_assoc]

private abbrev bounded (a : List Int) : Prop := ∀ x ∈ a, Regular x

private theorem read_regular (a : List Int) (h : bounded a) (j : Nat) (hj : j < a.length) :
    Regular a[j]! := by rw [getElem!_pos a j hj]; exact h _ (List.getElem_mem hj)

private theorem bounded_set (a : List Int) (h : bounded a) (i : Nat) (z : Int) (hz : Regular z) :
    bounded (a.set i z) := by
  intro x hx
  rcases List.mem_or_eq_of_mem_set hx with he | rfl
  · exact h x he
  · exact hz

private theorem warm_regular (n i : Nat) (a : List Int) (ha : a.length = 56)
    (hi : i + n ≤ 56) (hr : bounded a) :
    (warmInt n i a).length = 56 ∧ bounded (warmInt n i a) := by
  induction n generalizing i a with
  | zero => exact ⟨ha, hr⟩
  | succ n ih =>
    let j := 1 + (i + 30) % 55
    have hj : j < a.length := by
      have hm := Nat.mod_lt (i + 30) (by decide : 0 < 55)
      dsimp [j]; omega
    have hz := (regular_mix (read_regular a hr i (by omega)) (read_regular a hr j hj)).1
    let z := mixedInt a[i]! a[j]!
    exact ih (i + 1) (a.set i z) (by simpa) (by omega) (bounded_set a hr i z hz)

private theorem rounds_regular (n : Nat) (a : List Int) (ha : a.length = 56) (hr : bounded a) :
    bounded (warmRoundsInt n a) := by
  induction n generalizing a with
  | zero => exact hr
  | succ n ih =>
    obtain ⟨hlen, hb⟩ := warm_regular 55 1 a ha (by decide) hr
    exact ih _ hlen hb

private theorem final_first_round_step (t : Int) (a : List Int) (ht : SeedOffset t)
    (hx : ¬ Exceptional t) (ha : warmInv 55 a t) :
    (warmInt 1 55 a).length = 56 ∧ bounded (warmInt 1 55 a) := by
  obtain ⟨⟨hlen, ht55, hslots⟩, _, _, h31⟩ := ha
  obtain ⟨hn1, hn2⟩ := exclusions_slot55 a[31]! t ht hx (h31 (by decide))
  have hz := mix_slot55 a[31]! t (hslots 31 (by decide)) ht hn1 hn2
  change (a.set 55 (mixedInt a[55]! a[31]!)).length = 56 ∧ bounded (a.set 55 (mixedInt a[55]! a[31]!))
  rw [ht55]
  refine ⟨by simpa only [List.length_set] using hlen, ?_⟩
  let z := mixedInt t a[31]!
  intro x h
  obtain ⟨j, hj, he⟩ := List.mem_iff_getElem.mp h
  have hj' : j < a.length := by simpa only [List.length_set] using hj
  rw [← he, ← getElem!_pos (a.set 55 z) j hj, at_set a 55 j z hj']
  split
  · exact hz
  · exact hslots j (by omega)

private theorem first_round_regular (t : Int) (ht : SeedOffset t) (hx : ¬ Exceptional t) :
    (warmInt 55 1 (firstFill t)).length = 56 ∧ bounded (warmInt 55 1 (firstFill t)) := by
  obtain ⟨ha, hcong⟩ := firstFill_properties t ht
  have hinv : warmInv 1 (firstFill t) t := by
    refine ⟨ha, ?_, by omega, by omega⟩
    intro j _ hj
    exact hcong.2 j (by rw [ha.1]; omega)
  have ha := warm_first_prefix 54 1 (firstFill t) t (by decide) (by decide) hinv ht hx
  rw [warm_append 54 1 1 (firstFill t)]
  exact final_first_round_step t (warmInt 54 1 (firstFill t)) ht hx ha

set_option maxRecDepth 8192 in
set_option maxHeartbeats 10000000 in
private theorem exceptional_regular (t : Int) (hx : Exceptional t) : bounded (constructorInt t) := by
  have h : (constructorInt t).all (fun x => decide (Regular x)) = true := by
    rcases hx with rfl | rfl | rfl | rfl <;> decide
  simpa only [List.all_eq_true, decide_eq_true_eq] using h

private theorem constructorInt_regular (t : Int) (ht : SeedOffset t) : bounded (constructorInt t) := by
  by_cases hx : Exceptional t
  · exact exceptional_regular t hx
  · obtain ⟨hlen, hb⟩ := first_round_regular t ht hx
    exact rounds_regular 3 (warmInt 55 1 (firstFill t)) hlen hb

theorem new_valid (seed : I32) : DotNetRandom.new seed ⦃ rng => Valid rng ⦄ := by
  apply WP.spec_mono (new_spec seed)
  intro rng ⟨hleft, hright, harray⟩
  have hseed : SeedOffset (seedBase - magnitude seed.val) := by
    have hlo : -(2147483648 : Int) ≤ seed.val := by scalar_tac
    have hhi : seed.val ≤ (2147483647 : Int) := by scalar_tac
    change -1985680249 ≤ 161803398 - magnitude seed.val ∧
      161803398 - magnitude seed.val ≤ 161803398
    unfold magnitude
    split
    · decide
    · split <;> constructor <;> omega
  refine ⟨by omega, by omega, ?_⟩
  intro x hx
  have hm : x.val ∈ words rng.seed_array := List.mem_map.mpr ⟨x, hx, rfl⟩
  rw [harray] at hm
  exact (constructorInt_regular _ hseed _ hm).1

set_option maxRecDepth 8192 in
set_option maxHeartbeats 10000000 in
theorem seed_zero_inputs : DotNetRandom.new 0#i32 ⦃ rng =>
    rng.inext = 0#usize ∧ rng.inextp = 21#usize ∧
      rng.seed_array.index_usize 1#usize = ok 1440537475#i32 ∧
      rng.seed_array.index_usize 22#usize = ok 2028425576#i32 ⦄ := by
  apply WP.spec_mono (new_spec 0#i32)
  intro rng ⟨hl, hr, ha⟩
  refine ⟨UScalar.eq_of_val_eq hl, UScalar.eq_of_val_eq hr, ?_⟩
  have get (i : Usize) (value : I32) (hi : i.val < rng.seed_array.length)
      (h : (constructorInt 161803398)[i.val]! = value.val) :
      rng.seed_array.index_usize i = ok value := by
    have hb : i.val < (words rng.seed_array).length := by simpa [words] using hi
    have hw := (getElem!_pos (words rng.seed_array) i.val hb).symm
    change (rng.seed_array.val.map IScalar.val)[i.val] = _ at hw
    rw [List.getElem_map, ha, show seedBase - magnitude (0#i32).val = (161803398 : Int) by decide, h] at hw
    rw [Std.Array.index_usize, Std.Array.getElem?_Usize_eq,
      getElem?_pos rng.seed_array.val i.val (by simpa using hi)]
    exact congrArg Result.ok (IScalar.eq_of_val_eq hw)
  exact ⟨get 1#usize 1440537475#i32 (by simp) (by decide),
    get 22#usize 2028425576#i32 (by simp) (by decide)⟩

end PolyfishRandom

#print axioms PolyfishRandom.new_valid
#print axioms PolyfishRandom.seed_zero_inputs
#print axioms PolyfishRandom.guarded_negation
