# Hypothesis Driven Improvements

The idea is that we should get more systematic about coming up with a hypothesis for bottleneck on a performance metric, come up with experiments that move it, and either "commit" or "reject" it.

This will be the loop we will run continuously to ensure the Polybot continues to improve and get better, to eventually reach human-level capabilities.

Our #1 objective is to figure out how to get into a smooth learning curve regiment. Once we figure that out and can see more training time leads systematically to better playing from the AI, then we can deploy training regimen on the Cloud and let it run over 5M self-play games to reach human-level performance. We only have one shot at a $1M training run and we cannot waste it.

## Protocol

1. Name the bottleneck metric (currently: `villages_t2c_first_cond` at `villages_first_rate` ~1.0).
2. Write the EXP entry **before** running anything: the hypothesis (why we believe it), the exact change, and the expected result as a number with a sample size.
3. Measure. Fast loop: n=32 benchmark on a fixed worst-case tribe pair (Bardur+Imperius) with a fixed model snapshot, run in a scratchpad dir. Slow loop: a live training run read through `training_log.csv` / the dashboard. A training run is not an experiment by itself — it's the slow-loop measurement that closes out whichever EXPs shipped into it, recorded as a validation note, not a numbered EXP.
4. Verdict: **COMMITTED** or **REJECTED** (rejected changes get reverted the same day). We only keep what the data pays for.
5. Ambiguous outcomes become **WATCH** items with an explicit trigger that promotes them back to an EXP.

Shorthand used below: results quoted as `rate/cond` = fraction of games that capture a first village at all / mean capture turn over the games that did. Benchmarks are greedy-teacher-seat unless marked "production mix" (75% net + 25% anchor, the real self-play blend).

*EXP 1–9 are backfilled on Jul 10, 2026 — they were run before this document existed. From EXP 10 on, entries are written before the experiment runs.*

## Standing note (Aug 18, 2026): every gauge-derived verdict below is provisional

The strength gauge — the instrument EXP 10 built and EXP 11 wired into the loop —
**never recorded a reading**. `arena` rejected `--dump-stats-dir`, which
`run_gauge_match` always passed, and the loop tested whether the win count parsed
rather than checking arena's exit code: it printed `GAUGE: arena reading failed
to parse — skipping this reading` and continued. `ladder.py record` therefore
never ran, so `ladder.json` gained no readings, no plateau strike could fire, no
anchor could freeze at ≥80%, and `.anchor_decay_start` was never written. See P2
in `expert_pipeline_audit.md`.

Consequently **EXP 11's plateau observation and EXP_ELO_002's "+1pp, the +8pp
success bar was NOT met" were drawn from an instrument that was returning parse
failures, and both are provisional pending a re-baseline.** Any reading taken by
hand in that period is a real match but is not comparable across iterations for
four further reasons, each since fixed: maps were re-rolled every reading (no
`--seed`), `arena` searched the un-obscured game while self-play searched a
fog-obscured clone, the gauge played 30-turn games against 45-turn training
games, and the map generator gave seat 2 an island start in ~1/3 of Tiny/Drylands
seeds.

This does not overturn any verdict — it withdraws the evidence for the
gauge-derived ones. Behaviour-metric verdicts (EXP 1–9, EXP_ELO_001's per-turn
diagnosis) are unaffected; they were measured on the training log, not the
ladder. The re-baseline is the first thing that should happen on the repaired
instrument, and until it exists no EXP registered on Aug 18 can be closed out.

## EXP 1: Auxiliary training heads (ownership / fog / SPT+5 / opponent tech)
*Jul 9, 2026 · COMMITTED, watching*

The value head learns from one number per game: who won. Four new training-only heads make the net also predict final territory, hidden enemy units, income five turns ahead, and opponent tech — free supervision that forces it to understand the game, not just guess winners.

### Expected Results
Aux losses trend down over ~10 iters while policy CE stays at its floor and win-MSE doesn't degrade >10% for 5+ consecutive iters. Long-term: better value generalization from a richer trunk.

### Actual Results
Over run 1783687051 (51 iters): fog ~0.039–0.043, spt 0.026→0.032, ownership 0.22→0.26, tech 0.27→0.29 — flat to slightly **rising**, not falling. But games got longer and richer in the same window (avg moves 495→525, captures/SPT up), so the targets themselves got harder; policy CE fell 2.20→2.08 throughout, no corrosion signature. **Verdict: COMMITTED.** WATCH: shares a trigger with the value-head decline in EXP 10 — if aux stays high while policy/value both fit, that's the trunk-saturation signal (capacity trigger).

## EXP 2: De-censor the first-village metric + log the tribe pair
*Jul 9, 2026 · COMMITTED*

Instrumentation, not behavior. The first-village metric counted a no-capture game as "captured on the last turn", mixing slow with never; tribe pairs also shift the baseline ~2 turns. Split it into capture rate plus average turn when captured, and log the tribe pair.

### Expected Results
Separate capture *rate* from capture *speed*; make the turn-4.5–5.5 bar directly measurable per tribe pair.

### Actual Results
Revealed the old model's rate was ~0.8 — censoring alone inflated t2c by ~1.5–2 turns, and Oumaji/rider pairs run ~5.5 while warrior pairs ran 7–8. New CSV columns (`villages_first_rate`, `villages_t2c_first_cond`, `tribes`) + dashboard lines were evaluated; in the canonical training log header ([polyfish-rs/training_log.py:53](polyfish-rs/training_log.py#L53)), first-village timing was consolidated into `villages_t2c_first`. **Verdict: COMMITTED.**

## EXP 3: Deeper search — Gumbel 64 → 256 sims
*Jul 10, 2026 · REJECTED*

Early game turns are shallow — only 4–5 plies each — so maybe the bot captures late simply because 64 search sims can't look far enough ahead. We quadrupled the budget to 256 sims to test whether first-village speed is search-bound.

### Expected Results
cond drops toward ~5 if first-capture speed is search-depth-bound.

### Actual Results
n=32, Bardur+Imperius: rate 0.81→1.00, cond 7.9→**7.3**, throughput 129.7→56.9 moves/s (2.3× wall-clock). Depth fixed the never-capture *tail*, not speed: a first capture is a multi-**turn** walk, beyond any single-turn search horizon — priors and the value net have to carry direction between turns. **Verdict: REJECTED — stay at 64 sims.**

## EXP 4: Approach gradient in the expansion evaluator
*Jul 10, 2026 · COMMITTED (part of the EXP 5–7 stack)*

Nothing rewarded getting closer to a village — only the capture itself paid out. We added a small evaluator bonus that grows as a unit closes in on the nearest visible village, so self-play credits progress along the walk, not just the payoff. Standing still earns nothing.

### Expected Results
Shaped self-play credits partial approach before the capture lands, giving the value net a gradient across the multi-turn walk.

### Actual Results
No isolated benchmark — landed as part of the EXP 5–7 stack (stack results under EXP 7). **Verdict: COMMITTED as part of the stack.**

## EXP 5: Doorstep flight — Chebyshev distances + curiosity damping
*Jul 10, 2026 · COMMITTED*

Replays showed a unit two tiles from a village walked away half the time. Two bugs: distance used Manhattan math though units move diagonally, and exploration bonuses outbid the last approach steps. Fixed the math and damped curiosity when a capture is within two tiles.

### Expected Results
Large cond drop — this looked like *the* bug.

### Actual Results
Alone: cond ~8.9→8.93, no change. The fix was real but invisible, because the anchor "teacher" wasn't the greedy scorer at all (see EXP 7) — rollout noise drowned the ordering gradient. Included in the post-swap stack measurement. **Verdict: COMMITTED — necessary, not sufficient. Lesson: verify the change is actually on the measured path before benchmarking it.**

## EXP 6: Capture must outrank attack
*Jul 10, 2026 · COMMITTED*

In the move-ordering scores, the best attack (110) outbid capturing a village (99.8) — so a unit standing on a village would swing at an enemy instead of taking it. We raised capture scores above every possible attack score, so taking the village always wins.

### Expected Results
d=0 always converts to a capture.

### Actual Results
d=0 capture rate 100%; benchmark cond 6.47→**6.22** at rate 1.00 (n=32, Bardur+Imperius). **Verdict: COMMITTED.**

## EXP 7: Greedy anchor — replace the rollout-MCTS teacher
*Jul 10, 2026 · COMMITTED*

A quarter of self-play games use a teacher seat meant to demonstrate good habits. That seat ran a noisy rollout search that drowned out our tuned move ordering — the teacher never taught it. We swapped in the plain greedy scorer, the same scores the net's search priors use.

### Expected Results
Teacher demonstrates 4–6-turn first captures; training data quality jumps.

### Actual Results
Anchor seat: 0.94/8.9 → **1.00/6.47** (n=32, worst-case pair), with EXP 4–5 riding along. Largest single gain of the campaign. **Verdict: COMMITTED.**

## EXP 8: Frontier-resource beacon
*Jul 10, 2026 · COMMITTED*

Resources only spawn next to villages, so a fruit at the edge of the fog hints a hidden village sits nearby — the cue a human steers by at spawn (Verdi's screenshot). We added a pull toward resources that still have unexplored tiles around them.

### Expected Results
Blind-phase exploration steers toward hidden villages instead of random fog; cond drops on maps where no village is visible at spawn.

### Actual Results
Took three tries. v1 (pull toward any resource not explained by a known village) regressed ~1.5 turns: units parked on the fruit when their sight couldn't reach the hidden village behind it. v2 scaled the pull by how open the surrounding area is, which fixed the parking. v3 fixed the deeper bug: the capital's own structure "explained away" every fruit inside spawn vision — the exact evidence a human uses — so the rule became "resource still touching fog within 2 tiles". Final benchmark: 0.97/**5.97** (best single result of the campaign) vs 1.00/6.22 for the veto version — a statistical wash at n=32; kept v3 because it encodes the real signal instead of filtering it out. Remaining gap: greedy walks to the nearest single fruit and can't read the two-fruits-same-side direction cue; that inference is the net's job. **Verdict: COMMITTED.**

## EXP 9: Stronger center pull (×2)
*Jul 10, 2026 · REJECTED*

Villages are denser toward the middle of the map, so when a unit sees no village and no fruit, sweeping harder toward the center might find one faster. We doubled the center-pull weight in the move ordering to test it.

### Expected Results
Faster blind discovery, cond drop.

### Actual Results
cond 6.22→6.39 with a rate dip — the center pull overrode useful local evidence. Reverted same day. **Verdict: REJECTED (center weight stays ×1).**

## Training validation — run `1783687051` (slow-loop readout for EXP 4–8)
*Jul 10, 2026 · COMPLETE — 60 iterations*

Not a numbered experiment — nothing new changed here. This run is the slow-loop measurement that closes out the committed stack above: train on the new teacher and shaping for 60 iterations and watch whether the net absorbs it into its own play.

### Expected Results
Pre-registered: capture rate pins ~1.0; cond grinds from ~7 toward the low 5s, ending below the static teacher's own benchmark (6.2 on the worst pair, 6.58 in production mix).

### Actual Results
Cond fell 6.02 (first 10 iters) → 5.40 (iters 11–30) → **5.24** (last 10), at rate ~0.97 throughout; the censored metric went 6.54→6.02 (it hovered ~7.5 before the stack). Tribe-controlled, same trend: Imperius↔Kickoo ~6.6→~5.8, Oumaji↔XinXi ~5.0→**~4.5**. The net ends *faster than the teacher that bootstrapped it* — the direction-reading it adds over greedy nearest-fruit is real. Economy grows too: SPT@10 6.10→7.01, SPT@5 3.96→4.18; policy CE 2.20→2.08. First strength reading: the iter-60 league match vs the pre-fix checkpoint scored 5310 to 4907 for the current net (+8% — one match, average score, not a win rate). **Outcome: pre-registration met on speed and on beating the teacher; rate landed 0.97 vs the 1.0 target — residual resolved Jul 11, see the rate-residual WATCH below.**

WATCH items from this run:
- **Value head**: value_r2 slid 0.701→0.661 over iters 1–51 while games lengthened (avg moves 495→525), then held flat ~0.66 for the last 10. Plausibly the data just got harder. Trigger: r2 < 0.60 or the slide resumes → run the fixed-holdout probe (candidate below).
- **Rate residual — RESOLVED (Jul 11)**: dumped every zero-capture game from a 128-game Kickoo+Bardur probe (new `self_play --dump-failed-dir`: watcher replay + full per-decision search traces). All 7 were **Domination wins** — one side captured the enemy capital on turn 6–10 and the game ended before anyone banked a neutral village. Not lost units: the winner rushed (the greedy anchor does it too, in 2 of 7), the loser pulled units home to defend and died. The metric counts these wins as capture failures — third censoring artifact of this campaign. Artifacts: `polyfish-rs/replays/failed_games/`.
- **League cadence**: the six-run drought is explained — the GN migration quarantined every old checkpoint into `checkpoints/bn_era/`, and the selector needs ≥2 eligible `model_checkpoint_iter*` files before it fires. It self-healed at iter 60, but checkpoint-every-50 means one league reading per ~7h of training. Candidate fix: denser checkpoints or a standing arena benchmark vs the frozen `model_checkpoint_iter50_20260710_015335` (pre-fix reference).

## EXP 10: Strength gauge — the frozen-anchor Elo ladder
*Jul 11, 2026 · COMMITTED — and it immediately caught our biggest blind spot*

All our metrics so far measure behavior — capture speed, SPT, policy loss — not strength. This adds the missing y-axis: paired arena matches against frozen reference models, chained into one Elo curve. It's the line that must keep rising before we commit real money to the long cloud run.

### Design (instrumentation, no behavior change)

- **Reading**: n=32 seeds, sides swapped (64 games), `arena` at gumbel 64/k=16, `--gamemode 2`. Win rate = wins + draws/2.
- **Ladder rules**: a reading every 10th iteration vs the *active anchor* (a frozen checkpoint that never changes). ≥80% → freeze the current model as the next anchor and measure the link vs the outgoing one at n=64. Audit every 50 iters vs Greedy + one retired anchor — observed vs chain-predicted win rate flags Elo inflation/cycles.
- **Permanent floor anchor**: the Greedy backend (the production teacher seat), Elo 0 by definition — a non-net agent that can't join net-vs-net strategy cycles.
- **Backfill today**: `gn_v2` → `iter50_015335` → `iter50_220138` → current, each vs Greedy plus the informative net-vs-net pairs.

### Expected Results (pre-registered before any match ran)

1. Current beats Greedy at **≥60%**; if ≥80%, Greedy retires to audit duty on day one.
2. Monotonic ordering vs Greedy: `gn_v2` < `iter50_015335` < current.
3. Current vs `iter50_015335` ≥55%.
4. Transitivity: current vs the chain prediction within ~±10pp (no cycle).

### Actual Results

Backfill (n=32 paired, Domination, gumbel 64/k=16; Elo vs Greedy = 0; reading CI ≈ ±9pp):

| model | vs Greedy | ≈ Elo |
|---|---|---|
| `gn_v2` (era start) | 3.1% | −600 |
| `iter50_015335` (pre-fix run) | 23.4% | −206 |
| `iter50_220138` (latest run, iter 50) | 43.8% | −43 |
| current `model.safetensors` (iter ~60) | 25–34% | −110 to −190 |

Net-vs-net links: current beats `iter50_220138` at 53.1% (final-10-iters regression scare was sampling noise) and `iter50_015335` at 73.4%, inside the 63–74% chain prediction — **transitivity holds, the ladder chains**.

Pre-registrations #2–#4 met. **#1 failed: the net still loses to its greedy teacher ~2:1** while every behavioral metric said "improving" — village speed measured an opening skill, not strength. The good news is the trend: **~+500 Elo across the era, monotonic at every rung**. Graduation target for the next stint: >50% vs Greedy.

Method notes: vs-Greedy readings scatter more than net-vs-net, so the curve rides on net anchors (Greedy is for audits); the gauge is pinned to `--gamemode 2` (mode is a net input feature *and* a greedy-evaluator branch — Perfection under-read the net); arena now runs on the self_play eval-server stack (net-vs-net reading: 20 min → 83 s). Also found and fixed: arena let MCTS search mutate the real game (production was safe — `Brain` searches a clone); the corruption it caused proves some undo callbacks don't roundtrip exactly — WATCH if search ever goes clone-free.

## EXP 11: Gauge in the loop — auto-ladder + plateau early-stop
*Jul 11, 2026 · pre-registered, shipping*

Wire the EXP 10 reading into `run_training_loop.sh`: every `LEAGUE_INTERVAL` iters, arena vs the active anchor, appended to `ladder.json` (anchors + readings, human-readable, via `ladder.py`). ≥80% freezes the model as the next anchor (n=64 link match). Audit every 50 iters vs Greedy + a rotating retired anchor. Early stop: over the last 8 readings vs the same anchor, window means flat-or-down AND slope ≤ 0 counts one strike; two consecutive strikes ends the run — ~80+ iterations of evidence of non-improvement, robust to single-reading noise (±9pp).

### Expected Results
Next stint: readings every 10 iters climb from ~25–34% vs Greedy toward the >50% crossing; no false plateau stop on the way; first anchor freeze at ≥80%.

### Actual Results
It worked but we see it actually plateauing and the trained NN unable to beat the teacher enough to be made an anchor. It wins ~25% of the time against greedy-only.

**Note (Aug 2026, #31):** the shipped gate drifted from the rule registered
above — the slope conjunction was dropped for a Wilson-interval overlap test,
which strikes on any climb it cannot prove and so would have stopped a run
improving at exactly EXP_ELO_002's registered rate. The registered rule is
restored. This does not rehabilitate the plateau verdict recorded here: that
reading came from an instrument that never recorded a reading at all (audit P2),
and remains withdrawn pending the re-baseline.

---

*From here on, experiments are named by track: `EXP_ELO_*` targets the strength gauge (win rate vs the Greedy anchor / Elo curve). Other tracks get their own prefixes as they open.*

## EXP_ELO_001: Loss autopsy vs Greedy — name the mid-game bottleneck
*Jul 11, 2026 · pre-registered*

The net now opens faster than its teacher (t2c 5.24 vs 6.2) yet loses to it 2:1, and the ladder's vs-Greedy readings show a ~1,600-point average score gap (net ~3,800, Greedy ~5,400). Every metric we've optimized so far is an opening metric; the losses are being decided somewhere we don't measure. Hypothesis: Greedy pulls away in a specific mid-game window, and the first diverging sub-metric (SPT cadence, city count, army value, or units lost) is nameable and becomes the successor to `villages_t2c_first_cond` at the top of the protocol.

**Change (instrumentation only):** arena learns `--dump-stats-dir`: per-turn samples (score, SPT, city count, unit count, total unit cost, tech count — both sides) written as one JSON per game. Reading: the standard gauge setup — n=32 seeds sides-swapped (64 games), gumbel 64/k=16, `--gamemode 2`, metal eval — vs the Greedy backend, then plot the per-turn curves split by win/loss.

### EXP_ELO_001 Expected Results
A divergence window: Greedy's score curve breaks away from the net's between roughly turn 8 and turn 20, led by one identifiable sub-metric. Falsifiers: if the gap is uniform from turn 0, the opening work never mattered for strength; if it only appears at endgame, the bottleneck is closing, not economy. Either way the output is the new #1 bottleneck metric.

### EXP_ELO_001 Actual Results
n=32 seeds (64 games), model 37.5% — reading consistent with the ladder band. The score crossover lands in the predicted window (turn 8–9, gap peaking ~turn 16), but the causal chain starts earlier and has a clear shape:

1. **Units first (turn 3–4):** Greedy trains units immediately (3.0 vs 1.8 by turn 4) and never stops — by turn 16 its army value is 30 vs 13 (in its wins: 41 vs 10, then it kills us by ~turn 20).
2. **Expansion stalls after the first village:** first-capture speed is fine (the EXP 2–9 skill is real), but the model reaches a 3rd city in only **39% of games vs Greedy's 81%** — in Greedy's wins it's **20% vs 100%**. The model grabs one village and stops; Greedy runs an expand-forever engine.
3. **SPT follows cities (turn 6–8 on):** 8.4 vs 15.9 by turn 16 — a direct consequence of the city gap, amplified by harvests.
4. **Tech is anti-correlated:** the model out-researches Greedy in every split, including its losses (t24: 17.3 vs 12.1 techs). It converts stars into research (early score!) while Greedy converts them into units and cities. The model's early score *lead* (turns 1–7) is exactly this — buying scoreboard points that don't compound.

**Verdict: COMMITTED (instrument + diagnosis).** The opening-village campaign taught a skill the model has; the game is decided by expansion *continuation* and army production, where it under-invests — plausibly a research-shaped local optimum (tech = immediate score = shaped reward). New #1 bottleneck metric: **third-city rate** (target: ≥0.8 by turn 13, Greedy's level), with army value @ turn 12 as the co-metric. Caveat: per-turn means past ~turn 18 are survivorship-biased (Greedy's wins end ~turn 20, the model's ~turn 24).

## EXP_ELO_002: Hold the greedy anchor until the gauge crosses 50%
*Jul 11, 2026 · pre-registered*
<!-- heading restored Aug 18, 2026: it was lost in an edit, leaving this entry
     running on from EXP_ELO_001's results. Text below is unchanged. -->

The plateau's timing matches the crutch schedule, not a capacity wall: `anchor_frac` starts at 0.25 and decays 0.97^iter to its 0.1 floor by ~iter 30, and the heuristic prior weight decays 0.5→0.1 on the same clock — so from mid-run onward ~90% of games are weak-net-vs-weak-net. Value targets from those games teach "who beats a weak net", not "who beats Greedy". EXP 7 showed the teacher seat was the largest single gain of the campaign; we then removed it on a schedule instead of on a condition, while the model was still below the teacher.

**Change:** the loop holds `anchor_frac` at its starting 0.25 (no decay) while the latest ladder reading vs Greedy is <50%; once a reading crosses 50%, the decay clock starts from that iteration. Heuristic prior weight keeps its existing schedule — one variable at a time.

### Expected Results
Vs-Greedy gauge readings (n=32 every `LEAGUE_INTERVAL` iters) resume climbing: mean of the first 3 post-change readings ≥ the last pre-change window mean + 8pp, and no plateau strikes fire in the first 30 iters. Secondary (from EXP_ELO_001): third-city rate climbs toward Greedy's 0.81. Falsifier: 3 consecutive readings flat within ±5pp of the old mean → REJECT (teacher starvation isn't the plateau; escalate to the capacity trigger from EXP 1/10 or the shaping candidate from EXP_ELO_001's findings).

**Method amendment (Jul 11, pre-readout):** the first stint runs at a REDUCED budget (`-n 16 -k 4`, 20 iters, gauge every 5) — the new fast-experiment tier. Greedy uses no search, so a smaller budget weakens only the net's side: these readings sit at a lower level than the 64/k=16 ladder history and MUST NOT be compared to the 25–34% pre-change band or chained into the canonical Elo curve. Judge this stint within-budget only: the slope across its own readings plus the third-city-rate trend in the training log. A climb at 16 sims = mechanism confirmed (extend/rerun at full budget for the registered +8pp criterion); flat at 16 sims is *weak* evidence against — the search-improvement operator is also degraded at 16 sims — so a null here gets one re-test at 64 before REJECT.

### Actual Results
Run `1783809008`, 80 iters total: 20 at 16/k=4 (readings 30/33/23/27% — flat, as covered by the method amendment), then 60 overnight at the registered 64/k=16. The six 64-sim readings vs Greedy: **31.2, 37.5, 23.4, 35.9, 40.6, 33.6%** (Elo −137 → best −66, ending −118).

Against the registered criteria: first-3 mean 30.7% vs the ~29.5% pre-change window = **+1pp — the +8pp success bar was NOT met**. The falsifier also did not fire (37.5% and 40.6% both broke the ±5pp flat band; plateau strikes 0). Within the run, first-3 → last-3 means rose 30.7% → 36.7% (+6pp, ~1.2σ — suggestive, not conclusive alone).

The behavior curves carry the real signal. Across readings 30→80: the post-t15 city collapse shrank (t15→t25 bleed −0.67 → −0.32/−0.41), SPT@t25 rose 6.3 → ~7.2–8.1, army value@t25 8.0 → ~9.7–10.7, and the t25 score gap roughly halved (−1471 → −547/−878) — with Greedy's own curves *pulled down* at the good readings (the model interfering with a fixed opponent). Value R² dipped 0.72→0.67 while the first-ever 30-turn training data arrived (iters 22–50), then recovered to 0.74 — the late-game distribution was absorbed. Confound to note: the curriculum crossed into the 30-turn stage at iter 16, so "restored anchor signal" and "first late-game training data" are entangled in this window. Also: the 16-sim P2-seat skew did not replicate at 64 sims (P1 77 wins vs P2 52) — artifact/noise.

**Verdict: WATCH — mechanism engaged (value head learning, late-game behavior healing, no plateau), but the strength conversion is a slow climb, below the registered bar.** The anchor hold stays in place (it's condition-gated and the data shows no harm). This outcome is precisely the promotion trigger for EXP_ELO_003 below.

### Queued follow-up — EXP_ELO_003: anchor dose-response (0.25 → 0.4–0.5)
Promoted to a live EXP only after 002 reads out. Trigger: 002 shows a real but slow climb (readings rising but <8pp over 3) → test whether more anchor games speed value-head relabeling. Run with `ANCHOR_FRAC=0.4`–`0.5`, watch vs-Greedy win rate + third-city rate, and watch policy CE for imitation-regression (anchor games record the greedy seat as teacher targets — too high a dose re-anchors the policy to the teacher, whose ceiling we're trying to pass; it also risks overfitting an exploit lane against a deterministic opponent instead of general strength). If 002 outright fails its falsifier, skip 003 — dose was never the variable.

---

*Aug 18, 2026 — the entries below were written after the changes landed, which is
backwards for this protocol and is called out deliberately. Two repair waves fixed
the pipeline and the gauge (see `expert_pipeline_audit.md`) and carried several
behaviour changes with them. Each is registered here as its own EXP so it can be
judged, but **none has been run: no gauge reading exists on the repaired
instrument yet, so none of these has a verdict.** They are all ON by default
except EXP_SEARCH_001, which means one re-baseline reading cannot separate them —
plan the re-baseline accordingly.*

## EXP_LABEL_001: One zero-sum value label (`REL_W` 0.4 → 1.0)
*Aug 18, 2026 · REGISTERED, NOT YET RUN*

Two constants disagreed about whether the value label is zero-sum:
`FINAL_OUTCOME_REL_W = 1.0` ("an absolute own-progress component is NOT
antisymmetric") governed the final-outcome tail, while `reward::REL_W = 0.4`
("abs-dominant: rewards it regardless of the opponent") governed the TD body —
which carries `TD_W = 0.7` (`src/bin/self_play.rs:52`), so 70% of the label was
60% non-antisymmetric. The MCTS backup negates across every player-turn boundary
(`mcts_common.rs`), which is only valid for antisymmetric v, so the absolute
share was being corrupted through every EndTurn-crossing line — mildly in a
2–3 ply tree, worse as search deepens (and EXP_SEARCH_001 deepens it).

This is a **restoration, not a new idea**: notes.md's "Phase-1 training-signal
fixes" (Jul 8) already set both weights to 1.0 for exactly this reason, and 0.4
came back in a later re-import. The measured problem that motivated an absolute
share is real — in mirror play the relative swing nets to ~0 and the label goes
empty (Jul 7–8 decision traces) — and is attacked in the DATA instead, via
greedy-anchor games that make passivity actually lose.

**Change:** one constant, `reward::REL_W = 1.0` (`src/ai/reward.rs:26`), read by
both the TD body (`:47`) and the final-outcome tail (`self_play.rs:560`).
`GOOD_BOT_FINAL_SCORE` (`self_play.rs:49`) is live again as the absolute
yardstick, reachable only by lowering `REL_W`.

### Expected Results
Vs-greedy gauge on the fixed seed set (n=32 seeds sides-swapped) at or above the
pre-change 25–34% band, and `value_r2_holdout` no worse than −0.05 versus the
in-sample series it replaces. Direct co-metric: `vlab_wl_share` (the win/loss
share of the label's magnitude, plotted on the dashboard) rises.

### Falsifier
Three consecutive readings below the lower bound of the pre-change band →
REJECT and restore the split constants. **Check A2b first:** the label still
reads raw `score` (`reward.rs:54`) while training plays Domination, and score was
measured ~8pp worse than unit count at predicting the winner at every turn. A
zero-sum label built on the wrong quantity is not evidence against zero-sum.

### Actual Results
NOT YET RUN.

## EXP_LABEL_002: The `v_progress` head leaves the search Q (aux-only)
*Aug 22, 2026 · REGISTERED, NOT YET RUN · corrective, no measurement bar*

`GumbelNode::q_value()` returned `value_sum / visits + own_progress`, and the
root q_value is the TD bootstrap for the value label (`last_root_value`
→ `self_play.rs`'s `td_lambda_labels`). Two consequences, neither intended:

1. **The label was backend-dependent.** Only candle computes the head
   (`eval_server.rs:279-288`); tch (`:299-300`) and metal (`:657-659`, "MPSGraph
   doesn't compute the progress head") stub it to `0`. Identical games therefore
   produced different training data depending on which box generated them, and
   gauge readings taken on different backends were not comparable. This is the
   same failure family as the candle strided-tensor bug — an Apple run and a
   Linux run of the same weights were not training the same learner.
2. **It mis-signed under adversarial search.** `value_sum` holds the edge value
   in the **parent's** perspective (Gumbel convention, `mcts_common.rs`), while
   `own_progress` is the node's own mover's predicted city share. A handover
   child's Q therefore gained the *opponent's* progress un-negated, confounding
   EXP_SEARCH_001 — the one landed-but-unmeasured arm that can be cleanly A/B'd
   against the re-baseline.

3. **It reached the exported policy targets, not just the value label.**
   Beyond what #33 records: `extract_policy_targets` builds π′ from
   `sigma_completed_q(child_qvalues, ...)` (`gumbel_mcts.rs`), and those are
   `q_value()`s — so the *policy* target written into every training sample
   carried the progress term as well. Worse, `own_progress` is `0.0` on an
   unexpanded child, so within one node the term was added to in-cut children
   and not to out-of-cut ones, biasing π′ toward whatever the search happened
   to expand. `recommend_final_move` reads the same values, so it moved the
   played move too.

The term was not small: `progress_target` is a city share rescaled to ±1
(`self_play.rs:2300-2304`), the same magnitude as Q itself.

**Change:** `q_value()` returns the mean action value only; the `own_progress`
field and the vestigial `progress_sum` are gone from `gumbel_mcts.rs`, as is the
`(value, progress)` leaf tuple that existed only to feed them. `mcts_zero.rs`
already ignored the head, so the two search implementations now agree. The head
itself is untouched and still trained — `network.rs`'s `v_progress`, `train.py`'s
MSE on the `progress` target, and the target `self_play` writes are all as they
were. It is now aux-only, like the `aux_*` heads.

This is a **correction, not a hypothesis**: `git log -S own_progress` puts its
introduction in `0290a89` ("fixed improper city / capital target scoring") with
no registered rationale, and no verdict in this log depends on it. Nothing is
being traded away, so there is no success bar — but it changes what the search
computes, so it must land *before* the re-baseline rather than during it.

### Expected Results
Root values return to the value head's own scale (a perturbation probe moved
`last_root_value` from −0.46 to 273.55 before this change). Candle-generated and
tch/metal-generated training data — both value labels and policy targets —
become interchangeable. Because π′ changes, self-play trajectories differ from
any previous run even at a fixed seed, so this is behaviour-affecting in the
same sense as the movegen-ordering fix: no metric taken before it is comparable
with one taken after.

### Falsifier
Not falsifiable as a strength claim, and should not be treated as one. The one
outcome that would argue for the *other* repair — implementing the head in
tch/metal and sign-flipping it across handover edges — is a re-baseline that
comes in materially below the pre-change candle band, which would suggest the
progress term was carrying real signal rather than noise. Held by
`tests/test_progress_head_not_in_search.rs`, which perturbs `v_progress` and
asserts the search does not move; it was verified to fail before this change.

### Actual Results
NOT YET RUN.

## EXP_SEARCH_001: Adversarial in-tree search — give the opponent its turn
*Aug 18, 2026 · REGISTERED, NOT YET RUN · off by default*

The single largest behaviour defect found in this repo. `Game::simulate_move`'s
`EndTurn` branch looped `end_turn()` until control came back to the mover,
deleting every opponent turn in between — the comment read "Single-player MCTS:
skip enemy turns". The opponent still collected income and had its units
refreshed; it simply never acted. Measured: `simulate_move(EndTurn)` left player
1 to move while the opponent's stars went 5→7 and its units' `moved` flags reset;
a 60-ply descent across 15 turn boundaries visited only player 1; and production
`self_play` reported 5.06 in-tree `EndTurn` edges per move decision at only 16
MCTS iterations. So the search has always been optimising against an opponent
that banks resources and passes.

The two-player machinery was already built and correct (player-aware sign-flipping
backup, POV-correct leaf features, per-mover edge rewards); only `game.rs`
short-circuited it.

**Change:** `game::adversarial_search()` (`src/game.rs:34`, override
`set_adversarial_search` `:51`, env `POLYFISH_ADVERSARIAL_SEARCH=1`,
`arena --adversarial`) makes the `EndTurn` branch hand over exactly once
(`:390`). Shipped with it, because a naive flip hands control to an opponent with
no army: `clone_for_mcts` (`:258`) confines the in-tree opponent to the root
player's vision, so it plays a **belief-state** opponent — only the units, cities
and tiles the root player can currently see. Sign handling was audited in every
backend (`mcts_zero.rs:57` negates a handover child before comparing siblings via
`mcts_common::edge_hands_over` `:159`; `mcts.rs:72` minimises at opponent nodes;
`gumbel_mcts.rs:1290` refuses to re-root tree reuse across a handover).
`tests/adversarial_search.rs` pins the switch and the handover.

**Default OFF.** Nothing in `run_training_loop.sh` sets it.

### Expected Results
Head-to-head at equal sims, 32 seeds sides-swapped, same weights both sides:
adversarial ≥60% vs non-adversarial. Behaviour co-metrics unchanged or better
(third-city rate by t13, army value @ t12). Cost must be measured on the same
run: a turn of horizon now costs ~2× the plies (`brain.rs:423-426`), so also
compare at equal **wall-clock**, not only at equal sims.

### Falsifier
<55% at equal sims AND no better at equal wall-clock → keep it off, and record
that the null opponent was not the binding constraint. Note the honest weakness
of the fix before running it: a belief-state opponent that can only move what we
can see is a *weak* opponent model, not a correct one — a null result may be
about the belief state rather than about adversarial search.

### Actual Results
NOT YET RUN.

## EXP_SEARCH_002: `max_turns_ahead` honours its `max_turns` argument
*Aug 18, 2026 · REGISTERED, NOT YET RUN*

The in-tree horizon function ignored the argument it was given and hard-coded a
20-turn game: `if turn < 8 { 5 } else { (20 - turn).max(2).min(20) }`. From turn
18 onward it returned the floor of 2 — and the curriculum has been generating
30-turn and 45-turn games since well before that, so for most of every training
game the search was running at its minimum horizon for no stated reason.

**Change:** `(max_turns - current_turn).clamp(MIN_TURNS_AHEAD, MAX_TURNS_AHEAD)`
(`src/ai/brain.rs:430`, bounds at `:421` and `:426`). Monotonically
non-increasing in `current_turn`, never looks past the game's own end.

### Expected Results
At the 45-turn curriculum stage the horizon is 5 for every turn ≤40 instead of 2
from turn 18. The late-game metrics EXP_ELO_002 read as the real signal should
move first: SPT @ t25, army value @ t25, and the t25 score gap. Throughput falls
— quantify it, this buys depth with compute.

### Falsifier
No movement in the late-game metrics over 20 iterations while moves/sec falls
>15% → revert to a cheap constant horizon (the old function's *behaviour* was a
constant 2 in the late game; that is the arm to compare against).

### Actual Results
NOT YET RUN.

## EXP_SEARCH_003: Research actually unlocks inside the search
*Aug 18, 2026 · REGISTERED, NOT YET RUN*

`unlock_tech` set `discovered: state.settings._are_you_sure`, and the simulation
path deliberately never sets `_are_you_sure`. So inside the search, researching a
technology spent stars and granted score but unlocked nothing: no unit, no
structure, no harvest. The agent could never plan "research X, then use X" — only
"research X, then notice the scoreboard went up".

This is a plausible mechanism behind EXP_ELO_001's sharpest finding, that the
model out-researches Greedy in every split including its losses (17.3 vs 12.1
techs by t24) while converting fewer stars into units and cities.

**Change:** `discovered: true` unconditionally (`src/actions/tech.rs:37`). Real
states only ever carry discovered techs, so a simulated research now unlocks what
a real one does.

### Expected Results
Techs @ t24 in self-play falls toward Greedy's ~12, **or** stays high while
units/cities in the same window rise (research that now pays for itself). Either
is a pass; the failure mode is high tech with nothing bought with it.

### Falsifier
Techs @ t24 unchanged and army value / city count unchanged over 20 iterations →
the sim was not what made research look free, and the label is the suspect
instead (points at A2b: tech tier pays raw `score` directly).

### Actual Results
NOT YET RUN.

## EXP_DATA_001: Symmetric training maps
*Aug 18, 2026 · REGISTERED, NOT YET RUN*

Over 500 seeds of the exact Tiny/Drylands configuration `self_play` generates,
player 2 starts on an island with ≤2 land neighbours in 166/500 games (33%) while
player 1 does so in 0/500. Mean land in the 8 tiles around the capital is P1 8.00
vs P2 6.01, and 469/500 seeds give materially different seats. Symmetric mapgen
already existed and was simply never used for training. With `symmetric: true`
every metric is identical and island starts drop to 0/500.

An uncompensated seat advantage puts a seat term in every value label, which the
network can only fit as noise — and notes.md already recorded the symptom without
naming the cause ("p1 vs p2 score gap (~4256 vs 3291) is seat advantage, both
sides were the same model").

**Change:** `self_play --symmetric` defaults to true
(`src/bin/self_play.rs:1342`); `src/mapgen.rs:1712` asserts seat equality over
120 seeds, with the measurement kept as an `--ignored` diagnostic at `:1729`.

### Expected Results
The p1/p2 win-rate and score gap in the training log collapses toward even within
5 iterations. `value_r2_holdout` improves, because the seat term is no longer in
the label.

### Falsifier
p1/p2 gap unchanged over 10 iterations → the imbalance was not the source of it;
revert, since symmetric maps cost map diversity for nothing.

### Watch
Two interactions this does not settle. (1) The **gauge still plays asymmetric
maps** — `arena --symmetric` defaults to false and `run_gauge_match` does not
pass it, so training and evaluation now disagree about the map distribution; fix
before the re-baseline (audit M2). (2) The interaction with `AUGMENT_D4` is
unexamined: every training position now has a 180°-rotational relationship
between the two seats, and what that does to rotation augmentation has not been
measured. D4 is off by default and should stay off here.

### Actual Results
NOT YET RUN.

## EXP_DATA_002: Opening-move temperature — sample π′ for the first 8 plies
*Aug 18, 2026 · REGISTERED, NOT YET RUN*

Move-selection temperature was disabled (`TEMPERATURE_MOVE_THRESHOLD = 0`), so
every game in an iteration opened from the same state with the same deterministic
argmax. That is a duplicated-data problem before it is an exploration problem:
the buffer contains many near-identical opening trajectories, and the policy head
fits them repeatedly.

**Change:** `self_play --opening-temp-moves`, default 8 plies
(`src/bin/self_play.rs:1349`). For those plies the played move is a draw from the
search's improved policy π′ (`sample_opening_move`, `:580`; applied at `:868`);
the argmax resumes afterwards. **The policy target stays π′ either
way** — this changes which state the game visits, not what is learned at it,
which is the AlphaZero/Gumbel convention. A draw that is not legal in the
un-obscured state (the search ran on a fog-obscured clone) falls back to the
argmax.

8 plies is roughly one Polytopia turn (notes.md: ~8 plies to complete one game
turn), so this randomizes about the first turn only.

### Expected Results
Opening diversity within an iteration rises — measured as the fraction of games
sharing an identical first-8-ply command sequence, from ~1.0 to <0.5. No
degradation in the behaviour metrics over 10 iterations: `villages_t2c_first_cond`
within +0.5 turns, captures/game flat or up.

### Falsifier
t2c worsens by >0.5 turns or captures/game falls over 10 iterations → halve to 4
plies, and if that still costs, set 0 and record that the opening argmax was
load-bearing.

### Actual Results
NOT YET RUN.

## EXP_TEACH_001: Army-composition scoring in the greedy teacher
*Aug 18, 2026 · REGISTERED, NOT YET RUN*

EXP_ELO_001 named army production and composition as one of the two behavioural
bottlenecks. Until now every affordable unit scored identically at summon time
apart from a flat +15 for Giant, so the teacher — whose games are 25% of every
self-play iteration and whose ordering also feeds the search priors — had no
notion of an army that fits together.

**Change (`src/ai/scoring.rs`):** summon score gains the unit's meta value
(`UNIT_VALUES × SUMMON_QUALITY_W`, `:331`) plus three composition bonuses keyed
off a `UnitRole` classification (`:21`): a Frontline screen when ranged units
outnumber frontline, Ranged when frontline outnumbers ranged, and Mobile once
Roads is researched (constants `:57-60`, applied at `:349-352`).

This is a **teacher change, therefore a training-data change** — it must be
judged like one, not shipped as a tidy-up.

### Expected Results
Measured on the teacher itself, before any training: `greedy_teacher_behaviour_probe`
(`src/ai/scoring.rs`, `#[ignore]`d, 64 fixed seeds, reports the EXP_ELO_001
metrics) shows army value @ t12 up, and the frontline/ranged/mobile mix at t12
moves off a single role. Third-city rate by t13 unchanged — nothing here targets
expansion, and a drop means the composition bonuses are stealing stars from it.

```bash
cd polyfish-rs && cargo test --release --no-default-features \
    --lib greedy_teacher_behaviour_probe -- --ignored --nocapture
```

### Falsifier
Army value @ t12 flat, or third-city rate down → revert the bonuses. The teacher
is the training data; a worse teacher is strictly worse than no change (EXP 7 is
the precedent: swapping the teacher was the single largest gain of that
campaign).

### Note on the other evaluator edit
`evaluator::economy::penalty_partial_cities` no longer hits a `todo!()` on the
win-condition-less modes (Custom/Sandbox/Tutorial/None) and returns 0.0 instead
(`src/ai/evaluator/economy.rs:129`). That is a crash fix, not a behaviour change:
training runs Domination, whose arm is untouched.

### Actual Results
NOT YET RUN.

## EXP_TRAIN_001: Persistent optimizer and LR schedule across iterations
*Aug 18, 2026 · REGISTERED, NOT YET RUN*

`train.py` built a fresh Adam and a fresh `CosineAnnealingWarmRestarts` on every
invocation, and the loop invokes it once per iteration — so the LR sawtoothed
back to maximum every iteration and Adam's moments were thrown away each time.
notes.md recorded the symptom during the behaviour-cloning work without fixing
it: "each new train.py invocation restarts the cosine LR at max and undoes
fine-tuning (use one long run, or TRAIN_LR lower for continuations)".

**Change:** Adam state and the scheduler step persist in `optimizer_state.pt`,
keyed by `run_id` so a new run starts clean (`train.py:412`, load `:423-457`,
save `:459-466`, wired at `:651` and `:943`). The cosine schedule now spans the
run.

### Expected Results
Policy CE at equal iteration lower and visibly smoother — the per-iteration
sawtooth in the loss series disappears. `value_r2_holdout` up. No change to
throughput.

### Falsifier
Loss-curve shape unchanged over 20 iterations → revert, and note the real risk
being traded away: a stale optimizer state carried across a curriculum stage
change (10→15→30→45 turns) is a distribution shift Adam's moments were fitted
before.

### Actual Results
NOT YET RUN.

## EXP_TRUNK_001: `DETACH_VALUE_TRUNK` — let value gradient reach the trunk
*Aug 18, 2026 · REGISTERED, NOT YET RUN · the verdict audit A1 says was never written*

`run_training_loop.sh:23` exports `DETACH_VALUE_TRUNK=1`. `train.py:44-48`
documents it as bisect Arm D and `bisect_arm.sh:14` treats it as a diagnostic;
CLAUDE.md's own rule is that anything exported unconditionally from the loop is
a production setting. It has been on for the whole recorded history of this fork
with **no entry in this file** — which is precisely the state #12 documents for
`AUGMENT_D4`, where a measured rationale was lost and the setting then read as an
oversight.

Provenance is unrecoverable: this repo is a fork and the switch was set upstream.
So it is settled empirically rather than archaeologically, and this entry exists
so the next reader inherits a registered arm instead of an unexplained export.

**What the switch does.** With it on, no value-loss gradient reaches `conv1`, the
ResBlocks, or the cross-attention. The value head still trains at full strength,
but only on whatever representation the trunk built for move-picking — it cannot
cause the trunk to represent winning-ness at all. MCTS queries that head at every
leaf of every search, so a value head riding as a passenger on policy features
caps search quality no matter how good the policy is. The defensible reason to
have set it: two heads on one trunk can genuinely fight, and a noisy value signal
can degrade the policy. Detaching isolates that.

**Change:** run the arm both ways at equal budget on a fixed seed set. The switch
is now overridable rather than hardcoded (`run_training_loop.sh:23`), so the off
arm needs no edit to the driver:

```bash
DETACH_VALUE_TRUNK=0 ./run_training_loop.sh --new-run -i 20 -l 5
```

### Prerequisite — sequencing, not optional
Run this **after** the A2b label fix, not before. A2b changes the prior on why
the switch exists: detaching only pays if value gradient was actively harming the
policy, and A2b shows the value label is built on a quantity ~8pp worse than an
available alternative at every turn, degrading in the late game. A plausible
history is that the value signal genuinely was harmful, someone correctly saw the
policy suffering, and detaching treated the symptom rather than the cause. Remove
the detach *before* fixing the label and you reproduce the original harm and read
it as "value gradient hurts the trunk".

It also needs a gauge baseline (#1, #2, #4, #5, #7 — all now closed) so the two
arms are read on a common map set.

### Expected Results
With `DETACH_VALUE_TRUNK=0`: `value_r2_holdout` up materially — the trunk can
finally build features for the value question. vs-Greedy win rate up, because
the search's leaf evaluations improve. Policy CE flat or slightly worse early
(the trunk is now serving two objectives) and recovering.

### Falsifier
Policy CE materially worse and vs-Greedy win rate not up after 20 iterations →
detaching was load-bearing. Record that as the verdict and stop treating the
export as an accident.

Read `value_r2_holdout` rather than `value_r2`: in-sample R² rises under either
arm and cannot distinguish them.

### Actual Results
NOT YET RUN.


## Also landed Aug 18 — behaviour-affecting, not separately registered

Correctness and integrity fixes with no free parameter to tune, listed so a
behaviour change is never mistaken for noise:

- **Self-play no longer records samples for moves that never happened.** A
  training sample and a replay entry were pushed *before* `play_move`, so a move
  the engine rejected left a sample for a transition the game cannot reach.
  Nothing is recorded until the move lands, and a rejected legal move discards
  the whole game and increments a new `aborted_games` metric
  (`src/bin/self_play.rs:933`, `:962`, `:2506-2514`).
- **`GameRecorder` refuses to write steps with no outcome** instead of labelling
  them `win = 0.0` (`src/recorder.rs:79-108`). The old constant-0 label trained
  the value head toward a draw on every human/imitation state it covered.
- **`freeze_area` actually freezes, and its undo round-trips**
  (`src/actions/mod.rs:430`; `tests/freeze_undo.rs`). Polaris-only in effect, but
  a non-round-tripping undo corrupts the MCTS tree for everyone.
- **`Infiltrate` no longer exempts a unit from road/terrain movement rules**
  (`src/moves/mod.rs:691`) — it is an attack-targeting skill; the exemptions its
  carriers enjoy come from Creep or Fly. This narrows legal moves for those
  units.
- **Unimplemented structures cannot be built.** `Outpost` is skipped in movegen
  and rejected by `BuildMove::execute`
  (`src/settings/structures.rs:44`), so it can no longer silently burn 5 stars.
- **`arena` searches a fog-obscured clone**, as self-play does
  (`src/bin/arena.rs:306-313`) — a measurement-alignment fix (audit M2), but it
  changes what the graded agent can see, so old and new arena readings are not
  directly comparable.
- **`generate_legal_moves` returns a deterministic order.** Two containers in
  movegen were iterated to emit moves — `compute_reachable_tiles`'s `HashMap` of
  step targets (`src/moves/mod.rs:377`) and `generate_research_moves`'s
  `HashSet` (`src/moves/research.rs:113`) — and Rust seeds each map instance
  separately, so the same position produced the same moves in a different order
  on every run. The *policy* was insulated (`mapper.rs` maps moves to stable
  semantic coordinates precisely because raw ordering was not stable), but the
  **search** was not: root children are zipped with Gumbel draws by index, so a
  permuted list assigns different noise to different moves. This is why no
  search experiment was ever replayable. Ordered now (`BTreeMap`, and a sort
  before emission) and held by `tests/search_determinism.rs`. Behaviour-
  affecting: it changes which move gets which draw and how ties break, so
  self-play trajectories differ from any previous run even at a fixed seed.
- **Cross-attention was wrong for every batch row after the first, on the
  default backend.** `network.rs` fed the attention's `q_proj` a strided view
  (`x.flatten_from(2)?.transpose(1, 2)?`), and `candle_nn::Linear` on that
  layout returns different values from its contiguous equivalent for every row
  but row 0 — position, not contents: it reproduces with all rows identical.
  The eval server batches leaf evaluations by design, so on Linux and CUDA runs
  (candle is the default and the only non-Apple backend) most leaf evaluations
  in every search returned corrupted policy and value. `tch`/`metal` were
  unaffected — libtorch and MPSGraph handle the stride — so an Apple run was
  reading a different network from a Linux run of the same weights.
  **Behaviour-affecting in the strongest sense**: search quality on every
  non-Apple run changes, and any behaviour metric taken from one is not
  comparable with one taken after this fix. Found by the new
  `scripts/run_forward_parity.sh` on its first run; see audit T1 for the
  measurements, including why a batch-invariance test does not catch it.
- **The Gumbel agent owns its RNG.** `GumbelMctsAgent::with_search_seed(u64)`
  pins the stream; `POLYFISH_SEARCH_SEED` pins a base that still differs per
  agent, because a stream shared across actors would make every actor play the
  same game. Previously all three draw sites used the thread-local generator,
  so no test could pin search behaviour (audit T3). Not behaviour-affecting on
  its own — the default path is still seeded from OS entropy.

---

## EXP_ARCH_002: Dual-Path Spatial & Global Value Trunk (370 Inputs)
*Nov 7, 2026 · COMMITTED (trained iter 76 → 130)*

### Motivation & Problem
Under `EXP_ARCH_001`, the value head pooled spatial trunk activations into a single 64-dim global vector via global average pooling before scoring game win probability. Consequently, localized tactical threats (e.g., an enemy catapult sieging a border city 2 tiles away while overall army strength was equal) were smoothed out, leading to catastrophic value blindness in endgames.

### Architecture & Mechanics
Added a dual-path projection into `v_fc1`:
1. **Local Spatial Path**: 1x1 conv (`v_spatial_conv`) reducing trunk features ($64 \to 2$ channels), flattened to $2 \times 11 \times 11 = 242$ localized spatial dimensions.
2. **Global Pooled Path**: Channel-wise mean and max pooling ($64 + 64 = 128$ dimensions).
3. **Input Dimension**: $242 + 128 = 370$ concatenated features fed into `v_fc1` (Linear $370 \to 64$).

### Results & Verdict
Trained for 54 iterations (Iter 76 → 130). Value loss stabilized cleanly, and neural behavioral probe 2 (`probe_2_fatal_suicide_attack_discouragement`) and probe 3 (`probe_3_capital_defense_abandonment`) confirmed the model internalized tactical positioning and capital threats. **Verdict: COMMITTED.**

---

## EXP_ARCH_003: Action-Level Bilinear Compatibility Energy-Based Policy Head
*Nov 9, 2026 · REGISTERED & PRE-FLIGHT VERIFIED (Deployment Target: RTX 5090, Iter 76 → 176)*

### Motivation & Core Problem
Under both `EXP_ARCH_001` and `EXP_ARCH_002`, the policy factored as an independent product of marginal distributions:
$$\pi(a \mid s) = P(\text{action}) \times P(\text{source}) \times P(\text{target}) \times P(\text{option})$$
Because $P(\text{option})$ was conditioned solely on the pooled global trunk, options (such as `CityRewardType::CityWall` vs. `Workshop`, or structure builds) were evaluated with **zero spatial grounding**. 

In **Neural Behavioral Probe 4** (`test_neural_behavioral_probe.rs`), we proved this defect empirically:
- **Iter 76**: Frontline City Wall/Shop Ratio = `0.3461`, Backline City Wall/Shop Ratio = `0.3461` ($\Delta\text{LogRatio} = 0.000000$).
- **Iter 129**: Frontline City Wall/Shop Ratio = `0.0041`, Backline City Wall/Shop Ratio = `0.0041` ($\Delta\text{LogRatio} = 0.000000$).
- **Iter 130**: Frontline City Wall/Shop Ratio = `0.0000`, Backline City Wall/Shop Ratio = `0.0000` ($\Delta\text{LogRatio} = 0.000001$).

The network was mathematically incapable of preferring a City Wall on a besieged frontline city while choosing a Workshop in a safe interior city. Furthermore, over 54 iterations of factored training, `pi_option` learned that without spatial grounding, walls were globally wasteful, severely suppressing `CityWall` down to $p = 2.66 \times 10^{-6}$ (a **35,000x penalty** relative to Workshop).

### Architectural Solution
Implement an Action-Level Energy-Based Model (EBM) parameterized by low-rank bilinear compatibility projections ($D = 16$):
1. **Source Spatial Token**: $T_{\text{src}} = \text{Conv2D}(64 \to 16, 1\times 1)(x) \in \mathbb{R}^{B \times 121 \times 16}$
2. **Target Spatial Token**: $T_{\text{tgt}} = \text{Conv2D}(64 \to 16, 1\times 1)(x) \in \mathbb{R}^{B \times 121 \times 16}$
3. **Macro Action Token**: $G_{\text{macro}} = \text{Linear}(64 \to 16)(p_{\text{latent}}) \in \mathbb{R}^{B \times 16}$
4. **Option Embeddings**: $E_{\text{opt}} \in \mathbb{R}^{192 \times 16}$

**Energy Scoring Function**:
- **Directed Moves** (`Step`, `Attack`, `Convert`):
  $$\mathcal{E}(a, s) = U_{\text{act}}[\text{act}] + U_{\text{src}}[\text{src}] + U_{\text{tgt}}[\text{tgt}] + T_{\text{src}}[\text{src}] \cdot T_{\text{tgt}}[\text{tgt}]$$
- **Grounded Single-Tile Moves** (`Reward`, `Build`, `Summon`, `Harvest`, `Capture`, abilities):
  $$\mathcal{E}(a, s) = U_{\text{act}}[\text{act}] + U_{\text{tgt}}[\text{tile}] + T_{\text{tgt}}[\text{tile}] \cdot E_{\text{opt}}[\text{opt}]$$
- **Macro Actions** (`Research`):
  $$\mathcal{E}(a, s) = U_{\text{act}}[\text{Research}] + G_{\text{macro}} \cdot E_{\text{opt}}[\text{tech}]$$

Normalized via log-softmax over all legal moves in state $s$:
$$\pi(a \mid s) = \frac{\exp(\mathcal{E}(a, s))}{\sum_{a' \in \mathcal{A}(s)} \exp(\mathcal{E}(a', s))}$$

### Training Loss Formulation
Trained via batched outer-product matrix multiplications ($\text{bmm}$) directly on the existing replay buffer schema:
$$\mathcal{L}_{\text{unit}} = -\sum \left( (s \otimes t) \cdot \log \text{softmax}(\text{bmm}(T_{\text{src}}, T_{\text{tgt}}^T)) \right)$$
$$\mathcal{L}_{\text{grounded}} = -\sum \left( (t \otimes \text{opt}) \cdot \log \text{softmax}(T_{\text{tgt}} E_{\text{opt}}^T) \right)$$
$$\mathcal{L}_{\text{macro}} = -\sum \left( \text{opt} \cdot \log \text{softmax}(G_{\text{macro}} E_{\text{opt}}^T) \right)$$

### Pre-Flight Verification Gates Passed
1. **Forward Parity**: Candle CPU vs. PyTorch CPU raw logit delta $< 6.8 \times 10^{-4}$ on spatial heads; EBM tokens $\Delta < 1.1 \times 10^{-6}$; $E_{\text{opt}}$ $\Delta = 0.000$.
2. **Behavioral Probe 4 Foundation Check**: On freshly migrated weights, $\Delta\text{LogRatio} = 0.001369 > 0$ (symmetry broken!).
3. **Rust Test Suite**: All 77 unit tests and 41 integration test suites passed cleanly.
4. **Arena Sanity Check**: 2 games played in 19.4s with 0 panics, 0 NaNs, and only **1.04x** runtime overhead vs legacy.

### Deployment Strategy: Why `--resume-from 76` Instead of 130
- **Negative Transfer Avoidance**: Iter 130 has baked a $-10$ logit anti-wall penalty into `pi_option` over 54 iterations of factored training. Resuming from 130 forces the new $D=16$ projection head to fight this entrenched prior.
- **Clean Baseline**: Iter 76 (DAgger Foundation) maintains a balanced prior ($0.3461$ wall/shop ratio). Starting from 76 allows bilinear compatibility and unary biases to co-adapt from day 1.
- **Compute Feasibility**: On an RTX 5090 (Blackwell `sm_120`), 100 iterations (76 → 176) takes only $\sim$3.0 to 3.5 hours total.

### Pre-Registered Goals & Falsification Criteria
1. **Probe 4 Sensitivity Goal**: $\Delta\text{LogRatio}$ between frontline and backline city rewards grows from $0.001369 \to \ge 0.35$ by Iteration 150, with frontline cities prioritizing `CityWall` and backline cities prioritizing `Workshop`/`Park`.
   - *Falsification Threshold*: If $\Delta\text{LogRatio} < 0.05$ after 20 iterations (at Iter 96), bilinear learning rate or loss weight $\lambda_{\text{grounded}}$ is insufficient.
2. **Head-to-Head Arena Strength Goal**: By Iteration 150, EXP 003 achieves $\ge 60\%$ win rate (+70 Elo) in paired-seed matches against the EXP 002 (Iter 130) baseline.
   - *Falsification Threshold*: If win rate plateaus $\le 52\%$ against Iter 130 after 20 iterations, action-level compatibility is insufficient without turn-level sequential scoring.
3. **Siege Survivability**: Average turns-to-elimination in besieged positions increases by $\ge 15\%$ due to localized defensive builds and unit spawns.
4. **Compatibility Loss Convergence**: `loss_compat_unit` and `loss_compat_grounded` decline smoothly from $\sim 8.0$ (uniform init) to $\sim 2.5 - 3.5$ within 15 iterations without value loss destabilization.


---

## EXP_VALUE_001: Offline value lab — train and grade `v_win` on Greedy-game outcomes
*Nov 9, 2026 · REGISTERED before any corpus or model existed · first run Nov 9–10 · COMMITTED as an instrument*

### Motivation
Greedy beats every searched net on record (exp 2, iter 130, lost 95% of Hen's arena match against it on Nov 9), and `value_r2_holdout` sat near 0.55 for iters 100–126 of that run. The search reads `v_win` at every leaf, so a head that cannot tell who is winning caps everything built on it.

Three open items bear on that head and none has been measured: A2b (what the label should read), R2 (all 16 player scalars are own-side, `features.rs:705-722`) and EXP_TRUNK_001 (`DETACH_VALUE_TRUNK=1`, still exported by `run_training_runpod.sh`). Each costs pod-days to test through self-play. Greedy plays about 10 full 45-turn games per second on a laptop CPU, so the same questions can be asked offline in hours.

Measured while preparing this entry (CPU, 052dd7ce):

| | |
|---|---|
| Score-leader rule names the eventual winner, 200 distinct full Greedy-mirror games, turns 5/10/15/20/25/30 | 58 / 69 / 79 / 85 / 90 / 94 % |
| Same games, logistic on one side's own score only (what today's inputs carry) | 52 / 62 / 71 / 78 / 86 / 90 % |
| Greedy mirror games that end by elimination | 31% by turn 45, 41% by turn 150 (100 games) |

The second row is R2 in numbers. The third fixes the label: in Domination only elimination counts as a win (score "only tells how much you own"), and letting Greedy play on does not resolve the rest, so games stay at 45 turns and an unresolved game is labelled 0.

### Design (instrumentation; no behaviour change)
- **`value_corpus`** (`src/ai/value_corpus.rs`, `src/bin/value_corpus.rs`) plays the arena's `greedy` backend against itself on the arena's game (Tiny, Drylands, symmetric, Domination, 45 turns), one game per seed, two distinct tribes from the config.json pool. A move is drawn from Greedy's own softmax with probability `--explore-eps` (0.03), so games differ and positions off the main line get labelled.
- **Samples:** for a `--sample-rate` share of player-turns, the turn-start position and one random later decision of that turn. Features are `state_to_cpu_features(&state, pov)`, stored sparse: the spatial tensor is ~1–3% non-zero, so a position is a few KB, where `self_play`'s dense writer needs 68.7 KB.
- **Results are stored raw** (who was eliminated, who lost a capital and when, both final scores), so labels are computed in Python and a label change never needs regeneration.
- **`value_lab.py`** trains `train.py`'s `PolyZeroNet` on the value loss only and grades judges on a disjoint seed range. `tests/test_value_lab.py` pins its value path to `train.py`'s and its columns to the Rust writer's.

Labels: `elim` (+1 eliminated the opponent, −1 was eliminated, 0 otherwise) is the default. `code` is `self_play.rs`'s `outcome_for` without the mirror-pair blend, i.e. what `v_win` means today.

| Arm | Judge | Tests |
|---|---|---|
| B0 | score-leader rule (legal information) | the bar |
| B0u | unit-count leader (reads the opponent's hidden count) | upper reference, as in A2b |
| B1 | per-turn logistic on own-side scalars | what today's inputs allow |
| J1 | from scratch, 16 inputs, label `elim` | data source |
| J2 | J1 plus the opponent's live score as a 17th player scalar (Python-only) | R2 |
| J2c | J2 with label `code` | A2b |
| J2q | J2 on a quarter of the training games | data volume |
| J3 | foundation trunk frozen, value layers only, label `elim` | EXP_TRUNK_001, offline |
| J3c | J3 with label `code`, saved without the bilinear keys so Rust keeps the foundation's policy | a drop-in checkpoint for the existing search |
| B2 | any existing dual-path checkpoint's `v_win`, untouched | the head as MCTS self-play trained it |

```bash
cd polyfish-rs
./target/release/value_corpus --games 24000 --seed 1000000 --out-dir value_runs/train
./target/release/value_corpus --games 6000  --seed 9000000 --sample-rate 0.5 --out-dir value_runs/test
.venv/bin/python3 value_lab.py train --train value_runs/train --test value_runs/test --out value_runs/j2 --opp score
.venv/bin/python3 value_lab.py eval --train value_runs/train --test value_runs/test \
    --checkpoint value_runs/j2.safetensors --checkpoint checkpoints/<exp 2 iter 130>.safetensors
```

### Expected Results (registered before the first run)
Primary metric: held-out games **that ended by elimination**, turn-start positions, turns 6–25, share where `sign(judge)` names the eventual eliminator, each turn weighted equally (A2b's protocol). Differences carry a 95% interval from resampling games.

| | Prediction | Falsifier |
|---|---|---|
| P1 opponent info | J2 beats J1 by ≥ 3 points | gap < 1 point |
| P2 trustworthy judge | J2 beats B0 by ≥ 3 points, interval excluding 0 | gain < 1 point |
| P3 trunk gradient | J1 beats J3 by ≥ 2 points | gap < 0.5 point |
| P4 data volume | J2 beats J2q by ≥ 1 point | gap < 0.3 point |
| P5 label | J2 and J2c differ by < 2 points | they differ by ≥ 2 points |
| P6 drop-in | the foundation with J3c's value layers, under the existing Gumbel search (32 sims, k=8, adversarial), still loses clearly to Greedy: ≤ 18 wins of 50 full games | ≥ 19 wins |

What each outcome leads to: P2 passing makes the next patch a look-ahead agent on Greedy that reads this head (J1 loads in Rust as-is; J2 needs `PLAYER_STATE_DIM` 16 → 17 across `features.rs`, `network.rs`, `train.py` and the tch/metal backends). P1 passing with P2 failing still argues for R2 in the main net. P6 failing means the value head was the search's bottleneck after all.

### Limits
- The head learns who gets eliminated if both sides keep playing like Greedy. That is the right question for look-ahead on Greedy and not automatically for MCTS self-play.
- Only about a third of Greedy games produce a winner under the `elim` definition, so that label is 0 for most positions.
- Winner accuracy is a proxy; the gate that matters is whether look-ahead with the head beats Greedy.
- B2 cannot be read for the foundation checkpoint in Python: `_migrate_checkpoint` re-initialises its pre-dual-path value layers.

### Actual Results
*Nov 10, 2026 · first run, laptop CPU (i5-12600H, no GPU), 6.5 hours end to end*

**Corpus.** 24,000 training games (seeds from 1,000,000; 366,888 samples; 40.0% ended by elimination) and 6,000 test games (seeds from 9,000,000, sample rate 0.5; 458,641 samples; 39.9%). About 980 moves per game, 11.5 games/s on 10 threads, no aborted games. Six epochs per arm, best epoch chosen on a 5% slice of the training games.

**Primary metric**: 2,394 held-out games that ended by elimination, 41,313 turn-start positions, turns 6–25, 95% intervals resampled by game.

| Judge | Names the eliminator | vs score rule |
|---|---|---|
| B0 score-leader rule | 85.1% [84.2, 86.0] | |
| B0u unit-count leader (hidden information) | 86.6% | +1.5 [+0.8, +2.3] |
| B1 own-side logistic | 83.8% | −1.3 [−2.0, −0.7] |
| B5 both-sides logistic (hidden information) | 89.2% | +4.1 [+3.5, +4.7] |
| J3 frozen foundation trunk, `elim` | 86.9% | +1.8 [+1.1, +2.5] |
| J3c frozen foundation trunk, `code` | 87.7% | +2.6 [+2.0, +3.3] |
| J2q opponent score, quarter of the games | 88.7% | +3.6 [+3.1, +4.2] |
| J1 from scratch, 16 inputs | 89.3% | +4.2 [+3.6, +4.9] |
| J2 from scratch, opponent score | 90.0% | +4.9 [+4.4, +5.6] |
| J2c J2 with label `code` | 90.5% | +5.4 [+4.8, +6.0] |

By turn, score rule / J1 / J2: turn 6 70.9 / 71.4 / 75.7 · turn 10 78.4 / 80.4 / 82.1 · turn 15 83.1 / 91.0 / 91.1 · turn 20 91.4 / 97.2 / 97.0 · turn 25 96.8 / 99.3 / 99.7.

| | Result | Verdict |
|---|---|---|
| P1 opponent info | J2 − J1 = +0.7 [+0.5, +1.0] | **FALSIFIED** (< 1 point). The opponent's score is worth 2–4 points at turns 6–9, about 1 at turns 10–12, and nothing from turn 13 on. |
| P2 trustworthy judge | J2 − B0 = +4.9 [+4.4, +5.6] | **HELD** |
| P3 trunk gradient | J1 − J3 = +2.4 [+1.9, +2.9] | **HELD** |
| P4 data volume | J2 − J2q = +1.3 [+1.1, +1.6] | **HELD** |
| P5 label | J2 − J2c = −0.4 [−0.7, −0.2] | **HELD**. `code` is, if anything, the better label for naming the eliminator. |
| P6 drop-in | vs Greedy over the same 50 full games: foundation 3 wins, foundation + J3c's value layers 2, + J3's 3 | **HELD**. Greedy eliminated the net 21, 18 and 23 times. |

Secondary tables: on mid-turn positions J2 is at 90.5% against 85.7% for the score rule. Over all 5,995 test games under the arena's adjudication, J2 is at 86.3% and J2c at 87.1% against 82.4%. Test R² against each arm's own label (turns 6–25): J2c 0.647, J3c 0.565, J2 0.342, J1 0.333. Only the `code` arms are on `value_r2_holdout`'s scale, and their positions come from Greedy games, so the comparison with the exp 2 run's ~0.55 is indicative only.

**Reading.**
1. A value head trained on Greedy games names the eventual eliminator about 5 points more often than the score rule across turns 6–25, and 6–8 points more often at turns 14–19. P2's bar is met, so the look-ahead test is next.
2. R2 is real and small: worth doing for the opening, not a reason the head fails.
3. A trunk trained on the value question beats value layers riding the DAgger policy trunk by 2.4 points. That is offline evidence for EXP_TRUNK_001's `DETACH_VALUE_TRUNK=0` arm. The two arms also differ in initialisation and augmentation, so it is not the clean on/off test that entry registers.
4. Four times the data bought 1.3 points; 24,000 games is not the ceiling.
5. Swapping the lab's value layers into the foundation net did not change its result under the existing search (2–3 wins of 50 either way). At 32 simulations the search does not turn a better head into wins. The foundation's own pre-dual-path head could not be graded in Python, so "better" here means better than the score rule, not measured against the head it replaced.

**Verdict: COMMITTED as an instrument.** P2 is the gate for the next patch: a look-ahead agent on Greedy that reads J1, graded against plain Greedy.

**Nov 10 addition, after review.** `elim` means every city was taken, which is the engine's only elimination (`actions/city.rs:317-331`); a fallen capital alone does not set it. The shards already store when each starting capital fell, so `value_lab.py` gained a `capital` label and a matching table without regeneration. In the 24,000 training games 39.8% ended by elimination and another 5.3% saw a starting capital fall without one; in eliminations the first capital to fall was the loser's 99.8% of the time. On the 2,723 test games decided either way, J2 names the winner 87.8% of the time against 83.0% for the score rule (+4.8 [+4.3, +5.4]), the same picture as the primary table.

---

## EXP_VALUE_002: Greedy with one round of look-ahead, read by the lab's value head
*Nov 10, 2026 · REGISTERED before the first judged game · V1 falsified; the margin and `code`-label arms COMMITTED*

### Motivation
EXP_VALUE_001's P2 held: the lab's value head names the eventual eliminator about 5 points more often than the score rule. That is a statement about whole positions. Section 4 of `BOTTLENECK.md` records the opposite outcome once before (EXP_ELO_069: a well-calibrated value leaf that played 13 points worse than the heuristic leaf), because telling who is ahead is not the same as telling sibling moves apart. And P6 showed the existing 32-simulation search does not turn a better head into wins. So the head has to be tested where it would be used: choosing between complete turns.

A scratch prototype on Nov 9 did exactly this with the score margin as the judge (Greedy's top 4 moves, each played out by Greedy for one round) and lost to plain Greedy 81–119 over 200 full games. It kept pace on score, held 4.0 units to Greedy's 10.2 at turn 20, and was eliminated 72 times.

### Change
`src/ai/greedy_judge.rs`, arena backend `greedy-judge`. At each decision: Greedy's own move plus its three best-scored alternatives; each is played out by Greedy for both sides until the mover is next to act one turn on; the board reached is scored by `v_win` from the mover's point of view (an elimination inside the rollout outranks any score). The best candidate is played, and Greedy's own move keeps ties and anything within `GREEDY_JUDGE_MARGIN`. A judge that cannot separate the candidates therefore leaves plain Greedy. `GREEDY_JUDGE_EVAL=score` swaps in the score margin as the control arm. Needs `--adversarial` so the opponent's reply is simulated.

```bash
./target/release/arena --model1 value_runs/j1.safetensors --model2 value_runs/j1.safetensors \
    --backend1 greedy-judge --backend2 greedy --adversarial --games 25 --seed 515151
```

### Expected Results
Full-length games, Imperius mirror, read by the two-step rule (50 games; 32 or more wins is better, 18 or fewer is worse, otherwise 150 more on fresh seeds and 115 or more of 200 is better).

| | Prediction | Falsifier |
|---|---|---|
| V0 instrument check | with `GREEDY_JUDGE_MARGIN=inf` the agent is Greedy: every seed pair against Greedy splits 1–1 | any pair that does not |
| V1 strength | with J1 (4 candidates, 1 turn, margin 0) it beats plain Greedy | ≤ 18 of 50, or ≤ 100 of 200 |
| V2 survival | it is eliminated in under 25% of its games (the score-judge prototype: 36%) | ≥ 36% |
| V3 control | the same agent with the score margin as judge does not beat Greedy (≤ 100 of 200) | ≥ 115 of 200 |

My prior on V1 is about 35–40%: the judge was graded on naming winners, not on ranking four sibling moves.

### Actual Results
*Nov 10, 2026 · 200 full-length games per arm (seed 515151 × 25 pairs, then 616161 × 75 pairs), laptop CPU*

| | Result | Verdict |
|---|---|---|
| V0 instrument check | 10 of 10 seed pairs split 1–1, with identical lengths and mirrored scores | HELD |
| V1 strength | 27 of the first 50, 95 of 200 (47.5% [40.7, 54.4]) | **FALSIFIED** (≤ 100 of 200) |
| V2 survival | eliminated in 21 of 200 games (10.5%) | HELD |
| V3 control | the score-margin judge won 90 of 200 (45.0%) | HELD |

The two judges produce mirror-image players:

| 200 games against Greedy | eliminated Greedy | eliminated by Greedy | won at the cap | lost at the cap |
|---|---|---|---|---|
| `v_win` (J1, label `elim`) | 83 | 21 | 12 | 84 |
| score margin | 15 | 70 | 75 | 40 |

**Reading.**
1. The head does transfer to choosing between moves. Swapping the score margin for `v_win` in the same agent turned 15 eliminations of Greedy into 83 and 70 eliminations by Greedy into 21. The EXP_ELO_069 failure, a calibrated leaf that could not tell siblings apart, did not recur at the turn level.
2. It optimises what its label counts and nothing else. `elim` is 0 for every game that reaches the cap, so the head is indifferent between cap outcomes, and the agent following it falls behind when the kill does not come: 3.5 units to Greedy's 13.4 at turn 30 in games still running, 4,595 to 5,933 on score at the cap.
3. Whether the result is 95–105 or 83–21 depends on what a game that reaches turn 45 is worth. Under the arena's adjudication the agent is level with Greedy. Counting eliminations only, it wins four decided games in five; in the undecided ones it is the side that is behind.

**Verdict: WATCH.** V1 as registered is falsified. The promotion trigger is a judge whose label also prices the long game, registered below before either arm was run.

### Addendum, registered Nov 10 before running
`code` is the label the arena adjudicates by (±1 on elimination, score margin at the cap), and EXP_VALUE_001's P5 showed it costs nothing in naming eliminators.

| | Prediction | Falsifier |
|---|---|---|
| V4 | `greedy-judge` reading J3c (label `code`, frozen foundation trunk) beats Greedy by the two-step rule | ≤ 18 of 50, or ≤ 100 of 200 |
| V5 | reading J1c (label `code`, from scratch on the same 24,000 games, trained after this entry was written) it beats Greedy by the two-step rule | same |

My prior is about 50% on each.

### Addendum results
**V4: FALSIFIED at the first look.** Reading J3c the agent won 13 of the first 50 (26%), which the rule calls worse without the follow-up games. It eliminated Greedy once, was eliminated 9 times, lost 28 of the 40 games that reached the cap, and held 3.4 units to Greedy's 12.3 at turn 20. J3c scored 87.7% in EXP_VALUE_001, above the score rule's 85.1%, and still chose moves worse than the score-margin judge did. A head's accuracy at naming winners does not rank it as a move chooser.

V5 (J1c) is training.

### Second addendum, registered Nov 10 before running
The `elim` head is right about kills and threats and has no opinion otherwise, yet with margin 0 it overrides Greedy on any difference, noise included. `GREEDY_JUDGE_MARGIN` makes it speak only when it sees something: Greedy's move stands unless an alternative beats it by the margin. `v_win` here estimates P(eliminate) − P(be eliminated), so the margins below are 5 and 2 points of that.

| | Prediction | Falsifier |
|---|---|---|
| V6 | J1 with margin 0.05 beats Greedy by the two-step rule | ≤ 18 of 50, or ≤ 100 of 200 |
| V7 | J1 with margin 0.02 beats Greedy by the two-step rule | same |

Two margins are two chances, so a pass on either is a WATCH until it repeats on fresh seeds. My prior is about 55% that at least one passes.

### Second addendum results
First 50 games, the same 25 maps as V1:

| | Wins | Eliminated Greedy | Eliminated by Greedy | At the cap |
|---|---|---|---|---|
| V1, margin 0 (for reference) | 27 | 26 | 4 | 1–19 |
| V6, margin 0.05 | 34 (68%) | 26 | 2 | 8–14 |
| V7, margin 0.02 | 36 (72%) | 30 | 3 | 6–11 |

Both margin arms are better by the rule (32 or more of 50). They share their maps with each other and with V1, so this is one piece of evidence and not two; as registered it stays a WATCH until it repeats.

### Third addendum, registered Nov 10 before running
| | Prediction | Falsifier |
|---|---|---|
| V6r, V7r replication | each margin arm wins ≥ 87 of 150 further games on fresh maps (seed 616161), which a coin flip does about 3% of the time | ≤ 75 of 150 |
| V8 control | with no judge at all (`GREEDY_JUDGE_EVAL=none`: only an elimination inside the one-round rollout separates candidates) the agent does not clearly beat Greedy: ≤ 114 of 200 on the same maps | ≥ 115 of 200, which would mean the one-round elimination check does the work and not the learned head |

My prior on V8 is about 60%; a one-round check that never walks into an elimination and never misses one could be worth a lot by itself.

### Fourth addendum, registered Nov 10 before running
Every game so far is an Imperius mirror, a pairing J1 never saw in training (the corpus draws two distinct tribes). If the margin arm's edge is real it should not depend on the mirror.

| | Prediction | Falsifier |
|---|---|---|
| V9 | J1 with margin 0.05 is better by the rule (≥ 32 of 50) on each of two non-mirror pairings, Bardur–Oumaji and Kickoo–XinXi, seed 717171 | ≤ 25 of 50 on either |

### Third addendum results
200 full-length games per arm against plain Greedy, Imperius mirror, the same maps for every arm:

| Arm | Wins | Eliminated Greedy | Eliminated by Greedy | At the cap | Overrides of Greedy |
|---|---|---|---|---|---|
| V8 no judge | 101 | 25 | 24 | 76–75 | 1 in 89,236 decisions |
| V3 score margin | 90 | 15 | 70 | 75–40 | not counted |
| V1 `v_win`, margin 0 | 95 | 83 | 21 | 12–84 | not counted |
| V6 `v_win`, margin 0.05 | 137 (68.5% [61.8, 74.5]) | 106 | 18 | 31–45 | 2.6% of decisions, 8.7 a game |
| V7 `v_win`, margin 0.02 | 149 (74.5% [68.0, 80.0]) | 124 | 9 | 25–42 | 8.0% of decisions, 25.9 a game |

| | Result | Verdict |
|---|---|---|
| V6r | 103 of 150 on fresh maps | HELD |
| V7r | 113 of 150 on fresh maps | HELD |
| V8 | 101 of 200 | HELD. The one-round elimination check changes nothing by itself; the learned head does the work. |

**Reading.**
1. This is the first agent in this log that beats Greedy. It is Greedy's own game with 9 to 26 moves a game replaced, the ones where the value head sees a difference of 2 to 5 points in elimination probability one round ahead.
2. The margin is what separates signal from noise. Margin 0 lets every small difference through and loses the economy Greedy builds (12–84 at the cap); margin 0.02 keeps the kills (124 against 83) and most of the economy (25–42).
3. Its weak side is still the game that goes the distance, because `elim` has nothing to say about one.

### Fifth addendum, registered Nov 10 before running
J1c finished training (label `code`, from scratch, 16 inputs). V5 stands as registered, at margin 0. Since the margin turned out to be what makes the `elim` head usable, the `code` head gets the same two margins; its values are on `outcome_for`'s scale, so 0.02 and 0.05 are not the same quantities as for J1.

| | Prediction | Falsifier |
|---|---|---|
| V10 | J1c at margin 0.02 or 0.05 is better than Greedy by the two-step rule, and wins more of its turn-cap games than J1 did at the same margin (25–42 and 31–45) | neither margin reaches 115 of 200 |

My prior is about 50%.

### Fourth addendum results
J1 at margin 0.05 against plain Greedy on the two non-mirror pairings:

| Pairing | First 50 | All 200 | Eliminated Greedy | Eliminated by Greedy | At the cap |
|---|---|---|---|---|---|
| Bardur–Oumaji | 30 | 133 (66.5% [59.7, 72.7]) | 113 | 16 | 20–51 |
| Kickoo–XinXi | 31 | 138 (69.0% [62.3, 75.0]) | 125 | 17 | 13–45 |

V9 asked for 32 of the first 50 on each pairing and got 30 and 31: inside the rule's no-verdict band, and nowhere near the falsifier. The rule's 150 follow-up games (seed 818181) put both clearly above Greedy. **HELD on the follow-up**: the edge does not depend on the mirror.

### Fifth addendum results
J1c scored 89.9% on EXP_VALUE_001's primary metric (+4.8 [+4.3, +5.5] over the score rule), level with J2 and without the opponent's score. Against plain Greedy, 200 full-length games per arm, Imperius mirror, the same maps as the arms above:

| Arm | Wins | Eliminated Greedy | Eliminated by Greedy | At the cap | Overrides of Greedy |
|---|---|---|---|---|---|
| V5, J1c, margin 0 | 132 (66.0% [59.2, 72.2]) | 91 | 14 | 41–53 | 37% of decisions, 123 a game |
| V10, J1c, margin 0.02 | 150 (75.0% [68.6, 80.5]) | 117 | 11 | 33–39 | 10% of decisions, 33 a game |
| V10, J1c, margin 0.05 | 150 (75.0% [68.6, 80.5]) | 104 | 7 | 46–43 | 3.5% of decisions, 13.5 a game |

| | Result | Verdict |
|---|---|---|
| V5 | 25 of the first 50, 132 of 200 | HELD |
| V10 | 35 and 34 of the first 50; 115 and 116 of the 150 on fresh maps; a better turn-cap record than J1 at both margins | HELD |

### Verdict
**COMMITTED: `greedy-judge` reading a value head trained from scratch in the lab.** V1 as first registered (label `elim`, margin 0) stays falsified.

What the nine arms say together:
1. A value head trained on Greedy's own games, read one round ahead, beats Greedy three games in four (150 of 200, twice), and two in three on the two non-mirror pairings tried. Without the head the same look-ahead is plain Greedy (101 of 200), and with the score margin in its place it loses (90 of 200).
2. The label decides what the agent is good at. `elim` makes a killer that neglects the long game and needs the margin to be usable; `code` beats Greedy even at margin 0 and is level in games that reach the cap.
3. The trunk has to be trained for the job. The same `code` label on the frozen foundation trunk (J3c) chose moves worse than the score margin did (13 of 50), although it named winners more often. Lab accuracy screens heads; only games rank them.
4. Recommended setting: J1c with `GREEDY_JUDGE_MARGIN=0.05`. It replaces about 14 of Greedy's moves a game, was eliminated 7 times in 200 games, and eliminated Greedy 104 times.

Not shown: anything against an opponent other than Greedy, more than one round of look-ahead, or whether repeating the loop (a corpus of this agent's games, a head trained on it, the agent reading that head) keeps improving. That loop is the next experiment.

```bash
GREEDY_JUDGE_MARGIN=0.05 ./target/release/arena --model1 value_runs/j1c.safetensors --model2 value_runs/j1c.safetensors \
    --backend1 greedy-judge --backend2 greedy --adversarial --games 100 --seed 616161
```

### Sixth addendum, registered Nov 10 before running
Hen's observation on the committed agent: Greedy ends its turn only when every move left is worthless to it, and `greedy-judge` inherited that, so the judge can swap one purchase for another move but can never decline to spend. `GREEDY_JUDGE_ENDTURN` adds ending the turn as one extra candidate, judged like the others and held to the same margin. `spend` offers it whenever Greedy's own move costs stars, which is the proposal as written. `tail` offers it only when every move Greedy still values costs stars, so that stopping gives up purchases and never a unit's move. Whether a move costs stars is measured by simulating it. The option is off by default, and with a judge that cannot tell boards apart both modes play Greedy's game move for move (unit test).

Arms: J1c, margin 0.05, 4 candidates, 1 turn, against plain Greedy on the maps every arm above used (seed 515151 × 25 pairs, 616161 × 75 pairs). Each arm plays all 200 games; there is no early look. The reference is V10 at this setting, 150 of 200. Two 200-game arms resolve a difference of about 17 wins at 95%, so 167 or more is a gain, 133 or fewer is a loss, and anything between is no measurable difference.

| | Prediction | Falsifier |
|---|---|---|
| S0 instrument check | with the option off, the rebuilt agent replays V10's margin-0.05 record: the same winner, length and scores in all 200 games | any game that differs; the Nov 10 binary is then rerun to tell a repeatability limit of the arena from a change in the agent |
| S1 `tail` | no gain: fewer than 167 of 200 | 167 or more, repeated on 150 fresh maps (seed 919191) against the option-off agent on those maps |
| S2 `spend` | no gain by the same bar, and not ahead of `tail` by 17 or more | either |
| S3 what gets vetoed | more than half of all stops replace a Research | half or fewer |

Why I expect no gain. J1c learned from games in which both sides spend whatever Greedy values, so the stars a side holds at the start of its turn are its income plus small change. A board with a turn's purchases still in hand lies outside that data, and the head may read the extra stars as income. It also cannot see what a tech buys: its inputs carry the number of techs known, where one tech moves the input by 0.04, and not which ones. So I expect the stop to be taken mostly against research, on grounds the head cannot assess. My split is 50% no measurable difference, 30% a loss by hoarding, 20% a gain of some size, and about 10% a gain that clears the bar.

Reported either way: stops per game and by the move Greedy wanted, stars in hand at the end of a turn (the option-off rerun is the reference), units and techs at turns 10, 20 and 30.

A loss would not show the idea is wrong, only that this head cannot price it. The test that could is a head trained on games in which stopping occurs, which is the loop named in the verdict above.

### Seventh addendum, registered Nov 10 before any game on seed 919191
Written while S1 and S2 are still playing. S0 has finished and held (below). The first 50 games of each arm are in, 39 for `tail` and 43 for `spend` against the reference's 34 on the same maps, and their other 150 are not; nothing is decided on the 50. This entry fixes what "repeated" in the falsifier column means before a fresh map is played.

Fresh maps: seed 919191 × 75 pairs, Imperius mirror, the same settings. Three arms on the same 150 games: option off, `tail`, `spend`. The arena replays exactly (S0), so an arm's game and the option-off game on the same map and seat are one game until the first stop, and the pair is the unit of comparison.

| | Prediction | Falsifier |
|---|---|---|
| S4 replication | an arm that reached 167 of 200 also wins more of the 150 fresh games than the option-off agent, and the pairs with different winners favour it at p < 0.05 (exact sign test, one-sided) | it wins no more than the option-off agent: the 167 was the maps. More wins without p < 0.05 is a WATCH |
| S5 reference | the option-off agent wins between 99 and 126 of the 150 fresh games, the range its 150 of 200 predicts for a new sample | outside that range |

For an arm that did not reach 167 the fresh games are more data and decide nothing.

### Sixth addendum results
*Nov 10, 2026 · 200 full-length games per arm against plain Greedy, J1c at margin 0.05, the maps of the arms above*

| Arm | Wins | Eliminated Greedy | Eliminated by Greedy | At the cap | Stops a game | Stars in hand at end of turn |
|---|---|---|---|---|---|---|
| option off (rerun) | 150 (75.0% [68.6, 80.5]) | 104 | 7 | 46–43 | none | 1.5 |
| `tail` | 157 (78.5% [72.3, 83.6]) | 108 | 8 | 49–35 | 3.1 | 4.2 |
| `spend` | 161 (80.5% [74.5, 85.4]) | 98 | 9 | 63–30 | 7.6 | 17.8 |

| | Result | Verdict |
|---|---|---|
| S0 | all 200 games match the Nov 10 record in winner, length, move count and both scores. The 4-worker diagnostic replays below match their 10-worker originals the same way | HELD. The arena replays this matchup exactly. |
| S1 | 157 of 200 | HELD: no measurable difference |
| S2 | 161 of 200, 4 ahead of `tail` | HELD: no measurable difference |
| S3 | Research was 312 of `tail`'s 621 stops (50.2%), 340 of `spend`'s 1,519 (22.4%), 30.5% of all of them | **FALSIFIED** |

Paired by game, same map and same seat: `tail` won 25 games the reference lost and lost 18 it won (sign test p = 0.36); `spend` won 27 and lost 16 (p = 0.13). Units, techs and income at turns 10, 20 and 30 are within 0.5 units, 0.4 techs and 0.5 stars a turn of the reference in both arms.

The 50-game look would have been wrong. On the first 25 maps the arms won 39 and 43 against 34; on the other 75 they won 118 and 118 against 116. Nothing was decided at 50, as registered, and the difference at 50 was the maps.

**What the stops were.** A scratch build that prints one line per offered stop replayed the first 50 games of each arm. It is not in the repository (the diff travels with the match records), and its game records match the registered ones exactly.
- `tail` was offered the stop 82 times a game and took it 4% of the time; `spend` was offered it 116 times a game and took it 6%.
- The purchases declined most were Riders, Hunting, Mountain Temples, roads and sawmills. Greedy's scoring liked them: 4% of the declined moves scored below EndTurn's own 0.0, so this is not the judge removing moves Greedy already rated worse than stopping.
- A single purchase left at the end of a turn, the case in Hen's note, was 2 of `tail`'s 167 stops. Nearly always several purchases were still on offer.
- In `spend`, 58% of the stops came while Greedy still valued a move that costs nothing, which is a unit's step, attack or capture. That arm therefore changes two things at once, banking stars and giving up the rest of the units' moves, and cannot say which matters.
- The hoarding I registered as a risk is there. From turn 31 on the agent held 71 stars on average when it stopped in `tail` and 155 in `spend`, and went on declining purchases. The head was trained on games in which nobody banks stars, and it behaves as if it reads them as strength. That did not show up as lost games: both arms won more of their games at the cap than the reference (49–35 and 63–30 against 46–43).

### Seventh addendum results
| Maps | Option off | `tail` | `spend` |
|---|---|---|---|
| first 50 (seed 515151) | 34 | 39 | 43 |
| next 150 (seed 616161) | 116 | 118 | 118 |
| fresh 150 (seed 919191) | 119 | 117 | 121 |
| all 350 | 269 (76.9% [72.2, 81.0]) | 274 (78.3% [73.7, 82.3]) | 282 (80.6% [76.1, 84.4]) |

| | Result | Verdict |
|---|---|---|
| S4 | not triggered: neither arm reached 167 | not applicable |
| S5 | the option-off agent won 119 of the 150 fresh games | HELD |

Over all 350 pairs `tail` won 42 games the reference lost and lost 37 it won (p = 0.65); `spend` won 47 and lost 34 (p = 0.18). On the label's own scale (±1 for an elimination, the score margin at the cap) the paired difference is +0.049 [−0.027, +0.128] for `tail` and +0.064 [−0.014, +0.145] for `spend`. The pooled figures were not registered and decide nothing; they are the best estimate available.

**Reading.**
1. Hen's observation is correct about the code: the committed agent could not decline to spend. Given the choice, the judge uses it 3 to 8 times a game.
2. It does not measurably change the result. `tail` is level with the reference (+1.4 points over 350 games). `spend` is +3.7 points, with a 95% half-width of 6.1; if that is real, it lies in games that reach the cap (99–51 against 86–66) and not in eliminations (183 against 183).
3. My reason for expecting no gain was half right. The agent does hoard. But the stops fell on units and buildings more than on research, and the hoarding did not show up as lost games.
4. The 50-game look is the instructive part: +9 wins in 50 for `spend`, p = 0.02 paired, and +2 in each of the next two sets of 150.

**Verdict: WATCH.** `GREEDY_JUDGE_ENDTURN` stays off by default and the recommended setting is unchanged (J1c, margin 0.05). The promotion trigger is the loop named in the verdict above: a head trained on games in which stopping occurs has seen what a banked star is worth, and the option should be retested on that head, against that head without it.

## Gumbel root: end the turn when the prior masks every other move
*Nov 10, 2026 · fix with regression tests · measured after the fact, not pre-registered*

### Defect
Reported by Hen's agent and confirmed in the code. `build_fresh_root` and `finish_reused_root` strip EndTurn from the root whenever another legal move exists. The heuristic blend then turns every move scored −100 or lower into a −∞ prior. When that covers every move left, `build_in_cut` keeps them anyway, because it drops masked moves only if something finite remains; the search plays one, and `extract_policy_targets` writes a policy target over moves the prior had ruled out. `GreedyHeuristicAgent` ends the turn in this case. The search did not.

### Change
`search_and_extract` returns an empty root when the prior weight is above 0, EndTurn is legal and the prior masks every other legal move. The callers already turn an empty root into EndTurn with no policy target, the path a forced move takes, so self-play records no sample for it. `heuristic_masks()` is now the one definition of "masked", shared with the blend.

### Measured
Foundation net, Gumbel k = 8, 32 simulations, prior weight 0.1, `--adversarial`, Imperius mirror, seed 31000, 50 games against Greedy. A scratch counter in the arena, not part of the change, scores every move played on the real board and counts the masked ones.

| | Before | After |
|---|---|---|
| Masked moves played | 37 of 8,955 | 4 of 9,837 |
| Research among them | 27, costing 123 stars (4.3% of the stars spent on research) | 0 |
| Wins against Greedy | 2 of 50 | 2 of 50 |

The 4 that remain were not traced; the counter scores the real board and the search sees its fogged copy. The arena does not pin the search's random stream (`next_search_rng` seeds from the OS, and the same binary on the same three seeds gave six different games), so before and after are different games, and at this win rate 50 of them cannot resolve a change in strength. None is claimed. What the change removes for certain is the policy target written at those roots, one for each masked move the search was made to play: 37 in 50 games before.

### Not changed
- At prior weight 0 nothing is masked and the rule never fires. The root still cannot end a turn while any other legal move exists: stars are spent until nothing is affordable and units act until none can. `decay_crutch` cuts the weight to 0 at `--decay-last-iter`. This is the gap Hen pointed out in `greedy-judge` (sixth addendum above), in the search. A root that may choose EndTurn changes behaviour and belongs in a registered experiment; it is not folded into this fix.
- Teacher-corpus mode (`end_turn_retained`) keeps EndTurn as a root candidate, and the search already picks it there with the target on EndTurn (`tests/test_gumbel_root_stop_teacher.rs`).
- In-tree expansion (`mcts_common.rs`) still strips EndTurn.

## EXP_TEACH_002: Greedy holds below EndTurn
*Nov 10, 2026 · REGISTERED before the first game with the flag on · T1, A4 and T5 falsified; the bot's result holds; instrument COMMITTED*

### Defect
Reported by Hen's agent while checking the Gumbel root fix above; confirmed in the code and counted below. `scoring.rs` prices EndTurn at 0.0 and gives finite scores below it to moves it means to lose to stopping: an unforced suicide attack (−15, "strictly penalized below EndTurn (0.0) so the unit holds position"), Destroy (−10), Disband (−50), Clear Forest (−2 and down, "lower than EndTurn"), research with negative utility. But every agent strips EndTurn from its candidates whenever another legal move exists, and `GreedyHeuristicAgent` then drops only the −∞ moves. So the comparison with 0.0 never happens: once the moves it likes are spent, Greedy plays the ones it scored below stopping, one after another, until none is legal.

Counted on the board Greedy sees, 200 Greedy-against-Greedy games (seed 424242 × 100 pairs, full length): 26,596 of 204,558 decisions (13.0%) were moves scored below EndTurn. Per player per game:

| Move | Score | Times |
|---|---|---|
| Destroy one of its own structures | −10 | 39.8 |
| Clear Forest | −2 to −122 | 20.9 |
| Research with negative utility | −0.5 to −15 | 2.7 |
| Suicide attack | −15 | 2.5 |
| Grow Forest, Disband | −5, −50 | 0.6 |

The same player makes 78.5 Build moves a game, so about half of what it builds it also pulls down. Destroy is legal from Chivalry on and costs nothing. This is the Greedy that the arena results in this log are measured against, that the value lab's corpus was played by, and that `greedy-judge` uses for its own move and for both sides of its rollouts.

Teacher-corpus mode (`POLYFISH_TEACHER_KEEP_END_TURN=1`) keeps EndTurn in the list at 0.0, and there Greedy does stop at the line. It is process-wide, it needs adversarial search, and nothing in the repository turns it on.

### Change
`GreedyHeuristicAgent::hold` (off by default): when every move left scores below EndTurn's own score and EndTurn is legal, end the turn. Arena backend `greedy-hold` is Greedy with the flag on. `GREEDY_JUDGE_HOLD=1` turns it on for the Greedy inside `greedy-judge`. With the flag off nothing changes. The counter above is a scratch trace and is not part of the change.

### Expected Results
Full-length games, `--adversarial`, Imperius mirror. No early look; every arm plays all its games.

| | Arm | Prediction | Falsifier |
|---|---|---|---|
| T1 | `greedy-hold` against `greedy`, 400 games (seed 525252 × 200 pairs) | holding is clearly stronger: 240 or more (60%) | 220 or fewer (55%) |
| T2 | the recommended bot as it stands (J1c, margin 0.05, plain Greedy inside) against `greedy-hold`, the 200 games of V10's maps | its 150 of 200 does not survive a baseline that stopped hurting itself: fewer than 150, point estimate 110 | 150 or more |
| T3 | the same bot with `GREEDY_JUDGE_HOLD=1` against `greedy-hold`, same maps | it still beats the repaired baseline: 115 or more of 200 | 100 or fewer; between 101 and 114 is not distinguishable from level |
| T4 | the same bot with `GREEDY_JUDGE_HOLD=1` against plain `greedy`, same maps | at least the 150 it scores with plain Greedy inside | 133 or fewer |

My priors: T1 85%, T2 80%, T3 60%, T4 65%. T3 is the one that matters. J1c was trained on plain Greedy's games, where both sides churn their buildings, and has never seen a board where nobody does. If T3 fails, "the first agent in this log that beats Greedy" is true only of the Greedy that demolishes its own cities, and the next step is a corpus of `greedy-hold` games and a head trained on it.

### Not changed, pending T1
The same stripping applies to the search: `gumbel_mcts.rs` masks only scores of −100 and lower, so at a root where every other move scores between −100 and 0 the search must play one. Whether the search should stop there, or keep EndTurn as a root candidate and let the search decide, is a change to what self-play generates and is left out of this entry.

### Addendum, registered Nov 10 before running: which moves below EndTurn matter
T1 is in and falsified my prediction: `greedy-hold` won 218 of 400 (54.5%). T2 to T4 are still playing. The per-turn record of T1 says why to look closer. At turn 10 the holding Greedy has 5.5 units and 6.0 techs to plain Greedy's 7.2 and 8.1; at turn 40 it has 9.8 units to 8.3 and an income of 18.2 to 13.4. Holding costs something early and pays late, and the moves it gives up are of different kinds. So each kind is taken away separately.

Scratch build (the diff travels with the match records; it is not in the repository): with `GREEDY_HOLD_KINDS` set, `greedy-hold` refuses only the listed kinds of move scored below EndTurn and plays the rest as plain Greedy does. Each arm plays plain `greedy` over T1's 400 games (seed 525252 × 200 pairs). Against a level opponent 400 games resolve about 20 wins, so 220 or more is better than plain Greedy and 180 or fewer is worse.

| | Refuses | Prediction | Falsifier |
|---|---|---|---|
| A0 instrument check | all six kinds | replays T1: the same result in all 400 games | any game that differs |
| A1 | Destroy | better than plain Greedy: 220 or more | 200 or fewer |
| A2 | forest abilities (Clear, Grow, Burn) | no clear difference: 181 to 219 | outside that range |
| A3 | suicide attacks | no clear difference: 181 to 219 | outside that range |
| A4 | research with negative utility | worse than plain Greedy: 200 or fewer | 220 or more |
| A5 | everything except research | the best arm: 232 or more (58%) | 218 or fewer, T1's score |

My priors: A1 70%, A4 60%, A5 55%.

### Second addendum, registered Nov 10 before running: the bot against the strongest Greedy
T1 to T4 and A0 to A5 are in (results below). The ablation changed which baseline matters: refusing Destroy alone made Greedy win 270 of 400 against plain Greedy, far more than refusing everything (218). So T3, which I called the one that matters, was asked of the wrong opponent. `GREEDY_HOLD_KINDS` is now in the code, and the committed build replays T1 and A1 to A5 game for game. The same two questions, against the Greedy that refuses only Destroy (`GREEDY_HOLD_KINDS=destroy`), on V10's 200 games:

| | Arm | Prediction | Falsifier |
|---|---|---|---|
| T5 | the bot as it stands (J1c, margin 0.05, plain Greedy inside) against `greedy-hold` refusing Destroy | below its 136 against the all-kinds hold; point estimate 118 | 136 or more |
| T6 | the same bot with `GREEDY_JUDGE_HOLD=1`, so the Greedy inside it refuses Destroy too, against the same opponent | it still beats the strongest Greedy on record: 115 or more | 100 or fewer; 101 to 114 is not distinguishable from level |

My priors: T5 75%, T6 70%. If T6 fails, the bot's edge was over a Greedy that pulls down its own cities and the head has to be retrained on games of the repaired one before anything else is built on it.

### Actual Results
*Nov 10, 2026 · full-length games, `--adversarial`, Imperius mirror, laptop CPU*

Greedy variants against plain Greedy, 400 games each (seed 525252 × 200 pairs):

| | Refuses, below EndTurn | Wins | Eliminations for / against | At the cap | Verdict |
|---|---|---|---|---|---|
| T1 | every kind | 218 (54.5% [49.6, 59.3]) | 82 / 70 | 136–112 | **FALSIFIED** (predicted 240 or more) |
| A0 | every kind, listed one by one | replays T1 in all 400 games | | | HELD |
| A1 | Destroy | 270 (67.5% [62.8, 71.9]) | 65 / 63 | 205–67 | HELD |
| A2 | forest abilities | 192 (48.0%) | 72 / 58 | 120–150 | HELD: no clear difference |
| A3 | suicide attacks | 199 (49.8%) | 59 / 60 | 140–141 | HELD: no clear difference |
| A4 | research with negative utility | 221 (55.2%) | 63 / 64 | 158–115 | **FALSIFIED** (predicted 200 or fewer) |
| A5 | everything except research | 268 (67.0%) | 76 / 63 | 192–68 | HELD on the bar of 232; A1 is 2 ahead of it, so it is not the best arm |

The bot (J1c, margin 0.05), 200 games per cell on V10's maps:

| Greedy inside the bot | against plain Greedy | against the all-kinds hold | against the Destroy-refusing Greedy |
|---|---|---|---|
| plain | 150 (V10) | 136 (T2) | 140 (T5) |
| all-kinds hold | 150 (T4) | 159 (T3) | not run |
| Destroy-refusing | not run | not run | 147 (T6) |

| | Result | Verdict |
|---|---|---|
| T2 | 136 of 200 (68.0% [61.2, 74.1]) | HELD (fewer than 150), though far above my 110 |
| T3 | 159 of 200 (79.5% [73.4, 84.5]) | HELD |
| T4 | 150 of 200 | HELD |
| T5 | 140 of 200 (70.0% [63.3, 75.9]) | **FALSIFIED** (predicted fewer than 136) |
| T6 | 147 of 200 (73.5% [67.0, 79.1]); eliminated the opponent 102 times, was eliminated 4, 45–48 at the cap | HELD |

Instrument checks. With every flag off the rebuilt bot replays V10's first 50 games exactly. The ablation was run on the scratch build as registered; `GREEDY_HOLD_KINDS` was then committed, and the committed build replays T1 and A1 to A5 game for game. T2 to T6 ran on committed builds.

**Reading.**
1. The report is right about the mechanism and it is not a corner case: 13% of plain Greedy's moves are ones its own scoring puts below ending the turn.
2. Stopping at the line is not the repair. It wins 54.5%, and the ablation says why: two of the kinds pay the side that is made to play them. Clear Forest gains a star or two in this engine (`forest.rs`, `get_clear_forest_stars`), so forced clearing is income, and a Greedy that refuses it is 1.8 units and 2.1 techs behind at turn 10 (A2). Research the heuristic scores below zero still pays: refusing it on top of everything else costs 50 of 400 games (268 to 218). Those two scores say "worse than stopping" about moves that are better than stopping.
3. One kind does the damage. A Greedy that refuses only Destroy beats plain Greedy 270 to 130, almost all of it in games that reach the cap (205–67). At turn 40 its income is 19.2 to plain Greedy's 13.1 and its score 8,203 to 5,042.
4. The bot's result stands against the strongest Greedy on record. As it is, it wins 140 of 200 against the Destroy-refusing Greedy; with the same repair inside, 147. It wins by eliminating the opponent before the late game matters, and is level at the cap (45–48), as it was against plain Greedy (46–43). A scratch counter on V10's first 50 games shows the judge was already declining most of the self-destruction: the bot destroyed 9.0 of its own structures a game to plain Greedy's 35.9.
5. The search is made to play these moves too. The same counter on 12 games of the foundation net (Gumbel k = 8, 32 simulations, prior weight 0.1) against Greedy: 27.4 of its 195 moves a game score below EndTurn (5.7 Destroy, 13.8 forest, 4.5 research, 2.4 attacks).

### Verdict
**COMMITTED as an instrument: `GreedyHeuristicAgent::hold`, the `greedy-hold` backend, `GREEDY_HOLD_KINDS`.** Off by default; plain `greedy` is unchanged and remains the yardstick every number above was taken against.

For Hen to decide, since it moves that yardstick: a Greedy that never plays Destroy. For Greedy that is the same as scoring Destroy −∞ in `scoring.rs` (one line), or making `Hold::DESTROY` the default; either makes the teacher, the arena baseline and the heuristic prior a stronger player, and every result against "Greedy" has to be retaken. The bot's numbers against it are the T5 and T6 cells.

Not shown, and not changed:
- The search. A −∞ Destroy is masked while the prior weight is above 0; at weight 0 the root still has to play every legal move, Destroy included. That needs the root to be able to end a turn, which is the experiment named in the Gumbel note above.
- Whether the scores of Clear Forest and of negative-utility research should be raised. Being made to play them helps, which says the scores are too low, but by how much is a question for whoever owns the heuristic.
- J1c was trained on plain Greedy's games. A head trained on the Destroy-refusing Greedy's games is the natural first corpus for the loop.

### Correction, Nov 10, after the results
Two statements above are wrong or incomplete. No result depends on either.

1. **Destroy is gated on FreeSpirit, not Chivalry.** "Legal from Chivalry on" is what `settings/technology.rs` says. The move generator checks FreeSpirit (`moves/abilities/unit_actions.rs:101`), and that is what decides. The report from Hen's agent had this right and I corrected it wrongly from the table. It matters. Greedy never wants FreeSpirit: all 290 purchases in the 200 counted games were scored below EndTurn. It is made to buy it in about 7 player-games of 10, and from then on Destroy is legal on every structure it owns. So the chain is forced research, then FreeSpirit, then forced Destroy. The table puts Destroy at Chivalry, and so does the Polytopia wiki's Chivalry entry (read through a search summary; I could not open the page). Greedy researched Chivalry 16 times in those 400 player-games. Scratch check, not a registered arm: with line 101 reading Chivalry, the same 200 games show 4.6 Destroys per player per game where there were 39.8, 63 builds where there were 78.5, and a mean final score of 8,156 where it was 4,954. This is a third way to stop the damage, next to the two in the verdict, and the one that follows the game's rules.
2. **Burn Forest is not covered by the hold.** The `forest` kind lists it, but it is scored a flat +5.0 (`scoring.rs:185`; the comment says "unless contextual" and there is no context). That is above EndTurn, so no hold refuses it, and A2 covered Clear Forest and Grow Forest only. It was not played once in the 200 counted games, because Greedy never researched Construction, which unlocks it. With Construction in hand Greedy would burn a forest, at 3 or 4 stars each, whenever nothing left scores above 5. Pointed out by Hen's agent.

## EXP_VALUE_003: the judge on the repaired engine, and one turn of the loop
*Nov 15, 2026 · REGISTERED before the first game on the repaired engine · this is "exp 4" · the loop step (R1a) NOT MET: WATCH*

### Why this is exp 4
Hen handed the choice of exp 4 to this side. The pod experiments so far each changed the network and were measured only after a pod run; exp 2 and exp 3 then lost about 95% and 90% of their games to Greedy. The one agent that beats Greedy is `greedy-judge`, and what it has not shown is whether it improves when its judge is trained on its own games. That is the cheapest open question with the largest consequence: if the loop climbs, the project has a training method that runs on a laptop CPU; if it does not, that is known before any pod is rented for it. A turn-level policy head can be tested the same way afterwards, against whatever this produces.

### Two changes land first
1. **The engine.** Destroy is gated on Chivalry (`unit_actions.rs:101`), as the settings table and the game have it. Every game in this entry is played on the repaired engine, and no number above this entry is comparable with one below it. B1 retakes the baseline.
2. **The corpus generator.** `value_corpus --fog-view` makes each mover decide on its fog-obscured view, which is how every arena agent plays; `--judge` has both seats played by `greedy-judge`. EXP_VALUE_001's corpus had Greedy deciding on the true board. The new corpora all use the fogged view, so J0 below differs from J1c in two ways at once, engine and view. That is accepted: the question about J0 is whether it is the better judge for arena play, not which of the two changes did it.

### Design
All heads: 16 inputs, label `code`, from scratch, 6 epochs, the recipe of J1c. All matches: `greedy-judge` at margin 0.05, 4 candidates, 1 turn, full-length, `--adversarial`, Imperius mirror, seed 515151 × 25 pairs then 616161 × 75 pairs, every game played, no early look.

| Step | What | Size |
|---|---|---|
| B1 | J1c, the head recommended above, against Greedy on the repaired engine | 200 games |
| R0 corpus | Greedy both seats, fogged view, seeds from 2,000,000 (train) and 9,500,000 (test, sample rate 0.5) | 24,000 + 6,000 games |
| J0 | trained on the R0 corpus | |
| R0a | J0 against Greedy | 200 games |
| R0b | J0 against J1c, bot against bot | 200 games |
| R1 corpus | `greedy-judge` reading J0 in both seats, seeds from 3,000,000 (train) and 9,800,000 (test), sample rate 0.5 | 5,000 + 600 games |
| J1 | trained on the R0 and R1 train corpora together | |
| R1a | J1 against J0, bot against bot | 200 games |
| R1b | J1 against Greedy | 200 games |

### Expected Results
Read with the two-step rule's bars for 200 games: 115 or more is better than the opponent, 85 or fewer is worse.

| | Prediction | Falsifier |
|---|---|---|
| B1 | the bot still beats Greedy on the repaired engine: 115 or more, point estimate 140 (it won 140 and 147 against the Destroy-refusing Greedy) | 100 or fewer |
| R0a | J0 is at least as good against Greedy as J1c: no more than 17 below B1 | more than 17 below B1 |
| R0b | head to head J0 is not worse than J1c: 86 or more, point estimate 108 | 85 or fewer |
| R1a | **the loop step improves the bot: J1 beats J0, 115 or more** | 85 or fewer means the step made it worse; 86 to 114 means one step at this size does not measurably help |
| R1b | J1 is no worse against Greedy than J0: no more than 17 below R0a | more than 17 below R0a |
| L1 (lab) | on the R0 test games J0 names the eliminator more often than J1c does | J1c is ahead |
| L2 (lab) | on the R1 test games (bot against bot) J1 names the eliminator more often than J0 does | J0 is ahead |

My priors: B1 85%, R0a 75%, R0b 75% (and 35% that it reaches 115), R1a 40%, R1b 70%, L1 70%, L2 80%. R1a is the experiment. I put it under even because the judge's leaves are still reached by Greedy's rollouts, 5,000 games is a small corpus, and a head that learns how bot games end is not thereby better at ranking four sibling moves; J3c already showed that lab accuracy does not carry to play.

### Decision rule
- R1a at 115 or more: the loop works at laptop cost. Next is a second round with the same recipe, registered as its own entry, and the pod line is measured against J1.
- R1a between 86 and 114: no measurable gain from one round of 5,000 games. The next question is whether more look-ahead helps more than more data, not a bigger corpus by default.
- R1a at 85 or fewer: the step hurts; J0 stays and the corpus design is wrong somewhere.
- Whichever of J1c, J0 and J1 wins its head-to-head matches becomes the recommended judge.

### Actual Results
*Nov 15 to 16, 2026 · 14 hours on a laptop CPU, 14 threads, below-normal priority · every match 200 full-length games on the repaired engine*

| | Match | Wins | Eliminations for / against | At the cap | Verdict |
|---|---|---|---|---|---|
| B1 | J1c against Greedy | 147 (73.5% [67.0, 79.1]) | 103 / 4 | 44–49 | HELD |
| R0a | J0 against Greedy | 156 (78.0% [71.8, 83.2]) | 110 / 12 | 46–32 | HELD: 9 above B1 |
| R0b | J0 against J1c | 110 (55.0% [48.1, 61.7]) | 73 / 60 | 37–30 | HELD as registered (not worse); not a measurable gain |
| R1a | **J1 against J0** | **107 (53.5% [46.6, 60.3])** | 60 / 73 | 47–20 | **NOT MET.** Inside the 86 to 114 band: one step at this size does not measurably help |
| R1b | J1 against Greedy | 162 (81.0% [75.0, 85.8]) | 107 / 13 | 55–25 | HELD: 6 above R0a |

| | Lab reading (eliminator named, turn start, turns 6 to 25) | Verdict |
|---|---|---|
| L1 | on 2,617 Greedy games: J0 89.2%, J1c 89.1%, difference +0.1 [−0.1, +0.3] | HELD by the letter; level in substance |
| L2 | on 452 bot-against-bot games: J1 89.8%, J0 88.1%, difference +1.7 [+1.0, +2.3] | HELD |
| | J1 on the Greedy games: −0.1 [−0.3, +0.1] against J0 | nothing forgotten |

The corpora: Greedy against Greedy ends by elimination in 43% of games (933 moves a game); the bot reading J0 against itself in 75% (730 moves a game). The 5,000 bot games took 6.9 hours to play and J1 2.1 hours to train.

**Reading.**
1. The engine repair did not take the result away. Against a Greedy that no longer pulls down its own structures the bot as it stood wins 147 of 200.
2. Three steps, all pointing the same way, none measurable by itself. Against Greedy on the same 200 games the three judges win 147, 156 and 162; bot to bot the newer judge wins 110 and 107. On those games J1 beats Greedy in 39 where J1c did not and loses 24 where J1c won (sign test p = 0.08).
3. The loop step changed what kind of player the bot is more than how strong it is. Against J0, J1 lost the elimination count 60 to 73 and won the games that went the distance 47 to 20, with 13.4 units to 6.4 and an income of 23.4 to 16.3 at turn 40. Its eliminations come later (turn 27.4 on average, against 24.9).
4. The head learned what it was shown and that was not enough. It names the winner of bot games 1.7 points more often and lost nothing on Greedy games; that bought 3.5 points of win rate at most. Lab accuracy screens judges and does not rank them, for the third time in this log.

### Verdict
**WATCH.** The registered claim, that one turn of the loop makes a measurably better bot, is not met: 107 of 200. It is not refuted either; nothing got worse, and J1 has the best record against Greedy of any agent in this log (81%). By the rule written before the run, a second round at this size is not the default next step.

**Recommended judge on the repaired engine: J1** (`run5_loop\judges\j1.safetensors`), pending the direct match registered below. It won its head-to-head, J0 won its own, and neither margin is clear.

What exp 4 settled for the larger question: a judge trained on 24,000 games of a simple heuristic player, read one turn ahead, wins 3 games in 4 against that player on a correct engine; retraining it on its own games for a night moves it by a few points at most. More of the same data is not where the next large gain is.

### Addendum, registered Nov 16 before running: the two steps together
R0b and R1a each moved the bot by a few points and neither is measurable alone. Whether the two together are has not been asked. R2 is J1 against J1c, bot to bot, on the same 200 games with the same settings.

| | Prediction | Falsifier |
|---|---|---|
| R2 | the two steps together are a measurable gain: J1 wins 115 or more | 85 or fewer. 86 to 114 means exp 4 as a whole did not measurably improve the bot it started from |

My prior is 50%. Adding the two margins (55.0% and 53.5%) on the log-odds scale gives about 58%, which is 117 of 200 against a bar of 115.

### Addendum result
| | Match | Wins | Eliminations for / against | At the cap | Verdict |
|---|---|---|---|---|---|
| R2 | J1 against J1c | 108 (54.0% [47.1, 60.8]) | 65 / 62 | 43–30 | **NOT MET** (the bar was 115) |

By the registered reading, exp 4 as a whole did not measurably improve the bot it started from. Bot to bot the newest judge is 108 to 92 against the first; against Greedy it wins 15 more of the same 200 games (162 against 147, p = 0.08). The first 50 games read 30 and the other 150 read 78, the fourth time in this log that a 50-game look ran ahead of the result.

A note on the record. The process was stopped after its 150th game of the second part had finished and before it wrote its summary and JSON record: the host shut down background work when the PC ran low on memory. The 150 results are the per-game lines of `r2b.out`. The same parser rebuilds `r2a.jsonl` from `r2a.out` game for game, and the match replays exactly, so rerunning it regenerates the missing file.

## EXP_VALUE_004: deeper or wider look-ahead for the judge
*Nov 17, 2026 · REGISTERED before the first game · both forecasts FALSIFIED: wider look-ahead COMMITTED (16 candidates after the addendum)*

### Motivation
EXP_VALUE_003's rule for its own outcome: when one round of the loop does not measurably help, test look-ahead before more data. The bot weighs Greedy's move against its three best-scored alternatives (4 candidates) and judges each after one round of Greedy play (horizon 1). There are two cheap ways to look further, and neither needs training: judge after two rounds, or weigh eight candidates. Until now the judge's knobs were process-wide, so two settings could not meet in one arena; `GREEDY_JUDGE_<KNOB>_1` and `_2` now set them per side.

### Design
Both sides read the same judge, J1 of EXP_VALUE_003, at margin 0.05. Side 2 is the reference: 4 candidates, horizon 1. Bot against bot on the repaired engine, 200 full-length games (seed 515151 × 25 pairs, then 616161 × 75 pairs), `--adversarial`, Imperius mirror, `--inline-eval`. Every game is played; there is no early look.

| | Side 1 | Prediction | Falsifier |
|---|---|---|---|
| E0 instrument check | the reference against itself, the first 25 pairs | identical agents: every pair splits 1–1 | any pair that does not |
| D2 | horizon 2 (`GREEDY_JUDGE_HORIZON_1=2`) | not a measurable gain: fewer than 115 | 115 or more |
| W8 | 8 candidates (`GREEDY_JUDGE_K_1=8`) | not a measurable gain: fewer than 115 | 115 or more |

My priors are 65% for D2's prediction and 60% for W8's. Horizon 2 judges a board two rounds of Greedy play away from the move in question, so what separates sibling moves is diluted by everything Greedy does afterwards, and the head was trained to name winners, not to rank siblings. Eight candidates add moves Greedy scored lower, and every extra candidate is another chance for noise to clear the margin. Either costs roughly twice the thinking time.

Reported either way: wins, eliminations, the record at the cap, overrides per game and milliseconds per move for each side.

### Decision rule
- An arm at 115 or more is replayed on 150 fresh games (seed 919191 × 75 pairs). With 87 or more there, which a coin flip does about 3% of the time, it becomes the recommended setting, with its cost stated. If both arms clear, the combination is registered and played against the better one.
- An arm at 85 or fewer is worse and is dropped.
- If neither clears, Greedy-played look-ahead is not where the gain is either. The two cheap levers, more of the bot's own data and more look-ahead, are then both spent, and what is left is structural: who proposes the candidates and who plays the rollout.

### Actual Results
*Nov 17, 2026 · bot against bot, both sides reading J1 at margin 0.05, side 2 the reference (4 candidates, horizon 1)*

| | Registered 200 | First 50 / next 150 | Eliminations for / against | At the cap | Fresh 150 (seed 919191) | Verdict |
|---|---|---|---|---|---|---|
| E0 | all 25 pairs split 1–1, with the same length and mirrored scores | | | | | HELD |
| D2, horizon 2 | 122 (61.0% [54.1, 67.5]) | 30 / 92 | 91 / 44 | 31–34 | 91 (60.7% [52.7, 68.1]) | my forecast **FALSIFIED**; the gain repeats |
| W8, 8 candidates | 138 (69.0% [62.3, 75.0]) | 33 / 105 | 99 / 40 | 39–22 | 102 (68.0% [60.2, 74.9]) | my forecast **FALSIFIED**; the gain repeats |

Over all 350 games D2 won 213 (60.9%) and W8 won 240 (68.6%). Thinking time per move, variant against reference: 173 ms to 86 ms for D2 and 177 ms to 91 ms for W8, so each costs twice the reference. Overrides of Greedy per game: 21.2 for D2 against the reference's 18.0, and 22.9 for W8 against 16.5.

**Reading.**
1. Both forecasts were wrong, and wrong the same way. I expected the difference between sibling moves to wash out with more Greedy play and more candidates to let more noise through the margin. The bot got 11 and 19 points stronger, and the fresh maps agree to within a point.
2. Wider beats deeper at the same cost. Greedy's ranking hides good moves below its fourth choice, and the judge finds them: the wider bot overrides only six more of Greedy's moves a game than the reference does and wins 69% against it. It builds as it goes (10.3 units to 5.8 and an income of 20.4 to 14.8 at turn 30) and wins both ways.
3. Deeper is a different player. It eliminates the reference twice as often as it is eliminated (91 to 44) and is no better in games that go the distance (31–34), where it ends behind on units (7.5 to 10.1 at turn 40).
4. Scale. A night of training the judge on the bot's own games moved the bot 3.5 points (EXP_VALUE_003). One setting, with no training, moved it 11 and 19. On this evidence the four-candidate list was holding the bot back more than the judge was.

### Verdict
**COMMITTED: 8 candidates.** Recommended setting on the repaired engine: J1, `GREEDY_JUDGE_K=8`, horizon 1, `GREEDY_JUDGE_MARGIN=0.05`, at twice the thinking time of the 4-candidate bot (about 0.18 s a move on a laptop CPU). The code default stays at 4 so that the matches above replay as recorded. Horizon 2 is a measured gain as well; whether it adds to 8 candidates is the next arm.

### Addendum, registered Nov 17 before running: do the gains add, and does wider keep paying
Both arms cleared and repeated, so the rule's next step is the combination against the better arm. Two more questions are cheap to ask at the same time. All three use J1 at margin 0.05 on the usual 200 games, with no early look.

| | Side 1 | Side 2 | Prediction | Falsifier |
|---|---|---|---|---|
| C28 | 8 candidates, horizon 2 | 8 candidates, horizon 1 | the gains add: 115 or more | 85 or fewer means the combination is worse; 86 to 114 means depth adds nothing measurable on top of width |
| W16 | 16 candidates | 8 candidates | wider keeps paying: 115 or more | same reading |
| G8 | 8 candidates | plain Greedy | at least the 162 of 200 the 4-candidate bot scored (EXP_VALUE_003, R1b) | fewer than 162 |

My priors are 50% for C28, 45% for W16 and 75% for G8. They are less sceptical than my last two forecasts were, because both of those erred toward "no gain". Adding D2's and W8's margins on the log-odds scale puts C28 near 61%, but D2's strength was eliminations and W8 already eliminates the reference often, so the two may overlap. For W16 the candidates added are the ones Greedy scored ninth to sixteenth, and at some width they stop containing anything.

The same rule applies: an arm of C28 or W16 at 115 or more is replayed on 150 fresh games (seed 919191 × 75 pairs) and needs 87 or more to change the recommended setting. Each would cost about twice the 8-candidate bot's time again.

### Addendum results
| | Match | Wins | First 50 / next 150 | Eliminations for / against | At the cap | Fresh 150 (seed 919191) | Verdict |
|---|---|---|---|---|---|---|---|
| G8 | 8 candidates against Greedy | 173 (86.5% [81.1, 90.6]) | 43 / 130 | 128 / 6 | 45–21 | not required | HELD (the bar was 162) |
| C28 | 8 candidates at horizon 2 against 8 at horizon 1 | 89 (44.5% [37.8, 51.4]) | 22 / 67 | 81 / 75 | 8–36 | not required | **NOT MET.** Depth adds nothing on top of width, and it sits 4 games above the line for "worse" |
| W16 | 16 candidates against 8 | 115 (57.5% [50.6, 64.1]) | 32 / 83 | 95 / 52 | 20–33 | 105 (70.0% [62.2, 76.8]) | HELD at the bar, and repeated |

Over its 350 games W16 won 220 (62.9% [57.7, 67.8]), with 176 eliminations to 80 and 44–50 at the cap. Thinking time per move: W16 costs 1.8 times the 8-candidate bot and C28 1.6 times.

**Reading.**
1. Against Greedy the 8-candidate bot wins 173 of 200, 11 more than the 4-candidate bot on the same games (it won 25 that the other lost and lost 14 that the other won, p = 0.11). It eliminated Greedy 128 times and was eliminated 6.
2. Depth and width do not add. On top of 8 candidates, horizon 2 loses the games that go the distance 8 to 36 and holds 3.8 units to 11.2 at turn 30. What horizon 2 added to the 4-candidate bot was eliminations, and the wider bot already has them.
3. Wider keeps paying, more slowly and unevenly: 16 against 8 won 64%, 55% and 70% on the three map sets, 62.9% in all, where 8 against 4 won 68.6%. After the middle set I expected the fresh maps to fall short. That is the third forecast in this entry that erred toward "no gain".
4. The candidate limit binds nearly always: with 8 allowed the bot weighs 7.4 moves a decision.

### Verdict after the addendum
**Recommended setting: 16 candidates** (`GREEDY_JUDGE_K=16`), horizon 1, margin 0.05, J1. By the registered rule the fresh maps decide, and they did. The cost is 1.8 times the 8-candidate bot per move, about 3.5 times the 4-candidate one; where thinking time matters, 8 candidates is most of the gain for half the time. Horizon 2 is dropped.

### Second addendum, registered Nov 17 before running: how wide
Each doubling of the candidate list has paid so far, less each time. The next doubling, and the yardstick for the new setting, on the usual 200 games with J1 at margin 0.05:

| | Side 1 | Side 2 | Prediction | Falsifier |
|---|---|---|---|---|
| W32 | 32 candidates | 16 candidates | wider still pays: 115 or more | 85 or fewer means too wide is worse; 86 to 114 means the gain has run out by 16 |
| G16 | 16 candidates | plain Greedy | at least the 173 the 8-candidate bot scored | fewer than 173 |

My priors are 50% for W32 and 55% for G16. Against Greedy there is little room left above 86%, so G16 is a yardstick and a weak test. The statistics now report how many candidates were weighed per decision, which says how far 32 is from "every move Greedy values".

The same rule applies to W32: at 115 or more it is replayed on 150 fresh games (seed 919191 × 75 pairs) and needs 87 or more to change the recommended setting, at roughly twice the 16-candidate bot's time per move.

### Second addendum results
| | Match | Wins | First 50 / next 150 | Eliminations for / against | At the cap | Verdict |
|---|---|---|---|---|---|---|
| G16 | 16 candidates against Greedy | 182 (91.0% [86.2, 94.2]) | 49 / 133 | 147 / 3 | 35–15 | HELD (the bar was 173) |
| W32 | 32 candidates against 16 | 114 (57.0% [50.1, 63.7]) | 32 / 82 | 89 / 61 | 25–25 | **NOT MET**, by one game |

The 32-candidate bot takes 524 ms a move against 284 ms for 16 candidates (1.8 times) and weighs 24.0 candidates a decision; the 16-candidate bot weighs 13.5.

**Reading.**
1. Against Greedy the bot now wins 91% and was eliminated 3 times in 200 games. Greedy has stopped being a yardstick that can show improvement: 162, 173 and 182 for 4, 8 and 16 candidates, with the last two steps inside each other's intervals (16 against 8 on the same games: 19 won only by the wider bot, 10 only by the narrower, p = 0.14). From here strength has to be read bot against bot.
2. W32 is one game under the line W16 stood on. Its two map sets read 64% and 55%, the same shape as W16's first 200 games, which then repeated at 70% on fresh maps. The rule is a line and 114 is under it: no fresh-map replay is triggered and the recommended setting stays at 16. The honest summary is that the next doubling is unsettled, not refuted, and that at half a second a move its price is already most of the case against it.
3. Three doublings of the list won 69%, 63% and 57% against the list before, at 2.0, 1.8 and 1.8 times the thinking time. Even 32 is not every move Greedy values: the bot weighs 24 of the 32 it is allowed.

### Verdict after the second addendum
**Recommended setting unchanged: 16 candidates, horizon 1, margin 0.05, J1.** Against plain Greedy it wins 182 of 200. Width as a knob is spent as a cheap lever. What remains is the question the first decision rule ended on: which candidates are proposed, not how many.

### Diagnostic, Nov 17: which candidates the judge ends up playing (no registered games)
G16's first 50 games (seed 515151) were replayed with a trace of every judged decision; each replay matches the recorded match game for game. 17,726 decisions, 228,781 alternatives weighed, 1,142 overrides. The trace and the code that wrote it are in `run6_lookahead\diagnostics`.

| Would this find the moves the judge plays? | Measured | Reading |
|---|---|---|
| Greedy's own ranking | at the 13,672 decisions with all 16 candidates, 15% of the overriding moves are among Greedy's first 3 alternatives and 35% among its first 7; a uniform draw gives 20% and 47% | worse than chance inside the list, which is why each widening paid |
| Dropping moves Greedy plays later the same turn anyway | 16% of the alternatives weighed, 3% of the overrides | right, and worth 2 slots in 13 |
| The kind of move | played per 100 weighed: Capture 27.5, Reward 5.2, Harvest 1.6, Summon 1.5, Attack 1.5, Ability 0.9, Research 0.6, Step 0.41, Build 0.24 | those first five kinds are 7% of what is weighed and 25% of the overrides; Steps are 69% and 57%, and nothing here tells one Step from another |
| A screen: the judge's value of the board right after the move, no rollout | the overriding move is in the screen's top 4 of 16 in 48% of cases and its top 8 in 67% (chance: 25% and 50%) | informative, and not cheap (below) |

The screen was built (`GREEDY_JUDGE_SCREEN=<pool>`, with tests) and timed against Greedy on throwaway maps (seed 111 × 7 pairs, 14 games at once):

| Rollouts | Screened first | ms per move |
|---|---|---|
| 8 | none | 181 |
| 8 | pool of 16 | 243 |
| 8 | pool of 32 | 347 |
| 16 | none | 237 |
| 16 | pool of 32 | 426 |

A screened move costs 5 to 9 ms and one more rollout 8.6 ms: the evaluation is the cost, not the rollout. Rolling out the whole pool is therefore as cheap as screening it and sees strictly more, so the screen was not registered and is not in this series (the diff is kept in the run folder; on a GPU, where evaluations batch, this is unmeasured).

Two more facts from the same trace. 76% of the overrides fall in turns 0 to 14, which hold 41% of the decisions; from turn 25 on, 26% of the decisions hold 3% of the overrides (against Greedy, where the game is usually decided by then). And 60% of the overrides carry an edge under 0.10 over Greedy's move, 79% under 0.15.

**Reading.** No hand-written rule found here picks the judge's moves at a price worth a registered match. The proposer that would is a policy trained on the bot's own choices, which is the policy head's job; `greedy-judge` exports no policy target yet (`select_move_with_decomposed_visits` returns an empty one).

### Third addendum, registered Nov 17 before running: the margin at 16 candidates, and other tribes
Two things about the recommended setting have never been measured.

**The margin.** 0.05 was settled when the bot weighed 4 candidates (V10: J1c scored 150 of 200 against Greedy at 0.02 and at 0.05). The best of 16 noisy values is higher than the best of 4, so the same margin lets more noise through. Both sides: J1, 16 candidates, horizon 1; side 2 at margin 0.05; the registered 200 games (seed 515151 × 25 pairs, 616161 × 75 pairs).

| | Side 1 margin | What it changes, from the trace | Prediction | Falsifier |
|---|---|---|---|---|
| M10 | 0.10 | keeps about 40% of the overrides | no measurable difference: 86 to 114 | 115 or more: the small edges were noise; 85 or fewer: they were signal |
| M02 | 0.025 | adds overrides with an edge of 0.025 to 0.05 | no measurable difference: 86 to 114 | 115 or more: 0.05 was already too strict; 85 or fewer: 0.05 is a floor |
| M15 | 0.15 | keeps about 21% of the overrides | 86 to 114; runs only if M10 scores 100 or more | as M10 |

My point forecasts are 102, 97 and 95, with about 25% on M10 reaching 115. A margin that reaches 115 is replayed on 150 fresh games (seed 919191 × 75 pairs) and needs 87 or more there to replace 0.05. A one-pair rehearsal of M10 and M02 on the first map of seed 515151 ran before this registration to check the knobs; both pairs split, and those four games are part of the registered sets.

**Other tribes.** Every arena match of EXP_VALUE_002 to 004 is an Imperius mirror. J1's training games are all between two different tribes out of Imperius, Bardur, Oumaji, Kickoo and XinXi (counted in the corpus: ten pairings, no mirror), so the mirror is a pairing the judge never saw and the two below are not. 16 candidates, margin 0.05, against plain Greedy, 200 games a pair on maps of their own (seed 727272 × 25 pairs, 828282 × 75 pairs); each side plays each tribe once per map.

| | Tribes | Prediction | Falsifier |
|---|---|---|---|
| N1 | Bardur and Oumaji | better than Greedy by the two-step rule, and 150 or more | under 115: the bot's edge is an Imperius-mirror result; 115 to 149: it carries, weaker |
| N2 | Kickoo and XinXi | the same | the same |

My priors are 90% that both reach 115 and 60% that both reach 150 (the mirror read 182). Two unequal tribes pull the count toward 100, because the favoured tribe wins some games whoever plays it. T1 and T2 measure that pull: Greedy against Greedy on the same maps and tribes, which is deterministic, so each map gives one result, the tribe that wins it. They are reported, not tested. The settings rehearsals for N and T ran on other seeds (111, 112, 717171, 818181), none of them used here.

### Third addendum results
| | Match | Wins | First 50 / next 150 | Eliminations for / against | At the cap | Verdict |
|---|---|---|---|---|---|---|
| M10 | margin 0.10 against 0.05 | 80 (40.0% [33.5, 46.9]) | 14 / 66 | 30 / 101 | 50–19 | **FALSIFIED**: worse (the bar was 85 or fewer) |
| M02 | margin 0.025 against 0.05 | 93 (46.5% [39.7, 53.4]) | 24 / 69 | 84 / 84 | 9–23 | HELD: no measurable difference |
| M15 | margin 0.15 against 0.05 | not played | | | | M10 scored under 100 |
| N1 | Bardur and Oumaji, against Greedy | 156 (78.0% [71.8, 83.2]) | 41 / 115 | 126 / 15 | 30–29 | HELD |
| N2 | Kickoo and XinXi, against Greedy | 183 (91.5% [86.8, 94.6]) | 47 / 136 | 159 / 7 | 24–10 | HELD |

No match reached 115 on the margin, so no fresh-map replay was triggered. The overnight driver miscounted both margin totals (it printed 2 and 2); the branches it took are the ones the true counts require, checked afterwards against the match files, and the driver is fixed.

The margin decides how often the bot leaves Greedy's move: 4.0% of its decisions at 0.10, 9.1% at 0.05, 19.1% at 0.025, at the same time per move (250 to 330 ms on every side).

By tribe, with Greedy in the same seat on the same maps from T1 and T2 (Greedy against Greedy: Bardur wins 77 maps of 100 against Oumaji, Kickoo 58 of 100 against XinXi):

| The bot holds | Against Greedy holding | Bot wins of 100 | Greedy in that seat | Maps only the bot wins / only Greedy wins | Bot eliminated |
|---|---|---|---|---|---|
| Bardur | Oumaji | 100 | 77 | 23 / 0 | 0 |
| Oumaji | Bardur | 56 | 23 | 38 / 5 | 15 |
| Kickoo | XinXi | 96 | 58 | 40 / 2 | 2 |
| XinXi | Kickoo | 87 | 42 | 46 / 1 | 5 |

**Reading.**
1. 0.05 is bracketed at 16 candidates. Doubling it loses 60–40 (maps lost from both seats 32, won from both 12, p = 0.004): my forecast of no measurable difference was wrong, and this time the variant did worse than I expected, not better. Halving it doubles the overrides and reads 46.5%, inside the band.
2. The two directions fail differently. The stricter bot wins the long games (50–19 at the cap) and is eliminated in the short ones (101 against 30): the overrides with an edge of 0.05 to 0.10, which it gives up, are the ones that decide fights. The looser bot holds its own in eliminations (84 each) and loses at the cap (9–23): its extra overrides cost the economy Greedy's own moves build. That is what V1 showed at margin 0 (12–84 at the cap), now measured on both sides of the setting.
3. The bot's edge over Greedy is not an Imperius-mirror result. On pairings from the judge's own training pool it wins 78% and 91.5%, and in each of the four seats it beats what Greedy does in the same seat on the same maps (147 maps only the bot wins, 8 only Greedy).
4. Tribe matters more than any knob measured here. Greedy's Bardur beats Greedy's Oumaji 77–23, and the bot holding Oumaji against it is the one weak seat: 56 of 100, and 15 of its 22 eliminations in these 400 games. A mirror hides this; a ladder read on a mirror says nothing about it.

### Verdict after the third addendum
**Recommended setting unchanged and now bracketed on every knob: J1, 16 candidates, horizon 1, margin 0.05.** It holds on the training tribes. The knobs of this bot are spent: candidates (4, 8, 16, 32), horizon (1, 2), margin (0.025, 0.05, 0.10) and the stop option have each been measured. The diagnostic above says what is left: a proposer that knows which moves are worth weighing, which is a policy trained on this bot's choices. That needs `greedy-judge` to export its choice as a policy target, and it is the next thing to register.

---

## EXP_TEACH_003: the judge bot as teacher
**Date**: Nov 23, 2026 · **Status**: DONE, bar not met (results below) · **Runs in**: `run7_teach` (CPU, no pod)

### Why
Hen offered a pod for "the new changes". None of them changes what a pod run learns: they built a bot that beats Greedy 91% and left the network's policy untouched, and the pod runs of EXP 1 to 3, which start from a foundation cloned from Greedy, won 5 to 10% against Greedy. The open question is whether this network can learn to play from a better teacher, and it can be asked on a CPU first, with the pod's own trainer.

### What changed in the code
- `greedy-judge` exports each decision as a policy target, in the format Greedy's teacher already uses (`select_move_with_decomposed_visits`): a softmax over the values of the candidates it weighed, every alternative handicapped by the margin so that the move played weighs most. Until now `self_play --search-backend greedy-judge` recorded no position at all. The temperature (`GREEDY_JUDGE_LABEL_TEMP`) is 0.0125, a quarter of the margin: in a two-game smoke at 0.05 the heaviest target tile held 27% of a label on average, at 0.0125 it holds 73%.
- `GREEDY_JUDGE_PROPOSER=policy` ranks the bot's candidates by the network's policy prior in place of Greedy's score. Off by default: G8a and the first 16 games of W16a replay game for game on the patched arena.

### Design
1. **Data.** 2,000 games of the bot against itself, written by `self_play --search-backend greedy-judge --iteration 100` (Tiny, 45 turns, adversarial): J1, 16 candidates, margin 0.05. Each batch of 14 games plays one ordered pair of the judge's five tribes, in rotation, the way the pod launcher pins a pair per iteration (self-play's unpinned pool has 12 tribes, seven of which J1 never saw). About a million labelled positions.
2. **Training.** `train.py` as the pod runs it (batch 256, lr 2e-3, value weight 3, 15% of the files held out), three epochs over all files with the learning rate decaying across them. Two starting points: **F**, the DAgger foundation (`model_dagger_foundation.safetensors`, where a pod run starts), and **J**, the judge J1 itself (trained value head, untrained policy head). From F, `train.py` re-initialises the value head (EXP_ARCH_002) and adds the bilinear policy head (EXP_ARCH_003), as it does at the start of a pod run, so F's value head is learned from these files alone.
3. **Matches**, 200 games each on the registered maps (seed 515151 × 25 pairs, 616161 × 75 pairs), Imperius mirror, repaired engine, `--adversarial`.

| | Side 1 | Side 2 | Question |
|---|---|---|---|
| S0 | the foundation under the pod's search (Gumbel, 32 simulations, k = 8; the arena's defaults: heuristic prior 0.1, σ(Q) weights 1) | plain Greedy | the baseline |
| S1 | F after training, same search | plain Greedy | does the bot's label make the pod's player better |
| S2 | J after training, same search | plain Greedy | the same, from the judge's weights |
| P1 | J after training as judge, 8 candidates ranked by its own policy | the same net, 8 candidates ranked by Greedy | does the policy propose better candidates |
| P2 | J after training as judge, 16 candidates | J1, 16 candidates | did training on these files hurt the judge |

### Expected Results
| | Prediction | Falsifier |
|---|---|---|
| S0 | the foundation wins 20 or fewer | more than 20 |
| S1 | within 15 wins of S0: no gain | S0 + 30 or more |
| S2 | about 25 wins, short of S0 + 30 | S0 + 30 or more |
| P1 | 86 to 114: no measurable difference | 115 or more (then replayed on seed 919191 × 75 pairs, needing 87) |
| P2 | 86 to 114 | 85 or fewer: `train.py`'s value labels on these files damage the judge |

My priors that the bar is cleared: S1 15%, S2 25%, P1 30%. I hold the sceptical side on purpose: the player lost to Greedy when Greedy taught it, and the bot differs from Greedy in under a tenth of its moves.

### Decision rule
- **S1 or S2 reaches S0 + 30:** the network learns to play from the bot. The next patch makes the bot the teacher of `self_play --dagger` (hard-wired to Greedy today), and that is the pod run.
- **Neither does:** this is cloning from the teacher's own games, which this project already saw collapse until DAgger rounds were added (`04_ADVERSARIAL_DAGGER_TRACKING.md`). One DAgger round, the student playing and the bot labelling, is then run on this PC as a registered follow-up before any pod is rented.
- **P1 passes and the S matches do not:** the policy is useful to the bot and not yet to the search; that is CPU work, not a pod.

The S matches use a search seeded from the clock and do not replay; the P matches do. The whole chain was rehearsed at toy size on throwaway maps (4 games, one epoch, one pair of seed 111 per match).

### Actual Results
**Status**: DONE, Nov 24, 2026. **Bar not met; no pod.**

The data: 2,000 games in 143 files, about 1.28 million positions, 85 GB. Generation took 10 h 40 min, training 1 h 44 min an arm.

| Arm | Policy loss after epoch 1 / 2 / 3 | Value R², files fitted / files held out |
|---|---|---|
| F, from the foundation | 13.27 / 11.18 / 10.49 | 0.79 / 0.54 |
| J, from the judge | 13.41 / 11.19 / 10.42 | 0.79 / 0.60 |

| | Match | Wins | First 50 / next 150 | Eliminations for / against | At the cap | Verdict |
|---|---|---|---|---|---|---|
| S0 | the foundation under search, against Greedy | 1 (0.5% [0.1, 2.8]) | 0 / 1 | 0 / 81 | 1–118 | HELD (20 or fewer) |
| S1 | F after training, same search | 13 (6.5% [3.8, 10.8]) | 1 / 12 | 0 / 86 | 13–101 | HELD: 12 more than S0, the bar was 30 more |
| S2 | J after training, same search | 7 (3.5% [1.7, 7.0]) | 1 / 6 | 3 / 85 | 4–108 | under the bar; my "about 25" was high |
| P1 | 8 candidates ranked by the trained policy, against ranked by Greedy | 106 (53.0% [46.1, 59.8]) | 24 / 82 | 73 / 81 | 33–13 | HELD, and uninformative (see 4) |
| P2 | J after training as judge, against J1 | 14 (7.0% [4.2, 11.4]) | 4 / 10 | 10 / 140 | 4–46 | **FALSIFIED**: the judge is destroyed |

**Reading.**
1. The pod's starting player wins one game in 200 against the repaired Greedy and never eliminates it.
2. Training on the bot's games moves it to 13 (p = 0.0015 against S0, Fisher's exact test). The gain is real, small, and all of it at the turn cap. It is not the bar.
3. `train.py` turned J1 into a judge that loses 186 of 200 to J1. As a judge the retrained net overrides Greedy on 16.1% of its decisions, where J1 overrides on 4.9%, and it is eliminated 140 times. Its value R² on held-out files is 0.60: a head can fit outcomes that well and still be noise when it has to rank sibling positions a margin apart. The cause is not established. Two measured differences from how J1 was trained are the suspects: these files hold 2,000 outcomes spread over 1.28 million positions (J1 saw 29,000 games at about 15 positions each), and `self_play`'s value target is a ramp, not the outcome (in a sampled file the mean absolute target is 0.14 over the first tenth of a game and 0.87 over the last; 0.2% of positions carry a plain ±1).
4. P1 therefore says nothing about the proposer: both of its sides judged with the damaged head.
5. S1 and S2 carry the same confound. Their value heads came out of the same trainer, so their low scores do not separate "the policy did not learn" from "the search was fed a bad value".

### Verdict
**No pod.** Neither trained net reaches the bar, and the result that matters most was not on the list of hopes: the pod's trainer, run as it is on these files, destroys the one component that makes the bot strong. A pod run through that trainer would do the same.

The registered next step was one DAgger round. It is postponed, and that is a change to the rule made here, for this reason: the round would go through the same trainer and inherit the damage in 3, so it could not be read. Two questions come first, both on CPU: whether the pod's search can turn a good judge into wins at all, and whether the trained policy helps the bot when the judge is left untouched.

### Follow-up, registered Nov 24 before running: can the pod's search use the judge
The bot and the pod's player differ in three things at once: the value head, the priors, and how they search. S3 and S4 hold the first two at their best known values and vary only the third. The net is J1 untouched, so the value is the judge that wins 91% inside the bot; `--prior-heuristic-weight 1.0` replaces J1's untrained policy with Greedy's own scores as priors at the root and in the tree. No code changes. 200 games each on the registered maps, Imperius mirror, `--adversarial`, against plain Greedy. For reference, the bot with this judge and 8 candidates wins 173 of 200.

| | Side 1 | Prediction | Falsifier |
|---|---|---|---|
| S3 | Gumbel search, 32 simulations, k = 8 (the pod's setting) | under 100; my point forecast is 50 | 115 or more |
| S4 | the same with 128 simulations | under 100, and more than S3 | 115 or more |

- **Either reaches 115:** the search can use a good judge. The pod's player is then limited by its heads, not by the search, and a pod run becomes worth designing once the trainer is kept away from the judge (frozen value path, or a separate network).
- **Both stay under 100:** with the best value and priors available the flat search still loses to Greedy, so no training run fixes the pod's player. What is worth scaling is the bot's design: candidates, a Greedy round, the judge.
- **100 to 114:** unsettled; S4 is replayed on seed 919191 × 75 pairs.

A two-pair rehearsal on throwaway maps (seed 111) checked the settings. By a scripting slip S3a was also started 47 seconds before this entry was committed; that process was killed before it wrote a result, nothing from it was read, and the match was restarted from zero after the commit.

### Follow-up results
| | Match | Wins | First 50 / next 150 | Eliminations for / against | At the cap | Time per move | Verdict |
|---|---|---|---|---|---|---|---|
| S3 | J1 under Gumbel search, 32 simulations, Greedy's priors | 11 (5.5% [3.1, 9.6]) | 1 / 10 | 5 / 73 | 6–116 | 0.38 s | HELD: under 100 (my point forecast of 50 was far too high) |
| S4 | the same, 128 simulations | 18 (9.0% [5.8, 13.8]) | 1 / 17 | 10 / 65 | 8–117 | 1.84 s | HELD: under 100, and more than S3 |

For scale, on the same maps and against the same Greedy: the bot with this judge and 8 candidates wins 173 at 0.18 s a move.

**Reading.**
1. The same judge that wins 86% inside the bot wins 5.5% inside the pod's search, with Greedy's own scores as priors. The value head and the priors were the best this project has; what is left is the search.
2. Four times the search buys seven more wins (18 against 11; p = 0.25, not a measurable difference) at five times the time. More simulations are not the missing piece at any budget a training run could afford.
3. The difference between the two players is where the judge is asked. The bot asks it once per candidate, after Greedy has finished the turn and the opponent has replied. The search asks it in the middle of a turn, about boards that will change many more times before the opponent moves: `notes.md` puts the tree at 2 to 3 plies deep against about 8 plies a turn, and the bot's turns in these matches average 12 moves. This is that turn-depth problem, measured from the other side.
4. With this, S1 and S2 have their explanation: a net trained on the bot's games could not have reached the bar inside this search, whatever its heads had learned.

### Verdict after the follow-up
**Do not rent a pod for the present loop.** Both of its halves fail on evidence from this week: its player cannot use a good judge (S3, S4), and its trainer destroys one (P2). No amount of self-play through that loop fixes either.

What works, and is the thing to build a training loop around, is the bot's shape: propose candidates, let a fast policy finish the turn, judge the board after the opponent's reply. In that shape a trained network has two jobs, and each has a test that fits on a CPU: judging (done; J1) and proposing (the policy head, not yet tested with the judge left intact, because `greedy-judge` reads both from one checkpoint).

### Second follow-up, registered Nov 25 before running: the trained policy as proposer, the judge left alone
P1 could not answer its question because both of its sides judged with the head `train.py` had damaged. `GREEDY_JUDGE_PROPOSER_MODEL=<checkpoint>` (new) reads the proposer from a second network, so here the judge is J1 on both sides and only the ranking of the candidates differs. 8 candidates, margin 0.05, the registered 200 games, Imperius mirror; side 2 ranks by Greedy's score. Side 1 pays one more evaluation per decision.

| | Side 1's candidates are ranked by | Prediction | Falsifier |
|---|---|---|---|
| P3f | the policy of F after training (`models\f`) | 86 to 114; my point forecast is 106 | 115 or more, then 87 or more of 150 on seed 919191 × 75 pairs; or 85 or fewer |
| P3j | the policy of J after training (`models\j`) | the same | the same |

My prior is 35% for each arm. For the policy: Greedy's ranking is worse than chance at finding the moves the judge plays, so the bar is low. Against it: these heads were trained to predict the move played, which nine times in ten is Greedy's own and is candidate 0 already; what they know about the other candidates is what leaks from that. Two arms are two chances, so a pass counts only with its replay.

- **A pass with its replay:** the bot with J1 as judge and a trained proposer is the first place a trained policy earns its keep here. Next is how few policy-ranked candidates match 16 Greedy-ranked ones.
- **86 to 114:** a policy trained on the move played does not propose better than Greedy. The label then has to be about the alternatives (which of them beats Greedy's move), not about the move played.
- **85 or fewer:** the same, and Greedy's ranking is the better of the two.

Rehearsed with two pairs on throwaway maps (seed 111); a wrong checkpoint path aborts the match.

### Second follow-up results
| | Side 1's candidates ranked by | Wins | First 50 / next 150 | Eliminations for / against | At the cap | Maps won from both seats / lost from both | Verdict |
|---|---|---|---|---|---|---|---|
| P3f | F's policy | 111 (55.5% [48.6, 62.2]) | 27 / 84 | 86 / 67 | 25–22 | 22 / 11 | HELD: under 115 |
| P3j | J's policy | 110 (55.0% [48.1, 61.7]) | 30 / 80 | 93 / 69 | 17–21 | 22 / 12 | HELD: under 115 |

The two sides override Greedy equally often (8.4% and 8.8% of decisions for the policy-ranked side, 8.4% and 8.0% for the other) and weigh the same 7.3 candidates. The extra evaluation costs the policy-ranked side about 15% more time a move.

**Reading.**
1. Neither arm reaches the bar, so no replay is triggered and nothing is adopted. My forecast of 106 was close.
2. Both arms lean the same way by the same amount, and so did P1 (106) with a damaged judge. Three matches on the same 100 maps are not three independent readings, so this is a lean of about five points, not a finding. It is the same position W32 was left in.
3. A policy that has only been taught the move played is at best slightly better at proposing than Greedy's score, which is itself worse than chance at it. Imitating the move played is the wrong label for this job, as the rule said: nine labels in ten point at the candidate the bot already has.
4. What this follow-up leaves behind is the instrument. Any checkpoint can now be tried as the proposer without touching the judge, so a proposer can be trained with `train.py` as it is; its damage to the value head does not matter in a network whose value is never read.

### Where EXP_TEACH_003 leaves the project
- **Settled:** no pod for the present loop (S0 to S4, P2). The recommended bot is unchanged: J1, 16 candidates ranked by Greedy, horizon 1, margin 0.05.
- **Not settled:** whether a trained policy can earn its place in the bot. As a proposer by imitation it leans five points and does not pass. Two jobs for it have not been tried: a proposer trained on which alternative beats Greedy's move, and the policy that finishes the turn in the rollout in place of Greedy.
- **Cost of the next step, stated before it is taken:** either job needs new labelled games. In `self_play`'s dense format that is about 43 MB a game (2,000 games were 85 GB and 10 h 40 min on this PC); a sparse writer in `value_corpus` would cut the disk roughly fifteenfold (an estimate from the 3% of the input planes that are non-zero; it is not built).

### Third follow-up, registered Nov 25 before running: the trained policy alone
One check needs no new games. Whether a trained policy could finish the turn in the bot's rollout in place of Greedy depends first on how it plays by itself. `GREEDY_JUDGE_PLAY=policy` (new) plays the policy's first choice among the moves Greedy gives a finite score and ends the turn where Greedy does: no look-ahead, no judge. 200 games each on the registered maps, Imperius mirror, against plain Greedy.

| | The policy of | Prediction | Falsifier |
|---|---|---|---|
| R0 | the foundation, cloned from Greedy by DAgger | about 20 wins | a reference, not a test |
| R1f | F after training on the bot's games | about 10; under 86 | 86 or more |
| R1j | J after training | about 5; under 86 | 86 or more |

- **86 or more** (not measurably worse than Greedy): the rollout job is open. The next patch lets that policy finish the turn inside the bot, played against the bot as it is.
- **Under 86:** a policy weaker than Greedy would hand the judge worse boards than Greedy does. The rollout job is closed for these networks, and what remains is the proposer trained on the alternatives.

The forecasts are low because the settings rehearsal was not blind: F's policy lost all 8 of its games on throwaway maps (seed 111), by about 2,000 points to 7,000.

### Third follow-up results
| | The policy of | Wins | Eliminations for / against | At the cap | Mean final score, policy / Greedy | Verdict |
|---|---|---|---|---|---|---|
| R0 | the foundation | 3 (1.5% [0.5, 4.3]) | 0 / 70 | 3–127 | 3,693 / 11,204 | reference |
| R1f | F after training | 0 (0.0% [0.0, 1.9]) | 0 / 111 | 0–89 | 3,151 / 9,817 | HELD: under 86 |
| R1j | J after training | 1 (0.5% [0.1, 2.8]) | 0 / 107 | 1–92 | 3,184 / 9,687 | HELD: under 86 |

**Reading.**
1. Offered only the moves Greedy values, and stopped where Greedy stops, none of the three policies wins more than 3 games in 200 or eliminates Greedy once. The rollout job is closed for these networks.
2. R0 is the number to keep. The foundation is a clone of Greedy made by DAgger, and playing alone it ends with a third of Greedy's score. Taught by Greedy or by the bot, this policy head has not learned to pick the move. The limit is in the head or in how it is trained (four marginals, and bilinear terms fitted to products of those marginals), not in who the teacher is.
3. Training on the bot's games did not improve the first choice (0 and 1 against the foundation's 3, and eliminated more often). Under search the same net did better than the foundation (S1), so whatever improved there was not this.
4. P3 has its explanation as well: a policy that plays like this alone could only lean as a proposer.

### Verdict after the third follow-up
The policy head as it stands has no job in the bot: closed as the rollout player, a five-point lean as the proposer. More games in the same format would be more of the same label through the same head. The question that is left is what the policy should be, and the judge's own rollout values point at one answer: a head that scores a whole move, trained on the value the judge gave each candidate. That is a design decision, not the next run.

---

## EXP_VALUE_005: does the judge get stronger with more games
**Date**: Nov 25, 2026 · **Status**: REGISTERED · **Runs in**: `run8_ladder` (CPU, no pod)

### Why
A pod is worth renting when more games make a stronger player. EXP_TEACH_003 showed that cannot be the present loop, and it ended on a design question. That question was put, with every measured result, to a council of five independent advisors and five anonymous reviewers (the transcript is kept with the run records). All five reviewers named the same gap in every proposal, the lead's whole-move head included: each one scales a copy of the judge, and none scales the judge, which is the only place a game's outcome enters the player. A head trained on the judge's values can make the bot cheaper; it cannot know more than the judge. So "does it improve with more games" has to be asked of the judge first. It has been asked once, weakly: EXP_VALUE_003's loop round added 5,000 games to 24,000 and read 107 of 200.

### The ruler
The council's other point is about this log's own bar. A true 55% edge reaches 115 of 200 in 26% of matches, so 107, 110, 111 and 114 are unresolved, not nulls. For effects of that size this experiment plays 800 games (400 map pairs): **430 or more is better, 370 or fewer is worse.** With no real difference 430 is reached 1.8% of the time (115 of 200: 2.0%); a true 55% edge reaches it 77% of the time, a true 53% edge 35%.

### Design
Bot against bot; only the judge differs. 8 candidates, margin 0.05, horizon 1, Imperius mirror, repaired engine. Every judge is J0's recipe in `value_lab.py` (label `code`, 16 inputs, D4, batch 256, lr 1e-3, from scratch) on Greedy games written by the `value_corpus` build that wrote J0's.

| Rung | Side 1 | Side 2 | Maps |
|---|---|---|---|
| L1 | J0: 24,000 Greedy games, 6 epochs | Jq: the first 6,000 of those games, 24 epochs, which is the same number of training steps | seed 131313 × 400 pairs |
| L2 | J120: those 24,000 plus 96,000 fresh ones (seed 4,000,000), 6 epochs | J0 | seed 141414 × 400 pairs |

L2 runs only if L1 passes. Each side's override rate is reported with its wins, because a judge can lose by overriding Greedy too often (P2). Cost: L1 about an hour of training and two of play, no new games; L2 about 2.5 hours of generation (5 GB in the sparse format), 5.5 of training and 2 of play.

### Expected Results
| | Prediction | Falsifier |
|---|---|---|
| L1 | the full-data judge wins 430 or more; point forecast 445 | under 430 |
| L2 | under 430; point forecast 420 | 430 or more |

My priors: 60% that L1 passes, 30% that L2 does. Offline, a quarter of the games cost 1.3 points of accuracy in EXP_VALUE_001 (88.7% against 90.0%), which is a small edge to carry into play.

### Decision rule
- **L1 under 430:** an 800-game match cannot see a fourfold difference in the judge's data. More Greedy games buy nothing measurable, anything distilled from the judge inherits that, and there is no case for a pod. (370 or fewer would say less data is better and point at the recipe.)
- **L1 and L2 pass:** the judge improves with scale. That is the first job found for more compute, and the scaled run is registered next.
- **L1 passes, L2 does not:** 24,000 Greedy games are enough of that kind. The dose to try next is the bot's own games in quantity, read with this ruler.

The chain was rehearsed at toy size on throwaway data and maps (300-game judges, one map pair a part, seeds 111 to 412).

### Actual Results: rung 1
| | Match | Wins of 800 | By part of 200 | Eliminations for / against | At the cap | Maps won from both seats / lost from both | Overrides, side 1 / side 2 | Verdict |
|---|---|---|---|---|---|---|---|---|
| L1 | J0 (24,000 games) against Jq (6,000) | 570 (71.2% [68.0, 74.3]) | 144 / 148 / 140 / 138 | 413 / 141 | 157–89 | 204 / 34 | 5.8% / 7.3% of decisions | **HELD**, by far more than forecast (445) |

Jq's best epoch was 7 of 24: its held-out error fell to 0.299 and then rose, so the extra steps bought it nothing and the comparison is data against data. On the 6,000-game test corpus Jq's R² is 0.588 and J0's 0.615.

**Reading.**
1. Four times the games is worth 71% in play, the same size of step as the first doubling of the candidate list (69%) and the largest effect of training data this log has measured. The judge was nowhere near saturated at 6,000 games.
2. Offline it is almost invisible: 0.03 of R². No offline score in this project prices data; only play does.
3. The weaker judge overrides Greedy more often (7.3% against 5.8%), the pattern of P2 in miniature: a judge's noise shows up as extra overrides.
4. EXP_VALUE_003's loop round (5,000 games added to 24,000, read 107 of 200) was a 20% dose read with a short ruler. It is not evidence that the loop is dead.

Rung 2 started on this result, as registered.

### Actual Results: rung 2
96,000 fresh Greedy games took 2 h 07 min to generate (4.9 GB). J120 trained on 119,559 games (1.72 million positions) in 4 h 53 min; its held-out error was still falling at the sixth and last epoch. Test R²: Jq 0.588, J0 0.615, J120 0.635.

| | Match | Wins of 800 | By part of 200 | Eliminations for / against | At the cap | Maps won from both seats / lost from both | Overrides, side 1 / side 2 | Verdict |
|---|---|---|---|---|---|---|---|---|
| L2 | J120 (120,000 games) against J0 (24,000) | 429 (53.6% [50.2, 57.1]) | 111 / 107 / 109 / 102 | 292 / 291 | 137–80 | 107 / 78 | 6.1% / 7.4% of decisions | HELD: under 430, by one game |

**Reading.**
1. The rule is a line and 429 is under it: rung 2 does not pass. Five times the Greedy games bought 3.6 points where the four-fold step before it bought 21.
2. It is a lean, and probably a real one: every part is above 100 and the pairs split 107 to 78 (p = 0.04). But a real edge of this size is not a case for scale. At this rate each further fivefold of Greedy games would cost a day of training for a few points.
3. All of the lean is in the long games (137–80 at the cap; eliminations are level at 292 to 291). More Greedy games teach the judge who is ahead in a slow game, not how to win a fight.
4. One confound left open: J120 had not finished learning at its last epoch, so the same data with a longer schedule may be worth a little more. Not tested.

### Verdict after the ladder
**More games make a stronger judge, up to a point, and with Greedy's games that point is near 24,000.** From 6,000 to 24,000 the judge gains 21 points; from 24,000 to 120,000 it gains under 4. There is no pod-sized job in generating more Greedy games.

By the registered rule the dose to test next is the bot's own games. Greedy's games show the judge only the positions Greedy reaches; the bot's games are the positions the bot is actually asked about. EXP_VALUE_003 added 5,000 of them and read 107 of 200 on the short ruler, which is unresolved.

### Rung 3, registered Nov 30 before running: the bot's own games, on the long ruler
The first reading of that dose needs no new games. J1 of EXP_VALUE_003 is J0's recipe on the same 24,000 Greedy games plus 5,000 games the bot played against itself (sampled more densely, so they nearly double the positions: 637,000 against 344,000). J1 against J0 was played once, at 4 candidates over 200 games. Here it is played as the ladder is: 8 candidates, margin 0.05, 800 games (seed 151515 × 400 pairs), 430 to pass.

| | Side 1 | Side 2 | Prediction | Falsifier |
|---|---|---|---|---|
| L3 | J1: 24,000 Greedy games + 5,000 bot games | J0: the 24,000 Greedy games | about 428; my prior that it reaches 430 is 45% | 430 or more |

- **430 or more:** 5,000 of the bot's own games do what 96,000 more of Greedy's did not. The loop's own data is the valuable kind, and the next step is a second, larger round of it (the bot with J1 playing itself, sparse format), read the same way. That round is the first candidate for more compute.
- **Under 430:** neither kind of game moves this judge measurably past J0 at these doses. What is left is the judge itself: its size and its training schedule (J120 was still improving when its schedule ended).

### Actual Results: rung 3
| | Match | Wins of 800 | By part of 200 | Eliminations for / against | At the cap | Maps won from both seats / lost from both | Overrides, side 1 / side 2 | Verdict |
|---|---|---|---|---|---|---|---|---|
| L3 | J1 (24,000 Greedy + 5,000 bot games) against J0 | 421 (52.6% [49.2, 56.1]) | 113 / 107 / 100 / 101 | 296 / 283 | 125–96 | 107 / 86 | 7.1% / 7.5% of decisions | HELD: under 430 |

**Reading.** The long ruler gives the same answer the short one did (107 of 200): a lean of two or three points that an 800-game match cannot tell from none. Five thousand of the bot's own games are not worth more than Greedy's.

### The ladder as a whole
| Step | What was added to the judge's data | Wins of 800 against the judge before it |
|---|---|---|
| 6,000 → 24,000 Greedy games | 18,000 Greedy games | 570 (71.2%) |
| 24,000 → 120,000 Greedy games | 96,000 Greedy games | 429 (53.6%) |
| 24,000 Greedy → + 5,000 bot games | 5,000 bot games | 421 (52.6%) |

**The judge was hungry for data up to about 24,000 games and is close to full after that, with either kind of game.** No step past J0 reaches the bar, though both lean the same way. For this network and this recipe, more games are not what stands between the bot and a stronger bot, and nothing here is a job for a pod.

By the rule, what is left is the judge itself: how long it trains and how large it is.

### Rung 4, registered Nov 30 before running: the same games, twice the training
J120's held-out error was still falling when its six epochs ended, so "the judge is full" could also mean "its schedule was too short". J120b is J120 trained for six more epochs on the same 120,000 games: a second pass of the same schedule, starting from J120's weights. It plays J120, not J0, because the question is whether more training on the same data makes a stronger judge, and J120 has already had its reading against J0. 8 candidates, margin 0.05, 800 games (seed 161616 × 400 pairs), 430 to pass. Cost: about five hours of training and two of play; no new games.

| | Side 1 | Side 2 | Prediction | Falsifier |
|---|---|---|---|---|
| L4 | J120b: 12 epochs on the 120,000 games | J120: 6 epochs on them | under 430; point forecast 410 | 430 or more |

My prior that it passes is 20%.

- **430 or more:** training length is a lever, and what limits the judge is computation spent on training. That is work a GPU does; the next entry would register a longer and larger training run as the first candidate for a pod.
- **Under 430:** for this network, games and training are both spent. What is left is the network's size, which the engine and the trainer fix together (64 filters, 6 blocks), so it is a code change before it is an experiment.

### Actual Results: rung 4
J120b's second six epochs took 4 h 47 min. Its error on held-out games fell a little further (0.2776 to 0.2755) and its test R² rose from 0.635 to 0.640.

| | Match | Wins of 800 | By part of 200 | Eliminations for / against | At the cap | Maps won from both seats / lost from both | Overrides, side 1 / side 2 | Verdict |
|---|---|---|---|---|---|---|---|---|
| L4 | J120b (12 epochs) against J120 (6 epochs) | 382 (47.8% [44.3, 51.2]) | 82 / 95 / 110 / 95 | 256 / 294 | 126–124 | 82 / 100 | 6.8% / 6.3% of decisions | HELD: under 430 |

**Reading.** Twice the training on the same games does not make a stronger judge; if anything it leans the other way, inside the band. And once more the offline numbers point the wrong direction: better fit, no better play. The loose end of rung 2 is closed. For a network of this size, on games of this kind, data and training are both spent.

### Rung 5, registered Dec 1 before running: variety in the games
"Games of this kind" is the one remaining explanation that needs no code. Every training game is Greedy against Greedy with 3% of the moves drawn from Greedy's softmax (`--explore-eps 0.03`), and the bot's own games differ from Greedy's at 7% of decisions. The judge may be full of that one kind of game and still short of others. This rung adds 24,000 games generated at 20% (`--explore-eps 0.2`, seed 5,000,000) to J0's 24,000 and trains J0's recipe on the 48,000. They are different games: in the rehearsal's sample 57% of them ended in an elimination, against 42% of J0's.

The yardstick is rung 2, where 96,000 more games of the old kind bought 429. 8 candidates, margin 0.05, 800 games (seed 171717 × 400 pairs), 430 to pass. Cost: about half an hour of generation (1.3 GB), two hours of training and two of play.

| | Side 1 | Side 2 | Prediction | Falsifier |
|---|---|---|---|---|
| L5 | J48v: 24,000 standard + 24,000 varied games, 6 epochs | J0 | about 425; my prior that it reaches 430 is 40% | 430 or more |

- **430 or more:** a quarter as many games of a different kind do what 96,000 of the same kind did not. The judge is short of variety, not of games, and the ladder is repeated with varied games to see whether that kind keeps paying with volume.
- **Under 430:** variety at this rate does not move it either. The suspects left are the network's size and how little say the judge has in the bot, and both need code.

I named this the leading suspect before the run, so a miss counts against that reading.

### Actual Results: rung 5
The 24,000 varied games took 29 minutes to generate. J48v trained on 47,815 games (670,024 positions) in 1 h 55 min; its test R² is 0.625 against J0's 0.615.

| | Match | Wins of 800 | By part of 200 | Eliminations for / against | At the cap | Maps won from both seats / lost from both | Overrides, side 1 / side 2 | Verdict |
|---|---|---|---|---|---|---|---|---|
| L5 | J48v (24,000 standard + 24,000 varied) against J0 | 409 (51.1% [47.7, 54.6]) | 100 / 104 / 104 / 101 | 287 / 283 | 122–108 | 106 / 97 | 7.7% / 7.4% of decisions | HELD: under 430 |

**Reading.** Variety of this kind does nothing an 800-game match can see: 24,000 varied games add less than 96,000 standard ones did. The explanation I leaned on, that the games are too alike, is not supported in the form tested (moves drawn from Greedy's own softmax). It is not refuted for other kinds of variety, such as other opponents, but the cheap form is spent.

### Verdict of EXP_VALUE_005
| Rung | Change to the judge | Wins of 800 against the judge before it |
|---|---|---|
| L1 | 6,000 → 24,000 Greedy games | 570 (71.2%) |
| L2 | 24,000 → 120,000 Greedy games | 429 (53.6%) |
| L3 | + 5,000 of the bot's own games | 421 (52.6%) |
| L4 | the 120,000-game judge trained twice as long | 382 (47.8%) |
| L5 | + 24,000 varied Greedy games | 409 (51.1%) |

**The judge learns steeply up to about 24,000 games and then stops.** Every lever on it that needs no code has been pulled past that point: more games of the same kind, the bot's own games, varied games, longer training. None reaches the bar. Three of the four lean the same way by one to four points, which is consistent with a real but small residual gain and is not a reason to scale anything. **No job for a pod was found.**

Two things this experiment leaves standing:
- The ruler works. An 800-game match saw a 21-point effect at once and kept four small ones apart from it.
- Offline scores do not rank judges. R² rose at every rung (0.588, 0.615, 0.635, 0.640) while play went 71%, 54%, 48%.

What is left needs code: the network's size, which is two constants in `network.rs` (`FILTERS`, `RES_BLOCKS`) and two lines in `train.py`; and the bot's own structure, meaning who proposes the candidates and who finishes the turn.

## EXP_PROP_001: what is Greedy's ranking of the candidates worth
**Date**: Dec 1, 2026 · **Status**: REGISTERED · **Runs in**: `run9_candidates` (CPU, no pod)

### Why
EXP_VALUE_005 left two things: the network's size and the bot's structure. The fork was put to a second council (Dec 1; five advisors, five anonymous reviewers, a chairman; the transcript is kept with the run records). Its verdict: the judge has learned what Greedy's games can teach, the limit is the closed Greedy world and the bot built around it, and network size is tested last and on the 120,000 games, where a tie would mean something. Its first step is this experiment, which the first council already asked for on Nov 25 and which was not run then.

The reason to expect anything: Greedy's ranking is worse than chance at placing the alternative the judge ends up preferring (EXP_VALUE_004's diagnostic), and widening still pays (4 → 8 → 16 candidates), so good picks sit deep in Greedy's order. If the ranking carries no information the judge can use, seven alternatives drawn at random should play as well as Greedy's top seven. If it does, they should play worse.

### Design
Bot against bot, the same judge on both sides: J0, the 24,000-game judge every rung of EXP_VALUE_005 was measured against. 8 candidates, margin 0.05, horizon 1, Imperius mirror.

| | Side 1 | Side 2 | Maps |
|---|---|---|---|
| P1 | Greedy's move plus 7 drawn at random from every other move Greedy gives a finite score (`GREEDY_JUDGE_PROPOSER_1=random`) | Greedy's move plus its 7 next-ranked | seed 181818 × 400 pairs |

The draw is seeded by the position, so the match replays. It is uniform over everything Greedy scores, which includes moves Greedy rates below ending its turn and would never play; the judge alone has to turn those down. That makes this the harsh form of the control. There is contrast to measure: the bot weighs 7.4 candidates a decision at K=8, 13.2 to 13.7 at K=16 and 24.2 at K=32 (rung 2, M02, W32), so most decisions hold well over sixteen valued moves and a random seven is mostly not Greedy's seven.

Code: `Proposer::Random` in `greedy_judge.rs` (b5892982). Nineteen unit tests pass and six planted faults were each caught (the draw keeping Greedy's order, one seed for every position, the knob reading `random` as Greedy, two biased shuffles, an unknown name falling back to Greedy). With the option off the build replays 12 games of rung 5 to the same result, scores, move count and turn count. A proposer name the knob does not know now stops the run. The run script accepts a part only if side 1's agents report `Random` and side 2's `Greedy`; that check was tested on a planted wrong setting.

Cost: about two hours of play, no new games, no training, nothing new on disk beyond the match records. On 28 throwaway games (seed 990101) the random side ran no slower than Greedy's ranking.

### Expected Results
| | Prediction | Falsifier |
|---|---|---|
| P1 | random candidates win about 435 of 800; my priors: 50% that it reaches 430, 5% that it falls to 370 or under | none registered as a pass or fail; the three bands below are the reading |

I made this forecast without looking at who won the rehearsal games. I had seen their override rates: the random side overrode Greedy at 8.1% of decisions, Greedy's ranking at 5.2% and 7.2% in the same two rehearsals.

### Decision rule
- **430 or more:** Greedy's ranking is worse than a random draw. The bot gets stronger by switching, and which moves are offered is where it is capped: the next step is the same comparison at 16 candidates and then a proposer that beats random.
- **371 to 429:** at this width the ranking is worth no more than a random draw and no less. Nothing to switch. The proposer stays a suspect only if something better than both can be built, which EXP_TEACH_003's learned ranking (111 and 110 of 200, on shared maps) hints at and does not show.
- **370 or fewer:** Greedy's ranking earns its place, and the diagnostic was about where the judge's picks sit, not about which picks win games.

Whatever the band, each side's override rate and the split between eliminations and games at the cap are reported with the total.

### What follows, in the council's order
Recorded here so the order is fixed before any of it runs; each is registered separately before its games.
1. A log of how often two judges (24,000 and 120,000 games) pick different moves in the same positions. If they nearly always agree, the ladder measured the bot and not the judge.
2. The share of the outcome that is not knowable from a position: branch recorded positions with the 3% randomness the training games had. Only a high reading (0.25 or more against the judge's 0.278) settles anything, because the judge sees a fogged board.
3. A judge trained on 24,000 of the bot's own games against J0. This is the real test of "Greedy is too weak a teacher"; rung 3 was 5,000 games from a bot that plays Greedy's move 93% of the time. About 2.3 days of generation on the laptop at 8 candidates.
4. A half-width judge on the 120,000 games, which needs the engine to read the network's width from the checkpoint.
