# Recursive action prediction on 11×11 Drylands

December 30, 2026 · Polyfish world pilot · source snapshot `61f52cff`

**Recursive training rescued a large share of the unit predictions.** The one-action model recovered 191 of 202 exact unit layouts at depth one and just 6 at depth three. Starting each third action from the real preceding board recovered 194. The same transition architecture trained on its own predictions with board supervision recovered 152 at depth three and 129 at five.

The archived worktree preserved the original code and diary. I could not locate the old weights or move forks. I rebuilt the routed model from fresh games, including its star readout and learned settlement and combat transitions. The numbers below describe this rebuild. The previous checkpoint's recursive performance remains unknown.

## What happens as the rollout gets longer?

Every column uses the same 202 sequences from 62 of 96 fresh confirmation maps. A correct unit layout requires matching unit type and owner at **every observed tile**, including empty tiles. A sequence can recover after a mistake. The last row counts sequences with no wrong unit layouts at any intermediate step. HP is scored separately.

| Exact unit layouts | 1 | 2 | 3 | 5 | 8 | 10 actions |
|---|---:|---:|---:|---:|---:|---:|
| One-action fit | 94.6% | 36.6% | 3.0% | 0.5% | 0.0% | 0.0% |
| Same model given real state before last action | 94.6% | 94.1% | 96.0% | 94.1% | 93.1% | 91.1% |
| Latent only, 400 updates | 86.1% | 66.3% | 61.9% | 48.5% | 35.6% | 24.8% |
| Latent and board, 400 | 96.5% | 83.7% | 74.8% | 57.4% | 32.2% | 19.8% |
| Latent only, 800 | 88.6% | 69.3% | 62.9% | 57.9% | 49.5% | 36.6% |
| Latent and board, 800 | 93.1% | 81.7% | 75.2% | 63.9% | 48.5% | 36.1% |
| Latent and board, 800, every step correct | 93.1% | 81.2% | 72.8% | 58.4% | 41.1% | 26.7% |

The strongest evidence for board supervision is near the start. At 800 matched updates its paired gain over latent-only training was 12.4 percentage points at action two (95% interval +6.0 to +19.0) and 12.4 at action three (+4.6 to +20.9). At five it was +5.9 (−1.6 to +14.1), at ten −0.5 (−8.6 to +7.9). These are exploratory intervals from 5,000 paired map bootstrap samples. They account for multiple sequences per map. They do not measure variation across training initializations. The extra latent-only cycle was added after the initial confirmation read to match the combined model's training budget.

At action ten, 67 of 202 latent-only sequences stayed exact throughout versus 54 for the combined model. A lower latent error did not consistently preserve more facts. At action three the latent-only model had lower spatial RMSE (0.306 vs 0.355) while missing more unit layouts. At ten, both models recognized many of the actual edits, with around one wrong unit tile per board on average. The combined model recovered 93.6% of the tiles whose unit type or owner changed from the root, while the one-action model averaged 97.1 wrong tiles.

## Beyond unit positions

The following measures use the same confirmation sequences and 800 updates. The spatial layout includes all categorical terrain, structure, unit type, unit owner, city owner, resource and road fields on known tiles. Economy, status flags, HP and technology are outside that metric. HP error is the absolute error as a percentage of maximum HP across actual occupied sites. A wrong type can still have low HP error.

| Depth | Arm | Spatial layout exact | City ownership exact | HP error | Star MAE | Income MAE | Legality F1 | Spatial RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | Combined | 57.4% | 99.5% | 7.7 | 0.48 | 0.37 | 0.988 | 0.355 |
| 5 | Combined | 51.0% | 100% | 10.2 | 0.58 | 0.40 | 0.970 | 0.438 |
| 10 | Combined | 24.8% | 100% | 12.1 | 0.86 | 0.54 | 0.903 | 0.581 |
| 10 | Latent only | 21.3% | 93.6% | 13.4 | 1.01 | 0.47 | 0.934 | 0.472 |
| 10 | One-action fit | 0.0% | 87.1% | 64.2 | 8.12 | 4.52 | 0.116 | 7.376 |

At ten actions the combined model had exact terrain on 86.6% of boards, exact structures on 87.6% and all unit owners correct on 60.9%. Only 25 city ownership tiles changed across these 202 sequences. The full technology set matched on just 11.4%. Even decoding the exact endpoint latent gave only 74.8% exact spatial layouts, so some field errors arise during representation or readout. Exact endpoint reconstruction recovered 99.5% of unit layouts.

The legality diagnostic freezes a separately trained classifier on exact training embeddings. At each depth it answers queries over the union of root and endpoint legal action codes, excluding turn end and resignation. These sets are supplied for scoring only. A high F1 does not show that the actor can generate a legal sequence or value it correctly. All actions were supplied from real games. The experiment measures simulator fidelity, with no search, policy updates or arena win-rate claim.

## Data and validation

The release Rust collector generated and replay-verified 324 fogged Strategist mirror games with a 30-turn cap and both seats. Map seeds were disjoint from the project's reserved evaluation seeds. The original 228 games were split into 120 training, 36 validation and 72 test maps. The 96 confirmation games use a separate seed range. The 120 training maps supplied 25,882 retained actions across 8,560 segments, including 282 segments long enough to reach ten.

We broke each turn before a visibility change, newly disclosed resource or enemy, ruin capture, reward choice or turn handoff. The next segment starts from a real observation. Each retained sequence uses supplied legal actions and a single root observation. A successor needs a recorded legal list, so an action ending the game without a subsequent decision is omitted. Longer sequences select busy turns with relatively few reveals. No claim is made about hidden outcomes or play past a handoff.

The original fixed test panel contained 160 sequences across 52 maps. At five actions the baseline, latent-only and combined 800-update results were 0%, 45.6% and 57.5%. At ten they were 0%, 29.4% and 26.9%. On the fresh games, the broader five-action panel comprised 1,193 eligible sequences. Their respective rates were 0.8%, 59.8% and 62.0%. The CSV distinguishes these changing cohorts from the fixed ten-action panel.

## Fits and stopping decision

The one-step rebuild used the archived units256 encoder, categorical readouts and source/destination routing. It trained on factual actions rather than the old alternative forks. Reconstruction used 2,400 updates with final training loss 0.136, validation loss 0.218 and 97.7% exact unit layouts on 512 sampled validation observations. The discrete star reader selected update 600 by validation star error. The one-action routed fit selected 600 of 1,500 steps by validation loss (training 0.806, validation 1.925). Separate settlement and combat transitions selected updates 800 and 1,500. The combat module classified 94.7% of validation attack outcomes correctly. The later historical HP-only refinement and partial encoder unfreeze were not recreated.

Recurrent training froze the encoder, readouts, settlement and combat modules. Both arms trained the action embeddings, fast transition and source/destination routes with backpropagation through predicted states. Both used the same batch schedule and optimizer settings. Targets were cached in float32 from the frozen encoder. The loss covers changed and stable spatial features, global features and incremental differences. The combined arm adds 0.11335 times the frozen decoded field loss, scaled to equalize the two initial validation terms. It includes changed and preserved fields, status flags, health, economics, technology and a star readout. The decoder receives gradients through its inputs. Unit and city token updates are applied at evaluation. Settlement logits persist, and visible attacks use the preceding forecast's unit records and decoded context. Non-attack steps decode units again from the spatial state. Combat corrections do not overwrite the recurrent spatial tensor. This is a potential route for lost information.

| Fit | Final interval training loss | Validation loss | Validation board loss | Mean validation unit accuracy over six depths |
|---|---:|---:|---:|---:|
| Latent 400 | 0.405 | 0.346 | 6.396 | 52.0% |
| Latent 800 | 0.275 | 0.248 | 6.630 | 58.1% |
| Combined 400 | 0.653 | 0.754 | 2.654 | 63.7% |
| Combined 800 | 0.477 | 0.620 | 2.581 | 67.2% |
| Combined 1,000, rejected | 0.436 | 0.593 | 2.549 | 66.7% |

Training losses are minibatch means since the preceding check. The two objectives have different scales. The first cycle used 400 AdamW updates at 0.00015 and batch 32. The second started from the selected 400-step weights with fresh AdamW at 0.00010. On 90 ten-action validation sequences, the combined model reached its highest average accuracy at 800. The next two checks at 900 and 1,000 lowered loss while accuracy fell to 65.6% and 66.7%. Stopped there, retained 800, and matched the control's budget. No production checkpoint changed.

## Reproduction

The local directory is `polyfish-rs/diagnostics/recursive_physics/`. It holds the replays, split manifests, logs, checkpoints, per-sequence scores, paired intervals, and `metrics.csv`. The portable archive includes the two fixed test panels and model components. In an extracted copy using Python 3.13, NumPy and PyTorch 2.12.1, run `python recursive_audit.py --portable` to recompute the unit curves on CPU and verify the saved per-sequence results. The portable panel contains the first ten actions and eleven observations for each retained long sequence. Other gameplay inputs remain in the local worktree.

For a new training run, use a fresh output directory in a separate copy of the experiment source. From `polyfish-rs` with that environment active, run the following stages. The pilot pins tch for Torch 2.12.0. This run used the patch-level version override with 2.12.1. The Rust replay collector uses deterministic Strategist for both seats. Training used local MPS, and independent CPU evaluation reloaded the saved weights.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python recursive_data.py
python recursive_pretrain.py
python recursive_model.py
python recursive_legal.py
python recursive_eval.py baseline
python recursive_fit.py
python recursive_eval.py latent combined
python recursive_continue.py
python recursive_continue.py --control
python recursive_eval.py combined2 latent2
python -c 'from recursive_data import OUT, collect, load; p=OUT/"confirmation"; collect(p,{"test":96},97871000); load("test",p)'
python recursive_eval.py --confirm baseline latent combined latent2 combined2
python recursive_audit.py
python recursive_report.py
```

The Python suite ran 212 tests with one skip for a missing production checkpoint. The CLI contract passed. The audit checks identical sequence IDs across methods and depths, agreement at the first step between recursive and reset modes, and agreement between the training unroll and evaluation tensors. All reported unit counts were checked again in a separate pass.

## Follow-up on keeping predicted unit records

The 800-update combined model missed 453 of the 1,193 five-action confirmation layouts. In 210 of those misses, every wrong tile had been correct immediately after a visible attack and had received no subsequent action at that tile. A later action decoded the board again and lost that prediction. Keeping only those combat records until touched again raised exact unit accuracy from 62.0% to 77.6%. This test uses the predicted combat outcome, including any mistakes.

We compared four updates to the frozen model. The first retains combat records as described above. The second keeps the previous predicted unit type, owner and HP everywhere outside the current source and destination. The third additionally transports a friendly unit on a Step to a predicted empty destination. The fourth fits an update table from training games. These are separate comparisons against the same baseline. All use one observation at the root and supplied actions thereafter. The final spatial and global latent tensors matched the baseline exactly for every comparison.

| Five-action sequences | Frozen | Keep combat | Keep untouched | Also move | Fitted table | Fitted, all five correct |
|---|---:|---:|---:|---:|---:|---:|
| Validation, 425 | 60.7% | 75.3% | 76.9% | 85.4% | 87.5% | 86.8% |
| Test, 913 | 57.8% | 74.9% | 76.2% | 84.0% | 86.6% | 85.7% |
| Confirmation, 1,193 | 62.0% | 77.6% | 79.2% | 84.5% | 87.0% | 86.3% |
| Additional games, 1,224 | 57.3% | 73.0% | 75.5% | 83.8% | 87.4% | 86.0% |

For each action type and tile role (source, destination, both or neither), the model estimates how often a visible record stays the same, clears, copies the previous source, or needs the neural prediction. The training label is the first operation in that list that matches type, owner and HP, with neural prediction as the fallback. The model uses add-one smoothing and falls back to the neural prediction below 98% confidence. It learned to clear a Step source, copy its record to the destination and use the neural outcome for both attack endpoints. These choices were fitted in one counting pass over 25,882 actions on the 120 training maps. Negative log likelihood per visible tile was 0.00493 on training and 0.00467 on 7,088 validation actions. Unchanged tiles dominate this loss. Repeating the fit on identical data gives identical parameters.

The additional 96 replay-verified games began at seed 97881000, disjoint from all earlier splits. They were generated after the manual update design. Their manual results were visible before the table fit, so the comparisons are exploratory. At five actions 90 maps contributed sequences. The fitted table fixed 387 and broke 18, giving 1,070/1,224 correct. The paired map bootstrap gain was 30.1 percentage points (95% interval +27.1 to +33.2). All five steps stayed correct in 1,053 sequences, up from 637. HP MAE fell from 10.25% to 1.07% of maximum HP. Exact spatial layout improved from 47.7% to 70.7%. On the 200 sequences eligible for ten actions, exact units at ten improved from 55 to 144. On the earlier confirmation set, the corresponding ten-action change was 73 to 151 out of 202.

This improves the decoded unit state used in later combat. The latent transition and legality probe receive no feedback from the table. These replay results do not establish search quality or playing strength. No arena games or production changes were made. The same reveal and handoff exclusions apply. Actions that can affect distant units need separate checks before broader use.

Run `python recursive_unit_memory.py` and then `python recursive_unit_rule_fit.py` from the local experiment directory in `polyfish-rs` with the original caches available. Outputs under `diagnostics/recursive_physics/unit_memory/` include `results.json`, the fitted counts and choices in `rule_fit.json`, and `rule_results.json`. The original portable archive predates this follow-up.
