# Continuing the recursive action predictor

31 December 2026 · Research worktree at source revision `61f52cff` · [Previous experiments](recursive_physics.md)

**Selected checkpoint `long1`.** The previous predictor is the 800-update `combined2` rebuild with its fitted unit update table. The new action model forecasts the next spatial records from its own previous records and the supplied move. It also feeds those predictions into a recurrent correction to the spatial and global latent tensors. Root observations are real. All later states are predictions.

The run logged **61.01 minutes of optimizer work** across 112,100 updates and 75.0 elapsed minutes from first to last training check. These totals include controls and rejected cycles. We synchronized the device around each training interval, excluded validation, preparation, data generation and checkpoint writing, and checked that intervals did not overlap. The counter excludes a discarded combat pilot with a survivor mask error. All checkpoints are research artifacts. The production actor and its training loop are unchanged.

## Fresh test after checkpoint selection

The engine generated 144 new Strategist mirror games with both seats, fog of war, a 30-turn cap and 11×11 Drylands maps beginning at seed 97961000. We locked the candidate in `selection.json` before generating these games. All replays passed parity checks. After each real starting observation, the model received only supplied moves. Future frames were used to identify eligible sequences and score predictions.

| Sequences | Model | N | Exact units | All steps exact | Direct units | Direct layout | Structured layout | Layout + tech + economy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Five actions | Prior | 1,734 | 89.2% | 88.5% | 53.3% | 42.9% | 73.4% | 4.9% |
| Five actions | Selected | 1,734 | 99.0% | 99.0% | 98.3% | 96.6% | 99.0% | 87.6% |
| Ten actions | Prior | 305 | 77.7% | 75.7% | 21.3% | 15.4% | 57.0% | 1.6% |
| Ten actions | Selected | 305 | 98.4% | 98.4% | 96.7% | 94.4% | 98.4% | 87.5% |
| Complete eligible turns | Prior | 1,261 | 80.9% | 79.9% | 48.6% | 39.7% | 65.1% | 5.9% |
| Complete eligible turns | Selected | 1,261 | 98.3% | 98.3% | 96.0% | 91.8% | 98.3% | 92.4% |
| Complete turns of 5+ actions | Prior | 462 | 71.4% | 69.0% | 23.6% | 18.2% | 53.5% | 1.5% |
| Complete turns of 5+ actions | Selected | 462 | 96.8% | 96.5% | 94.8% | 93.3% | 96.8% | 85.1% |

Exact units means matching every visible tile's type and owner, including empty sites. All steps exact requires exact units throughout. Layout includes terrain, structure, unit type, unit owner, city owner, resource and road. The last column also requires the entire technology set and the correct integer star balance and income. It excludes health and unit status. The direct readout decodes the predicted latent tensors before using separate field outputs. The new tensors depend on predictions from structured memory. The structured forecast uses the explicit predicted records.

At five actions, 1,716 of 1,734 sequences from 139 maps matched, a gain of 9.7 points (paired 95% map bootstrap interval 8.0 to 11.5). The direct decoder gained 45.0 points (42.5 to 47.5). The 5,000-resample intervals capture map variation, excluding model initialization and policy variation. Different depths have different eligible samples. The chart and fixed-depth tables in the bundle use the same 305 sequences at every depth.

| Sequences | Model | HP error (% of max) | Star MAE | Income MAE | Exact tech | Legal F1 | Spatial RMSE | Global RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Five actions | Prior | 1.02 | 0.817 | 0.445 | 12.9% | 0.9281 | 0.4282 | 0.0703 |
| Five actions | Selected | 0.22 | 0.005 | 0.127 | 100.0% | 0.9530 | 0.2463 | 0.0590 |
| Ten actions | Prior | 1.95 | 1.511 | 0.598 | 12.5% | 0.9164 | 0.5873 | 0.0855 |
| Ten actions | Selected | 0.46 | 0.013 | 0.125 | 100.0% | 0.9764 | 0.3296 | 0.0682 |
| Complete eligible turns | Prior | 1.63 | 1.168 | 0.606 | 20.7% | 0.9365 | 0.4138 | 0.0775 |
| Complete eligible turns | Selected | 0.73 | 0.003 | 0.082 | 100.0% | 0.9782 | 0.2432 | 0.0621 |
| Complete turns of 5+ actions | Prior | 2.33 | 1.954 | 0.644 | 13.0% | 0.9222 | 0.5530 | 0.0935 |
| Complete turns of 5+ actions | Selected | 0.71 | 0.004 | 0.149 | 100.0% | 0.9828 | 0.3108 | 0.0669 |

Of 5,691 nonempty turns with an EndTurn action, 1,261 qualified as uninterrupted full turns. For these we rolled from ply zero through every substantive action and scored the state just before handoff. Shorter prefixes elsewhere could start from a later observed state. We exclude new visibility, new resources or enemies, ruin outcomes, reward choices, terminal transitions and handoffs. Legal F1 comes from the same frozen probe using the union of root and endpoint legal action codes for scoring. The actions were supplied from self-play. No search policy selected the moves here, and we did not measure arena strength or hidden outcomes.

## Data and selection

We used the replay-verified world pilot self-play generator. All 32 training batches of 120 new games were disjoint from the original splits, both previous confirmation sets, the extra validation maps and the final test maps. These 3,840 games yielded 791,137 within-segment actions and 48,936 five-action prefixes. A training cycle samples a subset of those opportunities. The final candidate can inherit a subset of the data and updates from this campaign. The earlier 120 training games remain available for replay. Map and action counts are in `progress.json`.

Each cycle retains step zero when training fails to beat it. Validation uses the original 36 maps with 425 five-action and 90 ten-action sequences. The composite scores unit accuracy at five (50%), exact prefixes at five (20%), units at ten (10%), spatial layouts at five (10%) and ten (5%), and exact prefixes at ten (5%), subtracting 0.1 times HP MAE. One-step, five-step, prefix and HP regression checks also apply. We restored the best weights between measured cycles and stopped individual runs on stalls or excessive validation loss regressions.

The larger validation set uses 96 separate maps beginning at seed 97951000. After investigating the first runs we chose a ranking that weights five-action accuracy most heavily, with checks on direct decoding, the broader layout, economy, legality, ten actions and complete turns. The exact formula lives in `recursive_hour_select.py`. These scores informed selection and are exploratory.

| Model | Score | Units at 5 | Direct units | Direct layout | Layout + tech + economy | Every step of turn |
|---|---:|---:|---:|---:|---:|---:|
| long1 | 0.96484 | 98.7% | 98.4% | 95.2% | 88.0% | 98.8% |
| long0 | 0.96469 | 98.7% | 98.2% | 94.4% | 88.0% | 98.8% |
| calibrated | 0.96193 | 98.7% | 97.7% | 93.2% | 88.0% | 98.8% |
| readout0 | 0.95641 | 98.7% | 97.7% | 93.2% | 82.5% | 98.8% |
| combined2 | 0.60474 | 89.1% | 50.8% | 41.4% | 5.7% | 80.9% |

The top two candidates were effectively tied. `long1` decoded more units correctly at five actions. `long0` had a small advantage in direct decoding at ten. The selected `long1` checkpoint came from update 1,050 of its run and inherits `long0`, `calibrated`, `readout0`, `focused1`, `focused0`, the three residual cycles, `expand0`, `extra` and `combined2`. Its combat weights come from `battle1`. The table fit for the cost refinement used all eight batches from train24 through train31. The final combat fit and last decoder continuation both failed to improve validation and were excluded from the selected weights.

## Training diary

The first two runs used the original objective on the original data and on mixed self-play respectively. Expansion batches improved unit accuracy before lower loss stopped yielding better boards. Combat errors dominated. The new local model fits tile updates by action, option and source or destination. Its neural combat head predicts joint survival, advance and health. During development a missing defender-survival case after an attacker loss caused a double deletion. We discarded those preliminary scores, added a regression test covering all four outcomes and retrained from the same seed.

Residual training uses only predicted records within each segment and provides the network with the current predicted board and predicted changes. We switched the training cache from half precision to float32 after the initial residual cycles to reduce small differences from live inference. Joint training improved loss while degrading five-step units. We rolled back, weighted the three hardest visible tiles and added predicted balance and technology feedback. We then trained the field decoders with an extra reconstruction term on true roots, retaining the frozen encoder. The refined balance model estimates cost splits by learned technology flags and production changes using observed city level and predicted occupation. Longer training samples lengths 8 or 10 in 55% of batches. The final combat check uses all fresh training shards.

The table reports training and validation loss at the end of each run, validation loss at the retained step, and behavior at the retained step. A retained step of zero means the incoming weights won. Loss scales change across objectives. Control and expansion score the old memory forecast. Battle rows score the learned records. All other rows score the direct neural readout, which is why there is a step down when residual training begins. Full checkpoints and the per-check log are in `polyfish-rs/diagnostics/recursive_physics/hour/`.

| Run | Updates | Kept | Active s | Last train | Last val | Kept val | Units 5 | Clean 5 | Units 10 | Layout 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 1,600 | 1,600 | 48.3 | 0.3897 | 0.5438 | 0.5438 | 89.9% | 89.2% | 76.7% | 68.0% |
| extra | 1,600 | 1,600 | 49.4 | 0.4425 | 0.5481 | 0.5481 | 90.1% | 89.4% | 77.8% | 70.1% |
| expand0 | 4,200 | 2,400 | 127.7 | 0.3832 | 0.4928 | 0.5118 | 93.4% | 92.5% | 83.3% | 73.4% |
| expand1 | 1,800 | 0 | 56.1 | 0.4035 | 0.5020 | 0.5118 | 93.4% | 92.5% | 83.3% | 73.4% |
| battle0 | 9,000 | 5,000 | 15.4 | 0.0466 | 0.0539 | 0.0756 | 98.6% | 98.1% | 97.8% | 98.6% |
| battle1 | 13,000 | 9,000 | 21.2 | 0.0381 | 0.0587 | 0.0516 | 98.8% | 98.4% | 97.8% | 98.8% |
| battle2 | 4,000 | 0 | 6.2 | 0.0370 | 0.0456 | 0.0516 | 98.8% | 98.4% | 97.8% | 98.8% |
| residual0 | 4,000 | 4,000 | 127.5 | 0.3457 | 0.4833 | 0.4833 | 91.5% | 89.2% | 81.1% | 76.7% |
| residual1 | 4,000 | 3,200 | 125.4 | 0.3189 | 0.3855 | 0.3913 | 93.2% | 91.5% | 91.1% | 79.8% |
| residual2 | 4,000 | 4,000 | 117.9 | 0.3109 | 0.3781 | 0.3781 | 93.9% | 92.9% | 90.0% | 80.0% |
| joint0 | 3,600 | 0 | 143.9 | 0.3024 | 0.3278 | 0.3781 | 93.9% | 92.9% | 90.0% | 80.0% |
| focused0 | 7,200 | 6,300 | 301.7 | 0.2833 | 0.3158 | 0.3152 | 95.5% | 93.6% | 94.4% | 82.6% |
| focused1 | 7,200 | 7,200 | 306.6 | 0.2815 | 0.3178 | 0.3178 | 97.9% | 96.5% | 94.4% | 84.0% |
| focused2 | 5,400 | 1,800 | 229.1 | 0.2784 | 0.3073 | 0.3093 | 97.6% | 96.7% | 94.4% | 86.1% |
| focused3 | 3,600 | 0 | 153.6 | 0.2869 | 0.3161 | 0.3093 | 97.6% | 96.7% | 94.4% | 86.1% |
| readout0 | 7,350 | 7,350 | 449.5 | 0.2568 | 0.2978 | 0.2978 | 98.4% | 97.9% | 95.6% | 92.5% |
| readout1 | 3,150 | 0 | 196.9 | 0.2581 | 0.3237 | 0.2978 | 98.4% | 97.9% | 95.6% | 92.5% |
| long0 | 7,350 | 7,350 | 424.9 | 0.2519 | 0.2474 | 0.2474 | 98.6% | 97.9% | 97.8% | 93.6% |
| long1 | 5,250 | 1,050 | 303.5 | 0.2586 | 0.2322 | 0.2353 | 98.6% | 97.9% | 96.7% | 96.5% |
| long2 | 4,200 | 0 | 240.3 | 0.2522 | 0.2360 | 0.2353 | 98.6% | 97.9% | 96.7% | 96.5% |
| battle3 | 7,000 | 0 | 10.1 | 0.0380 | 0.0471 | 0.0516 | 98.8% | 98.4% | 97.8% | 98.8% |
| finalfit0 | 3,600 | 0 | 205.5 | 0.2660 | 0.2635 | 0.2721 | 98.6% | 97.9% | 96.7% | 96.5% |

## Reuse

The Python suite ran 217 cases with one skip and the CLI contract passed. For the selected model, live and cached rollouts matched on 61 ten-action validation sequences, including exact decoded categorical predictions. The release check compares every step of the standalone predictor with the training implementation, then unpacks the archive in a clean temporary directory and runs the fixture.

Unzip `polyfish-recursive.zip` and run `python recursive_predictor.py` from the extracted directory. The bundled fixture contains 32 starting observations, ten supplied actions per observation and expected model outputs. The standalone `predictor.pt` includes the frozen encoder, transition, field readouts, combat model and fitted rules. Keep the entire returned forecast when branching or continuing. The bundled README describes the interface. The full game caches stay in the local worktree.
