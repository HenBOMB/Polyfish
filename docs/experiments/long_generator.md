# Learned GPU candidate generation

31 December 2026 · [Full-refresh reference](long_catalog.md) · Apple M3 Max, eight Rust workers

**Use the [expanded model at 0.65](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/continued/p65.f32) with `--overlap` for the next search experiments.** Keep the [manifest](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/continued/training.json) beside it. This is an opt-in research path. The [checkpoint](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/continued/best.pt) is available for further training. Production and pruning are unchanged.

## What the network learns

On each fog-masked root Rust constructs a vocabulary of possible semantic actions once. It preserves the exact legal root. The [vocabulary](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/vocabulary.rs) also includes possible continuations arising from changes in resources, technology, city capacity, occupation, unit movement and combat. An action outside this finite set cannot be recovered. The expanded vocabulary alone, with the old filter, increased misses to [811](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/widepool_loss.json).

At each later depth a [Metal kernel](../../polyfish-rs/src/bin/world_pilot/graph_pilot/portfolio/executor/generator.metal) forms a compact state for each retained prefix and candidate. It uses observable board facts, predicted combat outcomes from the frozen battle model, stars, technology, location changes, reward progress and actions already taken. A learned binary classifier replaces the old legality filter. It can activate previously unavailable moves and remove stale moves independently for each branch. The hand-designed state features and finite vocabulary remain limitations. The generator does not read the full spatial latent at every node.

The neural network has 44 input features (16 kind indicators and 28 other bits), 16 hidden ReLU units and one output. Four tables of 256 hidden vectors precompute its first layer. The exported 65,616-byte table evaluates the same learned logits, with the selected acceptance threshold folded into the bias. Metal evaluates all candidates once per branch before the existing four-child proposal limit and width-12 beam. The ten-action own-turn horizon, goal ranking, pruning scores, margin and frozen full `long1` MPS finalist scorer are unchanged. The live executor still verifies up to three actions per search against the engine.

### Supervision and measurement

The teacher played both seats against Strategist on disjoint maps. At each of nine possible prefixes the same Metal kernel emitted features, then Rust regenerated legal continuations on the observed branch. These labels include sibling-specific negatives, unaffordable moves and moves which used to be legal. Unrepresentable positives count against recall. Only represented candidates enter the binary cross-entropy loss. The teacher follows its own refreshed beam, so rare states reached after model errors may be underrepresented. Its trajectories can change as the vocabulary changes.

[Training](../../polyfish-rs/long_generator.py) combined identical feature words with their separate positive and negative counts. Tiny full-batch fits ran on CPU in PyTorch. The GPU runs teacher feature extraction and live inference. Map blocks start at 98510000 and 98511000 for training (120 maps each), 98512000 for validation (36), 98513000 for legal-set testing (36) and 98514000 for fresh games (120). Each checkpoint was selected by lowest validation loss in its run. We also checked competitive coverage and paired games before carrying a model forward.

## Experiment diary

Each development gameplay result covers the same 720 games against ordinary Strategist. The panel uses 4,693 matched searches grouped into 1,405 turns. It is a development diagnostic. The original compact policy drives every panel arm, and the engine reference is computed separately. A miss means no fully executable finalist beat the reference on goal rank or tied it with at least the same strength within 0.00001, allowing alternative sequences. This reference is itself a bounded heuristic search.

| Model | Training maps | Selected step | Training loss | Validation loss | Panel misses | Wins / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | — | — | — | — | 659 | 289 |
| Full refresh | — | — | — | — | 225 | 327 |
| [First](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/first/training.json), 0.50 | 120 | 1200 | .020947 | .015599 | 460 | 311 |
| [First continued](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/more/training.json), 0.50 | 240 | 650 | .019955 | .015448 | 459 | — |
| [Expanded](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/enhanced/training.json), 0.50 | 120 | 950 | .015146 | .014038 | 343 | 307 |
| Expanded, 0.65 | 120 | 950 | .015146 | .014038 | 302 | 307 |
| [Expanded continued](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/continued/training.json), 0.65 | 240 | 1000 | .014789 | .013888 | 299 | 314 |
| [Movement features](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/reach/training.json), 0.65 | 240 | 1400 | .012792 | .012862 | 325 | 315 |

The first vocabulary contained just 60.89% of newly legal validation actions. More examples reduced misses by one, so we switched to expanding possible action sequences. The second version added follow-up moves from projected combat positions, alternative sources for attacks, further rewards, structures and abilities. It included 91.68% of new validation moves. At 0.50 it admitted many impossible continuations, mostly movement. Increasing the acceptance threshold to 0.65 reduced incomplete compact winners from 121 to 54 and improved competitive coverage. First-version continuation stopped at the coverage plateau. The expanded version resumed the first checkpoint with verified gameplay. Its continuation used 92,678,720 represented option labels. No pruning changes were tested in these runs.

The final extension added a second movement calculation retaining visible enemy control and fed those facts to the GPU classifier. It resumed the expanded continuation and improved validation loss. The matched panel recorded 338, 325 and 306 misses at thresholds 0.50, 0.65 and 0.80. We took two settings into the reserved gameplay comparison. Both used 0.65. We chose the expanded continuation as primary before scoring those games. It and the movement model were one win apart on development maps, and the primary had fewer misses, fewer incomplete compact plans (54 versus 101) and fewer rejected live follow-ups (164 versus 211).

## What coverage means

| Arm | Competitive searches / 4,693 | Coverage | No competitive finalist | Affected turns |
|---|---:|---:|---:|---:|
| [Fixed](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/stages_loss.json) | 4,034 | 85.96% | 659 | 455 |
| [Two CPU refreshes](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/fused2_loss.json) | 4,270 | 90.99% | 423 | 294 |
| [Primary GPU](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/gencont_loss.json) | 4,394 | 93.63% | 299 | 236 |
| [GPU with movement features](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/reach65_loss.json) | 4,368 | 93.07% | 325 | 256 |
| [Full CPU refresh](../../polyfish-rs/diagnostics/recursive_physics/executor/long/hold/fused9_loss.json) | 4,468 | 95.21% | 225 | 174 |

The primary removed 360 misses on net, 82.95% of the 434-miss improvement from full refresh. Of its 299 remaining first losses, 28 had an absent code and the generator suppressed 37. The other 234 concerned the shared beam (105), proposal cutoff (87), four-child cap (40) or losing a completed line (2). The generator still influences which moves compete for those slots. These counts describe the first point of divergence on the engine path.

Legal-action recall asks a different question. On the independent 36-map teacher test, both versions represented 177,524 of 190,829 newly legal action occurrences. The [primary](recursive_results/generator/continued/test65.json) reached 95.93% recall and 99.56% precision across all legal actions. For newly available actions alone, recall was 60.65% and precision was 98.28%. New-action recall after one, two, five and nine actions was 82.8%, 73.9%, 58.4% and 45.7%. Its test loss was .013085.

The [movement model](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/reach/test65.json) reached 97.84% recall and 99.00% precision overall, with 79.90% recall and 92.21% precision on unlocks. Its test loss was .010751. It found 70,307 of 97,455 newly available steps versus 33,593 for the primary. It also proposed 11,823 invalid new steps versus 1,043. This illustrates how higher raw move recall can reduce the quality of the surviving plans at a fixed beam width.

## Independent comparison

On a second panel with 5,050 positions grouped into 1,508 complete turns on 36 new maps, the [fixed list](../../polyfish-rs/diagnostics/recursive_physics/executor/long/genprobe/base_panel_loss.json) missed 750, the [primary GPU model](../../polyfish-rs/diagnostics/recursive_physics/executor/long/genprobe/gencont_loss.json) missed 378, the [movement model](../../polyfish-rs/diagnostics/recursive_physics/executor/long/genprobe/reach65_loss.json) missed 398, and [full refresh](../../polyfish-rs/diagnostics/recursive_physics/executor/long/genprobe/fused9_loss.json) missed 242. The primary recovered 73.2% of the net coverage gain, with 48 first losses from missing codes and 53 from the learned filter. The remaining 277 broke down into 166 shared-beam decisions, 68 early cutoffs, 36 four-child limits and seven completed plans later dropped. Full refresh remains imperfect against the independent engine reference.

We reserved the `catalog`, `pruning` and `genplay` splits for the final gameplay comparison. Neither candidate was tuned on those games. The first two had archived control results. The third was new for all arms. Each split contains 120 maps from both seats with ordinary Strategist opposition and deterministic Strategist orders. Intervals use 10,000 paired bootstrap resamples of maps, keeping both seats together.

| Setting | Fresh panel coverage | Wins / 720 | Win rate | All new goals | Rejected live follow-ups |
|---|---:|---:|---:|---:|---:|
| Fixed | 85.15% | 264 | 36.67% | 97.81% | 933 / 52,851 |
| Primary GPU | 92.51% | 287 | 39.86% | 98.06% | 155 / 54,477 |
| GPU with movement features | 92.12% | 284 | 39.44% | 97.98% | 204 / 54,763 |
| Full refresh | 95.21% | 299 | 41.53% | 97.98% | 56 / 56,210 |

The primary gained [3.19 percentage points against fixed](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/gencont_vs_fast_catalog_pruning_genplay.json), 95% interval +0.28 to +6.11. It finished [1.67 points behind full refresh](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/gencont_vs_fused9_catalog_pruning_genplay.json), interval −4.44 to +1.11 for GPU minus full refresh. This leaves uncertainty about the gameplay gap. Across 11,154 eligible turns it met all new goals on 10,938 and preserved all 2,213 previously held orders. Both GPU variants had zero live branch expansions and zero CPU refresh time.

Combining development and reserved maps gives [601 wins versus 553 for fixed](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/gencont_vs_fast_final_verify_repeat_catalog_pruning_genplay.json) and [626 for full refresh](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/gencont_vs_fused9_final_verify_repeat_catalog_pruning_genplay.json) in 1,440 games per setting. The movement variant [won 599](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/reach65_vs_fast_final_verify_repeat_catalog_pruning_genplay.json). These combined numbers include the development comparisons used to select checkpoints. Repeated timing runs have no extra weight in the win rates.

### Coverage by reference plan length

Each row groups matched positions by the length of the independent engine's plan, including EndTurn if present. A competitive alternative can have a different length.

| Actions | Positions | Fixed | Primary GPU | GPU with movement features | Full refresh |
|---|---:|---:|---:|---:|---:|
| 1–3 | 3,236 | 96.45% | 99.47% | 99.47% | 99.81% |
| 4–6 | 1,122 | 73.71% | 89.04% | 88.32% | 93.67% |
| 7–10 | 692 | 50.87% | 65.61% | 63.87% | 76.16% |

The longest group contains 238 of 378 GPU misses and accounts for 73 of the 136 extra misses relative to full refresh. Difficult positions can also demand longer plans. These groups measure how coverage varies with the task, without isolating the causal effect of adding a search step.

## Speed on 240 games

The target uses the [same game loop as before](long_inference.md). It includes generating candidates, recursive scoring, communication, executing moves and playing the opponent. Command times include loading Python, the frozen models, initial map setup, opening opponent turns for seat two and writing output. They matter when running a single batch from a cold start.

| Batch group | Game loop seconds per 240 games | Median | Median full command |
|---|---|---:|---:|
| Initial GPU development | 13.13, 12.36, 13.27 | 13.13 | 14.33 |
| Initial GPU reserved | 13.67, 15.95, 16.34 | 15.95 | 18.00 |
| Battery repeat | 16.71, 17.03, 16.48 | 16.71 | 18.75 |
| Battery with overlap | 15.37, 14.65, 15.31 | 15.31 | 17.58 |

The six original runs had a 13.475 s median with four below 14 s. The median full command was 14.94 s. The original fixed and full-refresh controls had reserved medians of 12.34 and 16.22 s. Runs were sequential. Several controls came from earlier measurements. This is a shared Mac. During the slower repeat it reported battery power with Low Power Mode enabled. The exact point of any power change is unknown. The comparisons are paired for games and maps, with no control over machine load or power mode.

The [overlap option](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/pipeline_vs_gencont.json) uses the time waiting for tied scores to execute fixed choices and prepare the next vocabulary. All 720 game summaries, counters and executed sequences matched the original. One game differed on the fourth planned action after three actions had been committed. I also tested smaller padding buckets, changed worker counts and a schedule that submitted a second search while the first was waiting. On battery, these variants still took between 14.84 and 17.94 s on `genplay`. One extra trial crossing the power change finished in 10.02 s but produced a different search workload. I dropped these experimental paths. The selected `--overlap` option preserves original batch membership, precision and ordering.

### Matched AC runs

After confirming AC power, I reran all three reserved splits. I used the same eight Rust workers, four PyTorch threads and full recursive scorer in each run, rotating the order of the three arms between splits in the last comparison. The table shows seconds in `catalog`, `pruning`, `genplay` order. The first two rows are additional measurements of the learned model. The final three rows use the same release build with overlap for every arm.

| Arm | Game loop times | Median | Full command times | Median |
|---|---|---:|---|---:|
| [GPU, original schedule](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/acbase_vs_gencont.json) | 12.59, 12.48, 12.29 | 12.48 | 13.91, 13.79, 13.58 | 13.79 |
| [GPU, first overlap run](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/acover_vs_gencont.json) | 11.86, 11.15, 11.12 | 11.15 | 13.25, 12.48, 12.38 | 12.48 |
| [Fixed](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/acfixed_vs_fast.json) | 11.68, 11.02, 11.12 | 11.12 | 13.76, 12.30, 12.35 | 12.35 |
| [Primary GPU](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/acfinal_vs_acover.json) | 11.29, 12.15, 11.04 | 11.29 | 12.60, 13.59, 12.14 | 12.60 |
| [Full refresh](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/acfull_vs_fused9.json) | 14.37, 14.80, 14.61 | 14.61 | 15.66, 16.10, 15.92 | 15.92 |

[All six AC overlap batches with the generator](../../polyfish-rs/diagnostics/recursive_physics/executor/long/perf/acover_acfinal_vs_gencont.json) cleared 14 s including startup and output. The medians were 11.22 s in the loop and 12.54 s for the full command. The two rounds matched each other exactly on all 720 game records and search counters. Against the original trial the same unexecuted fourth move differed. The fixed control also had one difference beyond the committed moves and one fewer reranking. All three arms retained their executed sequences, goals and outcomes. See the [matched fixed comparison](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/acfinal_vs_acfixed_catalog_pruning_genplay.json) and [matched full-refresh comparison](../../polyfish-rs/diagnostics/recursive_physics/executor/long/catalog/acfinal_vs_acfull_catalog_pruning_genplay.json).

## Next experiment

Freeze this generator and compare pruning methods on identical positions and the same 14 s budget. Start with the shared beam. Track whether a competitive plan survives at each depth, especially in the 7–10 action group. The first loss counts indicate where a reference path diverges. They do not measure how many wins any pruning change would recover.

## Reproduction

Run in the research worktree’s `polyfish-rs` directory with the [existing environment and frozen scorer](long_inference.md). Training splits, report files and table names below match the archived experiment. The scripts reject duplicate game labels and training runs. Use a fresh diagnostics directory or unused run names when repeating. The analysis and inference files are in the same research worktree.

```sh
LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 cargo build --locked --release --features world-pilot,metal-eval --bin world_pilot
python long_executor.py genfit metal --refresh 9 --teach --label v1
python long_executor.py genfit metal --refresh 9 --teach --transitions --label v2
python long_executor.py genfit metal --refresh 9 --teach --reach --label v3
```

The [release pilot tests](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/pilot_final.log) passed 55 cases with ten ignored, including GPU branch isolation, root preservation and the overlap protocol. The [Python suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/tests_verified.log) ran 236 tests with one skipped. The [Rust regression suite](../../polyfish-rs/diagnostics/recursive_physics/executor/long/generator/rust.log) passed 331 cases with nine ignored. The scheduling change affects only the world pilot and was covered by its final release suite and paired gameplay checks.

Repeat the three teacher commands for `genmore`, `genval` and `gentest`. The basic fit needs only `genfit` and `genval`. The remaining commands use the paths relative to this directory.

```sh
python long_generator.py first
python long_generator.py more --more --resume diagnostics/recursive_physics/executor/long/generator/first/best.pt --lr .015 --epochs 900
python long_generator.py enhanced --data v2 --resume diagnostics/recursive_physics/executor/long/generator/first/best.pt --lr .04 --epochs 1400
python long_generator.py continued --data v2 --more --resume diagnostics/recursive_physics/executor/long/generator/enhanced/best.pt --lr .01 --epochs 1000
python long_generator.py reach --data v3 --more --resume diagnostics/recursive_physics/executor/long/generator/continued/best.pt --lr .03 --epochs 1400
python long_generator.py continued --test 65
python long_generator.py reach --test 65
python long_executor.py genprobe panel --label base_panel
python long_executor.py genprobe panel --label gencont --generator diagnostics/recursive_physics/executor/long/generator/continued/p65.f32
python long_executor.py genprobe panel --label fused9 --refresh 9
python long_pruning.py genprobe gencont
/usr/bin/time -p python long_executor.py genplay rank --rank full --label gencont --generator diagnostics/recursive_physics/executor/long/generator/continued/p65.f32
```

To reproduce the AC comparison, add `--overlap` to each gameplay arm, using labels `acfixed`, `acfinal` and `acfull` for the fixed, learned and full-refresh variants respectively. The other AC reruns used `acbase` for the learned generator alone and `acover` for the first overlap trial. Repeat the panel and `long_pruning.py` steps with each of `base_panel`, `gencont`, `reach65` (using the reach table) and `fused9` to compare coverage. The development panel uses `hold`.

The runner reads the neighboring `training.json` for the vocabulary version. Keep it with the table. Use earlier split names to repeat the other gameplay batches. For control games, use `--label fast` without `--generator` and `--label fused9 --refresh 9` for the full teacher. Each report checks the map and seat pairs and reconstructs complete turns.

```sh
python long_catalog.py --variant gencont --control fast --splits catalog pruning genplay
python long_catalog.py --variant gencont --control fused9 --splits catalog pruning genplay
python long_catalog.py --variant acfinal --control acfixed --splits catalog pruning genplay
python long_catalog.py --variant acfinal --control acfull --splits catalog pruning genplay
python long_benchmark.py acover --trials acfinal --reference gencont --splits catalog pruning genplay --report-differences
```
