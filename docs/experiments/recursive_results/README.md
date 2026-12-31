# Recursive search results

These are the compact results from the research branch before its rebase onto the new map generator. The [experiment diary](../world_model_restart.md) contains the progression and decisions.

- [Predictor](../recursive_hour.md) and [training progress](hour/progress.json)
- [Seeded comparisons](../long_seed_arena.md) and [Might results](fixed_seeds/might/summary.json)
- [Policy distillation](../long_dual_study.md) and [paired results](dual/combined_effects.json)
- [Exploration failures](../long_exploration_audit.md) and [diagnosis](dual/exploration/diagnosis.json)
- [Reveal experiments](../long_reveal_study.md), [paired results](reveal/r1/combined.json), [timing](reveal/r1/speed.json) and [replayed turns](reveal/r1/recovery/summary.json)

The JSON snapshots preserve the reported values. The frozen settings use repository-relative paths. Hashes refer to the original files in `polyfish-rs/diagnostics/recursive_physics`. Links into diagnostics in the experiment notes require that local archive, including the saved models, binaries and full game traces. The old seeds describe historical games. Use the original checkpoint branch for exact replays.

## Continuing after the map generator change

The original research checkpoint is `codex/recursive-physics` at `649fc701`. The continuation branch starts from `origin/main` at `7afcb25a`, which uses the new map generator. Equal seed numbers can now produce different maps. Run the control and candidate on the same engine revision for any new comparison.

The local archive under `executor/long/reveal/r1` retains two executables. The original game study used `world_pilot`, and the focused turn replays used `recovery/world_pilot`. The historical control parity check in `long_reveal_arena.py smoke` uses the earlier engine. Keep new runs in separate output directories.
