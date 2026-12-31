# Recursive search results

These are the compact results from the research branch before its rebase onto the new map generator. The [experiment diary](../world_model_restart.md) contains the progression and decisions.

- [Predictor](../recursive_hour.md) and [training progress](hour/progress.json)
- [Seeded comparisons](../long_seed_arena.md) and [Might results](fixed_seeds/might/summary.json)
- [Policy distillation](../long_dual_study.md) and [paired results](dual/combined_effects.json)
- [Exploration failures](../long_exploration_audit.md) and [diagnosis](dual/exploration/diagnosis.json)
- [Reveal experiments](../long_reveal_study.md), [paired results](reveal/r1/combined.json), [timing](reveal/r1/speed.json) and [replayed turns](reveal/r1/recovery/summary.json)

The JSON snapshots preserve the reported values. The frozen settings use repository-relative paths. Hashes refer to the original files in `polyfish-rs/diagnostics/recursive_physics`. Links into diagnostics in the experiment notes require that local archive, including the saved models, binaries and full game traces. The old seeds describe historical games. Use the original checkpoint branch for exact replays.
