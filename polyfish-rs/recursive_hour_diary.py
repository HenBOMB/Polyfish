"""Recreate the experiment diary from logged, selected and blind results."""

import json
from pathlib import Path

from recursive_hour_cycles import best, rows
from recursive_hour_data import RUN
from recursive_hour_report import report


def percent(n):
    return f"{100*n:.1f}%"


def bounds(values):
    return f"{100*values[1]:.1f} to {100*values[2]:.1f}"


def entry(name):
    history = rows(name)
    end, picked = history[-1], best(name)
    metrics = [percent(picked[k]) for k in ("d5","clean5","d10","layout5")]
    return (f"| {name} | {end['step']:,} | {picked['step']:,} | {end['active']:.1f} | "
            f"{end['train']:.4f} | {end['val']:.4f} | {picked['val']:.4f} | " + " | ".join(metrics) + " |")


def main():
    stats = report()
    selection = json.loads((RUN / "selection.json").read_text())
    data = json.loads((RUN / "blind/evaluation.json").read_text())
    name = selection["candidate"]
    baseline, model = data["combined2"], data[name]
    cases = [("Five actions", "depth5"), ("Ten actions", "depth10"),
             ("Complete eligible turns", "turn"), ("Complete turns of 5+ actions", "long_turn")]
    comparison, sensitivity = [], []
    for label, key in cases:
        previous, after = baseline[key], model[key]
        for tag, result in [("Prior",previous),("Selected",after)]:
            parts = [percent(result[k]) for k in ("unit","clean","raw_unit","raw_layout","layout","joint")]
            comparison.append(f"| {label} | {tag} | {result['n']:,} | " + " | ".join(parts) + " |")
            sensitivity.append(f"| {label} | {tag} | {100*result['hp_mae']:.2f} | {result['stars']:.3f} | "
                               f"{result['income']:.3f} | {percent(result['tech'])} | {result['legal_f1']:.4f} | "
                               f"{result['spatial_rmse']:.4f} | {result['global_rmse']:.4f} |")
    five = model["depth5"]
    lines = [entry(k) for k in sorted(stats["runs"], key=lambda k: rows(k)[0]["start"])]
    table = "\n".join(lines)
    results = "\n".join(comparison)
    further = "\n".join(sensitivity)
    val = json.loads((RUN / selection["validation"] / "evaluation.json").read_text())
    candidates = []
    for arm, rank in sorted(selection["ranking"].items(), key=lambda p:-p[1]):
        d = val[arm]["depth5"]
        candidates.append(f"| {arm} | {rank:.5f} | {percent(d['unit'])} | {percent(d['raw_unit'])} | "
                          f"{percent(d['raw_layout'])} | {percent(d['joint'])} | {percent(val[arm]['turn']['clean'])} |")
    ranking = "\n".join(candidates)
    body = f"""# Continuing the recursive action predictor

31 December 2026 · Research worktree at source revision `61f52cff` · [Previous experiments](recursive_physics.md)

**Selected checkpoint `{name}`.** The previous predictor is the 800-update `combined2` rebuild with its fitted unit update table. The new action model forecasts the next spatial records from its own previous records and the supplied move. It also feeds those predictions into a recurrent correction to the spatial and global latent tensors. Root observations are real. All later states are predictions.

The run logged **{stats['seconds']/60:.2f} minutes of optimizer work** across {stats['steps']:,} updates and {stats['elapsed']/60:.1f} elapsed minutes from first to last training check. These totals include controls and rejected cycles. We synchronized the device around each training interval, excluded validation, preparation, data generation and checkpoint writing, and checked that intervals did not overlap. The counter excludes a discarded combat pilot with a survivor mask error. All checkpoints are research artifacts. The production actor and its training loop are unchanged.

## Fresh test after checkpoint selection

The engine generated 144 new Strategist mirror games with both seats, fog of war, a 30-turn cap and 11×11 Drylands maps beginning at seed 97961000. We locked the candidate in `selection.json` before generating these games. All replays passed parity checks. After each real starting observation, the model received only supplied moves. Future frames were used to identify eligible sequences and score predictions.

| Sequences | Model | N | Exact units | All steps exact | Direct units | Direct layout | Structured layout | Layout + tech + economy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{results}

Exact units means matching every visible tile's type and owner, including empty sites. All steps exact requires exact units throughout. Layout includes terrain, structure, unit type, unit owner, city owner, resource and road. The last column also requires the entire technology set and the correct integer star balance and income. It excludes health and unit status. The direct readout decodes the predicted latent tensors before using separate field outputs. The new tensors depend on predictions from structured memory. The structured forecast uses the explicit predicted records.

At five actions, {five['unit_count']:,} of {five['n']:,} sequences from {five['maps']} maps matched, a gain of {five['unit_lift_ci'][0]*100:.1f} points (paired 95% map bootstrap interval {bounds(five['unit_lift_ci'])}). The direct decoder gained {five['raw_unit_lift_ci'][0]*100:.1f} points ({bounds(five['raw_unit_lift_ci'])}). The 5,000-resample intervals capture map variation, excluding model initialization and policy variation. Different depths have different eligible samples. The chart and fixed-depth tables in the bundle use the same {model['fixed10']['n']} sequences at every depth.

| Sequences | Model | HP error (% of max) | Star MAE | Income MAE | Exact tech | Legal F1 | Spatial RMSE | Global RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{further}

Of {data['nonempty_turns']:,} nonempty turns with an EndTurn action, {data['eligible_turns']:,} qualified as uninterrupted full turns. For these we rolled from ply zero through every substantive action and scored the state just before handoff. Shorter prefixes elsewhere could start from a later observed state. We exclude new visibility, new resources or enemies, ruin outcomes, reward choices, terminal transitions and handoffs. Legal F1 comes from the same frozen probe using the union of root and endpoint legal action codes for scoring. The actions were supplied from self-play. No search policy selected the moves here, and we did not measure arena strength or hidden outcomes.

## Data and selection

We used the replay-verified world pilot self-play generator. All 32 training batches of 120 new games were disjoint from the original splits, both previous confirmation sets, the extra validation maps and the final test maps. These {stats['generated']['games']:,} games yielded {stats['generated']['actions']:,} within-segment actions and {stats['generated']['chains']:,} five-action prefixes. A training cycle samples a subset of those opportunities. The final candidate can inherit a subset of the data and updates from this campaign. The earlier 120 training games remain available for replay. Map and action counts are in `progress.json`.

Each cycle retains step zero when training fails to beat it. Validation uses the original 36 maps with 425 five-action and 90 ten-action sequences. The composite scores unit accuracy at five (50%), exact prefixes at five (20%), units at ten (10%), spatial layouts at five (10%) and ten (5%), and exact prefixes at ten (5%), subtracting 0.1 times HP MAE. One-step, five-step, prefix and HP regression checks also apply. We restored the best weights between measured cycles and stopped individual runs on stalls or excessive validation loss regressions.

The larger validation set uses 96 separate maps beginning at seed 97951000. After investigating the first runs we chose a ranking that weights five-action accuracy most heavily, with checks on direct decoding, the broader layout, economy, legality, ten actions and complete turns. The exact formula lives in `recursive_hour_select.py`. These scores informed selection and are exploratory.

| Model | Score | Units at 5 | Direct units | Direct layout | Layout + tech + economy | Every step of turn |
|---|---:|---:|---:|---:|---:|---:|
{ranking}

The top two candidates were effectively tied. `long1` decoded more units correctly at five actions. `long0` had a small advantage in direct decoding at ten. The selected `long1` checkpoint came from update 1,050 of its run and inherits `long0`, `calibrated`, `readout0`, `focused1`, `focused0`, the three residual cycles, `expand0`, `extra` and `combined2`. Its combat weights come from `battle1`. The table fit for the cost refinement used all eight batches from train24 through train31. The final combat fit and last decoder continuation both failed to improve validation and were excluded from the selected weights.

## Training diary

The first two runs used the original objective on the original data and on mixed self-play respectively. Expansion batches improved unit accuracy before lower loss stopped yielding better boards. Combat errors dominated. The new local model fits tile updates by action, option and source or destination. Its neural combat head predicts joint survival, advance and health. During development a missing defender-survival case after an attacker loss caused a double deletion. We discarded those preliminary scores, added a regression test covering all four outcomes and retrained from the same seed.

Residual training uses only predicted records within each segment and provides the network with the current predicted board and predicted changes. We switched the training cache from half precision to float32 after the initial residual cycles to reduce small differences from live inference. Joint training improved loss while degrading five-step units. We rolled back, weighted the three hardest visible tiles and added predicted balance and technology feedback. We then trained the field decoders with an extra reconstruction term on true roots, retaining the frozen encoder. The refined balance model estimates cost splits by learned technology flags and production changes using observed city level and predicted occupation. Longer training samples lengths 8 or 10 in 55% of batches. The final combat check uses all fresh training shards.

The table reports training and validation loss at the end of each run, validation loss at the retained step, and behavior at the retained step. A retained step of zero means the incoming weights won. Loss scales change across objectives. Control and expansion score the old memory forecast. Battle rows score the learned records. All other rows score the direct neural readout, which is why there is a step down when residual training begins. Full checkpoints and the per-check log are in `polyfish-rs/diagnostics/recursive_physics/hour/`.

| Run | Updates | Kept | Active s | Last train | Last val | Kept val | Units 5 | Clean 5 | Units 10 | Layout 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

## Reuse

The Python suite ran 217 cases with one skip and the CLI contract passed. For the selected model, live and cached rollouts matched on 61 ten-action validation sequences, including exact decoded categorical predictions. The release check compares every step of the standalone predictor with the training implementation, then unpacks the archive in a clean temporary directory and runs the fixture.

Unzip `polyfish-recursive.zip` and run `python recursive_predictor.py` from the extracted directory. The bundled fixture contains 32 starting observations, ten supplied actions per observation and expected model outputs. The standalone `predictor.pt` includes the frozen encoder, transition, field readouts, combat model and fitted rules. Keep the entire returned forecast when branching or continuing. The bundled README describes the interface. The full game caches stay in the local worktree.
"""
    (Path(__file__).resolve().parents[1] / "docs/experiments/recursive_hour.md").write_text(body)


if __name__ == "__main__":
    main()
