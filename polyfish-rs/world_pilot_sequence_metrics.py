"""Metrics shared by held-out action-sequence audits."""

from collections import Counter, defaultdict

import numpy as np

from world_pilot_actor_search import END_TURN, fulfilled

GOAL_NAMES = ("reach", "defend", "bank")
DRAW_SEED = 48206
BOOTSTRAP_DRAWS = 2000


def replay_metrics(rows, depth=5):
    return {name: panel_metrics(panel, depth) for name, panel in goal_panels(rows).items()}


def goal_panels(rows):
    panels = {"all": [], **{name: [] for name in GOAL_NAMES},
              "initially_unsatisfied": [], "initially_satisfied": [],
              **{f"{name}_initially_{state}": [] for name in GOAL_NAMES
                 for state in ("unsatisfied", "satisfied")}}
    for row in rows:
        kind = row["goal"]["kind"]
        name = GOAL_NAMES[kind]
        state = "satisfied" if fulfilled(kind, row["paths"][0]["start_progress"]) else "unsatisfied"
        panels["all"].append(row)
        panels[name].append(row)
        panels[f"initially_{state}"].append(row)
        panels[f"{name}_initially_{state}"].append(row)
    return panels


def panel_metrics(rows, depth):
    starts = Counter(goal_fulfilled_at_start=0, distinct_paths=0, distinct_root_actions=0,
                     distinct_followup_paths=0, any_fully_legal_completion=0, any_prefix_completion=0)
    for row in rows:
        paths = row["paths"]
        kind = row["goal"]["kind"]
        starts["goal_fulfilled_at_start"] += fulfilled(kind, paths[0]["start_progress"])
        starts["distinct_paths"] += len({tuple(map(tuple, path["moves"])) for path in paths})
        starts["distinct_root_actions"] += len({tuple(path["moves"][0]) for path in paths})
        starts["distinct_followup_paths"] += followup_diversity(paths)
        starts["any_fully_legal_completion"] += any(path["fulfilled"] for path in paths)
        starts["any_prefix_completion"] += any(
            fulfilled(kind, path["end_progress"]) for path in paths
        )
    return {
        "starts": len(rows),
        **starts,
        "all": path_metrics(rows, depth, chosen_only=False),
        "chosen": path_metrics(rows, depth, chosen_only=True),
    }


def path_metrics(rows, depth, *, chosen_only):
    by_position = [Counter(proposed=0, legal=0, illegal=0, unreached=0) for _ in range(depth)]
    counts = Counter()
    stops = Counter()
    conflicts = Counter()
    reply_starts = Counter()
    lengths = Counter()
    end_turn_positions = [0] * depth
    by_map = defaultdict(Counter)
    for row in rows:
        kind = row["goal"]["kind"]
        map_counts = by_map[row["seed"]]
        paths = row["paths"][:1] if chosen_only else row["paths"]
        totals = path_totals(row, paths, depth)
        counts.update(totals)
        map_counts.update(totals)
        for path in paths:
            length = path["length"]
            prefix = path["legal_prefix"]
            if not 0 <= prefix <= length <= depth or not length or length != len(path["moves"]):
                raise ValueError("invalid sequence or legal prefix length")
            status = path["position_status"]
            if len(status) != length or sum(s == "legal" for s in status) != prefix:
                raise ValueError("inconsistent position replay status")
            lengths[length] += 1
            for i, state in enumerate(status):
                if state not in ("legal", "illegal", "unreached"):
                    raise ValueError(f"unknown sequence replay status {state!r}")
                by_position[i]["proposed"] += 1
                by_position[i][state] += 1
                end_turn_positions[i] += path["moves"][i][0] == END_TURN

            stops[path["stop_reason"]] += 1
            conflicts.update(path.get("observed_conflicts", ()))
            full = prefix == length
            reached = fulfilled(kind, path["end_progress"])
            unique = {tuple(code) for code in path["moves"]}
            counts["paths_with_duplicate_codes"] += len(unique) < length
            if prefix < length and status[prefix] == "illegal":
                counts["illegal_action_repeats_prior_code"] += path["moves"][prefix] in path["moves"][:prefix]
            early_end = length < depth and path["moves"][-1][0] == END_TURN
            counts["short_paths_without_endturn"] += length < depth and not early_end
            executed_early_end = early_end and status[-1] == "legal"
            counts["executed_early_endturn"] += executed_early_end
            counts["early_endturn_before_goal"] += executed_early_end and not reached
            predicted = fulfilled(kind, path["progress"])
            counts["predicted_but_no_exact_completion"] += predicted and not (full and reached)
            counts["exact_but_no_predicted_completion"] += full and reached and not predicted
            counts["prefix_completion"] += reached
            if path.get("reply_start") is not None:
                reply_starts[path["reply_start"]] += 1
            if path.get("reply_progress") is not None:
                counts["reply_observed"] += 1
    average = counts["legal_prefix_total"] / counts["paths"] if counts["paths"] else None
    full_count = counts["full_length_paths"]
    full_average = counts["full_length_legal_prefix_total"] / full_count if full_count else None
    return {
        **counts,
        "positions": [dict(position=i, **count) for i, count in enumerate(by_position, start=1)],
        "draft_length_counts": lengths,
        "average_draft_length": sum(length * n for length, n in lengths.items()) / counts["paths"] if counts["paths"] else None,
        "end_turn_proposed": end_turn_positions,
        "average_legal_prefix": average,
        "average_full_length_legal_prefix": full_average,
        "fully_legal_map_bootstrap_95": map_rate_interval(by_map),
        "stop_reasons": stops,
        "observed_conflicts": conflicts,
        "reply_starts": reply_starts,
    }


def map_rate_interval(by_map):
    if not by_map:
        return None
    totals = np.array([(row["fully_legal"], row["paths"]) for row in by_map.values()])
    sampled = map_draws(len(totals))
    successes, candidates = totals[sampled].sum(axis=1).T
    return np.quantile(successes / candidates, (0.025, 0.975)).tolist()


def map_draws(maps):
    return np.random.default_rng(DRAW_SEED).integers(maps, size=(BOOTSTRAP_DRAWS, maps))


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def followup_diversity(paths):
    return len({tuple(map(tuple, path["moves"][1:])) for path in paths if path["length"] > 1})


def paired_rate(left, right):
    """Bootstrap contender minus control with the same resampled maps."""
    if left.keys() != right.keys():
        raise ValueError("paired metric map sets differ")
    if not left:
        return {"maps": 0, "control": None, "contender": None, "delta": None, "interval_95": None}
    seeds = sorted(left)
    before = np.array([left[seed] for seed in seeds], dtype=np.float64)
    after = np.array([right[seed] for seed in seeds], dtype=np.float64)
    control = divide(*before.sum(axis=0))
    contender = divide(*after.sum(axis=0))
    draws = map_draws(len(seeds))
    left_num, left_den = before[draws].sum(axis=1).T
    right_num, right_den = after[draws].sum(axis=1).T
    valid = (left_den > 0) & (right_den > 0)
    differences = right_num[valid] / right_den[valid] - left_num[valid] / left_den[valid]
    return {"maps": len(seeds), "control": control, "contender": contender,
            "delta": contender - control if control is not None and contender is not None else None,
            "interval_95": np.quantile(differences, (0.025, 0.975)).tolist() if np.any(valid) else None,
            "valid_bootstrap_draws": int(np.sum(valid))}


def start_key(row):
    goal = row["goal"]
    return row["id"], row["seed"], row["turn"], row["seat"], goal["kind"], goal["tile"], goal["reserve"]


def path_totals(row, paths, depth):
    counts = Counter()
    kind = row["goal"]["kind"]
    for path in paths:
        full = path["legal_prefix"] == path["length"]
        max_length = path["length"] == depth
        predicted = fulfilled(kind, path["progress"])
        observed = path.get("reply_progress")
        completed = full and fulfilled(kind, path["end_progress"])
        non_end = [status for move, status in zip(path["moves"], path["position_status"], strict=True)
                   if move[0] != END_TURN]
        followups = sum(status == "legal" and move[0] != END_TURN
                        for move, status in zip(path["moves"][1:], path["position_status"][1:], strict=True))
        counts.update({
            "paths": 1,
            "fully_legal": full,
            "legal_prefix_total": path["legal_prefix"],
            "full_length_paths": max_length,
            "full_length_fully_legal": max_length and full,
            "full_length_legal_prefix_total": max_length * path["legal_prefix"],
            "early_endturn_paths": path["length"] < depth and path["moves"][-1][0] == END_TURN,
            "non_endturn_attempted": sum(status != "unreached" for status in non_end),
            "non_endturn_legal": non_end.count("legal"),
            "non_endturn_proposed": len(non_end),
            "legal_non_endturn_followups": followups,
            "two_legal_non_endturn_followups": followups >= 2,
            "three_legal_non_endturn_followups": followups >= 3,
            "fully_legal_completion": completed,
            "goal_held_after_reply": observed is not None and completed and fulfilled(kind, observed),
            "completions_with_reply_observed": observed is not None and completed,
            "predicted_completion": predicted,
            "predicted_and_exact_completion": predicted and completed,
        })
        for position, status in enumerate(path["position_status"], 1):
            counts[f"position_{position}_proposed"] += 1
            counts[f"position_{position}_attempted"] += status != "unreached"
            counts[f"position_{position}_legal"] += status == "legal"
    return counts


def audit_rates(rows, depth):
    maps = defaultdict(Counter)
    for row in rows:
        paths = row["paths"]
        counts = maps[row["seed"]]
        counts["starts"] += 1
        counts["any_completion"] += any(path["fulfilled"] for path in paths)
        counts["distinct_paths"] += len({tuple(map(tuple, path["moves"])) for path in paths})
        counts["distinct_followup_paths"] += followup_diversity(paths)
        for scope, drafts in (("all", paths), ("chosen", paths[:1])):
            counts.update({f"{scope}_{key}": value for key, value in path_totals(row, drafts, depth).items()})

    ratios = {"any_completion": ("any_completion", "starts"), "distinct_paths": ("distinct_paths", "starts"),
              "distinct_followup_paths": ("distinct_followup_paths", "starts")}
    path_ratios = {
        "fully_legal": ("fully_legal", "paths"),
        "average_legal_prefix": ("legal_prefix_total", "paths"),
        "full_length_fully_legal": ("full_length_fully_legal", "full_length_paths"),
        "legal_five_action_drafts_per_candidate": ("full_length_fully_legal", "paths"),
        "average_full_length_legal_prefix": ("full_length_legal_prefix_total", "full_length_paths"),
        "full_length_fraction": ("full_length_paths", "paths"),
        "non_endturn_legality_attempted": ("non_endturn_legal", "non_endturn_attempted"),
        "non_endturn_legality_proposed": ("non_endturn_legal", "non_endturn_proposed"),
        "legal_non_endturn_followups": ("legal_non_endturn_followups", "paths"),
        "two_legal_non_endturn_followups": ("two_legal_non_endturn_followups", "paths"),
        "three_legal_non_endturn_followups": ("three_legal_non_endturn_followups", "paths"),
        "early_endturn": ("early_endturn_paths", "paths"),
        "completion": ("fully_legal_completion", "paths"),
        "goal_held_after_reply": ("goal_held_after_reply", "completions_with_reply_observed"),
        "prediction_precision": ("predicted_and_exact_completion", "predicted_completion"),
        "prediction_recall": ("predicted_and_exact_completion", "fully_legal_completion"),
    }
    for position in range(1, depth + 1):
        stem = f"position_{position}"
        for denominator in ("attempted", "proposed"):
            path_ratios[f"{stem}_legality_{denominator}"] = (f"{stem}_legal", f"{stem}_{denominator}")
    for scope in ("all", "chosen"):
        ratios.update({f"{scope}_{name}": (f"{scope}_{num}", f"{scope}_{den}")
                       for name, (num, den) in path_ratios.items()})
    return {name: {seed: (counts[num], counts[den]) for seed, counts in maps.items()}
            for name, (num, den) in ratios.items()}


def paired_audit(control, contender, depth=5):
    if [start_key(row) for row in control] != [start_key(row) for row in contender]:
        raise ValueError("audit roots or assigned goals differ")
    for a, b in zip(control, contender, strict=True):
        first_actions = [{(path["root_index"], tuple(path["moves"][0])) for path in row["paths"]} for row in (a, b)]
        if first_actions[0] != first_actions[1]:
            raise ValueError("audit arms use different legal first-action candidates")
    left = goal_panels(control)
    right = goal_panels(contender)
    report = {}
    for name, rows in left.items():
        if rows:
            rates = audit_rates(right[name], depth)
            report[name] = {metric: paired_rate(samples, rates[metric])
                            for metric, samples in audit_rates(rows, depth).items()}
    return report


def repair_transitions(drafts, refined, *, draft_energy=False):
    """Compare repair outcomes at the same root and legal first action."""
    transitions = Counter()
    energy = {True: [], False: []}
    for old, new in zip(drafts, refined, strict=True):
        if start_key(old) != start_key(new):
            raise ValueError("repair comparison requires paired roots and goals")
        before = {path["root_index"]: path for path in old["paths"]}
        after = {path["root_index"]: path for path in new["paths"]}
        if before.keys() != after.keys():
            raise ValueError("refiner changed the legal first-action candidate set")
        for key, draft in before.items():
            path = after[key]
            old_legal = draft["legal_prefix"] == draft["length"]
            new_legal = path["legal_prefix"] == path["length"]
            transitions["paths"] += 1
            transitions["edited"] += draft["moves"] != path["moves"]
            transitions["shortened"] += path["length"] < draft["length"]
            transitions["lengthened"] += path["length"] > draft["length"]
            transitions["became_legal"] += new_legal and not old_legal
            transitions["became_illegal"] += old_legal and not new_legal
            transitions["became_completing"] += path["fulfilled"] and not draft["fulfilled"]
            transitions["stopped_completing"] += draft["fulfilled"] and not path["fulfilled"]
            if draft_energy and path.get("draft_energy") is not None:
                energy[old_legal].append(path["draft_energy"])
        transitions["selected_first_action_changed"] += old["paths"][0]["root_index"] != new["paths"][0]["root_index"]
    if energy[False] and energy[True]:
        order = np.array(energy[False])[:, None] - np.array(energy[True])[None, :]
        transitions["energy_invalid_vs_legal_auc"] = float(np.mean((order > 0) + 0.5 * (order == 0)))
        transitions["energy_legal_drafts"] = len(energy[True])
        transitions["energy_invalid_drafts"] = len(energy[False])
    return transitions


def arena_rates(rows):
    games = defaultdict(list)
    for row in rows:
        games[row["seed"]].append(row)
    for seats in games.values():
        if {row["seat"] for row in seats} != {1, 2} or len(seats) != 2:
            raise ValueError("arena must contain both seats from every map")
    return {
        "win_rate": {seed: (sum(row["outcome"] > 0 for row in seats), 2) for seed, seats in games.items()},
        "result": {seed: (sum(row["outcome"] for row in seats), 2) for seed, seats in games.items()},
        "actions_per_decision": {
            seed: (sum(row["actor"]["actions"] for row in seats), sum(row["replans"] for row in seats))
            for seed, seats in games.items()
        },
    }


def arena_game_results(rows):
    return [{**{key: row[key] for key in ("seed", "seat", "outcome", "score_result", "actor")},
             "replans": sum(row.get("burst_stops", {}).values())} for row in rows]


def first_arena_pass(report):
    execution = report.get("arena_execution", {})
    details = {"timing": "cold", "source": execution.get("source", "fresh")}
    if report.get("warmup_runs"):
        return report["warmup_runs"][0], {**details, "pass": "first_warmup"}
    timed = report.get("timed_runs")
    if timed:
        return timed[0], {**details, "pass": "first_measured"}
    return {**report, "game_results": arena_game_results(report["rows"])}, {**details, "pass": "single"}


def paired_routine_arena(control, contender):
    before, control_execution = first_arena_pass(control)
    after, contender_execution = first_arena_pass(contender)
    config = ("variant", "maps", "base_seed", "turn_cap", "opponent", "threads", "native_batch", "tensor_bucket",
              "single_move", "search_width", "search_depth")
    if (any(before.get(key) != after.get(key) for key in config)
            or control.get("artifacts", {}).get("seed_manifest") != contender.get("artifacts", {}).get("seed_manifest")):
        raise ValueError("routine arena configurations differ")

    def rates(report):
        rows = report["game_results"]
        metrics = arena_rates(rows)
        if len(metrics["win_rate"]) != report["maps"]:
            raise ValueError("routine arena is missing requested maps")
        for name, numerator, denominator in (("immediate_pass_rate", "immediate_passes", "turns"),
                                             ("goal_completion_rate", "goals_achieved", "goal_turns_finished")):
            totals = defaultdict(lambda: [0, 0])
            for row in rows:
                totals[row["seed"]][0] += row["actor"].get(numerator, 0)
                totals[row["seed"]][1] += row["actor"].get(denominator, 0)
            metrics[name] = totals
        return metrics

    left, right = rates(before), rates(after)
    return {"execution": {"control": control_execution, "contender": contender_execution},
            "outcomes": {"control": before["outcomes"], "contender": after["outcomes"]},
            "paired_map_intervals": {name: paired_rate(samples, right[name]) for name, samples in left.items()}}


def paired_arenas(control, contender):
    paired = []
    rates = ("seconds", "games_per_second", "actions_per_second", "replans_per_second",
             "candidate_paths_per_second", "actions_per_replan")
    for index, (before, after) in enumerate(zip(control["timed_runs"], contender["timed_runs"], strict=True), 1):
        config = ("maps", "base_seed", "turn_cap", "opponent", "threads", "native_batch", "single_move")
        if any(before[key] != after[key] for key in config):
            raise ValueError("arena configurations differ")
        left = arena_rates(before["game_results"])
        right = arena_rates(after["game_results"])
        paired.append({"repetition": index, "outcomes": {"control": before["outcomes"], "contender": after["outcomes"]},
                       "paired_map_intervals": {name: paired_rate(samples, right[name]) for name, samples in left.items()},
                       "rates": {name: {"control": before[name], "contender": after[name],
                                        "contender_over_control": divide(after[name], before[name])} for name in rates}})
    return paired
