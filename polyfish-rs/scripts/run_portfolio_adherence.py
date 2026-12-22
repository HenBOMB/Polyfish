"""Replay archived turns and compare three sources of goal-adherence labels."""

import argparse
from collections import Counter
import copy
import gzip
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from run_portfolio_pilot import engine, padded_orders
from world_pilot_graph_train import checked_loss_value
from world_pilot_portfolio_train import load_portfolio
from world_pilot_latent_arena import encode


GOALS = ("capture", "approach", "explore", "defend", "technology", "attack")
BOARD = 121


def residual(width):
    head = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 1))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


@torch.no_grad()
def features(model, rows):
    h, z = encode(model.core, rows, torch.device("cpu"))
    counts = [len(row["legal"]) for row in rows]
    moves = torch.tensor([mv for row in rows for mv in row["legal"]])
    owners = torch.arange(len(rows)).repeat_interleave(torch.tensor(counts))
    base = model.goal_free_inputs(h, z, moves, owners)
    orders, active = padded_orders([row["orders"] for row in rows], z.device)
    tech = torch.full(active.shape, -1)
    for i, row in enumerate(rows):
        codes = [-1 if code is None else code for code in row["tech_codes"]]
        tech[i, :len(codes)] = torch.tensor(codes, dtype=torch.long)
        if "active" in row:
            active[i, :len(row["active"])] &= torch.tensor(row["active"], dtype=torch.bool)
    kind, source, target = orders[owners].unbind(-1)
    source_move = moves[:, 1, None]
    destination = moves[:, 2, None]
    endpoint = torch.where(destination < BOARD, destination, source_move)

    def distance(a, b):
        return torch.maximum((a % 11 - b % 11).abs(), (a // 11 - b // 11).abs()).float()

    spatial = (kind != 4) & active[owners]
    source_match = (source == source_move) & spatial
    target_match = (target == endpoint) & spatial
    toward = (distance(source_move, target) - distance(endpoint, target)) * (source_move < BOARD)
    matching = torch.stack((source_match, target_match, spatial,
                            (tech[owners] == moves[:, 3, None]) & (moves[:, 0, None] == 8)), -1).float()
    location = torch.cat((matching, (toward / 4).unsqueeze(-1) * spatial.unsqueeze(-1)), -1)
    per_kind = F.one_hot(kind, len(GOALS)).float() * active[owners].unsqueeze(-1)
    relations = (per_kind.unsqueeze(-1) * location.unsqueeze(-2)).sum(1).flatten(1)
    goal_present = per_kind.sum(1)
    conditioned = model.policy_inputs(h, z, orders, active, z, moves, owners)
    context = conditioned[:, 3 * model.core.latent:3 * model.core.latent + model.order_count.embedding_dim]
    tail = base[:, 3 * model.core.latent + model.order_count.embedding_dim:]
    first, future = base[:, :model.core.latent], base[:, model.core.latent:2 * model.core.latent]
    x = torch.cat((first, future - first, tail, context, relations, goal_present), 1)
    return list(zip(x.split(counts), model.core.actor(base).flatten().split(counts), strict=True))


def log_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", compresslevel=2) as target:
            json.dump(data, target, allow_nan=False)
    else:
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def read_json(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as source:
            return json.load(source)
    return json.loads(path.read_text())


def labels(args):
    started = time.monotonic()
    edits = read_json(args.edits) if args.edits else []
    with engine(args) as call:
        start = call("adherence_panel", archive=str(args.archive), per_game=args.per_game, position=args.position,
                     goal_contract=args.method == "contract")
        replay_seconds = time.monotonic() - started
        rows = call("adherence_labels", method=args.method, edits=edits, cards=args.cards is not None)
    assert [row["id"] for row in start] == [row["id"] for row in rows]
    if {edit["root"] for edit in edits} - {row["id"] for row in rows}:
        raise ValueError("the review includes a root outside the replay panel")
    grade = lambda item: (item.get("held", 0), item["completed"], item["progress"])
    counts = Counter()
    kinds = Counter()
    positions = {}
    for row in rows:
        phase = positions.setdefault(row["position"], Counter())
        phase["roots"] += 1
        phase["end_turn"] += row["legal"][row["actual"]][0] == 10
        phase["has_active_goals"] += any(row["active"])
        if usable_label(row):
            counts["labeled_roots"] += 1
            phase["labeled_roots"] += 1
            kinds.update(GOALS[i] for i in {order[0] for order in row["orders"]})
        counts["decisions_considered"] += row["work"]
        reference = row["initial"] if args.method == "progress" else row["factual"]
        counts["improved_roots"] += bool(row["results"]) and max(
            grade(result) for _, result in row["results"]) > grade(reference)
        if row["review_control"] is not None:
            counts["reviewed"] += 1
            counts["review_legal"] += row["review_result"] is not None
            counts["review_improved"] += row["review_result"] is not None and (
                grade(row["review_result"]) > grade(row["review_control"]))
    if args.cards:
        # Select only training maps, from realized misses. The reviewer receives no search scores.
        eligible = [row for row in rows if row["seed"] % 5 and row["factual"]["completed"] < len(row["orders"])]
        rng = random.Random(158)
        rng.shuffle(eligible)
        panel = []
        seen = set()
        for kind in range(len(GOALS)):
            roots = [row for row in eligible if kind in {order[0] for order in row["orders"]}
                     and row["id"] not in seen][:args.cards_per_kind]
            panel.extend({"root": row["id"], "actual": row["actual"], **row["card"]} for row in roots)
            seen.update(row["id"] for row in roots)
        log_json(args.cards, panel)
    for row in rows:
        row.pop("card", None)
    log_json(args.output, rows)
    report = {"method": args.method, "roots": len(rows), "maps": len({row["seed"] for row in rows}),
              "seconds": time.monotonic() - started, "replay_seconds": replay_seconds,
              "label_types": dict(kinds), "positions": positions, **counts}
    log_json(args.output.with_suffix(".report.json"), report)
    print(json.dumps(report), flush=True)


def minibatch_loss(head, batch, reference=None):
    losses, coverage, regularization = [], [], []
    for x, anchor, positive, negative in batch:
        correction = head(x).flatten()
        scores = anchor + correction
        preferred = scores[positive]
        opposed = scores[negative]
        losses.append(torch.logsumexp(torch.cat((preferred, opposed)), 0) - torch.logsumexp(preferred, 0))
        coverage.append((preferred.max() > opposed.max()).float())
        delta = correction if reference is None else correction - reference(x).flatten()
        regularization.append(delta.square().mean())
    return torch.stack(losses).mean(), torch.stack(coverage).mean(), torch.stack(regularization).mean()


def usable_label(row):
    return row["positive"] and row["negative"] and any(row.get("active", [True]))


def matched_rows(rows, sampling):
    turns = {}
    for row in rows:
        turn = turns.setdefault(row["turn_id"], {})
        position = row["position"]
        if position in turn:
            raise ValueError(f"duplicate {position} sample in {row['turn_id']}")
        turn[position] = row
    result = []
    rng = random.Random(127)
    for validation in (False, True):
        matched = [turn for turn in turns.values()
                   if "first" in turn and len(turn) > 1 and (turn["first"]["seed"] % 5 == 0) == validation]
        rng.shuffle(matched)
        for i, turn in enumerate(matched):
            position = ("first", "middle", "late")[i % 3] if sampling == "matched-mixed" else "first"
            sample = turn.get(position)
            if sample is None:
                # This turn has exactly one informative later decision.
                sample = turn["late"] if position == "middle" else turn["middle"]
            result.append(sample)
    return result


def train(args):
    torch.manual_seed(476)
    rng = random.Random(1833)
    model, base = load_portfolio(args.checkpoint, torch.device("cpu"))
    rows = [row for path in (args.labels, *args.rehearsal)
            for row in read_json(path) if usable_label(row)]
    if args.sample != "all":
        rows = matched_rows(rows, args.sample)
    if not rows:
        raise ValueError("the label source provided no verified comparison")
    data = {}
    for start in range(0, len(rows), 48):
        group = rows[start:start + 48]
        inputs = features(model, group)
        for row, (x, anchor) in zip(group, inputs, strict=True):
            data[row["id"]] = (x, anchor, row["positive"], row["negative"])
    learning = [data[row["id"]] for row in rows if row["seed"] % 5]
    heldout = [data[row["id"]] for row in rows if row["seed"] % 5 == 0]
    if not learning:
        raise ValueError("the label source provided no training maps")
    inherited = set(base["train_seeds"])
    if args.resume_residual:
        head, prior = load_head(args.resume_residual, args.checkpoint)
        inherited.update(prior)
        head.train()
    else:
        head = residual(learning[0][0].size(1))
    reference = copy.deepcopy(head).eval().requires_grad_(False) if args.anchor_resume else None
    opt = torch.optim.AdamW(head.parameters(), lr=args.learning_rate)
    history = []
    holdout = []

    @torch.no_grad()
    def validate(step):
        sample = heldout or learning
        loss, hit, _ = minibatch_loss(head, sample)
        holdout.append({"update": step, "loss": loss.item(), "top_preference": hit.item()})

    validate(0)
    for step in range(1, args.updates + 1):
        batch = rng.sample(learning, min(16, len(learning)))
        loss, hit, drift = minibatch_loss(head, batch, reference)
        logged = checked_loss_value(loss + .08 * drift, step)
        opt.zero_grad(set_to_none=True)
        (loss + .08 * drift).backward()
        opt.step()
        history.append({"update": step, "loss": loss.item(), "objective": logged, "top_preference": hit.item()})
        if step % 20 == 0 or step == args.updates:
            validate(step)
    payload = {"schema": "portfolio-adherence-residual-v1", "state": head.state_dict(),
               "width": head[0].in_features, "base": str(args.checkpoint.resolve()),
               "train_seeds": sorted(inherited | {r["seed"] for r in rows if r["seed"] % 5})}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    report = {"training": history, "validation": holdout, "validation_uses_training": not heldout,
              "sampling": args.sample, "train_turns": sorted(row.get("turn_id", row["id"])
                    for row in rows if row["seed"] % 5),
              "train_positions": dict(Counter(row.get("position", "first")
                    for row in rows if row["seed"] % 5)),
              "train_roots": len(learning), "validation_roots": len(heldout), "updates": args.updates,
              "learning_rate": args.learning_rate}
    log_json(args.output.with_suffix(".json"), report)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("training", "train_turns")}), flush=True)


def summary(rows):
    outcomes = {kind: Counter() for kind in GOALS}
    intent = {kind: Counter() for kind in GOALS}
    contracts = {kind: Counter() for kind in GOALS}
    for row in rows:
        for kind, (initial, end) in zip(row["kinds"], row["outcomes"], strict=True):
            count = outcomes[GOALS[kind]]
            count["requires_action"] += not initial
            count["completed"] += not initial and end
            count["held"] += initial and end
            count["lost"] += initial and not end
        for order in row.get("intent", ()):
            count = intent[GOALS[order["kind"]]]
            count["requires_action"] += not order["initially_met"]
            count["completed"] += not order["initially_met"] and order["completed"]
            count["advanced"] += order["advanced"]
            count["lost"] += order["initially_met"] and not order["completed"]
        for order in row.get("contract") or ():
            count = contracts[GOALS[order["kind"]]]
            count[order["opportunity"]] += 1
            if order["opportunity"] != "eligible":
                continue
            count.update({key: int(value) for key, value in order["execution"].items()})
            for key in ("attacked_target", "maintained_garrison", "city_owned_at_end",
                        "city_owned_or_occupied_after_reply", "city_secure_after_reply"):
                if order[key] is not None:
                    count[key] += order[key]
    result = {"roots": len(rows), "goals": outcomes,
            "completed": sum(x["completed"] for x in outcomes.values()),
            "requires_action": sum(x["requires_action"] for x in outcomes.values()),
            "intent_goals": intent,
            "intent_completed": sum(x["completed"] for x in intent.values()),
            "intent_advanced": sum(x["advanced"] for x in intent.values()),
            "actions": sum(row["actions"] for row in rows),
            "lost": sum(x["lost"] for x in outcomes.values())}
    if any(contracts.values()):
        result["contract_by_goal"] = contracts
        result["contract_totals"] = sum(contracts.values(), Counter())
    return result


def witnesses(args):
    started = time.monotonic()
    with engine(args) as call:
        call("adherence_panel", archive=str(args.archive), per_game=args.per_game, position=args.position)
        rows = call("adherence_witnesses")
    counts = {kind: Counter() for kind in GOALS}
    joint_max = Counter()
    unresolved_pairs = []
    for row in rows:
        joint = [outcomes for _, outcomes in row["joint"]]
        focus = [outcomes for _, outcomes in row["focus"]]
        initial = row["initial_intent"]
        needed = [i for i, order in enumerate(initial) if not order["initially_met"]]
        held = [i for i, order in enumerate(initial) if order["initially_met"] and order["kind"] == 3]
        lines = [(legacy, intent) for legacy, intent in joint + focus
                 if all(intent[i]["completed"] for i in held)]
        if not lines:
            raise ValueError(f"{row['id']} needs at least the preserved current-board endpoint")
        observed = {i for i in needed if any(intent[i]["completed"] for _, intent in lines)}
        for i in needed:
            report = counts[GOALS[initial[i]["kind"]]]
            report["required"] += 1
            report["legacy_completed"] += any(legacy[i] for legacy, _ in lines)
            report["intent_completed"] += i in observed
            report["progress_only"] += i not in observed and any(intent[i]["advanced"] for _, intent in lines)
            for j in observed:
                if i < j and i in observed and not any(
                    intent[i]["completed"] and intent[j]["completed"] for _, intent in lines
                ):
                    unresolved_pairs.append({"root": row["id"], "orders": [row["orders"][i], row["orders"][j]]})
        joint_max["legacy"] += max(sum(legacy[i] for i in needed) for legacy, _ in lines)
        joint_max["intent"] += max(sum(intent[i]["completed"] for i in needed) for _, intent in lines)
        joint_max["intent_or_progress"] += max(
            sum(intent[i]["completed"] or intent[i]["advanced"] for i in needed) for _, intent in lines
        )
    report = {"roots": len(rows), "continuations": sum(len(r["joint"]) + len(r["focus"]) for r in rows),
              "by_goal": counts, "best_joint_totals": joint_max, "unresolved_pairs": unresolved_pairs,
              "seconds": time.monotonic() - started}
    log_json(args.output, {**report, "rows": rows})
    print(json.dumps({**report, "unresolved_pairs": len(unresolved_pairs)}), flush=True)


def load_head(path, base):
    arm = torch.load(path, weights_only=True, map_location="cpu")
    if base is not None and arm["base"] != str(base.resolve()):
        raise ValueError("the residual and baseline checkpoints disagree")
    head = residual(arm["width"])
    head.load_state_dict(arm["state"])
    return head.eval(), arm["train_seeds"]


def related_moves(row):
    active = [(order, code) for order, code, enabled in
              zip(row["orders"], row["tech_codes"], row["active"], strict=True) if enabled]
    relevant = []
    for action, source, destination, option in row["legal"]:
        endpoint = source if destination == BOARD else destination
        matching = any(
            (action == 8 and option == code) if kind == 4 else
            ((source == assigned or endpoint == target or (kind in (0, 3) and source == target))
             and source < BOARD)
            for (kind, assigned, target), code in active
        )
        relevant.append(matching or action == 10)
    return torch.tensor(relevant, dtype=torch.bool)


def actor_scores(head, x, base, row, scoped=False):
    if head is None or not any(row["active"]):
        return base
    correction = head(x).flatten()
    if scoped:
        correction = correction.masked_fill(~related_moves(row), 0)
    return base + correction


def trial_choices(model, head, rows, mask_goals=False, scoped=False):
    indices = [i for i, row in enumerate(rows) if not row["terminal"]]
    chosen = [None] * len(rows)
    for start in range(0, len(indices), 48):
        ids = indices[start:start + 48]
        observations = [rows[i] for i in ids]
        if mask_goals:
            observations = [{**row, "orders": [], "tech_codes": [], "active": []}
                            for row in observations]
        for i, (x, anchor) in zip(ids, features(model, observations), strict=True):
            chosen[i] = int(actor_scores(head, x, anchor, rows[i], scoped).argmax())
    return chosen


@torch.no_grad()
def corrections(args):
    started = time.monotonic()
    model, _ = load_portfolio(args.checkpoint, torch.device("cpu"))
    head, _ = load_head(args.residual, args.checkpoint)
    labels = []
    with engine(args) as call:
        rows = call("adherence_panel", archive=str(args.archive), per_game=args.per_game, position="first",
                    goal_contract=args.goal_contract)
        for _ in range(256):
            if all(row["terminal"] for row in rows):
                break
            choices = trial_choices(model, head, rows)
            labels.extend(call("adherence_corrections", choices=choices, preserve_reachable=args.preserve_reachable))
            rows = call("adherence_step", choices=choices)
    if not all(row["terminal"] for row in rows):
        raise ValueError("the correction rollout exceeded the action guard")
    log_json(args.output, labels)
    report = {"turns": len(rows), "judged_decisions": len(labels),
              "labeled_decisions": sum(bool(usable_label(row)) for row in labels),
              "labeled_disagreements": sum(bool(usable_label(row)) and row["actual"] in row["negative"]
                                          for row in labels),
              "seconds": time.monotonic() - started, "learner": str(args.residual),
              "focused_labels": dict(Counter(row["focus"] for row in labels if "focus" in row))}
    log_json(args.output.with_suffix(".report.json"), report)
    print(json.dumps(report), flush=True)


@torch.no_grad()
def ranking_test(args):
    model, base = load_portfolio(args.checkpoint, torch.device("cpu"))
    heads = {"baseline": (None, base["train_seeds"])}
    for path in args.residual:
        heads[path.stem] = load_head(path, args.checkpoint)
    rows = [row for row in read_json(args.labels) if usable_label(row)]
    seeds = {row["seed"] for row in rows}
    if any(seeds.intersection(trained) for _, trained in heads.values()):
        raise ValueError("the ranking test contains a training map")
    totals = {name: {} for name in heads}
    for start in range(0, len(rows), 48):
        batch = rows[start:start + 48]
        for row, (x, anchor) in zip(batch, features(model, batch), strict=True):
            pass_action = next((i for i, move in enumerate(row["legal"]) if move[0] == 10), None)
            outcomes = {i: grade["completed"] for i, grade in row["results"]}
            costly_pass = pass_action in outcomes and outcomes[pass_action] < max(outcomes.values())
            for name, (head, _) in heads.items():
                score = actor_scores(head, x, anchor, row)
                preferred, opposed = score[row["positive"]], score[row["negative"]]
                phase = totals[name].setdefault(row["position"], Counter())
                phase["roots"] += 1
                phase["preferred"] += (preferred.max() > opposed.max()).item()
                phase["loss_sum"] += (torch.logsumexp(torch.cat((preferred, opposed)), 0)
                                      - torch.logsumexp(preferred, 0)).item()
                phase["costly_pass_opportunities"] += costly_pass
                phase["costly_passes_chosen"] += costly_pass and int(score.argmax()) == pass_action
    log_json(args.output, totals)
    print(json.dumps(totals), flush=True)


@torch.no_grad()
def evaluate(args):
    model, payload = load_portfolio(args.checkpoint, torch.device("cpu"))
    heads = {"baseline": (None, payload["train_seeds"])}
    for path in args.residual:
        heads[path.stem] = load_head(path, args.checkpoint)
    reports = {}
    with engine(args) as call:
        for name, (head, trained) in heads.items():
            started = time.monotonic()
            rows = call("adherence_panel", archive=str(args.archive), per_game=args.per_game, position=args.position,
                        goal_contract=args.goal_contract, trace_contract=args.trace_contract)
            seeds = {int(row["id"].split(":")[0]) for row in rows}
            if seeds.intersection(trained):
                raise ValueError("whole-turn evaluation overlaps training maps")
            if name == "baseline":
                teacher = call("adherence_teacher")
                reports["goal_bound_strategist"] = {**summary(teacher), "rows": teacher}
            played = {row["id"]: [] for row in rows} if args.trace_contract else None
            for _ in range(256):
                if all(row["terminal"] for row in rows):
                    break
                choices = trial_choices(model, head, rows, name in args.mask_goals, scoped=args.scope_correction)
                if played is not None:
                    for row, choice in zip(rows, choices, strict=True):
                        if choice is not None:
                            context = row["contract_context"]
                            played[row["id"]].append({**context, "chosen": choice, "action": context["legal"][choice]})
                rows = call("adherence_step", choices=choices)
            if not all(row["terminal"] for row in rows):
                raise ValueError("adherence evaluation exceeded the guard")
            if played is not None:
                for row in rows:
                    row["played"] = played[row["id"]]
            reports[name] = {**summary(rows), "seconds": time.monotonic() - started, "rows": rows}
            print(json.dumps({name: {k: v for k, v in reports[name].items() if k != "rows"}}), flush=True)
    log_json(args.output, reports)


@torch.no_grad()
def arena(args):
    started = time.monotonic()
    seeds = [r["seed"] for r in read_json(args.seed_file)["seeds"][:args.games]]
    if not args.code_actor:
        model, _ = load_portfolio(args.checkpoint, torch.device("cpu"))
        head, trained = load_head(args.residual, args.checkpoint)
        if set(seeds).intersection(trained):
            raise ValueError("the arena contains a training map")
    with engine(args) as call:
        rows = call("start", arena=True, teacher_goals=True, adherence_arena=True, legacy_goals=True,
                    game_mode="domination",
                    turn_details=args.turn_details, goal_bound_opponent=args.goal_bound_opponent,
                    actor_audit=args.audit_actor, actor_audit_bound=args.audit_actor)
        for _ in range(256 * (args.turns + 1)):
            live = [i for i, row in enumerate(rows) if not row["terminal"]]
            if not live:
                break
            if args.code_actor:
                plans = [None] * len(rows)
                for i in live:
                    if not rows[i]["fresh"]:
                        raise ValueError("the code actor requires a fresh portfolio")
                    plans[i] = [] if args.without_orders else rows[i]["teacher_selected"]
                rows = call("execute", plans=plans)
                continue
            commands = [None] * len(rows)
            for start in range(0, len(live), 64):
                ids = live[start:start + 64]
                examples, plans = [], []
                for i in ids:
                    row = rows[i]
                    plan = row["teacher_selected"] if row["fresh"] else None
                    if plan is not None:
                        if args.without_orders:
                            plan = []
                        row = {**row, "orders": [row["candidates"][j] for j in plan],
                               "tech_codes": [row["tech_codes"][j] for j in plan],
                               "active": [True] * len(plan)}
                    plans.append(plan)
                    examples.append(row)
                for i, plan, row, (x, base) in zip(ids, plans, examples, features(model, examples), strict=True):
                    scores = actor_scores(head, x, base, row, args.scope_correction)
                    commands[i] = {"plan": plan, "action": int(scores.argmax())}
                    if args.audit_actor:
                        latent = model.core.latent
                        future = x[:, :latent] + x[:, latent:2 * latent]
                        values = model.core.value(future).tanh().flatten()
                        commands[i]["audit_scores"] = [scores.tolist(), values.tolist()]
            rows = call("step", commands=commands)
        if args.turn_details or args.audit_actor:
            rows = call("finish")
    if len(rows) != 2 * args.games or not all(row["terminal"] for row in rows):
        raise ValueError("the arena did not finish both seats")
    if {(row["seed"], row["seat"]) for row in rows} != {(seed, seat) for seed in seeds for seat in (1, 2)}:
        raise ValueError("the arena did not use the requested map seeds and seats")
    outcomes = [row["results"][row["seat"] - 1] for row in rows]
    report = {"games": len(rows), "wins": sum(x > 0 for x in outcomes), "scoped": args.scope_correction,
              "draws": sum(x == 0 for x in outcomes), "seconds": time.monotonic() - started,
              "planner": "empty" if args.without_orders else "strategist_portfolio",
              "actor": "bound_strategist" if args.code_actor else str(args.residual),
              "opponent": "strategist_portfolio_with_bound_actor" if args.goal_bound_opponent else args.opponent,
              "seed_file": str(args.seed_file), "max_turns": args.turns}
    print(json.dumps(report), flush=True)
    log_json(args.output, {**report, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    label = subs.add_parser("labels")
    label.add_argument("--method", choices=("progress", "search", "intent", "contract", "review"), required=True)
    label.add_argument("--edits", type=Path)
    label.add_argument("--cards", type=Path)
    label.add_argument("--cards-per-kind", type=int, default=5)
    fit = subs.add_parser("train")
    fit.add_argument("--labels", type=Path, required=True)
    fit.add_argument("--updates", type=int, default=80)
    fit.add_argument("--learning-rate", type=float, default=4e-4)
    fit.add_argument("--sample", choices=("all", "matched-first", "matched-mixed"), default="all")
    fit.add_argument("--rehearsal", nargs="*", type=Path, default=())
    fit.add_argument("--resume-residual", type=Path)
    fit.add_argument("--anchor-resume", action="store_true")
    evaluate_cli = subs.add_parser("evaluate")
    evaluate_cli.add_argument("--residual", nargs="+", type=Path, required=True)
    evaluate_cli.add_argument("--mask-goals", nargs="*", default=())
    evaluate_cli.add_argument("--trace-contract", action="store_true")
    rank_cli = subs.add_parser("rank-test")
    rank_cli.add_argument("--labels", type=Path, required=True)
    rank_cli.add_argument("--residual", nargs="+", type=Path, required=True)
    arena_cli = subs.add_parser("arena")
    actor = arena_cli.add_mutually_exclusive_group(required=True)
    actor.add_argument("--residual", type=Path)
    actor.add_argument("--code-actor", action="store_true")
    arena_cli.add_argument("--checkpoint", type=Path)
    arena_cli.add_argument("--seed-file", type=Path, required=True)
    arena_cli.add_argument("--without-orders", action="store_true")
    arena_cli.add_argument("--goal-bound-opponent", action="store_true")
    arena_cli.add_argument("--audit-actor", action="store_true")
    arena_cli.add_argument("--turn-details", action="store_true")
    for command in (evaluate_cli, arena_cli):
        command.add_argument("--scope-correction", action="store_true")
    witness_cli = subs.add_parser("witnesses")
    correction_cli = subs.add_parser("correct")
    correction_cli.add_argument("--residual", type=Path, required=True)
    correction_cli.add_argument("--preserve-reachable", action="store_true")
    for command in (evaluate_cli, correction_cli):
        command.add_argument("--goal-contract", action="store_true")
    for command in (label, evaluate_cli, arena_cli, witness_cli, correction_cli):
        command.add_argument("--engine", type=Path, required=True)
        command.add_argument("--games", type=int, required=True)
        command.add_argument("--seed", type=int, required=True)
        command.add_argument("--turns", type=int, default=30)
        command.add_argument("--workers", type=int, default=8)
        command.add_argument("--per-game", type=int, default=4)
        command.set_defaults(opponent="strategist", seed_file=None, data=None)
    arena_cli.add_argument("--opponent", choices=("strategist", "greedy"), default="strategist")
    for command in (label, evaluate_cli, witness_cli, correction_cli):
        command.add_argument("--archive", type=Path, required=True)
        command.add_argument("--position", choices=("first", "middle", "late", "all", "every"), default="first")
    for command in (fit, evaluate_cli, rank_cli, correction_cli):
        command.add_argument("--checkpoint", type=Path, required=True)
    for command in (label, fit, evaluate_cli, rank_cli, arena_cli, witness_cli, correction_cli):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train" and args.anchor_resume and not args.resume_residual:
        parser.error("--anchor-resume requires --resume-residual")
    if args.command == "train" and not (0 < args.learning_rate < float("inf")):
        parser.error("--learning-rate must be positive and finite")
    if args.command == "correct" and args.preserve_reachable and not args.goal_contract:
        parser.error("--preserve-reachable requires --goal-contract")
    if args.command == "evaluate" and args.trace_contract and (not args.goal_contract or args.position != "first"):
        parser.error("--trace-contract requires --goal-contract at turn starts")
    if args.command == "arena":
        if not args.code_actor and args.checkpoint is None:
            parser.error("the learned actor requires --checkpoint")
        if args.audit_actor and (args.code_actor or args.goal_bound_opponent or args.opponent != "strategist"):
            parser.error("--audit-actor requires a learned actor against plain Strategist")
        if args.goal_bound_opponent and args.opponent != "strategist":
            parser.error("--goal-bound-opponent requires --opponent strategist")
    torch.set_num_threads(4)
    {"labels": labels, "train": train, "evaluate": evaluate,
     "rank-test": ranking_test, "arena": arena, "witnesses": witnesses,
     "correct": corrections}[args.command](args)


if __name__ == "__main__":
    main()
