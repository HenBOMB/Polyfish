"""Deterministic opening elimination and global beam over a lazy transition interface."""

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, isfinite

Action = tuple[int, int, int, int]
Path = tuple[Action, ...]


@dataclass(frozen=True)
class Value:
    strength: float
    # None means EndTurn has not been offered. No descendant goal key is propagated.
    goal: int | None = None

    def __post_init__(self):
        if not isfinite(self.strength):
            raise ValueError("nonfinite strength")


@dataclass(frozen=True)
class Result:
    plan: Path | None
    evaluated: tuple[Path, ...]
    survivors: tuple[int, ...]
    allocations: tuple[tuple[int, ...], ...]


def rank(path, values):
    v = values[path]
    return (-(v.goal if v.goal is not None else -1), -v.strength, path)


def interleave(queues, cap):
    """Equal shares, redistributing only when a queue is exhausted."""
    picks = []
    waiting = deque(deque(q) for q in queues if q)
    while waiting and len(picks) < cap:
        q = waiting.popleft()
        picks.append(q.popleft())
        if q:
            waiting.append(q)
    return picks


def search(
    children: Callable[[Path], list[Action]],
    evaluate: Callable[[Path], Value],
    cap: int,
    method: str,
    width: int = 4,
    stop: Value | None = None,
) -> Result:
    """Charge each distinct predicted edge once. EndTurn reuses its parent's forecast."""
    if method not in ("beam", "half", "third") or width < 1:
        raise ValueError("unknown schedule or invalid width")

    def proposals(p):
        return [p + (action,) for action in sorted(set(children(p)))]

    opens = proposals(())
    if not opens or cap < len(opens):
        raise ValueError("budget must cover every opening")
    values = {p: evaluate(p) for p in opens}
    frontier = opens
    survivors = []
    shares = []
    while frontier and len(values) < cap:
        groups = defaultdict(list)
        for p in sorted(frontier, key=lambda a: rank(a, values)):
            if children(p):
                groups[p[0]].append(p)
        if not groups:
            break

        remaining = min(cap - len(values), max(width, len(opens)))
        survivors.append(len(groups))
        if method == "beam":
            parents = sorted(
                (p for group in groups.values() for p in group),
                key=lambda p: rank(p, values),
            )[:width]
            queues = [proposals(p) for p in parents]
            batch = interleave(queues, remaining)
        else:
            # One equal expansion quota before pruning, then widen the surviving openings.
            keep = len(groups)
            if shares and keep > 1:
                keep -= keep // 2 if method == "half" else ceil(keep / 3)
            active = sorted(groups, key=lambda a: rank(groups[a][0], values))[:keep]
            queues = [[q for p in groups[a] for q in proposals(p)] for a in active]
            batch = interleave(queues, remaining)
        shares.append(tuple(sum(p[0] == a for p in batch) for a in sorted(groups)))
        if not batch:
            break
        for p in batch:
            if p in values:
                raise ValueError("duplicate edge")
            values[p] = evaluate(p)
        frontier = batch

    complete = [p for p, v in values.items() if v.goal is not None]
    if stop is not None:
        if stop.goal is None:
            raise ValueError("unscored EndTurn")
        values[()] = stop
        complete.append(())
    pick = min(complete, key=lambda p: rank(p, values), default=None)
    values.pop((), None)
    return Result(pick, tuple(values), tuple(survivors), tuple(shares))
