"""Bound unique recursive transitions per tied goal tier, keeping full paths intact."""

from collections import Counter


def check_limit(limit):
    if type(limit) is not int or limit < 10:
        raise ValueError("the cap must fit a full ten-action path")


def select(lines, limit):
    """Retain the compact winner, cover distinct openings, then refill in prior order."""
    if sum(line["n"] for line in lines) <= limit:
        return range(len(lines))
    choices = []
    rest = []
    openings = set()
    for i, line in enumerate(lines):
        action = line["path"][0]
        if action in openings:
            rest.append(i)
        else:
            choices.append(i)
            openings.add(action)
    edges = set()
    kept = []
    for i in choices + rest:
        line = lines[i]
        path = tuple(line["path"][: line["n"]])
        n = len(path)
        # An existing prefix implies all its ancestors are present.
        while n and path[:n] not in edges:
            n -= 1
        if len(edges) + len(path) - n <= limit:
            kept.append(i)
            for k in range(n + 1, len(path) + 1):
                edges.add(path[:k])
    return sorted(kept)


def restrict(row, limit, burst):
    lines = row["lines"]
    ids = select(lines, limit)
    if len(ids) == len(lines):
        return row, ids
    chosen = [lines[i] for i in ids]
    if not any(l["n"] for l in chosen) or all(
        l["path"][:burst] == chosen[0]["path"][:burst] for l in chosen[1:]
    ):
        return None, [0]
    return {"packed": row["packed"], "tie": len(ids), "lines": chosen}, ids


class EdgeBudget:
    def __init__(self, engine, limit, cfg):
        check_limit(limit)
        if (
            cfg.get("adaptive") is not None
            or not cfg.get("binary")
            or not cfg.get("rerank")
        ):
            raise ValueError("a budget needs binary, fixed-commitment reranking")
        self.burst = cfg["burst"]
        if not 1 <= self.burst <= 10:
            raise ValueError("invalid commitment")
        self.engine = engine
        self.limit = limit
        self.stats = Counter()

    def choose(self, rows, *, with_scores=False):
        if with_scores:
            raise ValueError("partial candidates cannot supply full scores")
        active, target = [], []
        picks = [0] * len(rows)
        cut = total = 0
        for i, row in enumerate(rows):
            if row["tie"] != len(row["lines"]) or not row["tie"]:
                raise ValueError("expected only the best goal tier")
            limited, ids = restrict(row, self.limit, self.burst)
            total += row["tie"]
            cut += int(len(ids) != row["tie"])
            if limited is not None:
                active.append(limited)
                target.append((i, ids))
        self.stats.update(
            eligible=len(rows),
            limited=cut,
            bypassed=len(rows) - len(active),
            offered=total,
        )
        if active:
            for (i, ids), j in zip(target, self.engine.choose(active), strict=True):
                picks[i] = ids[j]
        return picks

    def report(self):
        info = self.engine.report()
        if info["roots"] + self.stats["bypassed"] != self.stats["eligible"]:
            raise ValueError("lost rerank requests")
        if sum(info["steps"].values()) > self.limit * info["roots"]:
            raise ValueError("exceeded forecast budget")
        info["budget"] = {"cap": self.limit, **self.stats}
        return info
