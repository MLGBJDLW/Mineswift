"""Locate the first different guess in open development traces only.

The engine replays deterministic closure. The independent simulator checks
that the competing player actually saw the same cells before its click.
Outcomes are for diagnosis. Never condition rollout labels on who won.
"""

import json
import math
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ms.frontier import native_player

from .boards import deal
from .develop import POOLS

META = (
    "seed",
    "won",
    "other_won",
    "same_observation",
    "turn",
    "left",
    "a",
    "b",
    "step",
    "hidden",
    "free",
    "components",
    "rank_a",
    "slate_a",
    "rank_b",
    "slate_b",
)
NUM = ("worlds", "risk_a", "risk_b", "min_risk", "estimate_a", "estimate_b")


def stream(traces, candidate, mode, count):
    start, limit = POOLS[mode]
    if count > limit or start + count >= 20_000_000:
        raise ValueError("outside development pool")
    with (
        (traces / (mode + ".trace")).open(encoding="ascii") as other,
        (candidate / (mode + ".csv")).open(encoding="ascii") as own,
    ):
        for seed in range(start, start + count):
            rid, rs, _, clicks = next(other).strip().split(",")
            oid, os, _, _, _, samples, choices = next(own).strip().split(",")
            if (int(rid), int(oid)) != (seed, seed):
                raise ValueError("different development seeds")
            yield (
                seed,
                mode,
                int(os),
                int(rs == "win"),
                int(samples),
                list(map(int, choices.split())),
                list(map(int, clicks.split())),
            )


def probe(engine, args):
    seed, mode, a, b, samples, choices, clicks = args
    field, first = deal(seed, mode)
    if samples < 0:
        return "limit", a, b
    try:
        result = engine.first_difference(
            first, np.flatnonzero(field.mines).tolist(), choices, clicks
        )
    except RuntimeError as exc:
        if "enumeration budget" not in str(exc):
            raise
        return "limit", a, b
    if result is None:
        return "same", a, b
    board, ids, values, features = result
    step = ids[4]
    for c in clicks[1:step]:
        if field.click(c) in ("noop", "boom"):
            raise ValueError("invalid trace prefix")
    cells = np.frombuffer(bytes(board), np.int8)
    public = np.where(cells < 0, -1, cells)
    observed = field.observation().reshape(-1)
    if np.any((observed >= 0) & (public != observed)):
        raise ValueError("prefix contradicts public observation")
    same = int(np.array_equal(public, observed))
    return "branch", a, b, (cells, [seed, a, b, same, *ids], values, features)


def grouping(data):
    vals = {k: v for k, v in zip(META, data["meta"].T)}
    vals.update(zip(NUM, data["values"].T))
    equal = vals["same_observation"] == 1
    risk = vals["risk_b"] - vals["risk_a"]
    w = vals["worlds"]
    n = vals["hidden"]
    x = data["x"]
    sets = {
        "all": np.ones(len(equal), bool),
        "matching": equal,
        "other_saw_less": ~equal,
        "tiny": w <= 4096,
        "later": (w > 4096) & (n <= 80),
        "middle": (n > 80) & (n <= 320),
        "early": (n > 320) & (n <= 470),
        "opening": n > 470,
        "other_risk_higher": risk > 1e-8,
        "other_risk_lower": risk < -1e-8,
        "equal_risk": np.abs(risk) <= 1e-8,
        "both_in_slate": (vals["slate_a"] > 0) & (vals["slate_b"] > 0),
        "excluded_from_slate": (vals["slate_b"] == 0) & (vals["rank_b"] > 0),
        "outside_pool": vals["rank_b"] == 0,
        "other_unconstrained": x[:, 1, 26] == 1,
        "our_unconstrained": x[:, 0, 26] == 1,
    }
    delta = vals["won"] - vals["other_won"]
    rows = {}
    for key, select in sets.items():
        if key not in ("all", "other_saw_less"):
            select = select & equal
        if not select.any():
            continue
        change = delta[select]
        rows[key] = {
            "count": int(select.sum()),
            "only_candidate": int((change > 0).sum()),
            "only_reference": int((change < 0).sum()),
            "gain": int(change.sum()),
            "se_games": round(float(change.std() * math.sqrt(len(change))), 2),
        }
    return rows


def run(args):
    engine = native_player(16, 30, weights=args.model)
    args.out.mkdir(exist_ok=True, parents=True)
    for mode in args.protocols:
        cases = []
        counts = Counter()
        with ThreadPoolExecutor(args.jobs) as pool:
            for i, result in enumerate(
                pool.map(
                    lambda t: probe(engine, t),
                    stream(args.traces, args.games, mode, args.n),
                    buffersize=128,
                ),
                start=1,
            ):
                tag, a, b, *value = result
                counts[tag] += 1
                counts["wins"] += a
                counts["other_wins"] += b
                if tag == "branch":
                    cases.append(value[0])
                elif a != b:
                    counts["unaligned_outcome"] += 1
                if i % 4096 == 0:
                    print(mode, i, counts, flush=True)
        if not cases:
            raise ValueError("no decisions to diagnose")
        cells, meta, values, x = zip(*cases)
        data = dict(
            cells=np.array(cells, np.int8),
            meta=np.array(meta, np.int32),
            values=np.array(values, np.float64),
            x=np.array(x, np.float32),
        )
        path = args.out / (mode + ".npz")
        np.savez(path, **data)
        summary = dict(games=args.n, totals=counts, groups=grouping(data))
        path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        print(mode, counts, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path)
    p.add_argument("games", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=24576)
    p.add_argument("--protocols", nargs="+", choices=POOLS, default=list(POOLS))
    p.add_argument("--jobs", type=int, default=3)
    run(p.parse_args())
