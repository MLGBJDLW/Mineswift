"""Evaluate intervention on bounded-risk candidates using disjoint posterior streams."""

import json
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from ms.frontier import native_player

from .branch_values import select


def jobs(engine, folder):
    for mode in ("modern", "classic", "random"):
        with np.load(folder / (mode + ".npz")) as d:
            data = dict(d)
        for idx in select(data, mode):
            if data["values"][idx, 0] <= 8192:
                continue
            seed, _, _, _, _, left, base, *_ = data["meta"][idx].tolist()
            key = data["cells"][idx].tobytes()
            locked = dict(engine.unavoidable(key, left))
            if not locked or base in locked or engine.links(key, left):
                continue
            candidates = sorted(locked, key=lambda c: (locked[c], c))[:4]
            yield seed, key, left, [base, *candidates]


def evaluate(engine, task):
    seed, public, left, arms = task
    key = int.from_bytes(sha256(b"matching-dev-1" + public).digest()[:8], "little")
    rows = []
    invalid = False
    for i, (n, strength) in enumerate(((128, 6), (128, 6), (384, 3))):
        risk, sums, missing = engine.compare_arms(public, left, arms, key ^ i, n, strength)
        r = np.asarray(risk)
        a = np.asarray(sums)
        if missing:
            invalid = True
        control = (a[:, 1] - 0.55 * a[:, 0]) / max(1, n - missing) + 0.55 * (1.0 - r)
        conditional = a[:, 1] / a[:, 0].clip(1) * (1.0 - r)
        rows.extend([control, conditional])
    return dict(
        seed=seed, cells=arms, risk=risk, invalid=invalid, forecasts=np.array(rows).tolist()
    )


def describe(records):
    valid = [r for r in records if not r["invalid"]]
    result = {"decisions": len(records), "scored": len(valid), "rules": {}}
    for name, indices in (
        ("plain", [0]),
        ("conditioned", [1]),
        ("both", [0, 2]),
        ("conditional256", [1, 3]),
    ):
        for threshold in (0.0, 0.003, 0.006, 0.01, 0.015, 0.02):
            changes = []
            for r in valid:
                values = np.asarray(r["forecasts"])
                scores = values[indices].mean(0)
                best = scores.argmax()
                if scores[best] > scores[0] + threshold:
                    changes.append(values[-2, best] - values[-2, 0])
            delta = np.asarray(changes)
            if len(delta):
                result["rules"][name + str(threshold)] = dict(
                    n=len(delta),
                    gain=float(delta.sum()),
                    se=float(delta.std() * np.sqrt(len(delta))),
                )
    return result


def run(args):
    engine = native_player(16, 30, weights=args.model)
    work = list(jobs(engine, args.data))
    print(len(work), "decisions", flush=True)
    records = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, record in enumerate(pool.map(lambda t: evaluate(engine, t), work, buffersize=16), 1):
            records.append(record)
            if i % 50 == 0 or i == len(work):
                summary = describe(records)
                print(i, len(work), summary["rules"].get("both0.0"), flush=True)
                args.out.write_text(json.dumps(summary, indent=2), encoding="utf8")
                args.out.with_suffix(".records").write_text(json.dumps(records), encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    run(p.parse_args())
