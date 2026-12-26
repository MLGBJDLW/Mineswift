"""Compare exact residual scores with prior exact certificates and older guesses."""

import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.native import core

EDGES = [32, 128, 512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 250000]


def run(args):
    player = core.Frontier(16, 30)
    stats = defaultdict(list)
    results = []
    for path in sorted(args.source.glob("*.npz")):
        with np.load(path) as package:
            data = dict(package)
        if np.max(data["seed"]) >= 20_000_000:
            raise ValueError("not in development range")
        for low, high in zip(EDGES, EDGES[1:]):
            sel = (data["worlds"] > low) & (data["worlds"] <= high)
            if args.unproved:
                sel &= data["wins"] == 0
            for i in np.flatnonzero(sel)[: args.n]:
                t = perf_counter()
                record = player.end_review(
                    data["cells"][i].tobytes(),
                    int(data["left"][i]),
                    int(data["choice"][i]),
                    args.work,
                )
                elapsed = perf_counter() - t
                count = int(data["worlds"][i])
                prior = int(data["wins"][i])
                if record is not None:
                    best, old, new, used, *rest = record
                    complete = not rest or bool(rest[0])
                    if prior and (old != prior or new != prior):
                        raise AssertionError(
                            f"exact value mismatch at {data['seed'][i]}: {old},{new},{prior}"
                        )
                    gain = (new - old) / count
                else:
                    best = old = new = used = -1
                    complete = False
                    gain = 0.0
                results.append(
                    [
                        int(data["seed"][i]),
                        int(data["turn"][i]),
                        prior,
                        count,
                        best,
                        old,
                        new,
                        used,
                        elapsed,
                    ]
                )
                stats[high].append((float(complete), float(prior > 0), gain, elapsed))
            if len(stats[high]):
                m = np.array(stats[high])
                if path == sorted(args.source.glob("*.npz"))[0]:
                    print(
                        high,
                        len(m),
                        m[:, 0].sum(),
                        "prior",
                        m[:, 1].sum(),
                        "changed",
                        int((m[:, 2] > 0).sum()),
                        "gain",
                        round(m[:, 2].sum(), 3),
                        "ms",
                        round(1000 * m[:, 3].mean(), 2),
                        flush=True,
                    )
    if not results:
        raise ValueError("no completed development batches available")
    report = {}
    for key, rows in stats.items():
        if not rows:
            continue
        m = np.array(rows)
        report[key] = dict(
            n=len(rows),
            proved=int(m[:, 0].sum()),
            both=int((m[:, 0] * m[:, 1]).sum()),
            prior=int(m[:, 1].sum()),
            improved=int((m[:, 2] > 0).sum()),
            gain=float(m[:, 2].sum()),
            total_seconds=float(m[:, 3].sum()),
            p95=float(np.quantile(m[:, 3], 0.95)),
        )
    print(
        "checked",
        len(results),
        "improvements",
        sum(r["improved"] for r in report.values()),
        flush=True,
    )
    args.out.write_text(json.dumps(report, indent=2), encoding="ascii")
    np.savez(args.out.with_suffix(".npz"), games=results)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--work", type=int, default=3_000_000)
    p.add_argument("--unproved", action="store_true")
    run(p.parse_args())
