"""Time and fingerprint posterior simulations on fixed development positions."""

import hashlib
import json
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ms.native import core


def examples(path, count):
    items = []
    for part in sorted(path.glob("*.npz")):
        with np.load(part) as z:
            arrays = dict(z)
        for i, s in enumerate(arrays["seed"]):
            if int(s) >= 20_000_000:
                raise ValueError("training positions only")
            a, b = arrays["offsets"][i : i + 2]
            items.append(
                (
                    arrays["cells"][i].tobytes(),
                    int(arrays["left"][i]),
                    arrays["choices"][a : min(b, a + 3)].tolist(),
                    int(s) ^ 702941,
                )
            )
            if len(items) == count:
                return items
    raise ValueError("not enough paired states")


def run(args):
    player = core.Frontier(16, 30)
    items = examples(args.data, args.count)
    if args.prior:
        model = json.loads(args.prior.read_bytes())
        player.set_model(model["mean"], model["std"], model["nets"])
    digest = hashlib.sha256()
    timings = []
    started = time.thread_time()
    for data in items:
        t = time.thread_time()
        observed = player.compare_arms(*data, args.draws, args.strength)
        timings.append(time.thread_time() - t)
        digest.update(repr(observed).encode("utf8"))
    result = dict(
        samples=args.count,
        draws=args.draws,
        strength=args.strength,
        hash=digest.hexdigest(),
        seconds=time.thread_time() - started,
        quantiles_ms=(np.quantile(timings, [0.5, 0.9, 0.95, 0.99, 1]) * 1000).tolist(),
    )
    print(json.dumps(result), flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=384)
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--strength", type=int, default=6)
    p.add_argument("--prior", type=Path)
    run(p.parse_args())
