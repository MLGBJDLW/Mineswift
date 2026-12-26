"""Generate paired, public counterfactual examples for the frontier policy."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ms.native import core
from .boards import deal

# At most one position per deal. All action labels come from freshly sampled
# posterior completions independent of the minefield used to reach the position.
MODES = ("modern", "classic", "random", "modern")


def batch(seeds, engine, args):
    games = []
    for seed in seeds:
        field, first = deal(seed, MODES[seed % len(MODES)])
        games.append((first, np.flatnonzero(field.mines).tolist(), seed ^ 0x174E12F37A1F282B))
    positions = engine.collect(games, args.draws, args.arms, args.strength)
    return [(seed, record) for seed, record in zip(seeds, positions, strict=True) if record is not None]


def save(path, samples):
    seeds, boards, left, offsets, ids, features, labels, drops = [], [], [], [0], [], [], [], []
    for seed, (board, budget, arms, vectors, outcomes, dropped) in samples:
        seeds.append(seed)
        boards.append(np.frombuffer(board, dtype=np.int8))
        left.append(budget)
        offsets.append(offsets[-1]+len(arms))
        ids.extend(arms)
        features.extend(vectors)
        labels.extend(outcomes)
        drops.append(dropped)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, seed=np.array(seeds, np.int32), cells=np.array(boards, np.int8),
                            left=np.array(left, np.int16), offsets=np.array(offsets, np.int32),
                            choices=np.array(ids, np.int16), x=np.array(features, np.float32),
                            y=np.array(labels, np.float32), dropped=np.array(drops, np.int16))
    temp.replace(path)
    return len(ids), sum(drops)


def main(args):
    if not (8_000_000 <= args.start < args.start + args.games <= 20_000_000):
        raise ValueError("reserved training range exceeded")
    args.out.mkdir(parents=True, exist_ok=True)
    engine = core.Frontier(16, 30)
    if args.prior:
        prior = json.loads(args.prior.read_bytes())
        if prior["features"] != engine.features():
            raise ValueError("prior input mismatch")
        engine.set_model(prior["mean"],prior["std"],prior["nets"])
    binary = Path(getattr(core, "_mineswift_core", core).__file__)
    metadata = dict(first=args.start, games=args.games, modes=MODES, draws=args.draws, arms=args.arms,
                    strength=args.strength, chunk=args.chunk, features=engine.features(), metrics=engine.metrics(),
                    native=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.prior:
        metadata["prior"] = hashlib.sha256(args.prior.read_bytes()).hexdigest()
    signature = args.out / "config.json"
    frozen = json.dumps(metadata, indent=2)
    if signature.exists() and signature.read_text(encoding="utf8") != frozen:
        raise ValueError("different teacher or sampling settings in this folder")
    signature.write_text(frozen, encoding="utf8")
    with ThreadPoolExecutor(args.jobs) as pool:
        for first in range(args.start, args.start + args.games, args.chunk):
            stop = min(first + args.chunk, args.start + args.games)
            path = args.out / f"{first:08d}-{stop:08d}.npz"
            if path.exists():
                continue
            t = time.perf_counter()
            batches = [range(i, min(i+8, stop)) for i in range(first, stop, 8)]
            rows = [r for group in pool.map(lambda s: batch(s, engine, args), batches) for r in group]
            ids, dropped = save(path, rows)
            print(stop, len(rows), "positions", ids, "actions", dropped, "incomplete draws",
                  round(time.perf_counter()-t, 2), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=8_000_000)
    p.add_argument("--games", type=int, default=200_000)
    p.add_argument("--arms", type=int, default=6)
    p.add_argument("--draws", type=int, default=64)
    p.add_argument("--strength", type=int, default=1)
    p.add_argument("--prior", type=Path)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--chunk", type=int, default=1000)
    main(p.parse_args())
