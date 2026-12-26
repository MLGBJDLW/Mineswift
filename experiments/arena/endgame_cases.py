"""Extract endgame decisions from a development pool, independent of results."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.frontier import native_player

from .boards import deal
from .develop import POOLS


def observe(engine, job):
    mode, seed, line = job
    code, _, _, _, _, tries, turns = line.split(",")
    if int(code) != seed:
        raise ValueError("unexpected seed")
    if int(tries) < 0:
        return []
    board, first = deal(seed, mode)
    steps = list(map(int, turns.split()))
    return [
        (seed, *row)
        for row in engine.end_states(first, np.flatnonzero(board.mines).tolist(), steps, 250_000)
    ]


def run(args):
    engine = native_player(16, 30, weights=args.model)
    args.out.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        for mode, (start, limit) in POOLS.items():
            if args.n > limit:
                raise ValueError("outside development region")
            data = (args.source / f"{mode}.csv").read_text().splitlines()[: args.n]
            tasks = [(mode, start + i, row) for i, row in enumerate(data)]
            if len(tasks) != args.n:
                raise ValueError("not enough games")
            records = []
            t = perf_counter()
            for k, items in enumerate(
                pool.map(lambda job: observe(engine, job), tasks, buffersize=128), 1
            ):
                records.extend(items)
                if not k % 8192:
                    print(mode, k, len(records), round(perf_counter() - t, 2), flush=True)
            seed, public, turn, left, choice, n, risk, hidden, wins = zip(*records)
            cells = np.frombuffer(b"".join(public), np.int8).reshape(len(seed), 480)
            np.savez(
                args.out / f"{mode}.npz",
                seed=seed,
                cells=cells,
                turn=turn,
                left=left,
                choice=choice,
                worlds=n,
                risk=risk,
                hidden=hidden,
                wins=wins,
            )
            n = np.asarray(n)
            edges = [32, 128, 512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 250000]
            for low, hi in zip(edges, edges[1:]):
                mask = (n > low) & (n <= hi)
                print(
                    mode,
                    hi,
                    int(mask.sum()),
                    int((np.asarray(wins)[mask] > 0).sum()),
                    int(np.median(np.asarray(hidden)[mask])) if mask.any() else None,
                    flush=True,
                )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--n", type=int, default=24576)
    run(p.parse_args())
