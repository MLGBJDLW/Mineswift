"""Replay wangyuanchuan2022/minesweeper_help's public C++ decide loop."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from .boards import PROTOCOLS, deal
from .protocol import test_range

COMMIT = "676223e8d4b1f41f00c8b9ac32b061e83f65919e"


def initialize(library):
    global engine
    os.environ.pop("MSW_DSTAR", None)
    spec = importlib.util.spec_from_file_location("mscore", library)
    if os.name == "nt" and shutil.which("g++"):
        with os.add_dll_directory(str(Path(shutil.which("g++")).parent)):
            engine = importlib.util.module_from_spec(spec)
    else:
        engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)


def play(item):
    seed, protocol = item
    field, _ = deal(seed, protocol)
    rows, cols = field.cfg.rows, field.cfg.cols
    view = np.zeros((rows+2, cols+2), np.int32)
    guesses = fallback = 0
    for _ in range(rows*cols):
        if field.won:
            return seed, "win", guesses, fallback
        # The opponent receives only the public, zero-padded board. Its
        # coordinates are one based and use x before y.
        view[1:-1,1:-1] = np.where(field.visible == -1, 9, field.visible).reshape(rows, cols)
        response = engine.decide(view, a=field.cfg.mines, w=cols, h=rows, is_play=True)
        if response["dstar"] != 256:
            raise RuntimeError("unexpected auto preset")
        certain = response["reason"] == "certain_safe"
        if certain:
            moves = response["tied"][:64]
        else:
            x,y = response["x"], response["y"]
            if x < 1 or y < 1:
                # The upstream batch entry uses the first unknown as its fallback.
                y,x = np.argwhere(view == 9)[0]
                fallback += 1
            moves = [(x,y)]
            guesses += 1
        advanced = False
        for x,y in moves:
            if not (1 <= x <= cols and 1 <= y <= rows):
                raise ValueError(f"invalid action on {seed}")
            c = (y-1)*cols+x-1
            if field.visible[c] != -1:
                continue
            advanced = True
            state = field.click(c)
            if state == "boom":
                return seed, "logic" if certain else "guess", guesses, fallback
            if state == "win":
                return seed, "win", guesses, fallback
        if not advanced:
            break
    return seed, "stuck", guesses, fallback


def run(args):
    folder = args.out/"pseq"
    folder.mkdir(parents=True, exist_ok=True)
    config = {"source": COMMIT, "library": hashlib.sha256(args.library.read_bytes()).hexdigest(),
              "protocol": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "preset":256}
    stamp = folder/"signature.json"
    if stamp.exists() and json.loads(stamp.read_bytes()) != config:
        raise ValueError("different C++ adapter or binary")
    stamp.write_text(json.dumps(config, indent=2), encoding="utf8")
    with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(args.library.resolve(),)) as workers:
        for mode in args.protocols:
            seeds = test_range(mode,"pseq") if not args.pilot else range(7_025_000, 7_025_000 + args.pilot)
            todo = []
            for k in range(0,len(seeds),512):
                block = seeds[k:k+512]
                path = folder/f"{mode}-{block.start}-{block.stop}.csv"
                if not path.exists():
                    todo.append((block,path))
            # Keep workers fed even when an unusually expensive position
            # delays completion of one of the earlier checkpoint blocks.
            batch = workers.map(play, ((s,mode) for block,_ in todo for s in block), chunksize=4)
            for block,path in todo:
                t = perf_counter()
                results = [next(batch) for _ in block]
                if [r[0] for r in results] != list(block):
                    raise ValueError("out of order or incomplete C++ results")
                with path.with_suffix(".tmp").open("w", encoding="ascii") as f:
                    for row in results:
                        print(*row, sep=",", file=f)
                path.with_suffix(".tmp").replace(path)
                print(mode, block.stop, round(perf_counter()-t,2),
                      Counter(r[1] for r in results) if args.pilot else len(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    run(p.parse_args())
