"""Separate larger-sample check of the two nonstandard large classic profiles."""

import gzip
import json
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.frontier import WEIGHTS
from ms.native import core

from .compare import adjust_holm, paired
from .shape_arena import CASES, batch, digest

CASES_EXTRA = {"large": range(12_800_000, 12_816_384), "portrait": range(12_850_000, 12_854_096)}


def play(task):
    name, seeds = task
    current = batch((name, seeds, WEIGHTS, False))
    prior = batch((name, seeds, None, False))
    for seed, a, b in zip(seeds, current, prior, strict=True):
        if a[0] != seed or b[0] != seed:
            raise ValueError("misaligned games")
    return [(a[0], a[1], b[1], *a[2:]) for a, b in zip(current, prior, strict=True)]


def run(args):
    args.cache.mkdir(exist_ok=True, parents=True)
    stamp = args.cache / "manifest.json"
    cfg = dict(
        checkpoint=digest(WEIGHTS),
        native=digest(Path(getattr(core, "_mineswift_core", core).__file__)),
        scripts={
            name: digest(Path(__file__).with_name(name))
            for name in ("variants.py", "shape_arena.py", "size_check.py")
        },
        numpy=np.__version__,
    )
    if stamp.exists() and cfg != json.loads(stamp.read_bytes()):
        raise ValueError("new settings cannot change the existing sequence")
    stamp.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    report = {}
    data = {}
    with ProcessPoolExecutor(args.jobs) as workers:
        for name, region in CASES_EXTRA.items():
            dest = args.cache / f"{name}.csv"
            if dest.is_file():
                sofar = dest.read_text(encoding="ascii").splitlines()
                if [int(s.split(",")[0]) for s in sofar] != list(region[: len(sofar)]):
                    raise ValueError("wrong prefix")
            else:
                sofar = []
            steps = [(name, region[j : j + 8]) for j in range(len(sofar), len(region), 8)]
            now = perf_counter()
            n = len(sofar)
            with dest.open("a", encoding="ascii") as output:
                for group in workers.map(play, steps, buffersize=32):
                    for row in group:
                        print(*row, sep=",", file=output)
                    n += len(group)
                    if n % 512 == 0:
                        output.flush()
                        print(name, n, round(perf_counter() - now, 2), "s", flush=True)
            mat = np.loadtxt(dest, delimiter=",", dtype=np.int64, ndmin=2)
            if mat.shape != (len(region), 6) or not np.array_equal(mat[:, 0], np.asarray(region)):
                raise ValueError("wrong result count")
            if np.any((mat[:, 1:3] < 0) | (mat[:, 1:3] > 1)):
                raise ValueError("unresolved board")
            data[name] = mat
            single = mat[:, 0] % 4 == 0
            report[name] = dict(
                first=region.start,
                last=region.stop - 1,
                board=CASES[name],
                comparison=paired(mat[:, 1], mat[:, 2]),
                single=paired(mat[single, 1], mat[single, 2]),
                zero=paired(mat[~single, 1], mat[~single, 2]),
                limits=int(mat[:, 3].sum()),
                replays=int(mat[:, 4].sum()),
                fallbacks=int(mat[:, 5].sum()),
                sha256=digest(dest),
            )
            print(name, report[name]["comparison"], flush=True)
    adjust_holm([entry["comparison"] for entry in report.values()])
    trace = args.out.with_suffix(".csv.gz")
    with trace.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as g:
        g.write(b"profile,seed,final,previous,limit,replayed,fallbacks\n")
        for name, x in data.items():
            for row in x.tolist():
                g.write((name + "," + ",".join(map(str, row)) + "\n").encode("ascii"))
    summary = dict(
        settings=cfg,
        profiles=report,
        trace=trace.name,
        sha256=sha256(trace.read_bytes()).hexdigest(),
    )
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    run(p.parse_args())
