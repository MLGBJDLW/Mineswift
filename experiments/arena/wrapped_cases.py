"""Evaluate all periodic neighbor rules via application decisions, with and without a logic guarantee.

The playable samples use an independent solver/generator for solvability with
our exported adjacency matrix. The second set simply draws mines uniformly
outside a protected first neighborhood. Only the second set may need guesses.
"""

import gzip
import json
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ms import wrapping
from ms.engine import Config, Minefield
from ms.frontier import SHAPE_WEIGHTS
from ms.policy import ExactSolverPolicy
from ms.solver import Solver
from ms.topology import POLYGONS, RULES
from ms.wrapping import board_offsets, periodic_policy

from .compare import paired
from .generated_logic import ARCHIVE, URL, build, cases

CASES = {
    "classic": ("classic", 12, 16, 36),
    "orthogonal": ("orthogonal", 12, 16, 28),
    **{kind: (kind, 12, 16, 36 if spec.hexagon else 29) for kind, spec in POLYGONS.items()},
}


def uniform(spec, first_seed, n):
    kind, h, w, mine_count = spec
    offsets = board_offsets(kind, h, w, True)
    for seed in range(first_seed, first_seed + n):
        rng = np.random.default_rng(seed)
        start = int(rng.integers(h * w))
        field = Minefield(Config(h, w, mine_count), rng, offsets=offsets)
        field.click(start)
        yield seed, start, np.flatnonzero(field.mines).tolist()


def solve(spec, seed, opening, indices, *, model=True, logic=False):
    kind, h, w, mine_count = spec
    offsets = board_offsets(kind, h, w, True)
    field = Minefield(Config(h, w, mine_count), np.random.default_rng(0), offsets=offsets)
    truth = np.zeros(h * w, bool)
    truth[indices] = True
    field.load(truth)
    if field.click(opening) not in ("ok", "win") or field.visible[opening] != 0:
        raise AssertionError("bad opening")
    if model:
        agent = periodic_policy(seed, kind, (h, w), "frontier")
        if agent.name != "frontier_search":
            raise AssertionError("missing native graph solver")
    else:
        agent = ExactSolverPolicy(seed)
        agent.solver = Solver(seed=seed, max_nodes=None, offsets=offsets)
    result = Counter()
    while not field.exploded and not field.won:
        move = agent.act(field.board())
        if move.kind not in ("guess", "flag", "open") or not move.cells:
            raise AssertionError(f"missing action for seed {seed}")
        if move.kind == "guess" and logic:
            raise AssertionError(f"no logical proof found for seed {seed}")
        changed = False
        for y, x in move.cells:
            idx = y * w + x
            if not (0 <= y < h and 0 <= x < w):
                raise AssertionError("invalid target")
            if field.visible[idx] >= 0 and move.kind == "open":
                continue
            if field.visible[idx] != -1:
                raise AssertionError("not a hidden cell")
            if move.kind == "flag":
                if not truth[idx]:
                    raise AssertionError("marked a safe cell as a mine")
                field.flag(idx)
            else:
                if field.click(idx) == "boom" and move.kind != "guess":
                    raise AssertionError("invalid safety proof")
            result[move.kind] += 1
            changed = True
            if field.exploded or field.won:
                break
        result["turns"] += 1
        if not changed or result["turns"] > h * w:
            raise AssertionError("stalled game")
    result.update(games=1, won=int(field.won), fallbacks=getattr(agent, "fallbacks", 0))
    return result


def run(args, exe):
    if not 0 < args.n <= 5000:
        raise ValueError("invalid number of games per topology")
    stamp = sha256()
    ledger = args.out.with_suffix(".csv.gz")
    details = {}
    overall = []
    logic = args.source == "logic"
    with (
        ledger.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as stream,
    ):
        stream.write(b"kind,seed,first,won,guesses,flags,opens,reference_won\n")
        for kind in args.kinds:
            begin = perf_counter()
            spec = CASES[kind]
            offset = (
                (17_500_000 if logic else 17_600_000)
                + RULES.index(kind) * 10000
                + (5000 if args.pilot else 0)
            )
            trials = Counter()
            scores = []
            for delta in range(0, args.n, 32):
                length = min(32, args.n - delta)
                deals = (
                    cases(exe, spec, offset + delta, length, args.timeout, wrapped=True)
                    if logic
                    else uniform(spec, offset + delta, length)
                )
                for key, first, layout in deals:
                    stamp.update(json.dumps((kind, key, first, layout)).encode())
                    test = solve(spec, key, first, layout, logic=logic)
                    trials.update(test)
                    if logic:
                        rival = ""
                    else:
                        rival = solve(spec, key, first, layout, model=False)["won"]
                        scores.append((test["won"], rival))
                    stream.write(
                        f"{kind},{key},{first},{test['won']},{test['guess']},{test['flag']},{test['open']},{rival}\n".encode()
                    )
                if (delta + length) % 128 == 0 or delta + length == args.n:
                    print(kind, trials, round(perf_counter() - begin, 2), flush=True)
            details[kind] = dict(profile=spec, first_seed=offset, model=trials)
            if scores:
                details[kind]["vs_minimum_risk"] = paired(*zip(*scores))
                overall += scores
    info = dict(
        source=args.source,
        counts=details,
        ledger=ledger.name,
        sha256=sha256(ledger.read_bytes()).hexdigest(),
        model=sha256(SHAPE_WEIGHTS.read_bytes()).hexdigest(),
        layouts=stamp.hexdigest(),
        graph=sha256(Path(wrapping.__file__).read_bytes()).hexdigest(),
    )
    if logic:
        info.update(generator=URL, archive=ARCHIVE)
    if overall:
        info["total_vs_minimum_risk"] = paired(*zip(*overall))
    args.out.write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", choices=["logic", "uniform"])
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--kinds", choices=CASES, nargs="+", default=list(CASES))
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if args.source == "logic":
        if args.archive is None:
            p.error("the logic test needs --archive")
        with TemporaryDirectory(dir=args.archive.parent) as path:
            run(args, build(args.archive, Path(path)))
    else:
        run(args, None)
