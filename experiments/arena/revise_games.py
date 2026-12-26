"""Replay candidate changes on open development seeds with unchanged prefixes."""

import json
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.frontier import native_player
from ms.native import core

from .boards import deal
from .compare import paired
from .develop import POOLS


def trace(seed, previous, mode):
    field, first = deal(seed, mode)
    k, status, _, n, _, tries, choices = previous.strip().split(",")
    guesses = list(map(int, choices.split()))
    if int(k) != seed or len(guesses) != int(n):
        raise ValueError("wrong baseline trace")
    return (first, np.flatnonzero(field.mines).tolist(), guesses, int(status)), int(tries) < 0


def run_batch(engine, mode, items, config, check_changed):
    current = [trace(seed, line, mode) for seed, line in items]
    deals, limited = zip(*current)
    result = engine.revise(deals, config, False)
    changed = []
    audits = []
    for k, ((seed, _), row, original) in enumerate(zip(items, result, deals, strict=True)):
        won, choices, _, deltas = row
        if limited[k] or won < 0:
            # A diagnostic summary cannot claim performance on an unscored game.
            continue
        if not deltas and (choices != original[2] or won != original[3]):
            raise AssertionError("unexplained change")
        if deltas and check_changed or seed % 1024 == 0:
            audits.append(k)
        if deltas:
            turn, kind, size, old, new, gap = deltas[0]
            changed.append((seed, original[3], won, turn, kind, size, old, new, gap, len(deltas)))
    if audits:
        replayed = engine.revise([deals[j] for j in audits], config, True)
        for j, full in zip(audits, replayed, strict=True):
            if full[:2] != result[j][:2] or full[3] != result[j][3]:
                raise AssertionError("unchanged prefix replay mismatch")
    missing = sum(lim or r[0] < 0 for lim, r in zip(limited, result, strict=True))
    return changed, missing, len(audits)


def summary(rows):
    n = len(rows)
    if not n:
        return dict(changed=0)
    data = np.asarray(rows)
    return dict(changed=n, **paired(data[:, 2].astype(bool), data[:, 1].astype(bool)))


def run(args):
    engine = native_player(16, 30, weights=args.model)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    def digest(p):
        return sha256(p.read_bytes()).hexdigest()

    signed = json.loads((args.data / "stamp.json").read_bytes())
    if signed["model"] != digest(args.model) or signed["fast"] or not signed["dominance"]:
        raise ValueError("mismatched model or settings")
    info = dict(
        signature=signed,
        settings=args.config,
        binary=digest(Path(getattr(core, "_mineswift_core", core).__file__)),
        script=digest(Path(__file__)),
        cases={},
    )
    allrows = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for mode in args.protocols:
            start, n = POOLS[mode]
            if args.n > n:
                raise ValueError("development range exceeded")
            lines = (args.data / f"{mode}.csv").read_text(encoding="ascii").splitlines()[: args.n]
            if len(lines) != args.n:
                raise ValueError("missing prior games")
            items = list(enumerate(lines, start=start))
            groups = [items[j : j + 16] for j in range(0, len(items), 16)]

            def study(batch):
                return run_batch(engine, mode, batch, args.config, args.audit_changes)

            records = []
            missed = audits = 0
            t = perf_counter()
            for i, (changes, count, checked) in enumerate(
                pool.map(study, groups, buffersize=96), 1
            ):
                missed += count
                audits += checked
                records.extend(changes)
                if not i % 256:
                    print(
                        mode,
                        i * 16,
                        "changes",
                        len(records),
                        "elapsed",
                        round(perf_counter() - t, 1),
                        flush=True,
                    )
            allrows.extend(records)
            info["cases"][mode] = dict(
                n=args.n, missing=missed, full_checks=audits, changes=summary(records)
            )
            print(mode, info["cases"][mode], flush=True)
            with (out / f"{mode}.csv").open("w", encoding="ascii") as f:
                for row in records:
                    print(*row, sep=",", file=f)
            info["by_type"] = {
                str(k): summary([r for r in allrows if r[4] == k]) for k in {r[4] for r in allrows}
            }
            info["total"] = summary(allrows)
            (out / "report.json").write_text(
                json.dumps(info, indent=2, allow_nan=False), encoding="utf8"
            )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--config", type=int, choices=(15, 335, 5631), default=15)
    p.add_argument("--n", type=int, default=24576)
    p.add_argument("--protocols", nargs="+", choices=POOLS, default=list(POOLS))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--audit-changes", action="store_true")
    run(p.parse_args())
