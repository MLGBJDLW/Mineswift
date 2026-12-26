"""Independent counterfactual validation for the first modified action.

Sample from each public posterior with a separate stream and a stronger
continuation. Select positions by policy disagreement, never outcome.
"""

import json
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from ms.frontier import native_player

from .boards import deal
from .develop import POOLS


def sample(engine, task, draws):
    seed, mode, choices, turn, kind, n, initial, current, margin = task
    field, first = deal(seed, mode)
    data = engine.first_difference(
        first, np.flatnonzero(field.mines).tolist(), choices, [first, *choices[:turn], current]
    )
    public, meta, _, _ = data
    if meta[0] != turn or meta[2] != initial or meta[3] != current:
        raise AssertionError("cannot restore disagreement")
    links = engine.links(public, meta[1])
    group = [pair for pair in links if current in pair[0] or current in pair[1]]
    if len(group) != 1 or group[0][2] != kind:
        raise AssertionError("missing exchange certificate")
    a, b, _ = group[0]
    if len(a) + len(b) != n or len(a) != len(b):
        raise AssertionError("unbalanced")
    other = (b if current in a else a)[0]
    arms = [initial, current, other]
    key = int.from_bytes(sha256(b"equity-compare-1" + public).digest()[:8], "little")
    risk, sums, dropped = engine.compare_arms(public, meta[1], arms, key, draws, 3)
    if max(abs(v - 0.5) for v in risk[1:]) > 1.0e-10:
        raise AssertionError("exchangeable cells must have exact one-half marginal")
    y = np.asarray(sums)
    score = (y[:, 1] - 0.55 * y[:, 0]) / max(1, draws - dropped) + 0.55 * (1.0 - np.asarray(risk))
    return [seed, kind, n, int(meta[5]), margin, *risk, *score, dropped]


def cases(games, outcomes):
    for mode, (start, limit) in POOLS.items():
        changes = (outcomes / (mode + ".csv")).read_text().splitlines()
        orig = (games / (mode + ".csv")).read_text().splitlines()
        for row in changes:
            f = row.split(",")
            seed, turn, kind, size, previous, current = [int(f[k]) for k in (0, 3, 4, 5, 6, 7)]
            if not start <= seed < start + limit:
                raise ValueError("not a development game")
            source = orig[seed - start].split(",")
            if int(source[0]) != seed:
                raise ValueError("wrong seed")
            choices = list(map(int, source[6].split()))
            yield seed, mode, choices, turn, kind, size, previous, current, float(f[8])


def summary(rows):
    data = np.asarray(rows)
    result = dict(total=len(data), incomplete=int((data[:, -1] > 0).sum()))
    data = data[data[:, -1] == 0]

    def compare(sel):
        sub = data[sel]
        dif = sub[:, 9] - sub[:, 8]
        side = sub[:, 9] - sub[:, 10]
        return dict(
            n=len(sub),
            expected_gain=float(dif.sum()),
            se=float(np.sqrt(len(sub)) * dif.std()),
            side_gain=float(side.sum()),
            side_se=float(np.sqrt(len(sub)) * side.std()),
        )

    result.update({str(kind): compare(data[:, 1] == kind) for kind in np.unique(data[:, 1])})
    result["all"] = compare(np.ones(len(data), bool))
    return result


def run(args):
    engine = native_player(16, 30, weights=args.model)
    work = list(cases(args.games, args.changed))
    saved = []
    report = args.out.with_suffix(".json")
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, values in enumerate(
            pool.map(lambda t: sample(engine, t, args.draws), work, buffersize=32), 1
        ):
            saved.append(values)
            if i % 64 == 0 or i == len(work):
                np.savez(args.out, rows=saved)
                stats = summary(saved)
                report.write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")
                print(i, len(work), stats["all"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("changed", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--draws", type=int, default=384)
    run(p.parse_args())
