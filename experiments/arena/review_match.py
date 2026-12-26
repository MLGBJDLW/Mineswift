"""Paired full-game evaluation of the optional extended endgame setting.

The default is run as the common policy up to the first changed move. Both
continuations after a difference use independent game instances. Recheck each
difference, and every 256th board, against the ordinary native default.
"""

import argparse
import copy
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from ms import extended_endgame
from ms.frontier import WEIGHTS, FrontierPolicy, native_player
from ms.native import core
from ms.play_web import load_policy

from .boards import PROTOCOLS, deal
from .compare import paired

SEEDS = {name: 18_100_000 + 100_000 * i for i, name in enumerate(PROTOCOLS)}


def commit(field, move, guesses):
    if move.kind not in ("flag", "open", "guess") or not move.cells:
        raise AssertionError("missing action")
    changed = False
    for r, c in move.cells:
        if not (0 <= r < 16 and 0 <= c < 30):
            raise AssertionError("outside grid")
        tile = int(r * 30 + c)
        if field.visible[tile] >= 0 and move.kind == "open":
            continue
        if field.visible[tile] != -1:
            raise AssertionError("covered target required")
        if move.kind == "flag":
            if not field.mines[tile]:
                raise AssertionError("incorrect mine proof")
            field.flag(tile)
        else:
            if move.kind == "guess":
                guesses.append(tile)
            if field.click(tile) == "boom" and move.kind != "guess":
                raise AssertionError("incorrect safety certificate")
        changed = True
        if field.exploded or field.won:
            break
    if not changed:
        raise AssertionError("stalled replay")


def test_game(player, mode, seed):
    game, first = deal(seed, mode)
    challenger = load_policy(seed)
    if not isinstance(challenger, FrontierPolicy) or not challenger.deep:
        raise AssertionError("wrong base policy")
    base = None
    before = []
    proposed = []
    report = Counter()
    shift = None
    while not (game.exploded or game.won):
        board = game.board()
        move = challenger.act(board)
        if move.kind == "guess":
            old = move
            move = extended_endgame.review(challenger, board, old)
            info = challenger.last_guess
            if "extra_search" in info:
                report[info["extra_search"]] += 1
            if move.cells != old.cells:
                prior = info["prior_wins"]
                higher = info["reviewed_wins"]
                worlds = info["extra_worlds"]
                if not 0 < prior < higher < worlds:
                    raise AssertionError("an improvement must have two exact scores")
                report["changes"] += 1
                if base is None:
                    base = copy.deepcopy(game)
                    before = proposed.copy()
                    shift = [
                        len(before),
                        int(old.cells[0][0] * 30 + old.cells[0][1]),
                        int(move.cells[0][0] * 30 + move.cells[0][1]),
                        int(worlds),
                        int(prior),
                        int(higher),
                        info["extra_search"],
                    ]
                    commit(base, old, before)
        commit(game, move, proposed)
    report["fallbacks"] += challenger.fallbacks
    if base is None:
        base = game
        before = proposed
    else:
        prior = load_policy(seed)
        while not (base.exploded or base.won):
            commit(base, prior.act(base.board()), before)
        report["fallbacks"] += prior.fallbacks
    if shift is not None or seed % 256 == 0:
        deal_input = (first, np.flatnonzero(game.mines).tolist())
        ((result, steps, _),) = player.play([deal_input])
        if result >= 0:
            if result != int(base.won) or steps != before:
                raise AssertionError(f"default trace mismatch at {mode} {seed}")
            report["audits"] += 1
        else:
            report["native_limits"] += 1
    return [seed, int(game.won), int(base.won), len(proposed), len(before), shift, dict(report)]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def summary(games):
    stats = Counter()
    shifts = []
    for seed, v, u, _, _, e, counters in games:
        stats.update(counters)
        if e:
            shifts.append((e[5] - e[4]) / e[3])
        elif v != u:
            raise AssertionError(f"result changed without a different decision on {seed}")
    return dict(
        paired=paired([g[1] for g in games], [g[2] for g in games]),
        search=stats,
        changed_games=len(shifts),
        first_change_sum_of_conditional_gains=sum(shifts),
    )


def run(args):
    if not 1 <= args.n <= 50_000:
        raise ValueError("invalid game count")
    root = args.work
    root.mkdir(exist_ok=True, parents=True)
    signature = dict(
        model=digest(WEIGHTS),
        source=digest(extended_endgame.__file__),
        evaluator=digest(__file__),
        native=digest(getattr(core, "_mineswift_core", core).__file__),
        max_worlds=extended_endgame.MAX_WORLDS,
        work=extended_endgame.WORK,
        n=args.n,
        pilot=args.pilot,
    )
    marker = root / "method.json"
    if marker.exists() and json.loads(marker.read_bytes()) != signature:
        raise ValueError("inconsistent analysis settings")
    marker.write_text(json.dumps(signature, indent=2), encoding="utf8")
    player = native_player(16, 30)
    groups = {}
    t0 = perf_counter()
    for mode, start in SEEDS.items():
        if args.pilot:
            start += 50_000
        games = []
        for pos in range(0, args.n, 64):
            seeds = range(start + pos, start + min(args.n, pos + 64))
            path = root / f"{mode}-{seeds.start}-{seeds.stop}.json"
            if path.exists():
                rows = json.loads(path.read_bytes())
            else:
                rows = [test_game(player, mode, k) for k in seeds]
                path.with_suffix(".tmp").write_text(json.dumps(rows), encoding="ascii")
                path.with_suffix(".tmp").replace(path)
            if [r[0] for r in rows] != list(seeds):
                raise ValueError("incomplete or overlapping shard")
            games.extend(rows)
            print(mode, len(games), round(perf_counter() - t0, 2), "s", flush=True)
        groups[mode] = games
    ledger = args.out.with_suffix(".csv.gz")
    with (
        ledger.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as out,
    ):
        out.write(
            b"mode,seed,extended,default,guesses,default_guesses,first_change,default_pick,extended_pick,layouts,prior_wins,extended_wins,certificate\n"
        )
        for mode, items in groups.items():
            for seed, v, u, gv, gu, shift, stats in items:
                row = [mode, seed, v, u, gv, gu, *(shift if shift else [""] * 7)]
                out.write((",".join(map(str, row)) + "\n").encode("ascii"))
    all_games = [r for rows in groups.values() for r in rows]
    report = dict(
        signature=signature,
        ledger=ledger.name,
        sha256=digest(ledger),
        groups={k: summary(rows) for k, rows in groups.items()},
        combined=summary(all_games),
    )
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["combined"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args())
