"""Same-seed live opening comparison, using the selected generator for both arms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import torch
from experiments.midgame_returns import frozen_actor
from ms.engine import EXPERT
from ms.eval import play_game
from ms.verified_search import VerifiedActor


def pair(args):
    rule, first, seed = args
    torch.set_num_threads(1)
    choices = []
    for opening in ("random", first):
        result = play_game(
            seed,
            VerifiedActor(frozen_actor(), seed),
            EXPERT,
            opening=opening,
            first_click_rule=rule,
        )
        choices.append(result.outcome)
    return rule, seed, *choices


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=1024)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    tasks = [
        (rule, first, s)
        for rule, first, base in (
            ("zero", "near-corner-3", 5830000),
            ("single", "corner", 5832000),
        )
        for s in range(base, base + args.games)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(pair, tasks, chunksize=4))
    from experiments.p0_validation import totals
    from ms.eval import mcnemar

    result = {}
    for rule in ("zero", "single"):
        data = [r for r in rows if r[0] == rule]
        arms = [
            totals(
                name, [dict(seed=r[1], moves=0, degraded=0, outcome=r[j]) for r in data]
            )
            for name, j in (("random", 2), ("practical", 3))
        ]
        result[rule] = dict(
            games=len(data),
            seed=data[0][1],
            wins=[a.wins for a in arms],
            logic=[a.losses_logic for a in arms],
            stuck=[a.stuck for a in arms],
            paired=mcnemar(*arms),
        )
    args.out.write_text(
        json.dumps(dict(results=result, boards=rows), separators=(",", ":")),
        encoding="utf8",
    )
    print(result)


if __name__ == "__main__":
    main()
