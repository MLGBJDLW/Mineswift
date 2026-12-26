"""Paired opening sweeps with one durable row per independent seed."""

import argparse
import hashlib
import json
import sqlite3
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import partial
from pathlib import Path

ZERO = ("near-corner-3", "near-corner-2-3", "near-corner", "near-corner-3-4")
SINGLE = ("diagonal", "jump", "opposite")


def init(root):
    from experiments.p0_validation import load_revision

    load_revision(root, "verified")
    import torch
    from replay_ms.belief_rl import BeliefActor
    from replay_ms.counterfactual import ConditionalActor, DistilledPolicy

    torch.set_num_threads(1)
    global make_policy
    base, cond = BeliefActor(), ConditionalActor()
    for model, name in ((base, "belief_rl"), (cond, "belief_counterfactual")):
        data = torch.load(
            root / "models" / (name + ".pt"), weights_only=True, map_location="cpu"
        )
        model.load_state_dict(data["model"])
    make_policy = partial(DistilledPolicy, base.eval(), cond.eval())


class SecondMove:
    def __init__(self, policy, arm):
        self.policy, self.arm, self.digit = policy, arm, None

    def act(self, board):
        import numpy as np

        from ms.solver import Move

        if self.digit is None:
            pos = np.argwhere(board.cells >= 0)
            self.digit = 0
            if len(pos) == 1:
                r, c = map(int, pos[0])
                self.digit = int(board.cells[r, c])
                if self.digit in (1, 2):
                    inward_r, inward_c = (1 if r == 0 else -1), (1 if c == 0 else -1)
                    target = {
                        "diagonal": (r + inward_r, c + inward_c),
                        "jump": (r + 2 * inward_r, c + 2 * inward_c),
                        "opposite": (board.rows - 1 - r, board.cols - 1 - c),
                    }[self.arm]
                    return Move("guess", (target,), None, "opening experiment")
        return self.policy.act(board)


def play(task):
    from ms.engine import EXPERT
    from ms.eval import play_game

    rule, seed = task
    outcomes = []
    digit = None
    for arm in ZERO if rule == "zero" else SINGLE:
        policy = make_policy(seed)
        if rule == "single":
            policy = SecondMove(policy, arm)
        outcome = play_game(
            seed,
            policy,
            EXPERT,
            opening=arm if rule == "zero" else "corner",
            first_click_rule=rule,
        ).outcome
        outcomes.append(outcome)
        if rule == "single":
            digit = policy.digit
            if digit not in (1, 2):
                outcomes *= len(SINGLE)
                break
    return seed, rule, digit, json.dumps(outcomes)


def finished_rows(pool, tasks, limit, fn=play):
    from itertools import islice

    pending = {pool.submit(fn, task) for task in islice(tasks, limit)}
    while pending:
        finished, pending = wait(pending, return_when=FIRST_COMPLETED)
        for task in islice(tasks, len(finished)):
            pending.add(pool.submit(fn, task))
        for future in finished:
            yield future.result()


def released_second(seed):
    from ms.engine import EXPERT
    from ms.eval import play_game

    result = play_game(
        seed, make_policy(seed), EXPERT, opening="corner", first_click_rule="single"
    )
    return seed, result.outcome


def compare_second(db, root, args, signature, weights):
    """Compare the three registered second moves with leaving the released actor in control."""
    from itertools import combinations

    from ms.eval import GameResult, GameStats, mcnemar

    rows = db.execute(
        "select seed,digit,outcomes from games where rule='single' order by seed"
    ).fetchall()
    if [r[0] for r in rows] != list(range(6_100_000, 6_100_000 + args.single_games)):
        raise ValueError("complete the single-protection opening sweep first")
    db.execute(
        "create table if not exists released_second(seed integer primary key, outcome text)"
    )
    done = {s for (s,) in db.execute("select seed from released_second")}
    todo = (s for s, digit, _ in rows if digit in (1, 2) and s not in done)
    with ProcessPoolExecutor(args.jobs, initializer=init, initargs=(root,)) as pool:
        for i, pair in enumerate(
            finished_rows(pool, todo, args.jobs * 3, released_second), 1
        ):
            db.execute("insert into released_second values (?,?)", pair)
            if i % 64 == 0:
                db.commit()
    db.commit()
    released = dict(db.execute("select * from released_second"))
    report = {}
    for digit in (1, 2):
        stats = [GameStats(s, {}) for s in ("released", *SINGLE)]
        for seed, observed, arms in rows:
            if observed != digit:
                continue
            for group, outcome in zip(
                stats, (released[seed], *json.loads(arms)), strict=True
            ):
                group.results.append(GameResult(seed, outcome == "win", 0, outcome))
                group.wins += outcome == "win"
                group.losses_logic += outcome == "logic"
                group.stuck += outcome == "stuck"
        report[digit] = {
            "games": len(stats[0].results),
            "arms": {s.policy: [s.wins, s.losses_logic, s.stuck] for s in stats},
            "paired": [mcnemar(left, right) for left, right in combinations(stats, 2)],
        }
    args.out.write_text(
        json.dumps(
            {
                "source": signature,
                "weights": weights,
                "seed": 6_100_000,
                "games": args.single_games,
                "results": report,
            },
            indent=2,
        ),
        encoding="utf8",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--games", type=int, default=50_000)
    p.add_argument("--single-games", type=int, default=10_000)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--second-reference",
        action="store_true",
        help="add the released actor to the completed single-protection sweep",
    )
    a = p.parse_args()
    if not (0 < a.games <= 100_000 and 0 <= a.single_games <= 100_000 and a.jobs > 0):
        p.error("requested seeds exceed opening pool")
    root = a.baseline.resolve()
    from experiments.p0_validation import source_digest

    signature = source_digest(
        root,
        sorted(
            str(f.relative_to(root)).replace(chr(92), "/")
            for f in (root / "ms").glob("*.py")
        ),
    )
    weights = [
        hashlib.sha256((root / "models" / (name + ".pt")).read_bytes()).hexdigest()
        for name in ("belief_rl", "belief_counterfactual")
    ]
    a.db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(a.db) as db:
        db.execute(
            "create table if not exists games(seed integer primary key, rule text, digit integer, outcomes text)"
        )
        db.execute("create table if not exists protocol(signature text primary key)")
        plan = json.dumps([signature, weights, ZERO, SINGLE, a.games, a.single_games])
        saved = db.execute("select signature from protocol").fetchone()
        if saved and saved[0] != plan:
            raise ValueError("opening database belongs to another protocol")
        db.execute("insert or ignore into protocol values (?)", (plan,))
        db.commit()
        if a.second_reference:
            compare_second(db, root, a, signature, weights)
            return
        done = {s for (s,) in db.execute("select seed from games")}
        tasks = (
            (rule, seed)
            for rule, base, n in (
                ("zero", 6_000_000, a.games),
                ("single", 6_100_000, a.single_games),
            )
            for seed in range(base, base + n)
            if seed not in done
        )
        with ProcessPoolExecutor(a.jobs, initializer=init, initargs=(root,)) as pool:
            for i, row in enumerate(finished_rows(pool, tasks, a.jobs * 3), 1):
                db.execute("insert into games values (?,?,?,?)", row)
                if i % 16 == 0:
                    db.commit()
                if i % 512 == 0:
                    print(f"{len(done) + i} paired seeds", flush=True)
        db.commit()
        from ms.eval import GameResult, GameStats, mcnemar

        report = {}
        for rule, arms in (("zero", ZERO), ("single", SINGLE)):
            rows = [
                (s, d, json.loads(v))
                for s, d, v in db.execute(
                    "select seed,digit,outcomes from games where rule=? order by seed",
                    (rule,),
                )
            ]
            for label in [None] if rule == "zero" else [1, 2]:
                stats = [GameStats(arm, {}) for arm in arms]
                for seed, digit, values in rows:
                    if label is not None and label != digit:
                        continue
                    for stat, outcome in zip(stats, values):
                        stat.results.append(
                            GameResult(seed, outcome == "win", 0, outcome)
                        )
                        stat.games += 1
                        stat.wins += outcome == "win"
                        stat.losses_logic += outcome == "logic"
                        stat.stuck += outcome == "stuck"
                report[rule if label is None else f"single_{label}"] = {
                    "games": stats[0].games,
                    "arms": {
                        s.policy: [s.wins, s.losses_logic, s.stuck] for s in stats
                    },
                    "versus_first": {s.policy: mcnemar(stats[0], s) for s in stats[1:]},
                }
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(
                {"source": signature, "weights": weights, "results": report}, indent=2
            ),
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
