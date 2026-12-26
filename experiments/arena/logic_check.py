"""Check deduction on independently generated no-guess boards. Not a win-rate pool."""

import gzip
import json
import subprocess
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.engine import Config, Minefield
from ms.play_web import load_policy

REVISION = "902e5142a2f56f711572deefd4877b2756a26b78"
CASES = {
    "beginner": (9, 9, 10, 2),
    "intermediate": (16, 16, 40, 2),
    "expert": (16, 30, 99, 3),
    "wide": (24, 32, 132, 3),
    "dense": (24, 30, 200, 3),
}


def replay(tier, seed, first, layout):
    rows, cols, mines, _ = CASES[tier]
    if (
        not 0 <= first < rows * cols
        or first in layout
        or len(set(layout)) != mines
        or len(layout) != mines
    ):
        raise ValueError("invalid no-guess deal")
    if not all(0 <= i < rows * cols for i in layout):
        raise ValueError("bad coordinate")
    field = Minefield(Config(rows, cols, mines), np.random.default_rng(seed))
    board = np.zeros(rows * cols, bool)
    board[layout] = True
    field.load(board)
    field.click(first)
    policy = load_policy(seed)
    if policy.name != "frontier_search":
        raise RuntimeError("application default has changed")
    flags = opened = turns = 0
    while not field.won:
        move = policy.act(field.board())
        if move.kind not in ("flag", "open") or not move.cells:
            raise AssertionError(f"unproved action on {tier} {seed}")
        changed = False
        for r, c in move.cells:
            i = r * cols + c
            if field.visible[i] >= 0:
                continue
            if move.kind == "flag":
                if not field.mines[i]:
                    raise AssertionError("false mine proof")
                field.flag(i)
                flags += 1
            else:
                if field.click(i) not in ("ok", "win"):
                    raise AssertionError("unsafe opening")
                opened += 1
            changed = True
            if field.won:
                break
        turns += 1
        if not changed or turns > rows * cols:
            raise AssertionError("stalled on an independently certified board")
    return turns, opened, flags


def run(args):
    def git(*cmd):
        return subprocess.check_output(["git", "-C", args.checkout, *cmd], text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain", "--", "src"):
        raise ValueError("a clean pinned generator checkout is required")
    script = Path(__file__).with_name("logic_boards.mjs")
    specs = [
        [name, *params, 16_500_000 + i * 10_000, args.attempts]
        for i, (name, params) in enumerate(CASES.items())
    ]
    if not 1 <= args.attempts <= 10000:
        raise ValueError("outside logic-check region")
    before = perf_counter()
    records = subprocess.check_output(["node", script, args.checkout.resolve(), json.dumps(specs)])
    lines = records.splitlines()
    if len(lines) != len(specs) * args.attempts:
        raise ValueError("incomplete generator output")
    summary = {}
    ledger = args.out.with_suffix(".csv.gz")
    with (
        ledger.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as out,
    ):
        out.write(b"profile,seed,first,certified,solved,turns,opened,flags\n")
        for j, part in enumerate(specs):
            profile = part[0]
            counts = Counter()
            for i in range(args.attempts):
                case = json.loads(lines[j * args.attempts + i])
                seed, first = case["seed"], case["first"]
                if case["tier"] != profile or seed != part[-2] + i:
                    raise ValueError("unexpected case")
                counts["requests"] += 1
                if case["layout"] is None:
                    counts["generator_limit"] += 1
                    out.write(f"{profile},{seed},{first},0,,,,\n".encode("ascii"))
                    continue
                n, a, b = replay(profile, seed, first, case["layout"])
                counts.update(certified=1, solved=1, turns=n, opened=a, flags=b)
                out.write(f"{profile},{seed},{first},1,1,{n},{a},{b}\n".encode("ascii"))
            summary[profile] = counts
            print(profile, counts, round(perf_counter() - before, 1), flush=True)
    report = dict(
        generator=REVISION,
        generated_sha256=sha256(records).hexdigest(),
        profiles=specs,
        results=summary,
        ledger=ledger.name,
        sha256=sha256(ledger.read_bytes()).hexdigest(),
    )
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--attempts", type=int, default=512)
    run(p.parse_args())
