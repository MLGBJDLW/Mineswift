"""Revisit a logged losing guess with public clues only.

A better action value is a count of compatible placements, not a claim that
a particular lost game would have been won. No hidden layout is recovered.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from ms.board import COVERED, FLAG, Board, Unreadable
from ms.extended_endgame import MAX_WORLDS, WORK, review
from ms.frontier import FrontierPolicy, native_ready
from ms.play_web import load_policy
from ms.solver import BudgetExceeded, Inconsistent, Solver
from ms.topology import RULES
from ms.wrapping import board_offsets, periodic_policy


def attempts(lines):
    """Only associate an input with its own subsequent terminal event."""
    kind = "classic"
    wrapped = False
    action = None
    active = sent = False
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            active = False
            continue
        if not isinstance(row, dict):
            active = False
            continue
        event = row.get("event")
        if event == "capture":
            kind = row.get("rules", "classic")
            wrapped = row.get("wrapped", False)
            active = False
        elif event == "attached":
            active = row.get("status") == "playing"
            action = None
            sent = False
        elif event == "decision" and active:
            action = row
            sent = False
        elif event == "input_sent" and active and action:
            sent = (
                action.get("action") == "guess"
                and row.get("button") == "left"
                and all(row.get(k) == action.get(k) for k in ("row", "col"))
            )
        elif event == "finished":
            if active and sent and row.get("status") == "lost":
                yield kind, wrapped, action
            active = False
        elif event in (
            "resynced",
            "restart_requested",
            "restarted",
            "control_returned",
            "stopped",
            "waiting",
        ):
            action = None
            sent = False
            if event != "resynced":
                active = False


def position(kind, wrapped, record):
    rows = record["board"]
    if kind not in RULES or type(wrapped) is not bool or not isinstance(rows, list) or not rows:
        raise ValueError("invalid topology")
    if not all(isinstance(r, str) and len(r) == len(rows[0]) for r in rows):
        raise ValueError("bad public grid")
    h, w = len(rows), len(rows[0])
    if not 1 <= h * w <= 1024:
        raise ValueError("outside native capacity")
    decode = {
        "#": COVERED,
        "F": COVERED,
        "?": COVERED,
        "⑩": 10,
        "⑪": 11,
        "⑫": 12,
        **{str(i): i for i in range(10)},
    }
    cells = np.array([[decode[x] for x in row] for row in rows], dtype=np.int8)
    original = record["row"] - 1, record["col"] - 1
    if not (0 <= original[0] < h and 0 <= original[1] < w and cells[original] == COVERED):
        raise ValueError("invalid recorded target")
    left = record["mines_left"] + sum(row.count("F") for row in rows)
    if type(left) is not int or not 0 < left < h * w:
        raise ValueError("invalid mine counter")
    return Board(h, w, cells, left), original


def evaluate(board, first, kind, wrapped, extended):
    h, w = board.cells.shape
    offsets = board_offsets(kind, h, w, wrapped)
    solver = Solver(max_nodes=250_000, offsets=offsets)
    # Prior flags and virtual marks are untrusted. Rebuild every certain
    # mine from the observation without inventing a number on a safe tile.
    for _ in range(h * w):
        belief = {}
        step = solver.deduce(board, belief=belief)
        if step is None:
            break
        if step.kind == "open":
            return dict(outcome="safe_action_available")
        if step.kind != "flag" or not step.cells:
            raise ValueError("bad archive")
        next_state = board.cells.copy()
        for cell in step.cells:
            next_state[cell] = FLAG
        board = Board(h, w, next_state, board.mines_left - len(step.cells))
    else:
        raise ValueError("no progress")
    if first not in belief:
        return dict(outcome="mine_could_be_proved")
    # The network chooses before examining any action from the log.
    agent = (
        periodic_policy(0, kind, (h, w), "frontier")
        if wrapped
        else load_policy(0, kind, strategy="frontier")
    )
    if not isinstance(agent, FrontierPolicy):
        raise RuntimeError("missing native analysis")
    guess = agent.act(board)
    if extended:
        guess = review(agent, board, guess)
    if guess.kind != "guess":
        raise AssertionError("inconsistent determination")
    pick = guess.cells[0]
    worlds = solver.last_stats["solutions"]
    result = dict(
        outcome="not_scored",
        same_cell=bool(pick == first),
        original_risk=belief[first],
        replayed_risk=belief[pick],
        worlds=worlds,
    )
    if worlds > MAX_WORLDS or board.covered().sum() > 64 or agent.fallbacks:
        return result

    def proof(cell):
        return agent._engine.end_review(
            board.cells.tobytes(), board.mines_left, cell[0] * w + cell[1], WORK
        )

    old = proof(first)
    new = old if first == pick else proof(pick)
    if old is None or new is None:
        return result
    if old[-1] and new[-1] and old[2] != new[2]:
        raise AssertionError("different optimal values on an identical board")
    result.update(
        outcome="improved" if new[1] > old[1] else "worse" if new[1] < old[1] else "tie",
        original_wins=old[1],
        replayed_wins=new[1],
    )
    if old[-1] or new[-1]:
        result["optimal_wins"] = old[2] if old[-1] else new[2]
    return result


def audit(directory, extended=False):
    if not native_ready():
        raise ValueError("请安装配套的原生推演内核。")
    if not directory.is_dir():
        raise ValueError("没有找到对局日志目录。")
    seen = set()
    counts = Counter()
    proofs = []
    for path in sorted(directory.glob("*.jsonl")):
        if path.name == "recognition.jsonl":
            continue
        with path.open(encoding="utf8", errors="replace") as stream:
            for kind, wrapped, event in attempts(stream):
                try:
                    b, first = position(kind, wrapped, event)
                    key = (kind, wrapped, b.cells.shape, b.cells.tobytes(), b.mines_left, first)
                    if key in seen:
                        counts["duplicates"] += 1
                        continue
                    seen.add(key)
                    row = evaluate(b, first, kind, wrapped, extended)
                except (
                    KeyError,
                    ValueError,
                    TypeError,
                    IndexError,
                    Unreadable,
                    Inconsistent,
                    BudgetExceeded,
                ):
                    counts["unavailable"] += 1
                    continue
                counts[row["outcome"]] += 1
                proofs.append(dict(rows=b.rows, cols=b.cols, rule=kind, wrapped=wrapped, **row))
    return dict(extended=extended, counts=counts, observations=proofs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    base = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Mineswift" / "runs"
    p.add_argument("directory", type=Path, nargs="?", default=base)
    p.add_argument("--extended-endgame", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(args.directory, args.extended_endgame), ensure_ascii=False, indent=2))
