"""Exercise the application player on exactly the same public games as the native run.

The port emulates a physical board and supplies only public observations.
Physical flags, including mistaken human flags, block a zero cascade.
"""

import json
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.board import COVERED, FLAG
from ms.engine import EXPERT, Minefield
from ms.frontier import WEIGHTS
from ms.opening import _OPENING_STREAM
from ms.play_web import load_policy, play
from ms.solver import NEIGHBOURS
from ms.symbol_constraints import ReadingCheck
from ms.web_vision import Frame, GridLayout

from .boards import deal
from .candidate import DEV, verify_chunk

STYLES = ("single", "chord", "blind", "hybrid", "batch", "inherited")


class PhysicalField(Minefield):
    def _flood(self, start):
        work = [start]
        while work:
            i = work.pop()
            if self.visible[i] != COVERED:
                continue
            self.visible[i] = self.adjacent[i]
            if self.adjacent[i] == 0:
                work.extend(int(j) for j in self.nb[i] if j >= 0 and self.visible[j] == COVERED)


class Port:
    def __init__(self, field, rule, first):
        self.field = field
        self.opening_rule = rule
        self.first = first
        self.layout = GridLayout((0, 0, 600, 320), 16, 30)
        self.choices = []
        self.counts = Counter()
        self.action = None
        self.guard = ReadingCheck(NEIGHBOURS)

    def frame(self):
        if self.field.won or self.field.exploded:
            return Frame(self.layout, "won" if self.field.won else "lost")
        return Frame(self.layout, "playing", self.field.board())

    def emit(self, event, **data):
        if event == "decision":
            self.action = data["action"]
            if data.get("refinement"):
                self.counts[data["refinement"]] += 1
            if self.action == "opening":
                cell = (data["row"] - 1) * 30 + data["col"] - 1
                if cell != self.first:
                    raise AssertionError("opening differs from paired deal")

    def click(self, before, cell, button):
        if not before.matches(self.frame()):
            raise AssertionError("stale gesture")
        self.apply(cell, button)

    def apply(self, cell, button):
        index = cell[0] * 30 + cell[1]
        if not (0 <= cell[0] < 16 and 0 <= cell[1] < 30):
            raise AssertionError("outside physical grid")
        if self.field.won or self.field.exploded:
            raise AssertionError("gesture after terminal")
        self.counts[button] += 1
        if button == "right":
            if self.action == "flag" and not self.field.mines[index]:
                raise AssertionError("incorrect mine proof")
            if self.action == "unflag":
                if self.field.visible[index] != FLAG:
                    raise AssertionError("no physical flag")
                self.counts["unflags"] += 1
            self.field.flag(index)
            return
        if button == "chord":
            result = self.field.chord(index)
        elif button == "left" and self.field.visible[index] == COVERED:
            if self.action == "guess":
                self.choices.append(index)
            result = self.field.click(index)
        else:
            raise AssertionError("incorrect physical button or target")
        if result == "noop":
            raise AssertionError("redundant physical input")
        if result == "boom" and self.action != "guess":
            raise AssertionError("guaranteed move hit mine")

    @staticmethod
    def read(port, validate=None, **kwargs):
        current = port.frame()
        if current.board is not None:
            port.guard.verify(current.board)
        if validate:
            validate(current)
        port.counts["reads"] += 1
        return current


class WavePort(Port):
    @contextmanager
    def open_wave(self, before, witness, targets):
        if not before.matches(self.frame()) or before.board.cells[witness] < 0:
            raise AssertionError("bad wave preflight")
        self.counts["waves"] += 1

        def dispatch(action):
            remaining = [p for p in action.opens if self.field.visible[30 * p[0] + p[1]] == COVERED]
            if not remaining or self.field.won:
                self.counts["skipped"] += 1
                return False
            if not all(p in targets for p in remaining):
                raise AssertionError("unplanned wave")
            self.apply(action.cell, "chord" if action.kind == "chord" else "left")
            return True

        yield dispatch


def run_game(item):
    mode, style, line = item
    key, outcome, _, _, _, _, guess = line.split(",")
    seed = int(key)
    installed, first = deal(seed, mode)
    field = PhysicalField(EXPERT, np.random.default_rng(13))
    field.load(installed.mines)
    rule = {"modern": "zero", "classic": "single", "random": "random"}[mode]
    port = (WavePort if style in ("batch", "inherited") else Port)(field, rule, first)
    if style == "inherited":
        field.click(first)
        rng = np.random.default_rng(seed + 2026)
        candidates = np.flatnonzero(field.visible == COVERED)
        for i in rng.choice(candidates, min(3, len(candidates)), replace=False):
            field.flag(i)
            port.counts["initial_marks"] += 1
            if not field.mines[i]:
                port.counts["incorrect_marks"] += 1
    agent = load_policy(seed)
    if agent.name != "frontier_search":
        raise AssertionError("did not load the application default")
    frame = port.frame()
    if frame.board is not None:
        port.guard.verify(frame.board)
    delivered, counts = play(
        port,
        agent,
        frame,
        np.random.SeedSequence([seed, _OPENING_STREAM]),
        port.emit,
        read_after=port.read,
        opening="auto",
        chords=style != "single",
        blind=style == "blind",
        hybrid=style in ("hybrid", "batch", "inherited"),
    )
    if delivered != ("won" if field.won else "lost") or not (field.won or field.exploded):
        raise AssertionError("wrong or missing terminal")
    expected = list(map(int, guess.split()))
    if field.won != (outcome == "win") or expected != port.choices:
        raise AssertionError(
            f"decision divergence at {mode} {key} {style}, {outcome} {delivered} {expected}/{port.choices}"
        )
    if counts["model"] != len(expected):
        raise AssertionError("guess counter differs")
    port.counts.update(games=1, won=int(field.won), lost=int(field.exploded), guesses=len(expected))
    return dict(port.counts)


def checked(item):
    try:
        return run_game(item)
    except Exception as exc:
        mode, style, line = item
        raise AssertionError((mode, style, line.split(",")[0], str(exc))) from exc


def run(args):
    sig = json.loads((args.data / "freeze.json").read_bytes())
    if sha256(WEIGHTS.read_bytes()).hexdigest() != sig["weights"]:
        raise ValueError("the application model differs from the recorded model")
    tasks = []
    for j, (mode, seeds) in enumerate(DEV.items()):
        path = args.data / f"{mode}-{seeds.start}-{seeds.stop}.csv"
        verify_chunk(path, seeds)
        lines = path.read_text(encoding="ascii").splitlines()
        if not 0 < args.n <= len(lines):
            raise ValueError("invalid pilot length")
        tasks.extend(
            (mode, STYLES[(i + j) % len(STYLES)], line) for i, line in enumerate(lines[: args.n])
        )
    start = perf_counter()
    summary = Counter()
    by_mode = {}
    by_style = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, ((mode, style, _), record) in enumerate(
            zip(tasks, pool.map(checked, tasks, chunksize=4, buffersize=16), strict=True), 1
        ):
            summary.update(record)
            by_mode.setdefault(mode, Counter()).update(record)
            by_style.setdefault(style, Counter()).update(record)
            if i % 48 == 0 or i == len(tasks):
                print(i, len(tasks), round(perf_counter() - start, 2), summary["won"], flush=True)
                args.out.write_text(
                    json.dumps(
                        dict(
                            model=sig["weights"], total=summary, by_mode=by_mode, by_style=by_style
                        ),
                        indent=2,
                    ),
                    encoding="utf8",
                )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--jobs", type=int, default=2)
    run(p.parse_args())
