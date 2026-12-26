"""Resolve repeated ink on registered open faces using integer clue equations."""

from collections import defaultdict

import numpy as np

from .board import COVERED, FLAG, UNREADABLE, Board
from .solver import BudgetExceeded, Inconsistent, Solver, _nbrs


class ReadingCheck:
    """Reject globally impossible *complete* observations before dispatch.

    All user flags are annotations. A second equal frame establishes visual
    stability but cannot establish consistency with the counter. Cache only
    successful counts, keyed by all equations of a component.
    """

    def __init__(self, offsets):
        self.solver = Solver(max_nodes=250_000, offsets=offsets)
        self.components = {}
        self.last = None

    def verify(self, board):
        from .board import Unreadable

        if np.any(board.cells == UNREADABLE):
            # Masked play has its own proof over every compatible reading.
            return
        cells = np.where(board.cells < 0, COVERED, board.cells).astype(np.int8)
        total = board.mines_left + int(board.flags().sum())
        key = (cells.shape, total, cells.tobytes())
        if key == self.last:
            return
        if len(self.components) > 256:
            self.components.clear()
        try:
            self.solver.measure(
                Board(*cells.shape, cells, total), exact_only=True, component_cache=self.components
            )
        except Inconsistent as exc:
            raise Unreadable("已读数字与全盘雷数不能同时成立，正在重新读盘") from exc
        except BudgetExceeded as exc:
            raise Unreadable("暂时无法完整核验数字和雷数，未执行点击") from exc
        self.last = key


def feasible_reading(cells, total, offsets, counter):
    marked = int((cells == FLAG).sum())
    if marked > total or (
        counter is not None
        and not marked <= total - counter <= marked + int((cells == UNREADABLE).sum())
    ):
        return False
    trial = np.where(cells < 0, COVERED, cells).astype(np.int8)
    try:
        Solver(max_nodes=12000, offsets=offsets).measure(
            Board(*cells.shape, trial, total), exact_only=True
        )
    except (Inconsistent, BudgetExceeded):
        return False
    return True


def proved_auto_flags(board, added, offsets):
    """Certify an automatic flag update from an independent, unmarked reading."""
    if np.any(board.cells == UNREADABLE) or not added.any():
        return False
    if np.any(added & ~board.flags()):
        return False
    # Treat every player flag, old and new, as unopened. Allow only new
    # annotations that are individually forced in every feasible layout.
    cells = np.where(board.cells < 0, COVERED, board.cells).astype(np.int8)
    total = board.mines_left + int(board.flags().sum())
    stats, counts = {}, {}
    try:
        Solver(max_nodes=250_000, offsets=offsets).measure(
            Board(*cells.shape, cells, total), stats, mine_counts=counts, exact_only=True
        )
    except (Inconsistent, BudgetExceeded):
        return False
    return all(counts.get(tuple(idx)) == stats["solutions"] for idx in np.argwhere(added))


def anchored_flags(cells, signatures, total, offsets, counter, *, individual=()):
    """Require a recurring flag silhouette with independent board evidence.

    A visible flag is still a human mark, never a proof of a mine. Compute
    the anchor from digits with *all* physical marks treated as untrusted.
    """
    groups = defaultdict(list)
    for pos, signature in signatures.items():
        if signature is not None:
            groups[signature].append(pos)
    groups = [g for g in groups.values() if len(g) >= 2]
    # Some small monochrome flags have a clear raised rim, continuous
    # pole and cloth but no repeated sample. Each such mark requires a
    # mine certificate on its own coordinate; do not transfer it.
    groups.extend([[p] for p in sorted(individual) if cells[p] == UNREADABLE])
    if not groups:
        return []
    counts, stats = {}, {}
    base = np.where(cells < 0, COVERED, cells).astype(np.int8)
    try:
        Solver(max_nodes=12000, offsets=offsets).measure(
            Board(*base.shape, base, total), stats, mine_counts=counts, exact_only=True
        )
    except (Inconsistent, BudgetExceeded):
        return []
    flags = [
        pos for g in groups if any(counts.get(p) == stats["solutions"] for p in g) for pos in g
    ]
    trial = cells.copy()
    for p in flags:
        trial[p] = FLAG
    if flags and feasible_reading(trial, total, offsets, counter):
        return flags
    return []


def unique_digits(cells, evidence, total, offsets):
    """Prove each missing clue on the set of all compatible mine layouts.

    A registered open face is safe even if its number cannot yet be read.
    The same downsampled mask can belong to different digits. Do not add
    equality constraints based on appearance. Unregistered cells and physical
    flags remain free. Coordinates are zero based.
    """
    if not evidence:
        return {}
    base = np.where(cells < 0, COVERED, cells).astype(np.int8)
    rows, cols = base.shape
    opened = tuple(evidence)
    solver = Solver(max_nodes=12_000, offsets=offsets)
    cache, stats, counts = {}, {}, {}
    try:
        solver.measure(
            Board(rows, cols, base, total),
            stats,
            mine_counts=counts,
            exact_only=True,
            component_cache=cache,
            open_without_clues=opened,
        )
    except (Inconsistent, BudgetExceeded):
        return {}
    worlds = stats["solutions"]
    agreed = {}
    for pos in opened:
        # The sum of the neighboring integer mine counts is the sum of
        # this clue across every layout. A constant must equal its mean.
        mass = [counts.get(n, 0) for n in _nbrs(rows, cols, *pos, offsets)]
        value, remainder = divmod(sum(mass), worlds)
        if remainder:
            continue
        if all(n == 0 or n == worlds for n in mass):
            agreed[pos] = value
            continue
        # The mean alone is insufficient (e.g. an equal mix of 6 and 8
        # also averages 7). Adding the clue must preserve *all* layouts.
        candidate = base.copy()
        candidate[pos] = value
        check = {}
        try:
            solver.measure(
                Board(rows, cols, candidate, total),
                check,
                exact_only=True,
                component_cache=cache,
                open_without_clues=tuple(p for p in opened if p != pos),
            )
        except (Inconsistent, BudgetExceeded):
            continue
        if check["solutions"] == worlds:
            agreed[pos] = value
    return agreed


def repeated_readings(cells, marks, total, offsets, counter):
    """Propose readings under a verified, identical full-color tile template.

    This is a visual hypothesis, separate from unique_digits. The caller
    supplies registered open faces with visible strokes. Normalized masks
    alone do not identify the same image. Unrelated unreadable cells and
    human flags stay unconstrained. Any unfinished check discards the batch.
    """
    grouped = defaultdict(list)
    for cell, native_key in marks.items():
        if cells[cell] == UNREADABLE:
            grouped[native_key].append(cell)
    groups = [g for g in grouped.values() if len(g) >= 2]
    if not groups or len(groups) > 8:
        return {}
    pending = {p for g in grouped.values() for p in g}
    base = np.where(cells < 0, COVERED, cells).astype(np.int8)
    rows, cols = base.shape

    def maximum(group):
        return min(
            sum(base[q] < 0 and q not in pending for q in _nbrs(rows, cols, *p, offsets))
            for p in group
        )

    groups.sort(key=lambda g: (maximum(g), -len(g)))
    domains = [range(maximum(g) + 1) for g in groups]
    unresolved = []
    for g in groups:
        pending.difference_update(g)
        unresolved.append(tuple(sorted(pending)))
    solver = Solver(max_nodes=12_000, offsets=offsets)
    cache = {}
    agreed = None
    work = 192

    def visit(k):
        nonlocal agreed, work
        for d in domains[k]:
            if not work:
                raise BudgetExceeded
            work -= 1
            for p in groups[k]:
                base[p] = d
            try:
                solver.measure(
                    Board(rows, cols, base, total),
                    exact_only=True,
                    component_cache=cache,
                    open_without_clues=unresolved[k],
                )
            except Inconsistent:
                continue
            if k + 1 < len(groups):
                visit(k + 1)
            elif agreed is None:
                agreed = {p: int(base[p]) for g in groups for p in g if base[p] > 0}
            else:
                agreed = {p: v for p, v in agreed.items() if base[p] == v}
            if agreed == {}:
                break
        for p in groups[k]:
            base[p] = COVERED

    try:
        visit(0)
    except BudgetExceeded:
        return {}
    if not agreed:
        return {}
    trial = cells.copy()
    for p, d in agreed.items():
        trial[p] = d
    return agreed if feasible_reading(trial, total, offsets, counter) else {}
