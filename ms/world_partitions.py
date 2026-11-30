"""Exact terminal scores on enumerated layouts, memoized by compatible layouts."""
import os
import numpy as np

from .board import COVERED, FLAG, QUESTION
from .endgame import _geometry, _observations
from .solver import BudgetExceeded, NEIGHBOURS
from .native import core


def _native_tree(safe, groups):
    if core is None:
        return None
    if os.getenv("MINESWIFT_ZOBRIST") == "1":
        return core.Partitions(safe, groups, True)
    return core.Partitions(safe, groups)


class WorldPartitions:
    def __init__(self, board, hidden, worlds, work, *, offsets=NEIGHBOURS):
        self.all = (1 << len(worlds)) - 1
        self.hidden = hidden
        self.root = board.cells.copy()
        self.known = ~board.covered()
        self.whole_board = len(hidden) == int((~self.known).sum())
        self.total_mines = board.mines_left + int(board.flags().sum())
        self.groups = []
        self.safe = []
        self.digit_groups = []
        self.memo = {}
        self.work = work
        self.orbits = {}
        if self.whole_board:
            index = {c:i for i,c in enumerate(hidden)}
            layouts = set(worlds)
            for axis in ((0,), (1,), (0,1)):
                reflected = {(dr * (-1 if 0 in axis else 1), dc * (-1 if 1 in axis else 1)) for dr,dc in offsets}
                if reflected != set(offsets) or not np.array_equal(np.flip(self.root,axis),self.root):
                    continue
                perm = np.flip(np.arange(self.root.size).reshape(self.root.shape),axis).ravel()
                order = [index[int(perm[c])] for c in hidden]
                if all(sum(1<<order[i] for i in range(len(order)) if mask & (1<<i)) in layouts for mask in worlds):
                    for i,j in enumerate(order):
                        self.orbits.setdefault(i,set()).add(j)
        if core is not None and len(hidden)<=64:
            self.safe,self.groups,self.digit_groups=core.make_parts(*_geometry(board,hidden,offsets),worlds)
            self.native = _native_tree(self.safe, self.groups)
            return
        rows = _observations(board, hidden, worlds, offsets=offsets)
        for cell in range(len(hidden)):
            parts = {}
            safe = 0
            for w, (mines, row) in enumerate(zip(worlds, rows)):
                if not (mines >> cell) & 1:
                    bit = 1 << w
                    key = row[cell]
                    parts[key] = parts.get(key, 0) | bit
                    safe |= bit
            self.groups.append(tuple(parts.values()))
            self.safe.append(safe)
            digits = [0] * 9
            for (_, planes), group in parts.items():
                digit = sum(((plane >> cell) & 1) << bit for bit, plane in enumerate(planes))
                digits[digit] |= group
            self.digit_groups.append(digits)
        self.native = _native_tree(self.safe, self.groups)

    def compatible(self, board):
        """Filter a whole-board tree by all newly visible digits and flags."""
        if (not self.whole_board or board.cells.shape != self.root.shape
                or board.mines_left + int(board.flags().sum()) != self.total_mines
                or not np.array_equal(board.cells[self.known], self.root[self.known])):
            return 0
        feasible = self.all
        for i, cell in enumerate(self.hidden):
            v = int(board.cells.flat[cell])
            if v == FLAG:
                feasible &= ~self.safe[i]
            elif 0 <= v <= 8:
                feasible &= self.digit_groups[i][v]
            elif v not in (COVERED, QUESTION):
                return 0
        return feasible

    def spend(self, work):
        self.work -= work
        if self.work < 0:
            raise BudgetExceeded

    def click(self, cell, feasible, min_wins=1):
        """Return the exact score if it reaches min_wins, otherwise zero."""
        groups = self.groups[cell]
        self.spend(len(groups))
        slack = (self.safe[cell] & feasible).bit_count() - min_wins
        if slack < 0:
            return 0
        children = [child for group in groups if (child := feasible & group)]
        wins = 0
        for child in sorted(children, key=int.bit_count):
            score = self.value(child)
            wins += score
            slack -= child.bit_count() - score
            if slack < 0:
                return 0
        return wins

    def value(self, feasible):
        if feasible.bit_count() <= 1:
            return feasible.bit_count()
        plan = self.memo.get(feasible)
        return self.best(feasible) if plan is None else plan[1]

    def best(self, feasible):
        # Full initial flood observations are reusable: knowing the new and old
        # digits lets us reconstruct the entire flood from the clicked square.
        # Previously opened cells therefore give constant observations here.
        self.spend(len(self.safe))
        risky = []
        chosen = None
        for cell, safe in enumerate(self.safe):
            survivors = feasible & safe
            if not survivors:
                continue
            if survivors != feasible and chosen is None:
                chosen = cell  # committing to a surviving layout wins at least one
            groups = self.groups[cell]
            if len(groups) < 2:
                continue
            self.spend(len(groups))
            first = next(part for group in groups if (part := feasible & group))
            if first == survivors:
                # A constant safe observation can be postponed until the end
                # of any winning path, even when the click itself is risky.
                continue
            if survivors == feasible:
                wins = self.click(cell, feasible)
                self.memo[feasible] = cell, wins
                return wins
            risky.append((survivors.bit_count(), cell))
        wins = 1
        for upper, cell in sorted(risky, reverse=True):
            if upper <= wins:
                break
            score = self.click(cell, feasible, wins + 1)
            if score > wins:
                chosen, wins = cell, score
        self.memo[feasible] = chosen, wins
        return wins

    def compare(self, incumbent, order, feasible=None):
        """Switch only on a completely evaluated, strictly better terminal score."""
        if feasible is None:
            feasible = self.all
        if feasible == self.all and self.orbits:
            seen = {incumbent, *self.orbits.get(incumbent,())}
            unique = []
            for cell in order:
                if cell not in seen:
                    unique.append(cell)
                    seen.update(self.orbits.get(cell,()))
                    seen.add(cell)
            order = unique
        if self.native is not None:
            result = self.native.compare(incumbent,list(order),feasible,self.work)
            self.memo.update(self.native.plans())
            self.work = self.native.remaining()
            return result
        try:
            original = self.click(incumbent, feasible)
        except BudgetExceeded:
            return None
        best, wins = incumbent, original
        for cell in order:
            if cell == incumbent or (self.safe[cell] & feasible).bit_count() <= wins:
                continue
            try:
                score = self.click(cell, feasible, wins + 1)
            except BudgetExceeded:
                return best, original, wins, False
            if score > wins:
                best, wins = cell, score
        return best, original, wins, True
