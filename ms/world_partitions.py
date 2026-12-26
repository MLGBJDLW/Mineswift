"""Exact terminal scores on enumerated layouts, memoized by compatible layouts."""
import os
from math import comb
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
        self.path_search = None
        self._pending_native = None
        self.memo = {}
        self.work = work
        self.orbits = {}
        # Single-word trees are cheap and retain the complete continuation table.
        if hasattr(core, "path_search") and len(worlds) > 64 and len(offsets)<=8 and 1<=len(hidden)<=26:
            geometry = _geometry(board,hidden,offsets)
            if all(m.bit_count()<=2 for m in geometry[0]):
                self.path_search=core.path_search(geometry[0],worlds)
                if self.path_search is not None:
                    self._pending_native=(core.build_partitions, geometry, worlds, os.getenv("MINESWIFT_ZOBRIST")=="1")
                    return
        if self.whole_board and not hasattr(offsets, "at"):
            index = {c:i for i,c in enumerate(hidden)}
            layouts = set(worlds)
            # A complete fixed-cardinality family is invariant under every cell permutation.
            k = worlds[0].bit_count() if worlds else 0
            uniform = (len(layouts)==comb(len(hidden),k)
                       and all(0<=m<1<<len(hidden) and m.bit_count()==k for m in layouts))
            seen_permutations = set()
            for axis in ((0,), (1,), (0,1)):
                reflected = {(dr * (-1 if 0 in axis else 1), dc * (-1 if 1 in axis else 1)) for dr,dc in offsets}
                if reflected != set(offsets) or not np.array_equal(np.flip(self.root,axis),self.root):
                    continue
                perm = np.flip(np.arange(self.root.size).reshape(self.root.shape),axis).ravel()
                order = [index[int(perm[c])] for c in hidden]
                key = tuple(order)
                if key == tuple(range(len(hidden))) or key in seen_permutations:
                    continue
                seen_permutations.add(key)
                if uniform or all(sum(1<<order[i] for i in range(len(order)) if mask & (1<<i)) in layouts for mask in worlds):
                    for i,j in enumerate(order):
                        self.orbits.setdefault(i,set()).add(j)
        if core is not None and len(hidden)<=64 and len(offsets)<=8:
            if hasattr(core,"build_partitions"):
                self.native,self.safe,self.groups,self.digit_groups=core.build_partitions(
                    *_geometry(board,hidden,offsets),worlds,os.getenv("MINESWIFT_ZOBRIST")=="1")
                return
            self.safe,self.groups,self.digit_groups=core.make_parts(*_geometry(board,hidden,offsets),worlds)
            self.native = _native_tree(self.safe, self.groups)
            return
        rows = _observations(board, hidden, worlds, offsets=offsets)
        self.groups,self.safe,self.digit_groups=[],[],[]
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
            digits = [0] * (len(offsets) + 1)
            for (_, planes), group in parts.items():
                digit = sum(((plane >> cell) & 1) << bit for bit, plane in enumerate(planes))
                digits[digit] |= group
            self.digit_groups.append(digits)
        self.native = _native_tree(self.safe, self.groups)

    def __getattr__(self,name):
        if name in ("native","safe","groups","digit_groups") and self._pending_native is not None:
            build, geometry, worlds, zobrist = self._pending_native
            self.native,self.safe,self.groups,self.digit_groups=build(*geometry, worlds, zobrist)
            self._pending_native=None
            return self.__dict__[name]
        raise AttributeError(name)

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
            elif 0 <= v < len(self.digit_groups[i]):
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
        plan = self.plan(feasible)
        return self.best(feasible) if plan is None else plan[1]

    def plan(self, feasible):
        plan=self.memo.get(feasible)
        if plan is None and self._pending_native is None and hasattr(self.native,"lookup"):
            plan=self.native.lookup(feasible)
        return plan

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
        if self.work <= 0:
            return None
        if feasible is None:
            feasible = self.all
        if self.path_search is not None and feasible==self.all:
            result=self.path_search.compare(incumbent,list(order),self.work)
            if result is None:
                self.work=-1
                return None
            best,original,wins,complete,self.work=result
            return best,original,wins,complete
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
            if not hasattr(self.native,"lookup"):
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
