"""Compress one solver `open` into the fewest mouse actions.

Chording = pressing both buttons (or the middle button) on an already-revealed number.
When the flags around that number equal its value, every other covered neighbour opens
in one action. Otherwise the click does nothing.

Why this is an execution concern and not a solver concern:

    A chord-legal number means  number - flags == 0, so constraint propagation already
    produces a Constraint(uncovered_neighbours, 0) and the solver already returns those
    cells as provably safe. The information is identical; only the number of mouse
    actions differs. Therefore chording cannot change a game's outcome - it can only
    change how long the game takes in wall-clock time.

Corollary: chording is only safe when every flag is trustworthy. In this project flags
come from `p == 1.0` deductions, so they are. Flags placed by a human are the one case
that can make a chord explode, which is why `Agent` must not chord on a board it did not
flag itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from .board import COVERED, FLAG, QUESTION, Board

NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

MIN_CHORD_CELLS = 2  # a chord that opens one cell is just a click with extra risk


@dataclass(frozen=True)
class Action:
    """One mouse action the executor must perform."""

    kind: Literal["open", "chord"]
    cell: tuple[int, int]                    # what to click / chord on
    opens: tuple[tuple[int, int], ...]       # cells this action is expected to reveal


def _nbrs(rows: int, cols: int, r: int, c: int):
    for dr, dc in NEIGHBOURS:
        rr, cc = r + dr, c + dc
        if 0 <= rr < rows and 0 <= cc < cols:
            yield rr, cc


def chord_candidates(board: Board):
    """Every (number_cell, openable_neighbours) whose flags currently match its value."""
    rows, cols = board.rows, board.cols
    out: list[tuple[tuple[int, int], tuple[tuple[int, int], ...]]] = []
    for r in range(rows):
        for c in range(cols):
            v = int(board.cells[r, c])
            if v < 0:
                continue
            nbrs = list(_nbrs(rows, cols, r, c))
            if sum(1 for rr, cc in nbrs if int(board.cells[rr, cc]) == FLAG) != v:
                continue
            opens = tuple(
                (rr, cc) for rr, cc in nbrs
                if int(board.cells[rr, cc]) in (COVERED, QUESTION)
            )
            if opens:
                out.append(((r, c), opens))
    return out


def cursor_route(cells, cursor=None, *, first_only=False):
    """Nearest-neighbor path followed by open-path 2-opt on small batches."""
    from math import dist
    remaining = set(cells)
    if not remaining:
        return []
    start = min(remaining) if cursor is None else cursor
    point, route = start, []
    while remaining:
        point = min(remaining,key=lambda c:(dist(point,c),c))
        route.append(point)
        if first_only:
            return route
        remaining.remove(point)
    if len(route) <= 64:
        for _ in range(3):
            changed = False
            for i in range(len(route)-1):
                prev = route[i-1] if i else start
                for j in range(i+1,len(route)):
                    nxt = route[j+1] if j+1<len(route) else None
                    old = dist(prev,route[i]) + (dist(route[j],nxt) if nxt else 0)
                    new = dist(prev,route[j]) + (dist(route[i],nxt) if nxt else 0)
                    if new < old - 1e-9:
                        route[i:j+1]=reversed(route[i:j+1])
                        changed=True
            if not changed:
                break
    return route


def joint_chord(board,physical,safe,flag_cost,chord_cost,cursor=None):
    """Count each shared flag and each newly opened cell once across the plan."""
    from itertools import combinations
    from math import dist
    safe=set(safe)
    options=[]
    for anchor,opens in chord_candidates(board):
        if board.cells[anchor]<=0 or len(opens)<2 or not safe.intersection(opens):
            continue
        if any(physical.cells[p]!=COVERED for p in opens):
            continue
        flags=frozenset(p for p in _nbrs(board.rows,board.cols,*anchor)
                        if board.cells[p]==FLAG and physical.cells[p]==COVERED)
        options.append((anchor,frozenset(opens),flags))
    def score(plan):
        return (len(set().union(*(p[1] for p in plan))) - len(plan)*chord_cost
                - len(set().union(*(p[2] for p in plan)))*flag_cost)
    def proximity(o):
        return (dist(cursor,o[0]) if cursor else 0,o[0])
    options.sort(key=proximity)
    best, gain = (), 0.
    pending = list(options)
    while pending:
        cluster = [pending.pop(0)]
        shared = set(cluster[0][1] | cluster[0][2])
        for _ in cluster:
            others = [p for p in pending if shared.intersection(p[1] | p[2])]
            for p in others:
                cluster.append(p)
                shared.update(p[1] | p[2])
                pending.remove(p)
        if len(cluster)<=12:
            plans=(plan for n in range(1,len(cluster)+1) for plan in combinations(cluster,n))
        else:
            # Bounded two-anchor lookahead still accounts for a shared prerequisite.
            plans=(*((p,) for p in cluster),*combinations(cluster,2))
        for plan in plans:
            value=score(plan)
            if value>gain:
                best,gain=plan,value
    if not best:
        return None
    anchor,opens,missing=min(best,key=lambda p:(len(p[2]),proximity(p)))
    if missing:
        return "flag",cursor_route(missing,cursor,first_only=True)[0],()
    return "chord",anchor,tuple(sorted(opens))


def plan_actions(board: Board, cells: Iterable[tuple[int, int]], *, cursor=None,
                 physical: Board | None = None, chords=True) -> list[Action]:
    """Cover `cells` (all proved safe by the solver) with the fewest mouse actions.

    Greedy set cover over the legal chords, then one plain click per leftover. Greedy is
    used deliberately: chords overlap by at most a handful of cells, and a wrong choice
    costs extra clicks, never correctness - every action opens a subset of `cells`.
    """
    target = {(int(r), int(c)) for r, c in cells}
    if physical is not None:
        target = {p for p in target if physical.cells[p] in (COVERED,QUESTION) and board.cells[p] in (COVERED,QUESTION)}
    remaining = set(target)
    actions: list[Action] = []
    physical = board if physical is None else physical
    candidates = []
    for anchor, opens in chord_candidates(board) if chords else ():
        if board.cells[anchor] <= 0 or not target.issuperset(opens):
            continue
        # A remembered mine may still be covered, and a human flag may be wrong.
        # A real chord uses every physical neighbour of the anchor.
        if all(board.cells[p] == physical.cells[p] for p in _nbrs(board.rows, board.cols, *anchor)):
            candidates.append((anchor, opens))

    while True:
        best: tuple[tuple[int, int], tuple[tuple[int, int], ...]] | None = None
        for cell, opens in candidates:
            gain = tuple(x for x in opens if x in remaining)
            if len(gain) >= MIN_CHORD_CELLS and (best is None or len(gain) > len(best[1])):
                best = (cell, gain)
        if best is None:
            break
        cell, gain = best
        actions.append(Action("chord", cell, gain))
        remaining.difference_update(gain)

    start = actions[-1].cell if actions else cursor
    actions.extend(Action("open", cell, (cell,)) for cell in cursor_route(remaining,start))
    return actions
