"""Prove moves from visible clues and count layouts under the global mine budget.

Per-component histograms are combined with the binomial placements in free cells.
Exact integer counts certify opens and flags. When a bounded count runs out of
work, decide() can rank guesses using weighted samples. deduce() requires proof.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from math import comb
from typing import Callable, Literal

import numpy as np

from .board import COVERED, FLAG, QUESTION, Board
from .decomposition import linear_pins, compile_factor
from .native import core

SAMPLE_SECONDS = 0.15  # wall-clock ceiling for the sampling fallback, per component

NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
ORTHOGONAL = ((-1,0), (0,-1), (0,1), (1,0))


@dataclass(frozen=True)
class Move:
    kind: Literal["open", "flag", "chord", "guess", "done"]
    cells: tuple[tuple[int, int], ...]
    p_mine: float | None  # None for policies that do not estimate mine risk
    reason: str


Cell = tuple[int, int]
GuessRanker = Callable[[Board, Cell, dict[Cell, int], int], Cell]


@dataclass(frozen=True)
class Constraint:
    cells: tuple[int, ...]  # cell ids (r * cols + c)
    mines: int


ComponentCache = dict[tuple[Constraint, ...],
                      tuple[list[int], list[dict[int, int]], dict[int, int], int, int]]


class BudgetExceeded(Exception):
    """The exact search tree grew past the latency budget; the caller must degrade."""


class Inconsistent(Exception):
    """No assignment satisfies the constraints: perception read something wrong."""


def _nbrs(rows: int, cols: int, r: int, c: int, offsets=NEIGHBOURS):
    for dr, dc in offsets.at(r,c) if hasattr(offsets,"at") else offsets:
        rr, cc = r + dr, c + dc
        if 0 <= rr < rows and 0 <= cc < cols:
            yield rr, cc


# --------------------------------------------------------------------------- #
# constraints from a visible board
# --------------------------------------------------------------------------- #
def raw_constraints(board: Board, *, strict: bool = False, offsets=NEIGHBOURS):
    """One constraint per revealed number: (covered neighbours, number - flags)."""
    rows, cols = board.rows, board.cols
    if core is not None and not hasattr(offsets,"at"):
        try:
            clues,frontier,free=core.raw_clues(board.cells.tobytes(),rows,cols,offsets,strict)
        except ValueError as exc:
            raise Inconsistent(str(exc)) from exc
        return [Constraint(tuple(c),k) for c,k in clues],set(frontier),set(free)
    if strict and np.any((board.cells < QUESTION) | (board.cells > len(offsets))):
        raise Inconsistent("unreadable cell or digit outside the selected rules")
    cons: list[Constraint] = []
    frontier: set[int] = set()
    pins: dict[int, bool] = {}
    for r in range(rows):
        for c in range(cols):
            v = int(board.cells[r, c])
            if v < 0:
                continue
            unk, flags = [], 0
            for rr, cc in _nbrs(rows, cols, r, c, offsets):
                x = int(board.cells[rr, cc])
                if x == FLAG:
                    flags += 1
                elif x == COVERED or x == QUESTION:
                    unk.append(rr * cols + cc)
            need = v - flags
            if strict:
                if not 0 <= need <= len(unk):
                    raise Inconsistent(f"clue at {(r, c)} needs {need} mines among {len(unk)} cells")
                if need == 0 or need == len(unk):
                    pin = need != 0
                    for cell in unk:
                        if pins.setdefault(cell, pin) != pin:
                            raise Inconsistent("two clues force opposite values on a cell")
            if unk:
                cons.append(Constraint(tuple(unk), need))
                frontier.update(unk)
    all_cov = {
        r * cols + c
        for r in range(rows)
        for c in range(cols)
        if int(board.cells[r, c]) in (COVERED, QUESTION)
    }
    return cons, frontier, all_cov - frontier


def certain_moves(raw: list[Constraint]) -> tuple[set[int], set[int]]:
    """Cells a single constraint already decides. Sound, cheap, no search."""
    safe: set[int] = set()
    mines: set[int] = set()
    for c in raw:
        if c.mines == 0:
            safe.update(c.cells)
        elif c.mines == len(c.cells):
            mines.update(c.cells)
    return safe - mines, mines


def simplify(raw: list[Constraint]) -> list[Constraint]:
    """Equivalent smaller equations, including every original forced variable."""
    def insert(table, cells, mines):
        if not 0 <= mines <= len(cells):
            raise Inconsistent("impossible residual mine count")
        if cells and table.setdefault(cells, mines) != mines:
            raise Inconsistent("two constraints disagree on the same cells")

    equations = {}
    for clue in raw:
        insert(equations, frozenset(clue.cells), clue.mines)
    pinned = {}
    while equations:
        facts = {}
        for cells, mines in equations.items():
            if mines in (0, len(cells)):
                for cell in cells:
                    value = int(mines != 0)
                    if facts.setdefault(cell, value) != value:
                        raise Inconsistent("a cell is forced both safe and mine")
        reduced = {}
        if facts:
            pinned.update(facts)
            for cells, mines in equations.items():
                insert(reduced, cells.difference(facts), mines - sum(facts.get(c, 0) for c in cells))
        else:
            # Keep A, replace its strict superset B by B-A. Total incidence
            # decreases on every replacement, including when no cell is pinned.
            by_anchor = defaultdict(list)
            changed = False
            for cells in sorted(equations, key=len):
                subset = next((s for c in cells for s in by_anchor.get(c, ()) if s < cells), None)
                if subset is None:
                    insert(reduced, cells, equations[cells])
                    by_anchor[min(cells)].append(cells)
                else:
                    insert(reduced, cells - subset, equations[cells] - equations[subset])
                    changed = True
            if not changed:
                pins = linear_pins(tuple((tuple(sorted(s)),k) for s,k in reduced.items()))
                if not pins:
                    break
                for c,v in pins.items():
                    insert(reduced, frozenset((c,)), v)
        equations = reduced
    return ([Constraint(tuple(sorted(c)), k) for c, k in equations.items()]
            + [Constraint((c,), value) for c, value in pinned.items()])


# --------------------------------------------------------------------------- #
# exact counting over one frontier component
# --------------------------------------------------------------------------- #
def _reduce(cur, value: list[int], undo: list[int]):
    """Decide whatever `cur` forces under the current `value` assignment.

    Returns the reduced constraint list, [] when nothing is left to decide, or None when
    the system became contradictory. Implicit decisions are appended to `undo`.
    """
    work = cur
    while True:
        out = []
        f0: list[int] = []
        f1: list[int] = []
        for cs, k in work:
            und = [i for i in cs if value[i] < 0]
            need = k - sum(1 for i in cs if value[i] == 1)
            if need < 0 or need > len(und):
                return None
            if und:
                out.append((tuple(und), need))
                if need == 0:
                    f0.extend(und)
                elif need == len(und):
                    f1.extend(und)
        if not out:
            return []
        if not f0 and not f1:
            return out
        if set(f0) & set(f1):
            return None
        for i in f0:
            if value[i] == 1:
                return None
            value[i] = 0
            undo.append(i)
        for i in f1:
            if value[i] == 0:
                return None
            value[i] = 1
            undo.append(i)
        work = out


def _rollback(value: list[int], undo: list[int], mark: int) -> None:
    while len(undo) > mark:
        value[undo.pop()] = -1


def _merged_clues(group):
    merged = {}
    for clue in group:
        key = tuple(sorted(clue.cells))
        if not 0 <= clue.mines <= len(key):
            raise Inconsistent("invalid mine count for a component clue")
        if merged.setdefault(key, clue.mines) != clue.mines:
            raise Inconsistent("two constraints disagree on the same cells")
    return merged


def enumerate_group(group: list[Constraint], max_nodes: int | None, *,
                    on_solution: Callable[[int], None] | None = None):
    """Exact counting on ONE component. Returns (cells, succ, hist, n_sol, nodes).

    Optional visitor receives each solution as a mine bitmask in sorted cell order.

    succ[j]  = number of solutions where cells[j] is a mine
    hist[m]  = number of solutions with exactly m mines
    n_sol    = total number of solutions (= sum(hist.values()))
    nodes    = search nodes used

    Counting is over the cells that constrain each other; a cell no constraint mentions is
    another component's business (or genuinely free) and reports succ 0, so the count stays
    exact instead of multiplying by 2^k.

    Fully decided constraints (k == 0 or k == |cells|) pin their cells outright. They are
    folded in first because their cells then need no branching:
      * if nothing undecided is left, a single solution is recorded;
      * otherwise the DFS runs and every recorded solution already includes those pins.

    Raises BudgetExceeded past max_nodes, Inconsistent when nothing satisfies the set.
    """
    merged = _merged_clues(group)
    cells = sorted({x for key in merged for x in key})
    idx = {c: i for i, c in enumerate(cells)}
    n = len(cells)

    succ_by_k: list[dict[int, int]] = [dict() for _ in range(n)]  # cell -> {k: mine worlds}
    hist: dict[int, int] = {}
    nodes = 0
    value = [-1] * n  # -1 undecided, 0 safe, 1 mine
    undo: list[int] = []

    open_cons: list[tuple[tuple[int, ...], int]] = []
    for key, k in merged.items():
        local = tuple(idx[x] for x in key)
        if k in (0, len(local)):
            pin = int(k != 0)
            for i in local:
                if value[i] not in (-1, pin):
                    raise Inconsistent("a cell is forced both safe and mine")
                value[i] = pin
        else:
            open_cons.append((local, k))

    def record() -> None:
        if on_solution is not None:
            on_solution(sum(1 << j for j in range(n) if value[j] == 1))
        m = 0
        for j in range(n):
            if value[j] == 1:
                m += 1
        hist[m] = hist.get(m, 0) + 1
        for j in range(n):
            if value[j] == 1:
                bucket = succ_by_k[j]
                bucket[m] = bucket.get(m, 0) + 1

    def dfs(cur) -> None:
        nonlocal nodes
        nodes += 1
        if max_nodes is not None and nodes > max_nodes:
            raise BudgetExceeded
        mark = len(undo)
        cur = _reduce(cur, value, undo)
        if cur is None:
            _rollback(value, undo, mark)
            return
        cell = -1
        for cs, need in sorted(cur, key=lambda t: len(t[0])):
            if need > 0:
                for cand in cs:
                    if value[cand] < 0:
                        cell = cand
                        break
            if cell >= 0:
                break
        if cell < 0:  # everything decided (pins count too)
            record()
            _rollback(value, undo, mark)
            return
        for val in (1, 0):
            value[cell] = val
            dfs(cur)
            value[cell] = -1
        _rollback(value, undo, mark)

    if open_cons:
        start = _reduce(open_cons, value, undo)
        if start is None:
            raise Inconsistent("no assignment satisfies the component")
        dfs(start)
        if not hist:
            raise Inconsistent("no assignment satisfies the component")
        n_sol = sum(hist.values())
    else:
        record()
        n_sol = 1
    return cells, succ_by_k, hist, n_sol, nodes


def sample_group(group: list[Constraint], rng: np.random.Generator, max_samples: int):
    """Estimate component counts by inverse-probability weighted attempts.

    A successful path contributes the product of its choice counts. A rejected
    path contributes zero. Histogram ratios are estimates, never proofs.
    """
    merged = _merged_clues(group)
    cells = sorted({c for key in merged for c in key})
    indices = {c: i for i, c in enumerate(cells)}
    constraints = [(tuple(indices[c] for c in key), k) for key, k in merged.items()]
    value = [-1] * len(cells)
    undo = []
    start = _reduce(constraints, value, undo)
    if start is None:
        raise Inconsistent("no assignment satisfies the component")
    hist = {}
    hits = [{} for _ in cells]
    mark = len(undo)
    nodes = 0
    deadline = time.perf_counter() + SAMPLE_SECONDS
    for _ in range(max_samples):
        cur = start
        weight = 1
        while cur:
            if nodes >= 2_000_000 or time.perf_counter() >= deadline:
                break
            nodes += 1
            unknown, need = min(cur, key=lambda clue: len(clue[0]))
            weight *= comb(len(unknown), need)
            chosen = set(rng.choice(unknown, size=need, replace=False))
            for i in unknown:
                value[i] = int(i in chosen)
                undo.append(i)
            cur = _reduce(cur, value, undo)
        if cur == []:
            mines = sum(value)
            hist[mines] = hist.get(mines, 0) + weight
            for i, bit in enumerate(value):
                if bit:
                    bucket = hits[i]
                    bucket[mines] = bucket.get(mines, 0) + weight
        _rollback(value, undo, mark)
        if not start or nodes >= 2_000_000 or time.perf_counter() >= deadline:
            break
    if not hist:
        raise BudgetExceeded("no complete sample within the component budget")
    return cells, hits, hist, sum(hist.values()), nodes


# --------------------------------------------------------------------------- #
# independent components
# --------------------------------------------------------------------------- #
def components(cons: list[Constraint]) -> list[list[Constraint]]:
    if core is not None:
        return [[cons[i] for i in ids] for ids in core.components([q.cells for q in cons])]
    parent = list(range(len(cons)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner: dict[int, int] = {}
    for i, c in enumerate(cons):
        for cell in c.cells:
            if cell in owner:
                a, b = find(i), find(owner[cell])
                if a != b:
                    parent[a] = b
            else:
                owner[cell] = i
    groups: dict[int, list[Constraint]] = {}
    for i, c in enumerate(cons):
        groups.setdefault(find(i), []).append(c)
    return list(groups.values())


def count_group_dp(group: list[Constraint], cols: int, *, max_states: int | None = None, sampler=False):
    """Exact histograms with shared suffixes for large frontier counts.

    At a fixed sweep position two prefixes with identical outstanding clue counts
    admit the same completions. Keep their multiplicities by total mines. A backward
    pass joins each mine edge's prefix and suffix histograms to get its marginal.
    """
    if any(not 0 <= clue.mines <= len(clue.cells) for clue in group):
        raise Inconsistent("invalid mine count for a component clue")
    group = list(dict.fromkeys(c for c in group if c.cells))
    if not group:
        return [], [], {0: 1}, 1, 0
    cells = sorted({x for clue in group for x in clue.cells})
    indices = {cell: i for i, cell in enumerate(cells)}
    column_order = sorted(cells, key=lambda c: (c % cols, c // cols))
    graph = {c: set() for c in cells}
    for clue in group:
        for cell in clue.cells:
            graph[cell].update(clue.cells)
    # A sweep from a peripheral vertex also follows diagonal or folded chains.
    neighbors = {c: sorted(ns - {c}, key=lambda j: (len(graph[j]), j))
                 for c, ns in graph.items()}

    def breadth_first(start):
        queue = deque([start])
        seen = {start}
        order = []
        while queue:
            cell = queue.popleft()
            order.append(cell)
            for other in neighbors[cell]:
                if other not in seen:
                    seen.add(other)
                    queue.append(other)
        return order

    def sweep_cost(order):
        positions = {cell: i for i, cell in enumerate(order)}
        delta = [0] * len(order)
        for clue in group:
            places = [positions[c] for c in clue.cells]
            delta[min(places)] += 1
            delta[max(places)] -= 1
        live = peak = area = 0
        for change in delta:
            live += change
            peak = max(peak, live)
            area += live
        return peak, area

    orders = [cells, column_order]
    bfs = breadth_first(min(cells, key=lambda c: (len(neighbors[c]), c)))
    if len(bfs) == len(cells):
        orders.extend((bfs, breadth_first(bfs[-1])))
    order = min(orders, key=sweep_cost)
    touches = {c: [] for c in cells}
    places = {c: i for i, c in enumerate(order)}
    for j, clue in enumerate(group):
        for remaining, cell in enumerate(sorted(clue.cells, key=places.get, reverse=True)):
            touches[cell].append((j, remaining))

    root = tuple(clue.mines for clue in group)
    if core is not None:
        try:
            plan = core.Contour([indices[c] for c in order], [touches[c] for c in order], root,
                                (1 << 63) - 1 if max_states is None else max_states)
        except RuntimeError as exc:
            raise BudgetExceeded from exc
        except ValueError as exc:
            raise Inconsistent(str(exc)) from exc
        total = plan.histogram()
        hits, states = plan.marginals()
        result = cells, hits, total, sum(total.values()), states
        return (*result, plan.unrank) if sampler else result
    prefixes = {root: {0: 1}}
    layers = []
    states = 0
    for cell in order:
        states += len(prefixes)
        if max_states is not None and states > max_states:
            raise BudgetExceeded
        edges = {}
        following = {}
        for residual, hist in prefixes.items():
            children = []
            for bit in (0, 1):
                if any(not 0 <= residual[j] - bit <= left for j, left in touches[cell]):
                    continue
                child = list(residual)
                for j, _ in touches[cell]:
                    child[j] -= bit
                key = tuple(child)
                children.append((bit, key))
                target = following.setdefault(key, {})
                for k, n in hist.items():
                    target[k + bit] = target.get(k + bit, 0) + n
            edges[residual] = children
        layers.append((prefixes, edges))
        prefixes = following
    terminal = (0,) * len(group)
    if terminal not in prefixes:
        raise Inconsistent("no assignment satisfies the component")
    total = prefixes[terminal]
    succ = [{} for _ in cells]
    suffixes = {terminal: {0: 1}}
    tails = []
    for cell, (prefix, edges) in zip(reversed(order), reversed(layers)):
        if sampler:
            tails.append(suffixes)
        before = {}
        hits = succ[indices[cell]]
        for residual, children in edges.items():
            tail = {}
            for bit, key in children:
                for k, n in suffixes.get(key, {}).items():
                    tail[k + bit] = tail.get(k + bit, 0) + n
                    if bit:
                        for j, m in prefix[residual].items():
                            s = j + 1 + k
                            hits[s] = hits.get(s, 0) + m * n
            before[residual] = tail
        suffixes = before
    result = cells, succ, total, sum(total.values()), states
    if not sampler:
        return result
    def unrank(mines, ticket):
        if not 0 <= ticket < total.get(mines,0):
            raise ValueError("ticket outside mine-count bucket")
        key, mask = root, 0
        for cell, (_,edges), suffix in zip(order,layers,reversed(tails)):
            for bit,child in edges[key]:
                n = suffix.get(child,{}).get(mines-bit,0)
                if ticket < n:
                    mask |= bit << indices[cell]
                    mines -= bit
                    key = child
                    break
                ticket -= n
        return mask
    return (*result, unrank)


def _count_component(group, cols, max_nodes):
    dfs_limit = 1500 if max_nodes is None else min(1500, max_nodes)
    try:
        return enumerate_group(group, dfs_limit)
    except BudgetExceeded:
        if max_nodes == dfs_limit:
            raise
    available = None if max_nodes is None else max_nodes - dfs_limit
    allowance = (1 << 62) if available is None else available
    budget = [allowance]
    cells, hits, hist, _ = compile_factor(group, cols, budget)
    return cells, hits, hist, sum(hist.values()), dfs_limit + allowance - budget[0]


def comps_hist(comps: list[dict], budget: int) -> dict[int, int]:
    """Convolve every component's mine histogram into one distribution."""
    out: dict[int, int] = {0: 1}
    for comp in comps:
        out = convolve(out, comp["hist"], budget)
    return out


def convolve(dist: dict[int, int], hist: dict[int, int], budget: int) -> dict[int, int]:
    out: dict[int, int] = {}
    for k, w in dist.items():
        for m, hw in hist.items():
            if k + m <= budget:
                out[k + m] = out.get(k + m, 0) + w * hw
    return out


class Solver:
    """Exact-by-construction, latency-bounded."""

    def __init__(self, seed: int = 0, max_nodes: int | None = 200_000, max_samples: int = 3000,
                 *, offsets=NEIGHBOURS):
        self.offsets = offsets
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.max_nodes = max_nodes
        self.max_samples = max_samples
        self.last_stats: dict = {}

    def _propagate(self, board: Board, stats: dict) -> Move | None:
        cols = board.cols
        covered = int(board.covered().sum())
        if not 0 <= board.mines_left <= covered:
            raise Inconsistent("mine counter is outside the covered cell count")
        raw, frontier, outside = raw_constraints(board, strict=True, offsets=self.offsets)
        if not covered:
            self.last_stats = {"kind": "done"}
            return Move("done", (), 0.0, "no covered cells")

        safe, mines = certain_moves(raw)
        if not len(mines) <= board.mines_left <= covered - len(safe):
            raise Inconsistent("local proofs contradict the global mine counter")
        stats.update(raw_cons=len(raw), frontier=len(frontier), outside=len(outside))
        if safe:
            stats.update(kind="certain_open", decided=len(safe))
            self.last_stats = stats
            return Move(
                "open",
                tuple(sorted((x // cols, x % cols) for x in safe)),
                0.0,
                f"propagation: {len(safe)} cell(s) safe",
            )
        if mines:
            stats.update(kind="certain_flag", decided=len(mines))
            self.last_stats = stats
            return Move(
                "flag",
                tuple(sorted((x // cols, x % cols) for x in mines)),
                1.0,
                f"propagation: {len(mines)} cell(s) are mines",
            )

        return None

    def _global_move(self, stats: dict, safe_now: set[Cell], certain_mine: set[Cell]) -> Move | None:
        if safe_now:
            stats.update(kind="certain_open_full", decided=len(safe_now))
            self.last_stats = stats
            return Move("open", tuple(sorted(safe_now)), 0.0,
                        f"probabilities: {len(safe_now)} cell(s) provably safe")
        if certain_mine:
            stats.update(kind="certain_flag_full", decided=len(certain_mine))
            self.last_stats = stats
            return Move("flag", tuple(sorted(certain_mine)), 1.0,
                        f"probabilities: {len(certain_mine)} cell(s) provably mines")

        return None

    def deduce(self, board: Board, *, belief: dict[Cell, float] | None = None) -> Move | None:
        """Return a proven move or done. None certifies a guess. A capped search may raise BudgetExceeded."""
        if belief is not None:
            belief.clear()
        stats: dict = {}
        move = self._propagate(board, stats)
        if move is not None:
            return move
        counts: dict[Cell, int] = {}
        probs, _ = self.measure(board, stats, mine_counts=counts, exact_only=True)
        stats["kind"] = "guess"
        self.last_stats = stats
        move = self._global_move(stats, {rc for rc, n in counts.items() if n == 0},
                                 {rc for rc, n in counts.items() if n == stats["solutions"]})
        if move is None and belief is not None:
            belief.update(probs)
        return move

    def decide(self, board: Board, *, guess_ranker: GuessRanker | None = None,
               exact_guess_counts: dict[Cell, int] | None = None) -> Move:
        """Play normally; expose counts only on an exactly measured guess if requested."""
        if exact_guess_counts is not None:
            exact_guess_counts.clear()
        stats: dict = {}
        move = self._propagate(board, stats)
        if move is not None:
            return move
        counts: dict[Cell, int] = {}
        probs, _ = self.measure(board, stats, mine_counts=counts)
        if not stats["degraded"]:
            move = self._global_move(stats, {rc for rc, n in counts.items() if n == 0},
                                     {rc for rc, n in counts.items() if n == stats["solutions"]})
            if move is not None:
                return move
        best = min(probs, key=lambda rc: (counts[rc], -self._adjacent_numbers(board, rc)))
        reason = f"guess: min p={probs[best]:.4f}"
        if exact_guess_counts is not None and not stats["degraded"]:
            exact_guess_counts.update(counts)
        if guess_ranker is not None and not stats["degraded"]:
            pick = guess_ranker(board, best, counts, stats["solutions"])
            if pick != best and counts.get(pick) == counts[best]:
                best = pick
                reason += " | lookahead broke exact-risk tie"
        p = probs[best]
        stats.update(kind="guess", guess_p=p)
        self.last_stats = stats
        return Move("guess", (best,), float(p), reason)

    # -- probability engine ------------------------------------------------ #
    def measure(self, board: Board, stats: dict | None = None, *,
                mine_counts: dict[Cell, int] | None = None, exact_only: bool = False,
                component_cache: ComponentCache | None = None,
                open_without_clues: tuple[Cell, ...] = ()):
        """Per-cell mine probability over the visible board; returns (probs, comps).

        When supplied, ``mine_counts`` receives integer numerators over ``stats['solutions']``.
        These are exact when ``stats['degraded']`` is false. All counts validate the
        visible clues. ``exact_only`` propagates BudgetExceeded on exhausting the budget.

        Method (no heuristics): every arrangement of mines consistent with the revealed
        numbers and the remaining mine count is a "world". A cell's probability is the
        fraction of worlds containing a mine there. Worlds are grouped by the per-component
        mine count k, so the sum over worlds collapses to
            sum_k  ways(comp uses k) * ways(rest of board fits | k) * P(cell | comp, k)
        where the last factor is exact inside the component (enumerated).
        """
        cols = board.cols
        budget = int(board.mines_left)
        if budget < 0:
            raise Inconsistent(f"mine counter is negative ({budget})")
        stats = {} if stats is None else stats
        raw, _, outside = raw_constraints(board, strict=True, offsets=self.offsets)
        if open_without_clues:
            # Vision has established an open surface, but its numeral is
            # unresolved. Encode safety, without inventing a zero clue.
            covered = board.covered()
            for r, c in open_without_clues:
                if not (0 <= r < board.rows and 0 <= c < cols and covered[r, c]):
                    raise Inconsistent("unresolved clue must have a covered placeholder")
                index = r * cols + c
                raw.append(Constraint((index,), 0))
                outside.discard(index)

        comps = []
        degraded = False
        for g in components(simplify(raw)):
            try:
                if component_cache is None:
                    measured = _count_component(g, cols, self.max_nodes)
                else:
                    key = tuple(sorted(set(g), key=lambda c: (c.cells, c.mines)))
                    # Only exhaustive counts are cached; the original traversal sets
                    # the cost. Do not seed this cache with approximate sample counts.
                    measured = component_cache.get(key)
                    if measured is None:
                        measured = _count_component(g, cols, self.max_nodes)
                        component_cache[key] = measured
                    elif self.max_nodes is not None and measured[-1] > self.max_nodes:
                        raise BudgetExceeded
                cells, succ_by_k, hist, n_sol, _ = measured
            except BudgetExceeded:
                if exact_only:
                    raise
                cells, succ_by_k, hist, n_sol, _ = sample_group(g, self.rng, self.max_samples)
                degraded = True
            comps.append({"cells": cells, "hist": hist, "n_sol": n_sol,
                          "succ_of": {cells[j]: dict(succ_by_k[j])
                                      for j in range(len(cells))}})
        stats.update(components=len(comps), degraded=degraded)

        free_cells = sorted(outside)
        free_n = len(free_cells)

        # Distribute mines between the components: dist[k] = ways to place exactly k mines
        # on the whole frontier; the free cells take the remainder with a binomial factor.
        dist: dict[int, int] = {0: 1}
        for comp in comps:
            dist = convolve(dist, comp["hist"], budget)

        def fit(used: int) -> int:
            """How many complete boards fit if `used` mines sit on the enumerated frontier."""
            left = budget - used
            if free_n:
                return comb(free_n, left) if 0 <= left <= free_n else 0
            return 1 if left == 0 else 0

        total_w = sum(w * fit(k) for k, w in dist.items())
        if total_w == 0:
            if degraded:
                raise BudgetExceeded("sampled components missed the global mine budget")
            raise Inconsistent(f"mine counter {budget} is impossible for this visible board")
        stats["solutions"] = total_w

        probs: dict[tuple[int, int], float] = {}
        for idx, comp in enumerate(comps):
            others: dict[int, int] = {0: 1}
            for j, other in enumerate(comps):
                if j != idx:
                    others = convolve(others, other["hist"], budget)
            completions = {k: sum(rw * fit(k + rk) for rk, rw in others.items())
                           for k in comp["hist"]}
            for cell, by_k in comp["succ_of"].items():
                mine_mass = sum(hits * completions[k] for k, hits in by_k.items())
                rc = (cell // cols, cell % cols)
                probs[rc] = mine_mass / total_w
                if mine_counts is not None:
                    mine_counts[rc] = mine_mass

        if free_n:
            mass = 0
            for k, ways in dist.items():
                left = budget - k
                if 0 <= left <= free_n:
                    mass += ways * comb(free_n, left) * left
            # Symmetry: mass sums the mines over all free cells and all worlds.
            each_mass = mass // free_n
            pf = each_mass / total_w
            for cell in free_cells:
                rc = (cell // cols, cell % cols)
                probs[rc] = pf
                if mine_counts is not None:
                    mine_counts[rc] = each_mass

        return probs, comps

    # -- helpers ----------------------------------------------------------- #
    def _adjacent_numbers(self, board: Board, rc) -> int:
        """Tiebreak only: cells touching more revealed numbers teach us more."""
        rows, cols = board.rows, board.cols
        return sum(1 for rr, cc in _nbrs(rows, cols, *rc, self.offsets) if int(board.cells[rr, cc]) >= 0)
