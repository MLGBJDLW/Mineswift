"""Exact preprocessing and conditional products of frontier components."""
from functools import lru_cache
from math import gcd

from .native import core


@lru_cache(maxsize=2048)
def linear_pins(equations):
    from .solver import Inconsistent
    if len(equations) < 2:
        return {}
    if core is not None:
        try:
            return core.linear_pins([s for s, _ in equations], [k for _, k in equations])
        except ValueError as exc:
            raise Inconsistent(str(exc)) from exc
    rows = [({i: 1 for i in s}, k) for s, k in equations]
    pivot = 0
    for col in sorted(set().union(*(row for row, _ in rows))):
        next_row = next((j for j in range(pivot, len(rows)) if col in rows[j][0]), None)
        if next_row is None:
            continue
        rows[pivot], rows[next_row] = rows[next_row], rows[pivot]
        base, value = rows[pivot]
        for j, (row, rhs) in enumerate(rows):
            if j == pivot or col not in row:
                continue
            a, b = base[col], row[col]
            row = {i: v for i in row.keys() | base.keys() if (v := a*row.get(i,0) - b*base.get(i,0))}
            rhs = a*rhs - b*value
            divisor = gcd(rhs, *row.values()) or 1
            rows[j] = {i: v//divisor for i,v in row.items()}, rhs//divisor
        pivot += 1
        if pivot == len(rows):
            break
    pins = {}
    for row, rhs in rows:
        low, high = sum(v for v in row.values() if v < 0), sum(v for v in row.values() if v > 0)
        divisor = gcd(*row.values())
        if not low <= rhs <= high or (divisor and rhs % divisor):
            raise Inconsistent("inconsistent binary linear system")
        if rhs in (low, high):
            for i,v in row.items():
                bit = int((v > 0) == (rhs == high))
                if pins.setdefault(i, bit) != bit:
                    raise Inconsistent("conflicting binary pins")
    return pins


def separator(group):
    """Tarjan low links on the primal graph. Removing a cut variable separates equations."""
    graph = {}
    for clue in group:
        for c in clue.cells:
            graph.setdefault(c,set()).update(clue.cells)
    start = min(graph)
    stamp, cuts = {}, {}
    def visit(c, parent):
        stamp[c] = len(stamp)
        low = stamp[c]
        sizes, size = [], 1
        for j in sorted(graph[c] - {c}):
            if j == parent:
                continue
            if j in stamp:
                low = min(low, stamp[j])
                continue
            back, n = visit(j, c)
            size += n
            low = min(low, back)
            if back >= stamp[c]:
                sizes.append(n)
        if sizes:
            sizes.append(len(graph)-1-sum(sizes))
            if sum(x > 0 for x in sizes) >= 2:
                cuts[c] = max(sizes)
        return low, size
    visit(start, None)
    return min(cuts, key=lambda c: (cuts[c],c)) if cuts else None


def compile_factor(group, cols, budget):
    """Condition cut variables once. Each leaf is a counted and rankable contour."""
    from .solver import BudgetExceeded, Constraint, Inconsistent, components, count_group_dp, convolve
    cells = sorted({c for clue in group for c in clue.cells})
    cut = separator(group) if len(cells) >= 12 else None
    if cut is None:
        cells, hits, hist, _, states, unrank = count_group_dp(group, cols, max_states=budget[0], sampler=True)
        if budget[0] is not None:
            budget[0] -= states
        return cells, hits, hist, unrank
    if budget[0] is not None:
        budget[0] -= 1
        if budget[0] < 0:
            raise BudgetExceeded
    indices = {c:i for i,c in enumerate(cells)}
    limit = len(cells)
    hist, hits, branches = {}, [{} for _ in cells], []
    def add(a,b):
        for k,v in b.items():
            a[k] = a.get(k,0)+v
    for bit in (0,1):
        conditioned = [Constraint(tuple(c for c in q.cells if c!=cut), q.mines-bit*int(cut in q.cells)) for q in group]
        if any(not 0 <= q.mines <= len(q.cells) for q in conditioned):
            continue
        try:
            factors = [compile_factor(g,cols,budget) for g in components([q for q in conditioned if q.cells])]
        except Inconsistent:
            continue
        suffix = [{} for _ in range(len(factors)+1)]
        suffix[-1] = {0:1}
        for j in reversed(range(len(factors))):
            suffix[j] = convolve(factors[j][2],suffix[j+1],limit)
        branch_hist = {k+bit:v for k,v in suffix[0].items()}
        add(hist,branch_hist)
        if bit:
            add(hits[indices[cut]],branch_hist)
        prefix = {bit:1}
        for j,(local, marginals, totals, _) in enumerate(factors):
            rest = convolve(prefix,suffix[j+1],limit)
            for c, counts in zip(local,marginals):
                add(hits[indices[c]],convolve(counts,rest,limit))
            prefix = convolve(prefix,totals,limit)
        branches.append((bit,factors,suffix,branch_hist))
    if not hist:
        raise Inconsistent("no branch satisfies the cut variable")
    def unrank(k,ticket):
        for bit,factors,suffix,counts in branches:
            if ticket >= counts.get(k,0):
                ticket -= counts.get(k,0)
                continue
            mask = bit << indices[cut]
            k -= bit
            for j,(local,_,totals,pick) in enumerate(factors):
                for n,ways in sorted(totals.items()):
                    tail = suffix[j+1].get(k-n,0)
                    if ticket >= ways*tail:
                        ticket -= ways*tail
                        continue
                    rank,ticket = divmod(ticket,tail)
                    bits = pick(n,rank)
                    for i,c in enumerate(local):
                        if bits & (1<<i):
                            mask |= 1<<indices[c]
                    k -= n
                    break
            return mask
        raise ValueError("ticket outside mine-count bucket")
    return cells,hits,hist,unrank
