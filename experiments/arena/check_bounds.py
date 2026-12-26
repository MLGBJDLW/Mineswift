"""Exhaustively verify structural guess bounds on small visible positions.

No counting or matching function in the native engine constructs the oracle.
"""

import random
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations

from ms.native import core

from .check_residual import oracle


def check(seed, n):
    rng = random.Random(seed)
    engine = core.Frontier(3, 4)
    neighbours = []
    for i in range(12):
        r, c = divmod(i, 4)
        neighbours.append(
            sum(1 << j for j in range(12) if i != j and max(abs(j // 4 - r), abs(j % 4 - c)) == 1)
        )
    total = Counter()
    while total["checked"] < n:
        open_count = rng.randint(2, 6)
        ids = rng.sample(range(12), 12)
        exposed = ids[:open_count]
        live = ids[open_count:]
        k = rng.randint(1, min(5, len(live) - 1))
        mines = sum(1 << j for j in live[:k])
        clues = {i: (neighbours[i] & mines).bit_count() for i in exposed}
        raw = bytes([clues.get(i, 255) for i in range(12)])
        layouts = []
        for q in combinations(live, k):
            mask = sum(1 << j for j in q)
            if all((neighbours[i] & mask).bit_count() == value for i, value in clues.items()):
                layouts.append(mask)
        if len(layouts) < 2 or len(layouts) > 14:
            continue
        if any(len({m >> i & 1 for m in layouts}) < 2 for i in live):
            continue
        count, risk, opens, flags = engine.measure(raw, k)
        if opens or flags or count != len(layouts):
            raise AssertionError("incorrect feasible layout count")
        groups = engine.links(raw, k)
        locked = engine.unavoidable(raw, k)
        total["checked"] += 1
        total["layouts"] += len(layouts)
        total["groups"] += len(groups)
        total["bounds"] += len(locked)
        if not locked and not groups:
            continue
        adjacency = [
            sum(1 << j for j, c in enumerate(live) if neighbours[i] >> c & 1) for i in live
        ]
        local = [sum(1 << j for j, c in enumerate(live) if m >> c & 1) for m in layouts]
        result = oracle(adjacency, local)
        for position, p in locked:
            upper = sum(1 for m in layouts if not m >> position & 1)
            if max(result) > upper or abs(1.0 - upper / len(layouts) - p) > 1.0e-12:
                raise AssertionError(("matching upper bound", raw, position, p, upper, result))
        for a, b, kind in groups:
            if len(a) != len(b) or not a or set(a) & set(b):
                raise AssertionError("overlapping exchange")
            x, y = (sum(1 << c for c in side) for side in (a, b))
            for m in layouts:
                other = m ^ x ^ y
                if other not in layouts or m & (x | y) not in (x, y):
                    raise AssertionError("not a bijection of the posterior")
                for j in range(12):
                    if not (m | other) >> j & 1:
                        if (m & neighbours[j]).bit_count() != (other & neighbours[j]).bit_count():
                            raise AssertionError("a safe cell distinguishes the pair")
            if 2 * max(result) > len(layouts) or any(risk[c] != 0.5 for c in a + b):
                raise AssertionError("not an unavoidable coin flip")
            if kind in (1, 2) and any(result[live.index(c)] != max(result) for c in a + b):
                raise AssertionError("equal exterior observations lost information")
    return total


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=194072)
    p.add_argument("--n", type=int, default=2000)
    args = p.parse_args()
    print(check(args.seed, args.n))
