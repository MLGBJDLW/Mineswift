"""Independent enumeration of all legal observation branches on tiny games."""

import random
from argparse import ArgumentParser
from functools import lru_cache
from itertools import combinations

from ms.native import core


def oracle(graph, layouts):
    def branches(worlds, i):
        children = {}
        for value in worlds:
            if not (value >> i) & 1:
                label = (value & graph[i]).bit_count()
                children.setdefault(label, []).append(value)
        return [tuple(v) for v in children.values()]

    def click(worlds, i):
        parts = branches(worlds, i)
        if parts == [worlds]:
            return 0
        return sum(value(child) for child in parts)

    @lru_cache(None)
    def value(worlds):
        if len(worlds) == 1:
            return 1
        return max(click(worlds, i) for i in range(len(graph)))

    return [click(tuple(layouts), i) for i in range(len(graph))]


def check(rng, count):
    checked = 0
    while checked < count:
        size = rng.randint(3, 12)
        count_mines = rng.randint(1, size - 1)
        pool = [sum(1 << k for k in row) for row in combinations(range(size), count_mines)]
        layouts = rng.sample(pool, rng.randint(min(3, len(pool)), min(14, len(pool))))
        if any(len({(m >> k) & 1 for m in layouts}) < 2 for k in range(size)):
            continue
        masks = [0] * size
        probability = rng.choice([0.0, 0.1, 0.3, 0.5, 0.8, 1.0])
        for i, j in combinations(range(size), 2):
            if rng.random() < probability:
                masks[i] |= 1 << j
                masks[j] |= 1 << i
        first = rng.randrange(size)
        result = core.Frontier.end_masks(masks, layouts, first, 10_000_000)
        values = oracle(masks, layouts)
        if (
            result is None
            or result[1] != values[first]
            or result[2] != max(values)
            or values[result[0]] != result[2]
        ):
            raise AssertionError((masks, layouts, first, result, values))
        if core.Frontier.end_masks(masks, layouts, first, 1) is not None:
            raise AssertionError("budget cutoff returned a result")
        if len(result) > 4:
            for work in (result[3] // 2, result[3] - 1):
                stop = core.Frontier.end_masks(masks, layouts, first, work)
                if stop is None:
                    continue
                chosen, old, best, _, complete = stop
                if complete or old != values[first] or best != values[chosen] or best <= old:
                    raise AssertionError(("invalid partial bound", work, result, stop, values))
        checked += 1
        if checked % 1000 == 0:
            print(checked, flush=True)
    return checked


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=5000)
    p.add_argument("--seed", type=int, default=11723508)
    args = p.parse_args()
    print("exhaustively matched", check(random.Random(args.seed), args.count), flush=True)
