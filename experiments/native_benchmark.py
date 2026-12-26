"""Measure the same exact operations in the native and Python reference implementations."""

from contextlib import ExitStack, contextmanager
from math import comb
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
import json
import os
import numpy as np
from ms import decomposition, endgame, solver, world_partitions
from ms.board import Board, COVERED
from ms.native import core


@contextmanager
def backend(native):
    with ExitStack() as stack:
        for module in (decomposition, endgame, solver, world_partitions):
            stack.enter_context(patch.object(module, "core", core if native else None))
        decomposition.linear_pins.cache_clear()
        yield
        decomposition.linear_pins.cache_clear()


def timed(fn, reps=5):
    values = []
    for _ in range(reps):
        start = perf_counter()
        result = fn()
        values.append((perf_counter() - start) * 1000)
    return result, median(values)


def blank(n, k):
    b = Board(1, n, np.full((1, n), COVERED, np.int8), k)
    return b, tuple(range(n))


def full_search_reference(out):
    """Independently verify the compressed path scores with the general observation tree."""
    board, hidden = blank(17, 6)
    budget = 250_000_000
    start = perf_counter()
    worlds = endgame._worlds(board, hidden, comb(17, 6), 800_000)
    geometry = endgame._geometry(board, hidden, solver.NEIGHBOURS)
    safe, groups, _ = core.make_parts(*geometry, worlds)
    tree = core.Partitions(safe, groups)
    result = tree.compare(1, list(hidden), (1 << len(worlds)) - 1, budget)
    if not result or not result[-1]:
        raise RuntimeError("the general observation tree did not finish")
    report = {"worlds": len(worlds), "work_budget": budget, "result": result,
              "elapsed_ms": (perf_counter() - start) * 1000, "work_left": tree.remaining()}
    out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


def run(out=Path("reports/deep_native_benchmark.json")):
    if core is None:
        raise RuntimeError("build the native wheel before benchmarking")
    b, h = blank(12, 4)
    masks = endgame._worlds(b, h, comb(12, 4), 20000)
    group = [solver.Constraint(tuple(range(46)), 21)]

    def count():
        return solver.count_group_dp(group, 23)[:4]

    def samples():
        *_, pick = solver.count_group_dp(group, 23, sampler=True)
        return [pick(21, i * (comb(46, 21) - 1) // 63) for i in range(64)]

    def solve():
        # Give both kernels enough work to return an exact, comparable result.
        tree = world_partitions.WorldPartitions(b, h, masks, 5000000)
        return tree.compare(1, h)

    def observations():
        return endgame._observations(b, h, masks)

    results = {}
    for name, fn in (
        ("contour", count),
        ("64_uniform_rank_tickets", samples),
        ("flood_observations", observations),
        ("build_and_search_495", solve),
    ):
        with backend(False):
            ref, p = timed(fn)
        with backend(True):
            compiled, n = timed(fn)
        if ref != compiled:
            raise AssertionError(name)
        results[name] = dict(python_ms=p, native_ms=n, speedup=p / n)
        if name == "build_and_search_495":
            with backend(True), patch.dict(os.environ, {"MINESWIFT_ZOBRIST": "1"}):
                alternate, alternate_ms = timed(fn)
            if alternate != ref:
                raise AssertionError("Zobrist search disagrees with the reference")
            results[name]["native_zobrist_ms"] = alternate_ms
    large = []
    for n, k in ((17, 6), (18, 8)):
        b, h = blank(n, k)
        timings = []
        scores = []
        for _ in range(5):
            start = perf_counter()
            masks = endgame._worlds(b, h, comb(n, k), 800000)
            built = perf_counter()
            tree = world_partitions.WorldPartitions(b, h, masks, 250000)
            searched = perf_counter()
            result = tree.compare(1, h)
            end = perf_counter()
            if not result or not result[-1]:
                raise RuntimeError(f"incomplete search on {len(masks)} layouts")
            scores.append(result)
            timings.append([(built-start)*1000,(searched-built)*1000,(end-searched)*1000,(end-start)*1000])
        if any(score != scores[0] for score in scores):
            raise AssertionError("repeated exact searches disagreed")
        enum_ms,build_ms,search_ms,total_ms = map(median,zip(*timings))
        large.append(
            dict(
                cells=n,
                worlds=len(masks),
                enumerate_ms=enum_ms, build_ms=build_ms, search_ms=search_ms, total_ms=total_ms,
                complete=bool(result and result[-1]), work_budget=250000,
                chosen_cell=result[0], incumbent_wins=result[1], winning_worlds=result[2],
                samples_total_ms=[sample[-1] for sample in timings],
            )
        )
    report = dict(median_repeats=5, kernels=results, large_endgames=large)
    out.write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(report)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("reports/deep_native_benchmark.json"))
    parser.add_argument("--general-reference",action="store_true",help="solve the 12,376 layouts with the general tree")
    args=parser.parse_args()
    (full_search_reference if args.general_reference else run)(args.out)
