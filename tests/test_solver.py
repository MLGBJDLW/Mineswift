"""Regression tests for the exact core. These are the tests that matter: every one of them
compares the solver against brute force, so a refactor that breaks exactness fails here
instead of quietly costing win rate in the evaluator.
"""
from __future__ import annotations

import itertools
import random

import numpy as np
import pytest

from ms.board import COVERED, FLAG, QUESTION, UNREADABLE, Board
from ms.engine import Config, Minefield, neighbour_ids
from ms.solver import (BudgetExceeded, Inconsistent, Solver, Constraint, count_group_dp,
                       enumerate_group, raw_constraints, sample_group, simplify)


def brute(cells, group):
    """All assignments of `cells` satisfying `group` - the definition of truth here."""
    out = []
    for bits in itertools.product([0, 1], repeat=len(cells)):
        st = dict(zip(cells, bits))
        if all(sum(st[x] for x in c.cells) == c.mines for c in group):
            out.append(st)
    return out


def random_group(rng, n_cells, n_cons):
    cells = list(range(100, 100 + n_cells))
    group = []
    for _ in range(n_cons):
        k = rng.randint(1, n_cells)
        group.append(Constraint(tuple(sorted(rng.sample(cells, k))), rng.randint(0, k)))
    return cells, group


@pytest.mark.parametrize("trial", range(120))
def test_enumeration_matches_brute_force(trial):
    """The enumerated counts must equal the counts a brute-force solver computes.

    Note the contract: a cell that no constraint mentions is not part of the component's
    count (it is another component's business, or free), so the brute-force reference is
    taken over the mentioned cells only.
    """
    rng = random.Random(trial)
    cells, group = random_group(rng, rng.randint(1, 8), rng.randint(1, 3))
    # brute force only over the cells the constraints mention: the others are free and are
    # deliberately not part of this component's count
    mentioned = sorted({x for c in group for x in c.cells})
    ref = brute(mentioned, group)
    if not ref:
        with pytest.raises(Inconsistent):
            count_group_dp(group, 4)
        with pytest.raises(Inconsistent):
            enumerate_group(group, 10 ** 7)
        return
    gc, succ_by_k, hist, n_sol, _ = enumerate_group(group, 10 ** 7)
    assert count_group_dp(group, 4)[:4] == (gc, succ_by_k, hist, n_sol)
    expected_hist: dict[int, int] = {}
    for st in ref:
        m = sum(v for k, v in st.items() if k in mentioned)
        expected_hist[m] = expected_hist.get(m, 0) + 1
    assert hist == expected_hist
    assert n_sol == sum(expected_hist.values())
    assert set(gc) == set(mentioned)
    for j, cell in enumerate(gc):
        assert sum(succ_by_k[j].values()) == sum(1 for st in ref if st[cell] == 1)
        # and the per-k split is exact too, not just the total
        for m, count in succ_by_k[j].items():
            want = sum(1 for st in ref if st[cell] == 1
                       and sum(v for k, v in st.items() if k in mentioned) == m)
            assert count == want


def test_large_exact_sweep_counts_marginals_without_listing_worlds():
    # For each fixed value of the hub, the other pairs admit 2**35 or 1 completions.
    group = [Constraint((0, 2*i + 1, 2*i + 2), 1) for i in range(35)]
    _, mine, hist, _, _ = count_group_dp(group, 72)
    assert hist == {35: 2**35, 1: 1}
    assert mine[0] == {1: 1}
    assert all(m == {35: 2**34} for m in mine[1:])


@pytest.mark.parametrize("trial", range(80))
def test_simplify_preserves_solution_set(trial):
    rng = random.Random(1000 + trial)
    cells, group = random_group(rng, rng.randint(2, 7), rng.randint(1, 3))
    ref = brute(cells, group)
    try:
        simp = simplify(group)
    except Inconsistent:
        assert not ref
        return
    assert {x for c in simp for x in c.cells} == {x for c in group for x in c.cells}
    assert brute(cells, simp) == ref


def test_inverse_path_weights_with_different_branch_sizes(monkeypatch):
    group = [Constraint((0, 1), 1), Constraint((1, 2, 3), 1)]
    # Four equally weighted trial tickets. Two reach B immediately, the other
    # two split between C and D; all three layouts must have equal mass.
    class Tickets:
        picks = iter((1, 1, 0, 2, 0, 3))

        def choice(self, cells, *, size, replace):
            picked = next(self.picks)
            assert size == 1 and not replace and picked in cells
            return [picked]

    monkeypatch.setattr("ms.solver.SAMPLE_SECONDS", 30)
    cells, hits, hist, total, _ = sample_group(group, Tickets(), 4)
    exact_cells, exact_hits, exact_hist, exact_total, _ = enumerate_group(group, None)
    assert cells == exact_cells and total == 4 * exact_total
    assert hist == {k: 4 * n for k, n in exact_hist.items()}
    assert hits == [{k: 4 * n for k, n in h.items()} for h in exact_hits]
    assert sum(hits[1].values()) * 3 == total
    assert sample_group([Constraint((0, 1), 2)], Tickets(), 1)[:4] == (
        [0, 1], [{2: 1}, {2: 1}], {2: 1}, 1)


def test_one_sample_cannot_prove_an_open_or_flag():
    cells = np.array([[COVERED, 1, COVERED, COVERED, COVERED]], dtype=np.int8)
    solver = Solver(max_nodes=0, max_samples=1)
    exposed_counts = {}
    move = solver.decide(Board(1, 5, cells, 2), exact_guess_counts=exposed_counts)
    assert move.kind == "guess" and solver.last_stats["degraded"] and not exposed_counts


@pytest.mark.parametrize("numerators", [(1, 10**24 - 1), (10**24 - 1, 5*10**23, 5*10**23 + 1)])
def test_near_certainty_is_still_a_guess(monkeypatch, numerators):
    total = 10**24
    board = Board(1, len(numerators), np.full((1, len(numerators)), COVERED, np.int8),
                  sum(numerators) // total)
    solver = Solver()

    def measured(board, stats, *, mine_counts):
        stats.update(solutions=total, degraded=False)
        mine_counts.update({(0, i): n for i, n in enumerate(numerators)})
        return {p: n / total for p, n in mine_counts.items()}, []

    monkeypatch.setattr(solver, "measure", measured)
    assert solver.decide(board).kind == "guess"


def test_budgeted_solver_switches_to_exact_dp_and_accounts_for_cache_work(monkeypatch):
    group = [Constraint((0, 2*i + 1, 2*i + 2), 1) for i in range(35)]
    board = Board(1, 71, np.full((1, 71), COVERED, np.int8), 35)
    monkeypatch.setattr("ms.solver.raw_constraints", lambda *args, **kw: (group, set(range(71)), set()))
    monkeypatch.setattr("ms.solver.sample_group", lambda *_: pytest.fail("sampled an exact component"))
    stats, counts, cache = {}, {}, {}
    Solver(max_nodes=3000).measure(board, stats, mine_counts=counts, component_cache=cache)
    assert stats["solutions"] == 2**35 and not stats["degraded"]
    assert counts[(0, 0)] == 0 and list(counts.values())[1:] == [2**34] * 70
    with pytest.raises(BudgetExceeded):
        Solver(max_nodes=1510).measure(board, exact_only=True, component_cache=cache)
    with pytest.raises(BudgetExceeded):
        count_group_dp(group, board.cols, max_states=10)


def test_unreadable_cell_cannot_create_a_false_local_proof():
    board = Board(1, 3, np.array([[UNREADABLE, 1, COVERED]], np.int8), 1)
    with pytest.raises(Inconsistent):
        Solver().decide(board)
    with pytest.raises(Inconsistent):
        Solver().measure(board)


@pytest.mark.parametrize(("digit", "budget"), [(0, 1), (1, 0)])
def test_impossible_budget_rejects_a_local_proof(digit, budget):
    board = Board(1, 2, np.array([[digit, COVERED]], np.int8), budget)
    with pytest.raises(Inconsistent):
        Solver().deduce(board)


def exact_probabilities(visible, cfg, nb, mines_total):
    """Brute force over the whole covered set: the definition of a correct probability."""
    n = cfg.rows * cfg.cols
    cov = [i for i in range(n) if visible[i] == COVERED]
    need = mines_total - int((visible == FLAG).sum())
    cons = []
    for i in range(n):
        v = int(visible[i])
        if v < 0:
            continue
        ns = [j for j in nb[i] if j >= 0]
        cons.append(([j for j in ns if visible[j] == COVERED],
                     v - sum(1 for j in ns if visible[j] == FLAG)))
    succ = {c: 0 for c in cov}
    total = 0
    for bits in itertools.product([0, 1], repeat=len(cov)):
        if sum(bits) != need:
            continue
        st = dict(zip(cov, bits))
        if all(sum(st[x] for x in cl) == k for cl, k in cons):
            total += 1
            for c, b in st.items():
                succ[c] += b
    return None if total == 0 else {c: succ[c] / total for c in cov}


@pytest.mark.parametrize("size,mines", [(5, 6), (6, 8)])
def test_probabilities_match_brute_force(size, mines):
    cfg = Config(size, size, mines)
    nb = neighbour_ids(size, size)
    checked = 0
    for seed in range(120):
        rng = np.random.default_rng(seed)
        mf = Minefield(cfg, rng)
        for _ in range(4):
            mf.click(int(rng.integers(0, size * size)))
            if mf.exploded:
                break
        if mf.exploded or not mf.placed:
            continue
        vis = mf.visible.copy()
        if int((vis == COVERED).sum()) > 15:
            continue
        ref = exact_probabilities(vis, cfg, nb, mines)
        if ref is None:
            continue
        board = Board(size, size, vis.reshape(size, size).copy(), mf.mines_left_counter())
        probs, _ = Solver(seed=seed).measure(board, {})
        model = {r * size + c: probs[(r, c)]
                 for r in range(size) for c in range(size) if vis[r * size + c] == COVERED}
        for cell in ref:
            assert abs(model[cell] - ref[cell]) < 1e-9, (seed, cell)
        checked += 1
    assert checked > 3, "not enough boards exercised"


def test_question_marks_are_openable():
    cells = np.full((5, 5), COVERED, dtype=np.int8)
    cells[2, 2] = 1
    cells[2, 3] = QUESTION
    board = Board(5, 5, cells, 1)
    move = Solver().decide(board)
    covered_or_question = {(r, c) for r in range(5) for c in range(5)
                          if cells[r, c] in (COVERED, QUESTION)}
    assert all(cell in covered_or_question for cell in move.cells)


def test_impossible_counter_is_reported_not_guessed():
    """A board that cannot exist on screen must raise, never produce a move."""
    cells = np.full((5, 5), COVERED, dtype=np.int8)
    cells[2, 2] = 1
    cells[2, 3] = FLAG
    cells[2, 1] = FLAG
    board = Board(5, 5, cells, 0)
    with pytest.raises(Inconsistent):
        Solver().decide(board)


def test_decide_is_deterministic():
    cfg = Config(9, 9, 10)
    mf = Minefield(cfg, np.random.default_rng(7))
    mf.click(40)
    board = mf.board()
    a = Solver(seed=0).decide(board)
    b = Solver(seed=0).decide(board)
    assert a == b
