"""Differential tests using a literal enumerator independent of both solvers."""

from itertools import combinations
from math import isclose

import numpy as np
import pytest

from ms.board import COVERED, FLAG, QUESTION, Board
from ms.engine import Config, Minefield
from ms.frontier import adjacency, native_ready
from ms.native import core
from ms.solver import NEIGHBOURS, Solver
from ms.topology import RULES, neighbourhood

native = pytest.mark.skipif(not native_ready(), reason="current frontier extension unavailable")


def solutions(board, offsets=NEIGHBOURS):
    hidden = np.flatnonzero(board.covered())
    known = board.flags().ravel()
    cfg = Config(board.rows, board.cols, board.mines_left + int(known.sum()))
    field = Minefield(cfg, np.random.default_rng(0), offsets=offsets)
    revealed = board.cells.ravel() >= 0
    for chosen in combinations(hidden, board.mines_left):
        layout = known.copy()
        layout[list(chosen)] = True
        field.load(layout)
        if np.array_equal(field.adjacent[revealed], board.cells.ravel()[revealed]):
            yield layout


def small_board(seed):
    rng = np.random.default_rng(seed + 7_020_000)
    cfg = Config(3, 4, int(rng.integers(1, 6)))
    field = Minefield(cfg, rng, first_click_rule="single")
    field.click(int(rng.integers(12)))
    field.visible[field.mines & (rng.random(field.n) < 0.15)] = FLAG
    field.visible[(field.visible == COVERED) & (rng.random(field.n) < 0.2)] = QUESTION
    return field.board()


@native
@pytest.mark.parametrize("kind", RULES[1:])
def test_different_neighborhoods_recount_their_own_digits(kind):
    offsets = neighbourhood(kind)
    player = core.Frontier(3, 4, **adjacency(3, 4, kind))
    for seed in range(14):
        rng = np.random.default_rng(7_690_000 + seed)
        field = Minefield(Config(3, 4, 3), rng, offsets=offsets, first_click_rule="single")
        field.click(int(rng.integers(12)))
        board = field.board()
        worlds = np.stack(list(solutions(board, offsets)))
        raw = board.cells.tobytes()
        count, risks, opens, marks = player.measure(raw, board.mines_left)
        hidden = np.flatnonzero(board.covered())
        assert count == len(worlds)
        np.testing.assert_allclose(np.array(risks)[hidden], worlds[:, hidden].mean(axis=0))
        assert sorted(opens) == [j for j in hidden if not worlds[:, j].any()]
        assert sorted(marks) == [j for j in hidden if worlds[:, j].all()]
        for j in hidden:
            neighbors = field.nb[j]
            digits = worlds[:, neighbors[neighbors >= 0]].sum(1)
            masses, hits = player.outcomes(raw, board.mines_left, int(j))
            assert sum(masses) == (~worlds[:, j]).sum()
            for k, number in enumerate(masses):
                portion = worlds[(digits == k) & ~worlds[:, j]]
                assert number == len(portion)
                np.testing.assert_array_equal(hits[k], portion.sum(0))
        if not opens and not marks and len(hidden):
            c, p, n, w = player.guess(raw, board.mines_left)
            assert w is not None and n == len(worlds) and p == risks[c]


@native
def test_twelfth_triangular_clue_and_neighbor_validation():
    links = adjacency(5, 5, "triangular")
    player = core.Frontier(5, 5, **links)
    cells = np.full(25, -1, np.int8)
    cells[12] = 12
    n, p, opens, marks = player.measure(cells.tobytes(), 12)
    assert n == 1 and set(marks) == set(links["adjacency"][12]) and len(opens) == 12
    cells[12] = COVERED
    masses, _ = player.outcomes(cells.tobytes(), 12, 12)
    assert len(masses) == 13 and masses[12] == 1
    # 12 cells are marked by the preceding logic. An exact search of
    # the remaining 13 cells can still produce an observation of 12.
    cells[links["adjacency"][12]] = FLAG
    masses, _ = player.outcomes(cells.tobytes(), 1, 12)
    assert masses[12] == 12
    for graph in ([[1], []], [[0], [1]], [[2], [0]], [[1, 1], [0]], [[1]]):
        with pytest.raises(ValueError):
            core.Frontier(1, 2, adjacency=graph)


@native
def test_count_matches_brute_with_partial_flags_questions_and_free_cells():
    player = core.Frontier(3, 4)
    for seed in range(150):
        board = small_board(seed)
        layouts = np.stack(list(solutions(board)))
        count, risks, opens, flags = player.measure(board.cells.tobytes(), board.mines_left)
        hidden = np.flatnonzero(board.covered())
        assert count == len(layouts)
        np.testing.assert_allclose(np.array(risks)[hidden], layouts[:, hidden].mean(axis=0))
        assert sorted(opens) == [i for i in hidden if not layouts[:, i].any()]
        assert sorted(flags) == [i for i in hidden if layouts[:, i].all()]


@native
def test_shared_budget_samples_original_layouts_with_equal_weight():
    board = Board(1, 9, np.array([[-1, 1, -1, 1, -1, -1, -1, 1, -1]], np.int8), 3)
    player = core.Frontier(1, 9)
    layouts = np.stack(list(solutions(board)))
    args = (board.cells.tobytes(), 3, 414, 40000)
    raw = player.sample(*args)
    assert raw == player.sample(*args)
    samples = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 9)
    observed, counts = np.unique(samples, return_counts=True, axis=0)
    assert set(map(tuple, observed)) == set(map(tuple, layouts))
    np.testing.assert_allclose(counts / len(samples), 1.0 / len(layouts), atol=0.012)


@native
def test_digit_and_cross_cell_masses_account_for_entire_mine_budget():
    player = core.Frontier(3, 4)
    for seed in range(48):
        board = small_board(seed)
        worlds = np.stack(list(solutions(board)))
        field = Minefield(Config(3, 4, 1), np.random.default_rng(0))
        for center in np.flatnonzero(board.covered()):
            adjacent = [c for c in field.nb[center] if c >= 0]
            digits = worlds[:, adjacent].sum(axis=1)
            mass, hits = player.outcomes(board.cells.tobytes(), board.mines_left, int(center))
            for d in range(9):
                part = worlds[(~worlds[:, center]) & (digits == d)]
                assert mass[d] == len(part)
                np.testing.assert_array_equal(hits[d], part.sum(axis=0) * board.covered().ravel())


@native
def test_frontier_bounds_and_invalid_states_fail_closed():
    with pytest.raises(ValueError):
        core.Frontier(25, 41)
    player = core.Frontier(1, 3)
    for cells, left in (([0, -1, 1], 1), ([-4, -1, -1], 0), ([1, -1, 1], 0), ([-1, -1], 1)):
        with pytest.raises(ValueError):
            player.measure(np.array(cells, np.int8).tobytes(), left)
    with pytest.raises(ValueError):
        player.guess(np.array([0, -1, -1], np.int8).tobytes(), 1)
    for deals in [[(0, [0])], [(0, [1, 1])], [(4, [])], [(0, [3])]]:
        with pytest.raises(ValueError):
            player.play(deals)


@native
def test_largest_balanced_board_counts_are_finite_and_consistent():
    from math import comb

    assert core.Frontier.maximum_cells() == 1024
    for rows, cols in [(30, 30), (32, 32), (16, 64)]:
        grid = core.Frontier(rows, cols)
        size = rows * cols
        raw = np.full(size, COVERED, np.int8)
        n, p, opens, flags = grid.measure(raw.tobytes(), size // 2)
        assert np.isfinite(n) and isclose(n, comb(size, size // 2), rel_tol=1e-13)
        np.testing.assert_allclose(p, 0.5, atol=1e-13, rtol=1e-13)
        assert not opens and not flags
        digit, hits = grid.outcomes(raw.tobytes(), size // 2, cols + 1)
        assert np.isfinite(hits).all()
        assert isclose(sum(digit) / n, 0.5, abs_tol=1e-13)
        np.testing.assert_allclose(
            np.asarray(hits).sum(axis=0)[-2:] / n, 0.5 * (size // 2) / (size - 1), rtol=1e-13
        )
        raw[0] = 2
        worlds, risks, _, _ = grid.measure(raw.tobytes(), size // 2)
        assert isclose(worlds, 3 * comb(size - 4, size // 2 - 2), rel_tol=1e-13)
        assert isclose(risks[1], 2 / 3) and isclose(risks[-1], 0.5)


def replay(field, engine, outcome, choices):
    solver = Solver(max_nodes=None)
    choices = iter(choices)
    while not field.won and not field.exploded:
        board = field.board()
        belief = {}
        move = solver.deduce(board, belief=belief)
        if move is None:
            c = next(choices)
            chosen, p, n, _ = engine.guess(board.cells.tobytes(), board.mines_left)
            assert chosen == c
            assert isclose(belief[divmod(c, board.cols)], p, abs_tol=1e-13)
            assert isclose(n, solver.last_stats["solutions"], rel_tol=1e-13)
            field.click(c)
        else:
            assert move.kind in ("flag", "open") and move.cells
            for r, c in move.cells:
                (field.flag if move.kind == "flag" else field.click)(r * board.cols + c)
    assert next(choices, None) is None
    assert outcome == int(field.won)


@native
def test_batch_replays_with_python_solver_and_independent_simulator():
    from experiments.arena.boards import deal

    player = core.Frontier(16, 30)
    for protocol in ("modern", "classic", "random"):
        pairs = [deal(7_020_200 + i, protocol) for i in range(16)]
        results = player.play([(first, np.flatnonzero(f.mines).tolist()) for f, first in pairs])
        for (field, _), (outcome, choices, _) in zip(pairs, results, strict=True):
            replay(field, player, outcome, choices)


@native
def test_pruned_actions_have_a_strict_survival_superset():
    all_choices = core.Frontier(3, 4, worlds=0, dominance=False)
    pruned = core.Frontier(3, 4, worlds=0, dominance=True)
    compared = omitted = 0
    # Two overlapping ones leave twelve possible layouts. The lower right
    # corner is dominated, despite being inside the candidate risk band.
    witness = Board(
        3, 4, np.array([[-1, -1, 1, -1], [-1, 1, -1, -1], [-1, -1, -1, -1]], np.int8), 2
    )
    for board in [witness, *(small_board(seed) for seed in range(300))]:
        args = board.cells.tobytes(), board.mines_left
        _, _, opens, flags = pruned.measure(*args)
        if opens or flags or not board.covered().any():
            continue
        before, after = [set(dict(p.ranking(*args))) for p in (all_choices, pruned)]
        assert after and after <= before
        compared += 1
        if before != after:
            layouts = np.stack(list(solutions(board)))
            for c in before - after:
                omitted += 1
                assert any(
                    np.all(~layouts[:, j] | layouts[:, c])
                    and layouts[:, j].sum() < layouts[:, c].sum()
                    for j in np.flatnonzero(board.covered())
                )
    assert compared >= 20 and omitted > 0


@native
def test_exact_win_counts_match_python_flood_tree():
    from ms.endgame import _observations, _Search

    engine = core.Frontier(3, 4, worlds=256, work=5_000_000)
    compared = 0
    for seed in range(130):
        board = small_board(seed)
        args = board.cells.tobytes(), board.mines_left
        count, _, opens, flags = engine.measure(*args)
        if opens or flags or not 2 <= count <= 128:
            continue
        c, _, _, wins = engine.guess(*args)
        hidden = tuple(map(int, np.flatnonzero(board.covered())))
        worlds = [
            sum(int(layout[j]) << k for k, j in enumerate(hidden)) for layout in solutions(board)
        ]
        reveals = _observations(board, hidden, worlds)
        search = _Search(worlds, reveals, board.mines_left, len(hidden), 10_000_000)
        cells, all_worlds = (1 << len(hidden)) - 1, (1 << len(worlds)) - 1
        z = hidden.index(c)
        assert wins == search.value(cells, all_worlds)
        assert search._click(cells, all_worlds & ~search.mine_worlds[z], z) == wins
        compared += 1
    assert compared >= 10


@native
def test_app_guess_repeats_on_same_visible_board_without_game_seed():
    from ms.play_web import explain, load_policy

    a, b = load_policy(99, strategy="frontier"), load_policy(6, strategy="frontier")
    cells = np.full((16, 30), COVERED, np.int8)
    cells[0, 0] = 1
    board = Board(16, 30, cells, 99)
    choice = a.act(board)
    assert choice == b.act(board) and a.last_guess == b.last_guess
    assert choice.kind == "guess"
    assert 0 < a.last_guess["estimated_win"] <= 1 - choice.p_mine
    assert "胜率" in explain(board, choice.cells[0], "guess", (), a.last_guess)


@native
def test_independent_regions_do_not_report_a_whole_game_win_probability():
    data = np.asarray([COVERED, 1, COVERED, FLAG, COVERED, 1, COVERED], np.int8).tobytes()
    local = core.Frontier(1, 7, worlds=0, pockets=True)
    cell, p, n, wins, q, draws, pocket = local.analyze(data, 2)
    assert cell in (0, 2, 4, 6) and p == 0.5 and n == 4
    assert wins is None and q is None and draws == 0 and pocket == (1, 2)
    assert core.Frontier(1, 7).analyze(data, 2)[3] == 1


@native
def test_shared_sample_blocks_and_model_changes_do_not_reuse_stale_choices():
    import json

    from ms.frontier import WEIGHTS, native_player

    engine = native_player(9, 9, deep=False)
    model = json.loads(WEIGHTS.read_bytes())["review"]
    args = model["mean"], model["std"], model["nets"]
    cells = np.full(81, COVERED, np.int8)
    cells[0] = 1
    state = cells.tobytes(), 10
    assert engine.analyze(*state)[5] == 0
    settings = dict(arms=4, width=1.0, strength=6, draws=24, direct=0.15)
    engine.set_review(*args, **settings)
    full = engine.analyze(*state)
    assert full[5] == 24 and full == engine.analyze(*state)
    engine.set_review(*args, **settings, block=8, retain=4, gap=1.0)
    staged = engine.analyze(*state)
    assert staged[:4] == full[:4] and staged[5:] == full[5:]
    assert abs(staged[4] - full[4]) < 1.0e-6
    engine.set_review(*args, draws=5, arms=3, width=1.0)
    assert engine.analyze(*state)[5] == 5
    for params in (dict(block=0), dict(block=7), dict(gap=float("nan")), dict(retain=0)):
        with pytest.raises(ValueError):
            engine.set_review(*args, **settings, **params)
    assert engine.analyze(*state)[5] == 5


@native
def test_context_scorer_is_equivariant_and_checks_shapes():
    import json

    from ms.frontier import WEIGHTS, native_player

    engine = native_player(9, 9)
    model = json.loads(WEIGHTS.read_bytes())["review"]
    mean, std = model["mean"], model["std"]
    n = len(mean)
    params = (n + 1) * 64 + 65 * 48 + 145 * 48 + 49 * 24 + 25
    with pytest.raises(ValueError):
        engine.set_context(mean, std, [[0.0] * 123], 0.75)
    rng = np.random.default_rng(11)
    net = rng.normal(0, 0.035, params).tolist()
    engine.set_context(mean, std, [net], 0.75)
    rows = rng.random((5, n)).tolist()
    pred = np.asarray(engine.context_scores(rows))
    assert np.all(pred >= 0) and np.all(pred <= 1.0 - np.asarray(rows)[:, 0])
    np.testing.assert_allclose(pred, engine.context_scores(rows[::-1])[::-1], atol=2.0e-6, rtol=0.0)
    for bad in ([], rows * 2, [rows[0][:-1]], [[float("inf")] * n]):
        with pytest.raises(ValueError):
            engine.context_scores(bad)
