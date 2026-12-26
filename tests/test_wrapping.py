"""Opt-in cyclic edges must agree in capture, proof, inference and actuation."""

from types import SimpleNamespace

import numpy as np
import pytest

from ms.board import COVERED, Board, Stuck, Unreadable
from ms.engine import Config, Minefield, neighbour_ids
from ms.frontier import SHAPE_WEIGHTS, native_ready
from ms.play_web import play, run_rounds
from ms.solver import Inconsistent, Solver, raw_constraints
from ms.topology import RULES, neighbourhood
from ms.web_vision import Frame, GridLayout
from ms.wrapping import board_offsets, periodic_policy


@pytest.mark.parametrize("rule", RULES)
def test_periodic_edges_are_unique_reciprocal_and_repeat_the_same_geometry(rule):
    h, w = 8, 10
    planar = neighbourhood(rule)
    assert board_offsets(rule, h, w) is planar
    torus = board_offsets(rule, h, w, True)
    graph = neighbour_ids(h, w, torus)
    assert graph.shape == (h * w, len(planar))
    # Obtain the graph via a separate tiling and fold the central copy.
    tiling = neighbour_ids(3 * h, 3 * w, planar)
    for y, x in np.ndindex((h, w)):
        idx = y * w + x
        neighbors = set(graph[idx])
        assert idx not in neighbors and -1 not in neighbors and len(neighbors) == len(planar)
        assert all(idx in graph[node] for node in neighbors)
        base = tiling[(y + h) * 3 * w + x + w]
        assert neighbors == {(i // (3 * w) % h) * w + i % w for i in base}


@pytest.mark.parametrize(
    "rule,h,w",
    [
        ("hexagonal", 7, 8),
        ("hexagonal-even-r", 5, 8),
        ("hexagonal-odd-q", 6, 7),
        ("hexagonal-even-q", 8, 7),
        ("triangular", 7, 8),
        ("triangular-left", 8, 9),
        ("triangular-down", 8, 4),
        ("triangular-right", 4, 8),
        ("classic", 2, 6),
    ],
)
def test_reject_bad_seams_before_decisions(rule, h, w):
    with pytest.raises(Unreadable):
        board_offsets(rule, h, w, True)


@pytest.mark.parametrize("rules", ["classic", "orthogonal"])
def test_opposite_side_clue_proves_mine(rules):
    cells = np.zeros((6, 6), np.int8)
    cells[0, -1] = COVERED
    for y, x in [(0, 0), (0, 4), (1, 5), (5, 5)]:
        cells[y, x] = 1
    if rules == "classic":
        cells[[1, 1, 5, 5], [0, 4, 0, 4]] = 1
    board = Board(6, 6, cells, 1)
    with pytest.raises(Inconsistent):
        raw_constraints(board, strict=True, offsets=neighbourhood(rules))
    solver = Solver(offsets=board_offsets(rules, 6, 6, True))
    move = solver.deduce(board)
    assert (move.kind, move.cells) == ("flag", ((0, 5),))


def test_wrong_solver_can_never_send_a_click():
    field = Minefield(Config(6, 6, 4), np.random.default_rng(4))
    frame = Frame(GridLayout((0, 0, 120, 120), 6, 6), "playing", field.board())
    with pytest.raises(Stuck, match="环绕"):
        play(
            SimpleNamespace(wrapped=True),
            SimpleNamespace(solver=Solver()),
            frame,
            11,
            lambda *a, **k: None,
        )


@pytest.mark.parametrize("rules", RULES)
def test_periodic_posterior_agrees_at_an_ambiguous_position(rules):
    d = board_offsets(rules, 6, 8, True)
    board = Board(6, 8, np.full((6, 8), COVERED, np.int8), 1)
    board.cells[0, 0] = 1
    # A single remaining mine must be adjacent to this corner.
    belief, _ = Solver(offsets=d).measure(board)
    assert sum(risk > 0 for risk in belief.values()) == len(d)
    assert belief[0, 7] == pytest.approx(1 / len(d))
    # The public clue permits mines both inside and outside the frontier.
    board = Board(6, 8, board.cells, 2)
    actor = periodic_policy(3, rules, (6, 8), "frontier-fast")
    move = actor.act(board)
    assert move.kind == "guess"
    cell = move.cells[0]
    assert move.p_mine == pytest.approx(1 / (len(d) if cell in d.at(0, 0) else 47 - len(d)))
    if native_ready(SHAPE_WEIGHTS):
        assert actor.name == "frontier_fast" and not actor.fallbacks
        with pytest.raises(Stuck):
            actor.act(Board(8, 6, board.cells.T, 2))


def test_play_no_guess_and_seam_clue_with_physical_coordinates():
    # One remaining safe cell. The wrapping clue is necessary for the other
    # visible digits to be consistent. No wave or rectangular chord permitted.
    offsets = board_offsets("classic", 6, 6, True)
    field = Minefield(Config(6, 6, 1), np.random.default_rng(2), offsets=offsets)
    mines = np.zeros(36, bool)
    mines[-1] = True
    field.load(mines)
    field.visible[:] = np.where(mines, COVERED, field.adjacent)
    field.visible[30] = COVERED
    events = []

    class Port:
        wrapped = True
        verify_readings = True

        def open_wave(self, *args):
            raise AssertionError("a physical chord or wave was dispatched")

        def read(self):
            layout = GridLayout((0, 0, 120, 120), 6, 6)
            if field.won:
                return Frame(layout, "won")
            return Frame(layout, "playing", field.board())

        def click(self, before, cell, button):
            assert before.matches(self.read())
            assert button == "left" and cell == (5, 0)
            assert field.click(cell[0] * 6 + cell[1]) == "win"

    port = Port()
    run_rounds(
        port,
        port.read(),
        19,
        lambda e, **kw: events.append((e, kw)),
        games=1,
        blind=True,
        hybrid=True,
        no_guess=True,
        opening="auto",
    )
    assert field.won
    assert next(row for event, row in events if event == "policy_loaded")["wrapped"]
    assert [row["action"] for event, row in events if event == "decision"] == ["open"]


@pytest.mark.parametrize("rules", ["classic", "orthogonal"])
def test_desktop_and_browser_check_the_same_wrapped_terminal(chrome_page, tmp_path, rules):
    from ms.desktop_grid import DesktopReader
    from ms.web_browser import discover
    from ms.web_chrome import settled
    from tests._synthetic import random_theme, render

    field = Minefield(
        Config(6, 6, 1), np.random.default_rng(1), offsets=board_offsets(rules, 6, 6, True)
    )
    mines = np.zeros(36, bool)
    mines[-1] = True
    field.load(mines)
    terminal = np.where(mines, COVERED, field.adjacent).reshape(6, 6).astype(np.int8)
    initial = terminal.copy()
    initial[0, 1] = COVERED
    html = '<div id="mine" style="display:grid;grid-template-columns:repeat(6,30px);width:180px">'
    for n in initial.flat:
        label = str(n) if n >= 0 else "covered"
        html += (
            '<button style="font:10px sans-serif;height:30px;border:1px solid" aria-label="'
            + label
            + '"></button>'
        )
    chrome_page.set_content(html + "</div>")
    port = discover(lambda: [chrome_page], 0.3, 1, wrapped=True, region_rules=rules)
    try:
        before = settled(port)
        np.testing.assert_array_equal(before.board.cells, initial)
        port.click(before, (0, 1), "left")
        chrome_page.locator("button").nth(1).evaluate(
            "(e,n)=>e.setAttribute('aria-label',n)", str(terminal[0, 1])
        )
        assert port.read().status == "won"
        port.wrapped = False
        with pytest.raises(Unreadable, match="终局"):
            port.read()
    finally:
        port.close()
    pytest.importorskip("cv2")
    theme = random_theme(np.random.default_rng(12), cell=24)

    def draw(cells):
        image, (x, y) = render(cells, theme)
        return image[y : y + 144, x : x + 144]

    fresh = draw(np.full_like(terminal, COVERED))
    reader = DesktopReader(fresh, (6, 6), (0, 0), 1, rules=rules, wrapped=True)
    done = draw(terminal)
    zero, one = (tuple(int(x) + 1 for x in np.argwhere(terminal == v)[0]) for v in (0, 1))
    reader.save_samples(done, tmp_path, [("0", *zero), ("1", *one)])
    reader = DesktopReader(fresh, (6, 6), (0, 0), 1, tmp_path, rules=rules, wrapped=True)
    assert reader.decode(done, GridLayout((0, 0, 144, 144), 6, 6)).status == "won"


def test_periodic_app_selection_retains_ten_planar_choices():
    from ms.app import App
    from ms.play_web import STRATEGY_LABELS

    class Value:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

        current = get

    empty = Value(False)
    ui = SimpleNamespace(
        target_box=Value("http://grid.test"),
        targets={},
        format=Value("8x10/12"),
        strategy=Value(tuple(STRATEGY_LABELS).index("frontier")),
        opening=Value(0),
        no_guess=empty,
        partial=empty,
        chroma=empty,
        scroll_grid=empty,
        colors=empty,
    )
    for index, kind in enumerate(RULES * 2):
        ui.rule = Value(index)
        spec = App.spec(ui)
        assert spec["rules"] == kind and spec["wrapped"] == (index >= len(RULES))
    ui.strategy = Value(tuple(STRATEGY_LABELS).index("distilled"))
    with pytest.raises(ValueError, match="环绕"):
        App.spec(ui)
