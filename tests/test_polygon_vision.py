"""Visible pixel geometry, high triangular clues, and unsafe-view rejection."""

import os

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("PIL")
pytest.importorskip("torch")

from experiments.polygon_validation import render, scenario, shapes
from ms.board import COVERED, Unreadable
from ms.polygon_vision import (
    PolygonLayout,
    PolygonReader,
    locate_polygons,
    verify_edges,
)
from ms.symbol_constraints import ReadingCheck
from ms.topology import POLYGONS, neighbourhood


@pytest.mark.parametrize("kind", POLYGONS)
def test_physical_neighbours_are_exactly_the_tiles_with_a_shared_vertex(kind):
    from ms.play_web import load_policy
    from ms.solver import _nbrs
    from ms.web_topology import verify_affine

    rows, cols = 7, 8
    centers, corners = {}, {}
    for pos, center, points in shapes(rows, cols, 32, kind):
        centers[pos] = center
        corners[pos] = {tuple(np.round(p, 5)) for p in points}
    offsets = neighbourhood(kind)
    assert load_policy(123, kind).solver.offsets == offsets
    for pos, points in corners.items():
        expected = {q for q, v in corners.items() if pos != q and v.intersection(points)}
        assert expected == set(_nbrs(rows, cols, *pos, offsets))
    verify_affine(centers, kind)
    opposite = next(
        k
        for k, v in POLYGONS.items()
        if (v.columns, v.hexagon, v.phase)
        == (POLYGONS[kind].columns, POLYGONS[kind].hexagon, 1 - POLYGONS[kind].phase)
    )
    with pytest.raises(Unreadable):
        verify_affine(centers, opposite)


def test_changed_orientation_keeps_physical_svg_indices(chrome_page):
    from ms.web_browser import discover

    for kind in (
        "hexagonal-even-r",
        "hexagonal-even-q",
        "hexagonal-odd-q",
        "triangular-down",
        "triangular-right",
        "triangular-left",
    ):
        polygons = []
        for pos, _, points in shapes(6, 7, 24, kind):
            label = "0" if pos == (2, 3) else "covered"
            vertices = " ".join(f"{x + 3},{y + 3}" for x, y in points)
            polygons.append(
                f'<polygon points="{vertices}" aria-label="{label}" fill="gray" '
                'onclick="this.setAttribute(&quot;aria-label&quot;,&quot;2&quot;)"/>'
            )
        chrome_page.set_content('<svg width="220" height="220">' + "".join(polygons) + "</svg>")
        port = discover(lambda: [chrome_page], 0, 7, indexed_rules=kind)
        try:
            first = port.read()
            assert first.board.cells.shape == (6, 7)
            assert first.board.cells[2, 3] == 0 and first.board.covered().sum() == 41
            port.click(first, (5, 6), "left")
            assert port.read().board.cells[5, 6] == 2
        finally:
            port.close()


@pytest.mark.parametrize("kind", ("hexagonal", "triangular"))
def test_polygon_centers_use_the_selected_topology(kind):
    box = (10, 20, 300, 260) if kind == "hexagonal" else (10, 20, 160, 332)
    grid = PolygonLayout(box, 9, 14, kind)
    for pos in np.ndindex(grid.geometry()):
        x, y = grid.center(pos)
        assert grid.cell_at(x, y) == pos
        assert grid.translated(-20, 20).center(pos) == (x - 20, y + 20)
        a, b, c, d = grid.tile_box(pos)
        assert a < x < c and b < y < d
    with pytest.raises(Unreadable):
        grid.cell_at(*box[:2])
    with pytest.raises(Unreadable):
        verify_edges(
            np.zeros((300, 300, 3), np.uint8), PolygonLayout((0, 0, 300, 300), 9, 14, kind)
        )


@pytest.mark.skipif(os.name != "nt", reason="uses a local Windows font")
@pytest.mark.parametrize(
    "kind,side,seed",
    [
        ("hexagonal", 32, 7_480_000),
        ("hexagonal", 41, 7_480_002),
        ("triangular", 48, 7_480_003),
        ("triangular", 60, 7_480_006),
    ],
)
def test_find_and_read_outlined_polygons(kind, side, seed):
    values, total, mines = scenario(kind, seed)
    values.ravel()[np.flatnonzero(mines)[:2]] = -2
    screenshot, centers = render(values, kind, side, "arialbd.ttf", 0)
    pad = np.pad(screenshot, ((12, 12), (12, 12), (0, 0)))
    ((shape, box),) = locate_polygons(pad, values.shape, kind)
    x, y, r, b = box
    crop = pad[y:b, x:r]
    reader = PolygonReader(crop, shape, None, total, rules=kind)
    result = reader.decode(crop, reader.cal)
    np.testing.assert_array_equal(result.board.cells, values)
    assert result.board.mines_left == total - 2
    ReadingCheck(neighbourhood(kind)).verify(result.board)
    for pos, (u, v) in centers.items():
        xx, yy = reader.cal.translated(x, y).center(pos)
        assert abs(xx - u - 12) < 2 and abs(yy - v - 12) < 2
    with pytest.raises(Unreadable):
        reader.decode(np.zeros_like(crop), reader.cal)
    with pytest.raises(Unreadable):
        reader.decode(crop, reader.cal, counter=total)


@pytest.mark.skipif(os.name != "nt", reason="uses a local Windows font")
@pytest.mark.parametrize("kind,side", [("hexagonal", 40), ("triangular", 60)])
def test_polygon_start_then_reveal(kind, side):
    values, total, _ = scenario(kind, 7_480_000)
    closed = np.full_like(values, COVERED)
    start, _ = render(closed, kind, side, "segoeuib.ttf", 1)
    reader = PolygonReader(start, values.shape, None, total, rules=kind)
    assert (reader.decode(start, reader.cal).board.cells == COVERED).all()
    later, _ = render(values, kind, side, "segoeuib.ttf", 1)
    np.testing.assert_array_equal(reader.decode(later, reader.cal).board.cells, values)


@pytest.mark.skipif(os.name != "nt", reason="uses a local Windows font")
@pytest.mark.parametrize("kind", ["triangular", "triangular-down"])
def test_outline_registration_disambiguates_fractional_bottom(kind):
    values, total, _ = scenario(kind, 7_490_020)
    grid, _ = render(values, kind, 60, "constanb.ttf", 2)
    pad = np.pad(grid, ((15, 22), (25, 40), (0, 0)), constant_values=19)
    ((shape, (x, y, r, b)),) = locate_polygons(pad, values.shape, kind)
    assert (x, y, r, b) == (25, 15, 25 + grid.shape[1], 15 + grid.shape[0])
    crop = pad[y:b, x:r]
    reader = PolygonReader(crop, shape, None, total, rules=kind)
    np.testing.assert_array_equal(reader.decode(crop, reader.cal).board.cells, values)
