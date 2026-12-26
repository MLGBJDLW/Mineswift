"""Ambiguous glyphs must stay unresolved until independently confirmed."""

from types import SimpleNamespace

import numpy as np
import pytest

from ms.board import COVERED, FLAG, UNREADABLE, Board, Unreadable
from ms.solver import NEIGHBOURS, Inconsistent, Solver
from ms.symbol_constraints import ReadingCheck, anchored_flags, unique_digits


def board(row, left):
    return Board(1, len(row), np.array([row], np.int8), left)


def test_visible_automatic_flags_must_be_forced_without_believing_any_mark():
    from ms.board import Stuck
    from ms.play_web import verify_change
    from ms.web_vision import Frame, GridLayout

    layout = GridLayout((0, 0, 80, 20), 1, 4)

    def read(data, left):
        return Frame(layout, "playing", board(data, left))

    initial = read([COVERED] * 4, 2)
    correct = read([1, FLAG, COVERED, COVERED], 1)
    verify_change(initial, correct, (0, 0), "opening")
    with pytest.raises(Stuck):
        verify_change(initial, read([1, FLAG, COVERED, COVERED], 2), (0, 0), "opening")
    with pytest.raises(Unreadable):
        verify_change(
            initial, read([1, FLAG, COVERED, COVERED], 2), (0, 0), "opening", during_update=True
        )
    with pytest.raises(Stuck):
        verify_change(initial, read([COVERED, FLAG, 1, COVERED], 1), (0, 2), "opening")
    with pytest.raises(Stuck):
        verify_change(initial, correct, (0, 2), "opening")
    with pytest.raises(Stuck):
        verify_change(initial, read([1, FLAG, UNREADABLE, COVERED], 1), (0, 0), "opening")


def test_auto_flag_proof_uses_the_physical_neighborhood():
    from ms.board import Stuck
    from ms.play_web import verify_change
    from ms.web_vision import Frame, GridLayout
    from ms.wrapping import board_offsets

    layout = GridLayout((0, 0, 80, 80), 4, 4)
    cells = np.full((4, 4), COVERED, np.int8)
    initial = Frame(layout, "playing", Board(4, 4, cells.copy(), 8))
    cells[0, 0] = 8
    cells[-1, -1] = FLAG
    after = Frame(layout, "playing", Board(4, 4, cells, 7))
    verify_change(initial, after, (0, 0), "open", offsets=board_offsets("classic", 4, 4, True))
    with pytest.raises(Stuck):
        verify_change(initial, after, (0, 0), "open")


def test_auto_opening_observed_nonzero_only_affects_this_unknown_expert_session():
    from ms.rule_prior import automatic_opening

    position = Board(16, 30, np.full((16, 30), COVERED, np.int8), 99)
    port = SimpleNamespace()
    learned = {(16, 30, 99)}
    assert automatic_opening(port, position, "classic", set())[0] == "zero"
    assert automatic_opening(port, position, "classic", learned)[0] == "single"
    assert automatic_opening(port, position, "orthogonal", learned)[0] == "random"
    assert automatic_opening(port, board([-1, -1, -1], 1), "classic", learned)[0] == "random"
    port.opening_rule = "zero"
    assert automatic_opening(port, position, "classic", learned) == ("zero", None)
    port.opening_rule = "random"
    assert automatic_opening(port, position, "classic", learned) == ("random", None)


@pytest.mark.parametrize(
    "rule,expected",
    [
        ("Safe Area", "zero"),
        ("safe_area", "zero"),
        ("area", "zero"),
        ("首步开空", "zero"),
        ("Tile", "single"),
        ("safe-tile", "single"),
        ("首格安全", "single"),
        ("unknown", None),
    ],
)
def test_explicit_first_click_label_keeps_area_and_tile_distinct(rule, expected):
    from ms.rule_prior import declared_opening

    assert declared_opening(SimpleNamespace(opening_rule=rule), default=None) == expected


@pytest.mark.parametrize(
    "rules,profile",
    [
        ("orthogonal", (12, 16, 28)),
        ("orthogonal", (16, 12, 28)),
        ("hexagonal", (9, 14, 25)),
        ("triangular", (9, 14, 19)),
    ],
)
def test_profiled_opening_uses_session_feedback_without_ever_claiming_protection(rules, profile):
    from ms.rule_prior import automatic_opening

    h, w, n = profile
    position = Board(h, w, np.full((h, w), COVERED, np.int8), n)
    initial, report = automatic_opening(SimpleNamespace(), position, rules, set())
    assert initial == "zero" and "未声明" in report
    assert automatic_opening(SimpleNamespace(), position, rules, {profile})[0] == "single"
    assert automatic_opening(
        SimpleNamespace(opening_rule="safe area"), position, rules, {profile}
    ) == ("zero", None)


@pytest.mark.parametrize(
    "shape,mines,kind,distance",
    [
        ((9, 9), 10, "classic", (2, 2)),
        ((16, 16), 40, "classic", (2, 2)),
        ((30, 16), 99, "classic", (3, 3)),
        ((12, 16), 28, "orthogonal", (1, 2)),
        ((16, 12), 28, "orthogonal", (2, 1)),
        ((9, 14), 19, "triangular", (1, 1)),
    ],
)
def test_shape_dependent_protected_opening(shape, mines, kind, distance):
    from ms.rule_prior import practical_opening

    rng = np.random.default_rng(31941)
    state = Board(*shape, np.full(shape, COVERED, np.int8), mines)
    for rule, expected in (("zero", distance), ("single", (0, 0))):
        for _ in range(8):
            chosen = practical_opening(state, rule, rng, rules=kind)
            assert tuple(min(x, n - x - 1) for x, n in zip(chosen, shape)) == expected


def test_multiple_unknown_digits_use_public_constraints_only():
    cells = np.array([[1, COVERED, UNREADABLE, COVERED, 1] * 5], np.int8)
    evidence = {(0, c): bytes([c]) for c in range(2, 25, 5)}
    assert unique_digits(cells, evidence, 10, NEIGHBOURS) == {pos: 2 for pos in evidence}
    assert unique_digits(cells, evidence, 9, NEIGHBOURS) == {}
    assert np.count_nonzero(cells == UNREADABLE) == 5


def test_reading_keeps_only_digits_shared_by_every_completion():
    cells = np.array([[1, -1, -4, -1, 1, -4, -1, -1]], np.int8)
    # The final 1 reaches past the first pair only to the registered open
    # glyph. The right-hand group can read 0 or 1.
    assert unique_digits(cells, {(0, 2): b"a", (0, 5): b"b"}, 3, NEIGHBOURS) == {(0, 2): 2}


def test_seven_requires_the_full_distribution_not_just_a_mean():
    high = np.full((3, 3), COVERED, np.int8)
    high[1, 1] = UNREADABLE
    assert unique_digits(high, {(1, 1): b"?"}, 7, NEIGHBOURS) == {(1, 1): 7}
    # The eight adjacent cells and eight further cells share 14 mines.
    # The mean is exactly seven but the visible number could be 6, 7 or 8.
    cells = np.full((5, 5), COVERED, np.int8)
    cells[2, 2] = UNREADABLE
    cells[[0, -1], :4] = UNREADABLE
    marks = {tuple(p): b"same-low-resolution-mask" for p in np.argwhere(cells == UNREADABLE)}
    assert (2, 2) not in unique_digits(cells, marks, 14, NEIGHBOURS)


def test_native_repeated_tile_is_a_separate_reading_hypothesis():
    from ms.symbol_constraints import repeated_readings

    cells = np.array([[COVERED, UNREADABLE, COVERED, UNREADABLE, COVERED]], np.int8)
    a, b = (0, 1), (0, 3)
    copies = {a: b"a", b: b"a"}
    assert unique_digits(cells, copies, 2, NEIGHBOURS) == {}
    assert repeated_readings(cells, copies, 2, NEIGHBOURS, None) == {a: 1, b: 1}
    assert repeated_readings(cells, {a: b"a", b: b"b"}, 2, NEIGHBOURS, None) == {}
    assert repeated_readings(cells, copies, 2, NEIGHBOURS, -1) == {}
    assert np.count_nonzero(cells == UNREADABLE) == 2


def test_foreground_repetition_requires_same_shape_and_signed_color():
    from ms.tile_surfaces import TileSurfaces, interior

    a, b = (0, 0), (0, 1)
    closed = np.full((20, 20, 3), 102, np.uint8)
    covers = [interior(closed).astype(np.int16)]
    first, second = closed + 50, closed + 80
    palette = TileSurfaces(
        [covers + [interior(t).astype(np.int16)] for t in (first, second)], [0, 0], [a, b]
    )
    for image in (first, second):
        image[5:14, 8:11] = [30, 50, 90]
    same = dict.fromkeys([a, b], np.ones((24, 24), np.uint8).tobytes())
    assert len(set(palette.digit_templates({a: first, b: second}, same).values())) == 1
    other = {a: same[a], b: np.full((24, 24), 255, np.uint8).tobytes()}
    assert len(set(palette.digit_templates({a: first, b: second}, other).values())) == 2
    second[5:14, 8:11] = [90, 50, 30]
    assert len(set(palette.digit_templates({a: first, b: second}, same).values())) == 2


def test_a_large_set_of_ambiguous_marks_cannot_hide_an_independent_proof():
    cells = np.array([[1, -1, -4, -1, 1] + [-4, -1, -1] * 48], np.int8)
    marks = {(0, i): bytes([i]) for i in np.flatnonzero(cells[0] == UNREADABLE)}
    assert unique_digits(cells, marks, 40, NEIGHBOURS) == {(0, 2): 2}


@pytest.mark.parametrize("rules", ["classic", "orthogonal", "hexagonal-even-q", "triangular-down"])
def test_forced_digits_match_enumeration_with_colliding_masks(rules):
    from itertools import combinations

    from ms.solver import _nbrs
    from ms.topology import neighbourhood

    rng = np.random.default_rng(38112)
    offsets = neighbourhood(rules)
    positions = list(np.ndindex(3, 4))
    neighbours = {p: set(_nbrs(3, 4, *p, offsets)) for p in positions}
    for _ in range(40):
        rng.shuffle(positions)
        missing, visible, hidden = positions[:3], positions[3:6], positions[6:]
        total = int(rng.integers(1, 6))
        mines = set(hidden[:total])
        cells = np.full((3, 4), COVERED, np.int8)
        cells[hidden[-1]] = FLAG  # deliberately wrong human mark
        for p in visible:
            cells[p] = len(neighbours[p] & mines)
        for p in missing:
            cells[p] = UNREADABLE
        candidates = [
            set(q)
            for q in combinations(hidden, total)
            if all(len(neighbours[p].intersection(q)) == cells[p] for p in visible)
        ]
        values = {p: {len(neighbours[p] & m) for m in candidates} for p in missing}
        forced = {p: next(iter(v)) for p, v in values.items() if len(v) == 1}
        assert unique_digits(cells, dict.fromkeys(missing, b"identical"), total, offsets) == forced


def test_unknown_open_is_safe_without_inventing_its_digit():
    state = board([1, -1, -1, -1, 1], 2)
    stats = {}
    p, _ = Solver().measure(state, stats, exact_only=True, open_without_clues=((0, 2),))
    assert p[0, 2] == 0 and stats["solutions"] == 1
    with pytest.raises(Inconsistent):
        Solver().measure(state, open_without_clues=((0, 0),))


def test_reader_guard_rejects_global_conflict_and_distrusts_human_flags():
    check = ReadingCheck(NEIGHBOURS)
    # Two local implications are independently possible but need two mines.
    with pytest.raises(Unreadable):
        check.verify(board([1, -1, -1, 1], 1))
    check.verify(board([1, -1, -1, 1], 2))
    check.verify(board([0, FLAG, -1], 0))
    # A cached success cannot bless a different mine counter.
    with pytest.raises(Unreadable):
        check.verify(board([0, FLAG, -1], 1))


def test_a_fuzzy_digit_resolving_is_not_an_extra_click_or_a_confirmed_target():
    from ms.board import Stuck
    from ms.play_web import verify_change
    from ms.web_vision import Frame, GridLayout

    layout = GridLayout((0, 0, 100, 20), 1, 5)
    before = Frame(layout, "playing", board([1, -1, UNREADABLE, 0, COVERED], 1))
    after = Frame(layout, "playing", board([1, -1, 1, 0, 0], 1))
    verify_change(before, after, (0, 4), "open")
    with pytest.raises(Stuck):
        verify_change(before, after, (0, 2), "open")
    before.proved_marks = frozenset({(0, 2)})
    with pytest.raises(Stuck):
        verify_change(before, after, (0, 4), "open")


def test_a_deferred_numeral_must_stabilize_and_cannot_confirm_a_guess():
    from ms.play_web import verify_change
    from ms.web_vision import Frame, GridLayout

    layout = GridLayout((0, 0, 100, 20), 1, 5)
    before = Frame(layout, "playing", board([0, -1, -1, -1, 1], 1))
    partial = board([0, -4, -1, -1, 1], 1)
    unknown = Frame(layout, "playing", partial, deferred=(((0, 1), b"glyph-a"),))
    changed = Frame(layout, "playing", partial, deferred=(((0, 1), b"glyph-b"),))
    assert not unknown.matches(changed)
    verify_change(before, unknown, (0, 1), "open")
    with pytest.raises(Unreadable):
        verify_change(before, unknown, (0, 1), "guess")
    with pytest.raises(Unreadable):
        verify_change(unknown, changed, (0, 2), "open")


def test_only_independent_proofs_can_continue_around_a_low_confidence_number():
    from ms.play_web import play
    from ms.web_vision import Frame, GridLayout

    layout = GridLayout((0, 0, 100, 20), 1, 5)
    frame = Frame(layout, "playing", board([0, -1, -4, -1, 1], 1), deferred=(((0, 2), b"ink"),))
    sent = []
    port = SimpleNamespace(click=lambda _, cell, button: sent.append((cell, button)))

    def no_model(*args):
        pytest.fail("no guess or learned candidate is allowed near unresolved digits")

    solved = Frame(layout, "won")
    result, _ = play(
        port,
        SimpleNamespace(act=no_model),
        frame,
        1,
        lambda *a, **kw: None,
        read_after=lambda *a, **kw: solved,
    )
    assert result == "won" and sent == [((0, 1), "left")]
    unresolved = Frame(layout, "playing", board([-1, -1, -4, -1, -1], 1), deferred=frame.deferred)
    with pytest.raises(Unreadable, match="没有独立确定步"):
        play(port, SimpleNamespace(act=no_model), unresolved, 1, lambda *a, **kw: None)
    assert len(sent) == 1


def test_certified_reveal_preserves_the_total_without_assuming_the_unknown_digit():
    from ms.play_web import play
    from ms.rule_prior import masked_move
    from ms.solver import Move
    from ms.web_vision import Frame, GridLayout

    layout = GridLayout((0, 0, 100, 20), 1, 5)
    initial = Frame(layout, "playing", board([-1, 1, -1, -1, -1], 1))
    uncertain = Frame(
        layout, "playing", board([-1, 1, -1, -4, -1], 1), deferred=(((0, 3), b"unknown"),)
    )
    assert masked_move(uncertain.board, budgets=[1, 2]) is None
    sent = []
    port = SimpleNamespace(click=lambda _, p, button: sent.append((p, button)))
    policy = SimpleNamespace(act=lambda _: Move("open", ((0, 3),), 0, "safe"))
    frames = iter([uncertain, Frame(layout, "won")])
    result, _ = play(
        port, policy, initial, 1, lambda *a, **kw: None, read_after=lambda *a, **kw: next(frames)
    )
    assert result == "won" and sent == [((0, 3), "left"), ((0, 4), "left")]


@pytest.mark.parametrize("pitch", [16, 20, 25, 32, 37.5])
def test_rounded_seams_are_not_merged_into_four_cell_blocks(pitch):
    from ms.desktop_grid import DesktopReader
    from ms.periodic_grid import separator_shape

    h, w = round(10 * pitch), round(12 * pitch)
    yy, xx = np.indices((h, w))
    a, b = (xx + 0.5) % pitch, (yy + 0.5) % pitch
    around = np.maximum(np.abs(a - pitch / 2) - 0.28 * pitch, 0) ** 2
    around += np.maximum(np.abs(b - pitch / 2) - 0.28 * pitch, 0) ** 2
    img = np.full((h, w, 3), [20, 19, 44], np.uint8)
    face = around < (0.22 * pitch - 1) ** 2
    img[face] = [32, 32, 55]
    img[face & (((xx // pitch + yy // pitch) % 2) == 0)] = [83, 79, 130]
    assert separator_shape(img) == (10, 12)
    for shape in ((None, None), (10, None), (None, 12)):
        result = DesktopReader.fit(img, shape)
        assert (result.rows, result.cols) == (10, 12)
    with pytest.raises(Unreadable, match="盘型不一致"):
        DesktopReader.fit(img, (5, 6))
    img[h // 2 - 4 : h // 2 + 4, :] = 185
    assert separator_shape(img) is None


def test_a_physical_mark_needs_repetition_and_an_independent_anchor():
    key = ("red", b"flag")
    slots = {(0, 0): key, (0, 3): key}
    assert not anchored_flags(board([-4, -1, -1, -4], 2).cells, slots, 2, NEIGHBOURS, None)
    cells = board([-4, 1, 0, -4, -1], 2).cells
    assert anchored_flags(cells, slots, 2, NEIGHBOURS, None) == list(slots)
    assert not anchored_flags(cells, {(0, 0): key}, 2, NEIGHBOURS, None)
    assert not anchored_flags(cells, slots, 2, NEIGHBOURS, 1)


@pytest.mark.parametrize(
    "label,n",
    [
        ("７", 7),
        ("7️⃣", 7),
        ("⑧", 8),
        ("八", 8),
        ("十一", 11),
        ("٧", 7),
        ("7 adjacent mines", 7),
        ("⚑", FLAG),
        ("问号", -3),
    ],
)
def test_indexed_glyphs(label, n):
    from ms.web_topology import public_value

    assert public_value(label, 12) == n
    with pytest.raises(Unreadable):
        public_value("row 4 col 7", 12)
    with pytest.raises(Unreadable):
        public_value("７", 6)


def test_visible_css_numbers_and_conflicting_dom_labels(chrome_page):
    import json

    from ms.web_browser import GRID

    chrome_page.set_content("""<style>main{display:grid;grid-template-columns:repeat(3,20px)}
    i{height:20px}.seven:before{content:'７'}</style>
    <main role="grid"><i role="gridcell" class="revealed seven"></i>
    <i role="gridcell">⑧</i><i role="gridcell">?</i>
    <i role="gridcell">二</i><i role="gridcell">⚑</i>
    <i role="gridcell">covered</i></main>""")
    root = chrome_page.locator("main")
    options = dict(mines=2, json=True)
    data = json.loads(root.evaluate(GRID, options))
    assert data["values"] == [7, 8, -3, 2, -2, -1]
    root.locator("i").nth(1).evaluate("e=>e.className='closed'")
    from playwright.sync_api import Error

    with pytest.raises(Error, match="状态冲突"):
        root.evaluate(GRID, options)


def test_canvas_failure_keeps_only_the_grid(tmp_path):
    from PIL import Image

    from ms.web_vision import Layout, read_canvas, record_failed_grid

    layout = Layout((10, 60, 114, 114), (46, 24, 71, 49), (10, 24, 49, 47))
    port = SimpleNamespace()
    called = []

    class BadFace:
        def read(self, *args):
            raise Unreadable("missing")

    sprites = SimpleNamespace(tiles=SimpleNamespace(classic=False), faces=BadFace())
    image = Image.new("RGB", (104, 90), "white")
    image.paste("red", (0, 0, 104, 36))
    with pytest.raises(Unreadable):
        read_canvas(port, image, layout, sprites)
    record_failed_grid(port, tmp_path / "game.jsonl", lambda *a, **kw: called.append(kw))
    assert called == [{"board_image": "game.png"}]
    with Image.open(tmp_path / "game.png") as f:
        assert f.size == (104, 54) and np.all(np.array(f) == 255)


def test_classic_bevel_cannot_turn_into_an_open_zero():
    from PIL import Image, ImageDraw, ImageFont

    from ms.web_vision import CanvasTiles

    font = ImageFont.load_default(size=21)
    colors = ["gray", "blue", "green", "red", "navy", "maroon", "teal", "black", "gray"]
    images = {}
    for n in range(9):
        face = Image.new("RGB", (25, 25), (192, 192, 192))
        if n:
            ImageDraw.Draw(face).text((12, 12), str(n), fill=colors[n], font=font, anchor="mm")
        images[n] = face
    closed = images[0].copy()
    pen = ImageDraw.Draw(closed)
    pen.line([(0, 24), (0, 0), (24, 0)], "white", 5)
    pen.line([(0, 24), (24, 24), (24, 0)], "gray", 5)
    images[COVERED] = closed
    images[FLAG] = Image.new("RGB", (25, 25), "red")
    bank = CanvasTiles(images)
    assert bank.classic
    for n in [COVERED, 0, 1, 2, 3, 4, 5, 6, 7, 8]:
        assert bank.read(images[n]) == n
    crop = closed.resize((15, 15), Image.Resampling.BILINEAR)
    assert bank.read(crop) == COVERED
    with pytest.raises(Unreadable):
        bank.read(Image.new("RGB", (25, 25), "white"))


def test_gray_flag_requires_keycap_and_pole_and_base():
    cv2 = pytest.importorskip("cv2")
    from ms.desktop_grid import _raised_flag, _tile

    patch = np.full((38, 38, 3), 192, np.uint8)
    patch[:4] = patch[:, :4] = 255
    patch[-4:] = patch[:, -4:] = 128
    cv2.fillConvexPoly(patch, np.array([[20, 7], [10, 13], [20, 19]], np.int32), (234, 51, 35))
    patch[18:27, 18:20] = 0
    patch[26:30, 10:28] = 0

    def check(tile):
        return _raised_flag(_tile(tile), tile[5:-5, 5:-5])

    assert check(patch)
    depressed = patch.copy()
    depressed[:4] = depressed[:, :4] = 128
    assert not check(depressed)
    broken = patch.copy()
    broken[21:24, 18:20] = 192
    assert not check(broken)
    patch[26:30] = 192
    assert not check(patch)


def test_dark_red_cloth_on_a_keycap_needs_a_continuous_pole():
    pytest.importorskip("cv2")
    from ms.desktop_grid import _red_cloth, _tile

    patch = np.full((17, 17, 3), 192, np.uint8)
    patch[:2] = patch[:, :2] = 255
    patch[-2:] = patch[:, -2:] = 128
    patch[5:10, 5:12] = [117, 20, 14]
    patch[10:14, 5] = [159, 102, 99]
    assert _red_cloth(_tile(patch), patch[2:-2, 2:-2])
    patch[11, 5] = 192
    assert not _red_cloth(_tile(patch), patch[2:-2, 2:-2])


def test_one_dim_highlight_on_a_tinted_button_is_not_a_blank():
    from ms.desktop_grid import _faint_bevel

    center = np.asarray([193, 199, 200])
    patch = np.broadcast_to(center, (24, 24, 3)).astype(np.float32)
    patch[0] += 11
    patch[:, 0] += 2
    patch[-1] -= 55
    patch[:, -1] -= 33
    assert _faint_bevel(patch, center)
    patch[:, -1] += 33
    assert not _faint_bevel(patch, center)


def test_blue_closed_faces_with_aliased_rims_never_turn_into_open_zeros():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from ms.desktop_grid import DesktopReader
    from ms.perception import Calibration
    from ms.web_vision import GridLayout

    blue = (112, 163, 243)
    pitch = 25
    closed = np.full((pitch, pitch, 3), blue, np.uint8)
    closed[:3] = closed[:, :3] = (198, 222, 254)
    closed[-3:] = closed[:, -3:] = (70, 118, 196)
    fresh = np.tile(closed, (9, 9, 1))
    layout = GridLayout((0, 0, pitch * 9, pitch * 9), 9, 9)
    reader = DesktopReader(
        fresh, (9, 9), None, 10, calibration=Calibration(9, 9, 0, 0, pitch, pitch)
    )
    first = reader.decode(fresh, layout)
    pixels = fresh.copy()
    one = np.full_like(closed, (238, 248, 255))
    cv2.putText(one, "1", (5, 20), cv2.FONT_HERSHEY_DUPLEX, 0.72, (10, 22, 213), 2, cv2.LINE_AA)
    reader.crop(pixels, 4, 4)[:] = one
    for j in range(6):
        tile = reader.crop(pixels, 1, j)
        tile[:] = blue
        if j % 2:
            tile[:1] = tile[:, :1] = (135, 182, 249)
            tile[-1:] = tile[:, -1:] = (102, 150, 235)
    result = reader.decode(pixels, layout, (fresh, first.board.cells))
    assert result.board.cells[4, 4] == 1
    assert np.count_nonzero(result.board.covered()) == 80
    ReadingCheck(NEIGHBOURS).verify(result.board)


def test_gray_dither_must_span_the_tile_and_cannot_touch_a_covered_cell():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from ms.desktop_grid import DesktopReader, _dithered_face
    from ms.perception import Calibration
    from ms.web_vision import GridLayout

    pitch = 48
    closed = np.full((pitch, pitch, 3), 192, np.uint8)
    closed[:5] = closed[:, :5] = 255
    closed[-5:] = closed[:, -5:] = 128
    light = np.full_like(closed, 192)
    light[:2] = light[:, :2] = 128
    mark = light.copy()
    mark[11:32, 22:25] -= 5
    assert not _dithered_face(mark, np.full(3, 192))
    noise = np.random.default_rng(1543).integers(190, 196, (pitch, pitch, 1), np.uint8)
    stipple = light.copy()
    stipple[4:-4, 4:-4] = noise[4:-4, 4:-4]
    assert _dithered_face(stipple, np.full(3, 192))
    pixels = np.tile(closed, (5, 5, 1))
    cal = Calibration(5, 5, 0, 0, pitch, pitch)
    reader = DesktopReader(pixels, (5, 5), None, 3, calibration=cal)
    layout = GridLayout((0, 0, 5 * pitch, 5 * pitch), 5, 5)
    digits = light.copy()
    cv2.putText(digits, "1", (12, 37), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 2, cv2.LINE_AA)
    pixels[: 3 * pitch, : 3 * pitch] = np.tile(digits, (3, 3, 1))
    reader.crop(pixels, 1, 1)[:] = stipple
    assert reader.decode(pixels, layout).board.cells[1, 1] == 0
    reader.crop(pixels, 2, 2)[:] = closed
    with pytest.raises(Unreadable):
        reader.decode(pixels, layout)


def test_pitch_requires_distributed_boundaries_and_a_distinct_peak():
    pytest.importorskip("cv2")
    from ms.periodic_grid import choose_period

    tile = np.full((30, 30, 3), 192, np.uint8)
    tile[:3] = tile[:, :3] = 255
    tile[-3:] = tile[:, -3:] = 128
    pixels = np.tile(tile, (16, 16, 1))
    good = (0.74, (16, 16), None)
    wrong = (0.54, (18, 18), None)
    assert choose_period(pixels, [wrong, good]) == (16, 16)
    assert choose_period(pixels, [wrong]) is None
    assert choose_period(pixels, [good, (0.70, (8, 8), None)]) is None
    pixels[114:126] = 192
    assert choose_period(pixels, [good]) is None


def test_pixel_expert_never_converts_empty_ink_or_disagreement():
    pytest.importorskip("torch")
    from ms import tile_expert

    logits = np.eye(tile_expert.CLASSES)
    result = tile_expert.decide(
        logits[[7, 7, 8, 0, 9]],
        logits[[7, 7, 7, 0, 9]],
        logits[[7, 8, 8, 0, 9]],
        [0.99] * tile_expert.CLASSES,
    )
    assert result == [7, None, None, None, None]


def test_double_counter_requires_two_enclosed_spaces():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from ms.tile_expert import two_counters

    canvas = np.zeros((24, 24), np.uint8)
    cv2.rectangle(canvas, (4, 3), (19, 20), 255, 2)
    assert not two_counters(canvas)
    cv2.line(canvas, (4, 12), (19, 12), 255, 2)
    assert two_counters(canvas)
    canvas[:10, 2:7] = 0
    assert not two_counters(canvas)


def test_first_seven_on_textured_surface_is_read_without_more_open_examples():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from ms.desktop_grid import DesktopReader
    from ms.perception import Calibration
    from ms.web_vision import GridLayout

    side = 24
    yy, xx = np.indices((side, side))
    texture = ((yy + xx) % 5 < 2).astype(np.int16)[:, :, None] * 15
    hidden = np.uint8(texture + [79, 130, 171])
    start = np.tile(hidden, (9, 9, 1))
    reader = DesktopReader(start, (9, 9), None, 20, calibration=Calibration(9, 9, 0, 0, side, side))
    layout = GridLayout((0, 0, *start.shape[:2]), 9, 9)
    first = reader.decode(start, layout)
    assert np.all(first.board.cells == COVERED)
    current = start.copy()
    tile = np.uint8(texture + [230, 215, 172])
    cv2.putText(tile, "7", (5, 20), cv2.FONT_HERSHEY_DUPLEX, 0.72, (8, 13, 17), 2, cv2.LINE_AA)
    current[2 * side : 3 * side, 2 * side : 3 * side] = tile
    second = reader.decode(current, layout, (start, first.board.cells))
    assert second.board.cells[2, 2] == 7
    assert np.count_nonzero(second.board.covered()) == 80
    ReadingCheck(NEIGHBOURS).verify(second.board)
    # A changed blank background alone does not establish the new clue.
    current[2 * side : 3 * side, 2 * side : 3 * side] = 255
    with pytest.raises(Unreadable):
        reader.decode(current, layout, (start, first.board.cells))


def test_first_flag_and_raster_corner_noise_before_a_blank_appears():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from ms.tile_surfaces import TileSurfaces, interior
    from ms.tile_vision import FLAG_CLASS, classify

    patch = np.full((25, 25, 3), (83, 79, 130), np.uint8)
    ref = interior(patch).astype(np.int16)
    surfaces = TileSurfaces([[ref], [ref]], [0, 0], [(0, 0), (0, 1)])
    patch[2, 2] += 8
    assert surfaces.observe(patch, 0) == (True, None)
    cv2.line(patch, (10, 6), (10, 19), (25, 30, 35), 2)
    cv2.line(patch, (6, 19), (15, 19), (25, 30, 35), 2)
    cv2.fillConvexPoly(patch, np.array([[10, 5], [19, 9], [10, 13]], np.int32), (245, 60, 36))
    closed, flag = surfaces.observe(patch, 0)
    assert closed and classify([flag]) == [FLAG_CLASS]
    patch[:] = 192
    assert surfaces.observe(patch, 0) == (None, None)


def test_new_digit_geometry_distinguishes_a_seven_from_a_one_and_a_hook():
    pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    from ms.tile_expert import descending_seven, serif_one

    seven = np.zeros((24, 24), np.uint8)
    cv2.line(seven, (4, 4), (19, 4), 255, 3)
    cv2.line(seven, (19, 4), (6, 20), 255, 3)
    assert descending_seven(seven) and not serif_one(seven)
    broken = seven.copy()
    broken[14:17] = 0
    assert not descending_seven(broken)
    one = np.zeros_like(seven)
    one[2:6, 6:17] = 255
    one[3:21, 10:16] = 255
    one[18:22, 6:20] = 255
    assert serif_one(one) and not descending_seven(one)
