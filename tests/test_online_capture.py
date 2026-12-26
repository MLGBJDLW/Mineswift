from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from ms.desktop_grid import DesktopReader, find_lattice
from ms.play_web import visible_rows
from ms.web_vision import GridLayout


OCEAN_ROWS = [
    "#########1001###", "#########10012##", "#########1000111",
    "#########1000000", "#########3121100", "#############100",
    "#############111", *(["################"] * 9),
]


# Manually transcribed board crops from three failed desktop sessions. Keep
# these captures out of the font bank and compare every cell, including blanks.
@pytest.mark.parametrize("skin,rows", [
    ("square-six", ["####1000", "####4210", "###FFF20", "####6F21", "#####222", "#####2##"]),
    ("blue-flag", ["########"] * 2 + ["###112##", "###201F#", "###20111", "###10000",
                  "###11100", "#####211"] + ["########"] * 4),
    ("tinted-bevel", ["########"] * 2 + ["#####211", "#####100", "####1100", "####1000",
                     "####1000", "####1000", "####2110", "######21"] + ["########"] * 2),
])
@pytest.mark.parametrize("scale", [0.75, 1, 1.25])
def test_failed_desktop_skins(skin, rows, scale):
    from ms.perception import Calibration

    with Image.open(Path(__file__).with_name("fixtures") / (skin + ".png")) as image:
        pixels = np.array(image.resize((round(image.width * scale), round(image.height * scale)),
                                       Image.Resampling.BILINEAR))
    h, w = pixels.shape[:2]
    nr, nc = len(rows), len(rows[0])
    reader = DesktopReader(pixels, (nr, nc), None, 10, classic_colors=True,
                           calibration=Calibration(nr, nc, 0, 0, w/nc, h/nr))
    assert visible_rows(reader.decode(pixels, GridLayout((0, 0, w, h), nr, nc)).board) == rows


@pytest.mark.parametrize("skin", ["small-serif", "small-seven"])
def test_small_native_chrome_digits(skin):
    from ms.perception import Calibration

    with Image.open(Path(__file__).with_name("fixtures") / (skin + ".png")) as image:
        pixels = np.array(image.convert("RGB"))
    assert pixels.shape == (160, 160, 3)
    reader = DesktopReader(pixels, (10, 10), None, 2, calibration=Calibration(10, 10, 0, 0, 16, 16))
    frame = reader.decode(pixels, GridLayout((0, 0, 160, 160), 10, 10))
    expected = np.stack([np.roll([-1, *range(9)], r // 2) for r in range(10)])
    np.testing.assert_array_equal(frame.board.cells, expected)


@pytest.mark.parametrize("covered", [None, (0, 2)])
def test_rounded_keycaps_read_flags_and_reject_occlusion(covered):
    from ms.board import Unreadable

    folder = Path(__file__).with_name("fixtures")
    with Image.open(folder / "caldera-clean-16.png") as image:
        pixels = np.array(image.convert("RGB"))
    with Image.open(folder / "caldera-occluded-16.png") as image:
        occluded = np.array(image.convert("RGB"))
    layout = GridLayout((0, 0, 192, 160), 10, 12)
    reader = DesktopReader(pixels, (10, 12), covered, 27)
    current = reader.decode(pixels, layout)
    assert visible_rows(current.board) == [
        "01#111211011", "02221#3#212#", "12#112#34#3#", "###20112####", "###21001####",
        "####2111####", "############", "############", "############", "########F#F#",
    ]
    with pytest.raises(Unreadable):
        reader.decode(occluded, layout, (pixels, current.board.cells))
    with pytest.raises(Unreadable):
        DesktopReader(occluded, (10, 12), covered, 27).decode(occluded, layout)
    faint = pixels.copy()
    faint[6:10, 40:42] -= 6
    with pytest.raises(Unreadable):
        reader.decode(faint, layout, (pixels, current.board.cells))


def test_rounded_keycaps_can_bind_before_the_first_reveal():
    with Image.open(Path(__file__).with_name("fixtures") / "caldera-clean-16.png") as image:
        playing = np.array(image.convert("RGB"))
    closed = np.tile(playing[0:16, 32:48], (10, 12, 1))
    layout = GridLayout((0, 0, 192, 160), 10, 12)
    reader = DesktopReader(closed, (10, 12), None, 27)
    first = reader.decode(closed, layout)
    assert (first.board.cells == -1).all()
    frame = reader.decode(playing, layout, (closed, first.board.cells))
    assert visible_rows(frame.board)[-1] == "########F#F#"


def test_fractional_bevel_cannot_swallow_a_faint_central_mark():
    from ms.tile_surfaces import TileSurfaces

    def tile(r, c):
        image = np.full((18, 18, 3), 90, np.uint8)
        image[2, 2:-2] = 108
        image[-3, 2:-2] = 40
        image[2, 2] = 50 if r % 2 else 98
        return image

    learned = TileSurfaces.discover_texture(tile, (8, 8), fractional=True)
    assert learned is not None and learned.all_closed
    for loc in np.ndindex(2, 2):
        image = tile(*loc)
        parity = sum(loc) % 2
        assert learned.observe(image, parity) == (True, None)
        image[6:11, 9:11] -= 6
        cover, mark = learned.observe(image, parity)
        assert cover is True and mark is not None and not mark.any()

    def repeated_mark(r, c):
        image = tile(r, c)
        image[6:11, 9:11] -= 6
        return image

    assert TileSurfaces.discover_texture(repeated_mark, (8, 8), fractional=True) is None


def test_flag_stays_visible_when_painting_its_neighbour_changes_one_corner():
    from ms.board import COVERED, FLAG
    from ms.perception import Calibration

    # Chrome rendering of live_replay --novel --seeds 7810503. Only the two
    # parity exemplars and the icons around the second right-click are needed.
    with np.load(Path(__file__).with_name("fixtures") / "rounded-repaint.npz") as tiles:
        first = tiles["closed"]
        second = np.roll(first, 29, axis=1)
        closed = np.tile(np.vstack((first, second)), (4, 4, 1))
        before = closed.copy()
        before[0:29, 29:58] = tiles["before"]
        after = before.copy()
        after[0:29, 29:87] = tiles["after"]
        assert np.count_nonzero(before[:29, 29:58] != after[:29, 29:58]) == 1
    layout = GridLayout((0, 0, 232, 232), 8, 8)
    reader = DesktopReader(closed, (8, 8), None, 10, calibration=Calibration(8, 8, 0, 0, 29, 29))
    previous = None
    for frame, flags in ((closed, 0), (before, 1), (after, 2)):
        board = reader.decode(frame, layout, previous).board
        expected = np.full((8, 8), COVERED, np.int8)
        expected[0, 1:flags+1] = FLAG
        np.testing.assert_array_equal(board.cells, expected)
        assert board.mines_left == 10 - flags
        previous = frame, board.cells


def test_calibrated_grid_centres_must_be_inside_the_capture():
    from ms.board import Unreadable
    from ms.perception import Calibration

    pixels = np.zeros((144, 144, 3), np.uint8)
    with pytest.raises(Unreadable):
        DesktopReader(pixels, (9, 9), None, 10, calibration=Calibration(9, 9, 46, 0, 16, 16))


@pytest.mark.parametrize("tint", [(0, 15, 60), (0, 60, 10)])
def test_shared_open_and_covered_colour_uses_the_bevel(tint):
    from ms.perception import Calibration

    with Image.open(Path(__file__).with_name("fixtures") / "tinted-bevel.png") as image:
        pixels = np.uint8(np.asarray(image) * .75 + tint)
    h, w = pixels.shape[:2]
    reader = DesktopReader(pixels, (12, 8), None, 10, classic_colors=True,
                           calibration=Calibration(12, 8, 0, 0, w/8, h/12))
    board = reader.decode(pixels, GridLayout((0, 0, w, h), 12, 8)).board
    assert visible_rows(board)[3] == "#####100"
    assert visible_rows(board)[8] == "####2110"


@pytest.mark.parametrize("covered", [(0, 0), None])
@pytest.mark.parametrize("scale", [0.5, 0.75, 1, 1.25])
def test_resume_flat_coloured_board(covered, scale):
    from ms.perception import Calibration

    with Image.open(Path(__file__).with_name("fixtures") / "ocean-intermediate.png") as source:
        image = source.resize((round(source.width * scale), round(source.height * scale)),
                              Image.Resampling.BILINEAR)
        box = find_lattice(np.asarray(image), 16, 16)
        pixels = np.asarray(image.crop(box))
    height, width = pixels.shape[:2]
    reader = DesktopReader(pixels, (16, 16), covered, 40, classic_colors=True,
                           calibration=Calibration(16, 16, 0, 0, width / 16, height / 16))
    board = reader.decode(pixels, GridLayout(box, 16, 16)).board
    assert visible_rows(board) == OCEAN_ROWS


def test_bevel_and_gentle_gradient_leave_a_blank_face_readable():
    from ms.tile_vision import observe

    ramp = np.linspace(-5, 5, 28).round().astype(int)[:, None, None]
    face = np.full((28, 28, 3), (178, 155, 137), dtype=int) + ramp
    face[[0, -1], :, :] -= 6
    face[:, [0, -1], :] -= 6
    assert observe(face.astype(np.uint8))[1] is None
    face[6:21, 14:16] -= 7
    assert observe(face.astype(np.uint8))[1] is not None


def test_right_click_confirms_a_rectangular_flag_and_can_reattach():
    from ms.board import FLAG
    from ms.perception import Calibration
    from ms.play_web import verify_change
    with Image.open(Path(__file__).with_name("fixtures") / "classic-stalled.png") as im:
        base = np.array(im.convert("RGB").resize((297,297), Image.Resampling.NEAREST))
    p = 33
    cell = (6, 4)
    tile = base[6*p:7*p, 4*p:5*p]
    tile[:] = base[:p, :p]
    layout = GridLayout((0, 0, 297, 297), 9, 9)
    def reader(pixels):
        return DesktopReader(pixels, (9,9), (0,0), 10, calibration=Calibration(9,9,0,0,p,p))
    r = reader(base)
    before = r.decode(base, layout)
    marked = base.copy()
    tile = marked[6*p:7*p, 4*p:5*p]
    ink = [70, 83, 96]
    tile[8:25, 9:11] = ink
    for x in range(9, 23):
        offset = (x-9)//6
        tile[8+offset:18+offset, x] = ink
    after = r.decode(marked, layout, (base, before.board.cells))
    verify_change(before, after, cell, "flag")
    assert reader(marked).decode(marked, layout).board.cells[cell] == FLAG


def coloured_grid(seed, equal_luminance):
    import cv2

    rng = np.random.default_rng(seed)
    colours = []
    while len(colours) < 13:
        colour = rng.integers(12, 245, 3)
        if equal_luminance:
            colour[1] = round((126 - .299 * colour[0] - .114 * colour[2]) / .587)
        if 0 <= colour[1] <= 255 and all(np.linalg.norm(colour - c) > 52 for c in colours):
            colours.append(colour)
    grid, cover1, cover2, open1, open2, *inks = colours
    cells = np.full((9, 9), -1, np.int8)
    cells[2:6, 2:7] = [[0, 1, 2, 3, 4], [1, 2, 3, 4, 5], [8, 7, 6, 5, 0], [0, 0, 0, 1, 2]]
    pitch, margin = 40, 13
    image = np.full((9*pitch + 2*margin, 9*pitch + 2*margin, 3), grid, np.uint8)
    for (row, col), value in np.ndenumerate(cells):
        x, y = margin + col*pitch, margin + row*pitch
        faces = (cover1, cover2) if value < 0 else (open1, open2)
        image[y+1:y+pitch-1, x+1:x+pitch-1] = faces[(row + col) % 2]
        if value > 0:
            font = cv2.FONT_HERSHEY_COMPLEX_SMALL
            (w, h), _ = cv2.getTextSize(str(value), font, 1.3, 2)
            cv2.putText(image, str(value), (x+(pitch-w)//2, y+(pitch+h)//2),
                        font, 1.3, inks[value-1].tolist(), 2, cv2.LINE_AA)
    return image, cells


@pytest.mark.parametrize("seed", [27, 91, 831, 1001])
@pytest.mark.parametrize("equal_luminance", [True, False])
def test_full_window_random_checkerboard_palettes(seed, equal_luminance):
    from ms.perception import Calibration

    image, expected = coloured_grid(seed, equal_luminance)
    box = find_lattice(image, 9, 9)
    assert max(abs(a-b) for a, b in zip(box, (13, 13, 373, 373))) <= 1
    x, y, r, b = box
    pixels = image[y:b, x:r]
    reader = DesktopReader(pixels, (9, 9), None, 10, classic_colors=True,
                           calibration=Calibration(9, 9, 0, 0, (r-x)/9, (b-y)/9))
    frame = reader.decode(pixels, GridLayout(box, 9, 9))
    np.testing.assert_array_equal(frame.board.cells, expected)


def test_recoloured_dark_board_and_faint_mark_stop():
    from PIL import ImageOps
    from ms.board import Unreadable
    from ms.perception import Calibration

    with Image.open(Path(__file__).with_name("fixtures") / "ocean-intermediate.png") as source:
        image = ImageOps.invert(source)
    box = find_lattice(np.asarray(image), 16, 16)
    pixels = np.array(image.crop(box))
    h, w = pixels.shape[:2]
    reader = DesktopReader(pixels, (16, 16), None, 40,
                           calibration=Calibration(16, 16, 0, 0, w/16, h/16))
    layout = GridLayout(box, 16, 16)
    frame = reader.decode(pixels, layout)
    assert visible_rows(frame.board) == OCEAN_ROWS
    changed = pixels.copy()
    tile = reader.crop(changed, 0, 10)
    tile[12:25, 15:20] = tile[10, 10] + 4
    with pytest.raises(Unreadable, match="无法确认"):
        reader.decode(changed, layout, previous=(pixels, frame.board.cells))


@pytest.mark.parametrize("pitch", [16, 24, 36])
def test_readback_after_opening_red_three(pitch):
    from ms.perception import Calibration

    with Image.open(Path(__file__).with_name("fixtures") / "classic-stalled.png") as source:
        pixels = np.asarray(source.resize((9*pitch, 9*pitch)))
    reader = DesktopReader(pixels, (9, 9), None, 10, classic_colors=True,
                           calibration=Calibration(9, 9, 0, 0, pitch, pitch))
    board = reader.decode(pixels, GridLayout((0, 0, 9*pitch, 9*pitch), 9, 9)).board
    assert board.mines_left == 9
    assert visible_rows(board) == [
        "##2100000", "#3#100000", "121101110", "000001#21", "0000012##",
        "0001111##", "0012F21##", "001######", "001######",
    ]


@pytest.mark.parametrize("scale", [1, 2 / 3, 1.25])
def test_resume_online_hd_from_a_window_screenshot(scale):
    pytest.importorskip("cv2")
    with Image.open(
        Path(__file__).with_name("fixtures") / "online-beginner.png"
    ) as source:
        image = source.resize(
            (round(source.width * scale), round(source.height * scale))
        )
    box = find_lattice(np.asarray(image), 9, 9)
    assert np.max(np.abs(np.array(box) - np.array([28, 124, 352, 448]) * scale)) < 3
    pixels = np.asarray(image.crop(box))
    reader = DesktopReader(pixels, (9, 9), None, 10, classic_colors=True)
    board = reader.decode(pixels, GridLayout(box, 9, 9)).board
    assert visible_rows(board) == [
        "000000000",
        "110000011",
        "#2221001#",
        "####10011",
        "####10000",
        "####10000",
        "####20000",
        "####20000",
        "####10000",
    ]


def test_hybrid_pays_for_a_flag_only_when_the_chord_saves_gestures():
    from ms.board import Board
    from ms.play_web import economical_chord

    def board(cells, left):
        return Board(2, 3, np.array(cells, dtype=np.int8), left)

    logical = board([[-2, 1, -1], [-1, -1, -1]], 0)
    screen = board([[-1, 1, -1], [-1, -1, -1]], 1)
    assert economical_chord(logical, screen, [(0, 2)]) == ("flag", (0, 0), ())
    assert economical_chord(logical, logical, [(0, 2)])[:2] == ("chord", (0, 1))
    screen.cells[1, 2] = -2  # inherited flag has not been proved
    assert economical_chord(logical, screen, [(0, 2)]) is None


def test_online_face_is_centred_above_the_grid():
    from ms.desktop_grid import online_face

    with Image.open(Path(__file__).with_name("fixtures") / "online-beginner.png") as im:
        x, y = online_face(np.asarray(im), (28, 124, 352, 448), 9)
    assert abs(x - 190) <= 2 and abs(y - 62) <= 3


def test_chord_with_equal_gesture_count_can_save_a_slow_reveal():
    from ms.board import Board
    from ms.play_web import economical_chord

    logical = Board(2, 2, np.array([[-2, 1], [-1, -1]], dtype=np.int8), 0)
    physical = Board(2, 2, np.array([[-1, 1], [-1, -1]], dtype=np.int8), 1)
    safe = [(1, 0), (1, 1)]
    assert economical_chord(logical, physical, safe) is None
    assert economical_chord(logical, physical, safe, .13, 1.04) == ("flag", (0, 0), ())
    assert economical_chord(logical, physical, safe, .13, 2.2) is None


def test_physical_mouse_moves_only_to_requested_cells(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from ms import desktop_grid

    moves, buttons = [], []
    mouse = SimpleNamespace(user32=None, move=lambda *xy: moves.append(xy),
                            cursor=lambda: moves[-1], grabbed=nullcontext,
                            press=buttons.append, release=buttons.append,
                            pressed_together=buttons.append, released_together=buttons.append)
    port = desktop_grid.DesktopGame.__new__(desktop_grid.DesktopGame)
    port.mouse, port.hwnd, port.region, port.guard = mouse, 17, (0, 0, 100, 100), lambda: None
    monkeypatch.setattr(desktop_grid, "_window_at", lambda user, x, y: port.hwnd)
    monkeypatch.setattr(desktop_grid.time, "sleep", lambda _: None)
    targets = [(20, 15), (32, 45), (65, 73)]
    for target, button in zip(targets, ("left", "right", "chord")):
        port.press(target, button)
        assert mouse.cursor() == target
    assert moves == targets
    assert buttons == ["left", "left", "right", "right", ("left", "right"), ("right", "left")]


def test_desktop_wave_uses_verified_crops_and_yields_to_the_mouse(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from ms import desktop_grid
    from ms.board import Board, COVERED, FLAG
    from ms.chording import Action
    from ms.web_chrome import StopRequested
    from ms.web_vision import Frame

    port = desktop_grid.DesktopGame.__new__(desktop_grid.DesktopGame)
    port.layout = GridLayout((-80, 10, 0, 50), 2, 4)
    port.region = port.layout.bounds()
    cells = np.array([[1, FLAG, 1, COVERED], [1, 1, COVERED, COVERED]], dtype=np.int8)
    before = Frame(port.layout, "playing", Board(2, 4, cells, 0))
    port.last_pixels = np.repeat(np.repeat((cells+4).astype(np.uint8), 20, axis=0), 20, axis=1)
    port._verified = port.last_pixels, cells
    live = port.last_pixels.copy()
    port.read = Mock(return_value=before)
    def grab(box):
        x, y, r, b = box
        assert box != port.region
        return live[y-10:b-10, x+80:r+80]
    port.screen_capture = SimpleNamespace(grab=grab)
    port.guard = Mock()
    pointer = [(5, 5)]
    port.mouse = SimpleNamespace(cursor=lambda: pointer[0], user32=None)
    port.hwnd = 5
    monkeypatch.setattr(desktop_grid, "check_clear_region", lambda *args: None)
    pressed = []
    def press(point, button, check):
        pointer[0] = point
        if not check():
            return False
        pressed.append(button)
        live[:20, 60:] = 4  # opened as part of the same wave
        return True
    port.press = press
    with port.open_wave(before, (0,0), [(0,3), (1,2), (1,3)]) as dispatch:
        assert dispatch(Action("open", (1,2), ((1,2),)))
        assert not dispatch(Action("open", (0,3), ((0,3),)))
        live[:] = port.last_pixels
        live[:20, 20:40] = 3  # a prerequisite flag disappeared
        assert not dispatch(Action("chord", (0,2), ((0,3), (1,3))))
        pointer[0] = (300, 200)
        with pytest.raises(StopRequested):
            dispatch(Action("open", (1,3), ((1,3),)))
    assert pressed == ["left"] and port.read.call_count == 1


def test_capture_reuses_mss_and_checks_an_overlay_between_cell_centres(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from ms import screen_capture
    from ms.board import Stuck

    backend = Mock()
    backend.grab.return_value = np.zeros((2, 3, 4), dtype=np.uint8)
    factory = Mock(return_value=backend)
    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=factory))
    monkeypatch.setitem(sys.modules, "mss.exception", SimpleNamespace(ScreenShotError=OSError))
    session = screen_capture.RegionCapture()
    for _ in range(2):
        assert session.grab((0, 0, 3, 2)).shape == (2, 3, 3)
    session.close()
    session.close()
    assert backend.grab.call_count == 2
    factory.assert_called_once()
    backend.close.assert_called_once()

    user = Mock()
    user.GetWindow.side_effect = lambda hwnd, _: {7:8, 8:0}[hwnd]
    user.IsWindowVisible.return_value = True
    user.IsIconic.return_value = False
    def rect(hwnd, dest):
        dest._obj.left, dest._obj.top, dest._obj.right, dest._obj.bottom = 20, 35, 21, 36
        return True
    user.GetWindowRect.side_effect = rect
    with pytest.raises(Stuck, match="遮挡"):
        screen_capture.check_clear_region(user, 7, (0, 0, 600, 320))
    screen_capture.check_clear_region(user, 7, (21, 0, 600, 320))
    monkeypatch.setattr(screen_capture, "_cloaked", lambda _: True)
    screen_capture.check_clear_region(user, 7, (0, 0, 600, 320))


def test_live_read_recaptures_every_time_and_classifies_only_changed_pixels(monkeypatch):
    from unittest.mock import Mock
    from ms import desktop_grid
    from ms.board import FLAG
    from ms.perception import Calibration

    with Image.open(Path(__file__).with_name("fixtures") / "classic-stalled.png") as source:
        screen = np.array(source)
    port = desktop_grid.DesktopGame.__new__(desktop_grid.DesktopGame)
    port.layout = GridLayout((0, 0, 216, 216), 9, 9)
    port.title = "Minesweeper Online"
    port.reader = DesktopReader(screen, (9, 9), None, 10, classic_colors=True,
                                calibration=Calibration(9, 9, 0, 0, 24, 24))
    port.capture = Mock(return_value=screen)
    classify = Mock(wraps=desktop_grid._tile)
    monkeypatch.setattr(desktop_grid, "_tile", classify)
    first = port.read()
    classify.reset_mock()
    assert port.read().matches(first)
    assert classify.call_count == 0
    screen[:24, :24] = screen[144:168, 96:120]
    changed = port.read()
    assert changed.board.cells[0, 0] == FLAG and changed.board.mines_left == 8
    assert classify.call_count == 1 and port.capture.call_count == 3


def test_classic_score_prompt_requires_a_game_specific_message():
    from ms.desktop_grid import _score_message
    assert _score_message("36 is a new all-time high score! Please enter your name")
    assert _score_message("Please enter your name to submit your score (36)")
    assert not _score_message("Please enter your name")


def test_last_reveal_verifies_new_tiles_under_banner():
    from ms.desktop_grid import DesktopGame
    from ms.perception import Calibration
    from ms.board import COVERED, FLAG

    with Image.open(Path(__file__).with_name("fixtures") / "classic-stalled.png") as im:
        sheet = np.array(im)
    tiles = {value: sheet[r*24:r*24+24, c*24:c*24+24]
             for value, (r,c) in {0:(0,4), 1:(0,3), COVERED:(0,0), FLAG:(6,4)}.items()}
    cells = np.zeros((9,9), np.int8)
    cells[:2,:2] = 1
    cells[0,0] = cells[-1,-1] = COVERED
    start = np.vstack([np.hstack([tiles[v] for v in row]) for row in cells])
    end = start.copy()
    end[:24,:24] = tiles[FLAG]
    end[-24:,-24:] = tiles[0]
    end[24:48, 24:55] = [200, 10, 145]  # a banner obscures a previously read clue
    port = DesktopGame.__new__(DesktopGame)
    port.layout, port.title = GridLayout((0,0,216,216), 9, 9), "Local visual test"
    port.reader = DesktopReader(start, (9,9), (0,0), 1, classic_colors=True,
                                calibration=Calibration(9,9,0,0,24,24))
    port.capture = lambda: start
    before = port.read()
    port.press = lambda *args: None
    port.click(before, (8,8), "left")
    assert port.final_reveal(end).status == "won"
    assert port.final_reveal(start) is None
    end[-24:,-24:] = tiles[1]  # the new clue contradicts its neighbours
    assert port.final_reveal(end) is None


def test_custom_size_grid_from_lines_without_page_metadata():
    from ms.desktop_grid import locate_lattices
    rng = np.random.default_rng(123)
    rows, cols, pitch = 12, 18, 19
    image = np.full((280, 440, 3), 240, np.uint8)
    field = image[21:21+rows*pitch+1, 28:28+cols*pitch+1]
    field[:] = rng.integers(125, 159, field.shape, dtype=np.uint8)
    field[::pitch, :] = 16
    field[:, ::pitch] = 16
    matches = locate_lattices(image)
    assert len(matches) == 1 and matches[0][0] == (rows, cols)
    assert max(abs(a-b) for a,b in zip(matches[0][1], (28,21,28+cols*pitch,21+rows*pitch))) <= 2


def test_window_binding_uses_the_detected_grid_without_fitting_the_crop_again(monkeypatch):
    from contextlib import ExitStack
    from queue import Queue
    from types import SimpleNamespace
    from ms import app_session
    from ms.play_web import Controls

    with Image.open(Path(__file__).with_name("fixtures") / "online-beginner.png") as im:
        screenshot = im.copy()
    title = "Game #1 - Minesweeper Online - Google Chrome"
    monkeypatch.setattr(app_session, "windows", lambda: {123: title})
    monkeypatch.setattr(app_session, "window_capture", lambda _: ((0, 0, *screenshot.size), title, screenshot))
    monkeypatch.setattr(DesktopReader, "fit", lambda *args: pytest.fail("duplicated grid fit"))
    monkeypatch.setattr(app_session.DesktopGame, "calibrated",
                        lambda hwnd, rect, title, box, reader, restart: SimpleNamespace(
                            layout=GridLayout(box, reader.rows, reader.cols), name="desktop"))
    session = app_session.Session(Queue(), Queue(), Controls())
    with ExitStack() as stack:
        session.bind(stack, dict(hwnd=123, url=None, shape=None, mines=None, rules="classic", classic_colors=True))
    assert session.events.get_nowait()[0] == "capture_image"
    name, preview = session.events.get_nowait()
    assert name == "preview" and preview["board"][2] == "#2221001#"
