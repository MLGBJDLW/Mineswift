import base64
import io
import sys

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image

from ms.board import Board, COVERED, FLAG, Stuck, Unreadable
from ms.engine import INTERMEDIATE, Minefield
from ms.executor import WindowsMouse
from ms.play_web import Controls, best_chord, load_policy, play, run_rounds, verify_change
from ms.web_chrome import ChromeGame, RestartRound, settled
from ms.web_vision import Frame, Layout, Sprites, decode


@pytest.fixture(scope="module")
def artwork():
    # Self-contained synthetic artwork, including all public rendering states.
    rng = np.random.default_rng(7)
    images, records = {}, []
    for name, count, size in (("bgf", 9, (25, 25)), ("sgf", 4, (25, 25)),
                              ("dgf", 10, (13, 23)), ("fgf", 3, (21, 21))):
        for i in range(count):
            color = rng.integers(0, 256, (4, 4, 3), dtype=np.uint8)
            image = Image.fromarray(color).resize(size, Image.Resampling.NEAREST)
            output = io.BytesIO()
            image.save(output, format="GIF")
            records.append(f'{name}[{i}]="data:img/gif;base64,'.encode()
                           + base64.b64encode(output.getvalue()) + b'"')
            images[name, i] = image
    return images, Sprites(b"\n".join(records))


@pytest.mark.parametrize("scale", [1, 1.25, 1.5, 2])
def test_visible_board_at_multiple_scales(artwork, scale):
    images, sprites = artwork
    cells = [[0, 1, 2, 3, 4], [5, 6, 7, 8, FLAG], [COVERED]*5]
    layout = Layout((0, 33, 129, 112), (54, 0, 79, 25), (0, 1, 39, 24))
    image = Image.new("RGB", (129, 112), "gray")
    image.paste(images["fgf", 0], (56, 2))
    for i, digit in enumerate([0, 0, 3]):
        image.paste(images["dgf", digit], (13*i, 1))
    for r, row in enumerate(cells):
        for c, val in enumerate(row):
            key = ("bgf", val) if val >= 0 else ("sgf", int(val == FLAG))
            image.paste(images[key], (2 + 25*c, 35 + 25*r))
    scaled = Layout(*(tuple(round(v*scale) for v in box) for box in (layout.grid, layout.face, layout.counter)))
    screen = image.resize((round(129*scale), round(112*scale)), Image.Resampling.BILINEAR)
    frame = decode(screen, scaled, sprites)
    assert frame.status == "playing" and frame.board.mines_left == 3
    np.testing.assert_array_equal(frame.board.cells, cells)
    x, y = scaled.center((2, 3))
    screen.paste("white", (x-round(11*scale), y-round(11*scale), x+round(11*scale), y+round(11*scale)))
    with pytest.raises(Unreadable):
        decode(screen, scaled, sprites)


def position(cells, remaining):
    grid = np.asarray(cells, dtype=np.int8)
    layout = Layout((0, 25, 25*grid.shape[1]+4, 25*grid.shape[0]+29), (0, 0, 25, 25), (26, 0, 65, 23))
    return Frame(layout, "playing", Board(*grid.shape, grid, remaining))


def test_expert_dimensions_with_outward_rounded_accessibility_bounds():
    # A 30 by 16 board at 75%, with a 17.25-pixel-high counter reported as 18.
    layout = Layout((10, 40, 576, 343), (280, 10, 299, 29), (15, 10, 45, 28))
    assert layout.geometry()[:2] == (16, 30)


def test_canvas_correction_is_scoped_and_checked_before_resume(artwork):
    from queue import Queue
    from types import SimpleNamespace
    from ms.app_session import Session
    from ms.web_vision import CanvasTiles, TileReadError, read_canvas
    images, bank = artwork
    template = {n:images["bgf",n] for n in range(9)}
    template.update({COVERED:images["sgf",0],FLAG:images["sgf",1]})
    sprites = SimpleNamespace(tiles=CanvasTiles(template),digits=bank.digits,faces=bank.faces)
    layout = Layout((0,33,79,87),(45,0,70,25),(0,0,39,23))
    image = Image.new("RGB",(79,87),"gray")
    image.paste(images["fgf",0],(47,2))
    for i,d in enumerate((0,0,1)):
        image.paste(images["dgf",d],(i*13,0))
    for r,c in np.ndindex(2,3):
        image.paste(images["sgf",0],(2+25*c,35+25*r))
    image.paste("white",(2,35,27,60))
    port = SimpleNamespace(last_pixels=np.array(image),sprites=sprites,name="canvas")
    with pytest.raises(TileReadError):
        read_canvas(port,image,layout,sprites)
    session=Session(Queue(),Queue(),Controls())
    session.port,session.spec=port,{"rules":"classic"}
    session.show_canvas_error()
    with pytest.raises(Unreadable):
        session.calibrate({"point":(40,14),"label":"1"})
    with pytest.raises(Unreadable):
        session.calibrate({"point":(14,14),"label":"7"})
    assert not sprites.tiles.annotations and session.canvas_sample is not None
    session.calibrate({"point":(14,14),"label":"1"})
    assert session.canvas_sample is None
    assert read_canvas(port,image,layout,sprites).board.cells[0,0] == 1
    assert not CanvasTiles(template).annotations


def test_canvas_wave_compares_visible_tiles_in_a_scrolled_viewport(chrome_page, artwork):
    from ms.chording import Action
    from ms.web_browser import discover

    page = chrome_page
    images, sprites = artwork
    sheet = Image.new("RGB", (104, 87), "gray")
    sheet.paste(images["fgf",0], (57,2))
    for i, d in enumerate([0,0,1]):
        sheet.paste(images["dgf",d], (i*13,0))
    for r,c in np.ndindex(2,4):
        tile = images["bgf",1] if (r,c) == (0,0) else images["sgf",0]
        sheet.paste(tile, (2+c*25,35+r*25))
    png = io.BytesIO()
    sheet.save(png, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    page.set_content(f'''<body style="height:1800px">
        <div style="position:absolute;left:24px;top:840px;width:104px;height:87px;background-image:url({url})">
        <canvas id="rm" width="39" height="23" style="position:absolute"></canvas>
        <canvas id="face" width="25" height="25" style="position:absolute;left:55px"></canvas>
        <canvas id="paf" width="104" height="54" style="position:absolute;top:33px"></canvas>
        </div></body>''')
    page.evaluate("""() => {
        scrollTo(0,740);
        window.taps = 0;
        document.querySelector('#paf').onclick = e => {
            ++window.taps;
            e.target.getContext('2d').fillRect(27,2,50,25);
        };
    }""")
    port = discover(lambda: [page], 0, 1)
    port.sprites = sprites
    before = port.read()
    with port.open_wave(before, (0,0), [(0,1), (0,2)]) as dispatch:
        assert dispatch(Action("open", (0,1), ((0,1),)))
        assert not dispatch(Action("open", (0,2), ((0,2),)))
    assert page.evaluate("window.taps") == 1


@pytest.mark.parametrize("index,status", [(1, "won"), (2, "lost")])
def test_terminal_face_ends_game_without_clicking(artwork, index, status):
    images, sprites = artwork
    layout = position([[COVERED]*3], 1).layout
    image = Image.new("RGB", (79, 54), "white")
    image.paste(images["fgf", index], (2, 2))
    frame = decode(image, layout, sprites)
    assert play(None, None, frame, 1, lambda *a, **kw: None) == (status, {})


def test_distilled_midgame_loads_actor_for_a_genuine_guess():
    pytest.importorskip("torch")
    frame = position([[1, 1], [COVERED, COVERED]], 1)
    policy = load_policy(71,strategy="distilled")
    seen = []
    policy.actor.register_forward_pre_hook(lambda _, args: seen.append(args[0].numpy().copy()))
    events = []

    class TwoChoices:
        def click(self, before, cell, button):
            assert before.matches(frame) and cell in ((1, 0), (1, 1)) and button == "left"
            self.result = Frame(frame.layout, "lost" if cell == (1, 0) else "won")

        def read(self):
            return self.result

    result, counts = play(TwoChoices(), policy, frame, 71, lambda event, **v: events.append((event, v)))
    assert result in ("won", "lost") and counts == {"model": 1}
    assert policy.guesses == 1 and len(seen) == 1
    np.testing.assert_array_equal(seen[0][0], frame.board.cells)
    assert events[0][1]["source"] == "model"


def test_distilled_guess_still_scores_and_baselines_stay_selectable():
    pytest.importorskip("torch")
    from ms.belief_search import RolloutActor
    from ms.counterfactual import DistilledPolicy
    from ms.verified_search import VerifiedActor

    policy = load_policy(13,strategy="distilled")
    assert isinstance(policy, DistilledPolicy)
    board = Board(4, 6, np.full((4, 6), COVERED, np.int8), 6)
    assert policy.act(board).kind == "guess" and policy.reviews == 1
    assert type(load_policy(13, strategy="verified")) is VerifiedActor
    assert type(load_policy(13, review=False)) is RolloutActor


def test_random_opening_with_an_existing_flag_skips_the_flag():
    frame = position([[FLAG, COVERED, COVERED]], 0)

    class Unopened:
        def click(self, before, cell, button):
            assert cell in ((0, 1), (0, 2)) and button == "left"

        def read(self):
            return Frame(frame.layout, "won")

    _, counts = play(Unopened(), None, frame, 2, lambda *a, **kw: None)
    assert counts == {"opening": 1}


def test_resumed_game_validates_a_preexisting_wrong_flag():
    pytest.importorskip("torch")
    frame = position([[FLAG, 0, 1, COVERED]], 0)
    uncovered_flag = position([[COVERED, 0, 1, COVERED]], 1)
    clicks = []

    class AlreadyStarted:
        def click(self, before, cell, button):
            clicks.append((cell, button))
            self.next = uncovered_flag if len(clicks) == 1 else Frame(frame.layout, "won")

        def read(self):
            return self.next

    _, counts = play(AlreadyStarted(), load_policy(1), frame, 1, lambda *a, **kw: None)
    assert clicks == [((0, 0), "right"), ((0, 0), "left")]
    assert counts == {"solver": 1, "unflag": 1}


def test_swallowed_or_unexpected_click_stops():
    before = position([[1, COVERED, COVERED]], 1)
    class Still:
        def read(self):
            return before
    with pytest.raises(Stuck):
        settled(Still(), before, timeout=.1)
    with pytest.raises(Stuck):
        verify_change(before, position([[1, FLAG, FLAG]], 0), (0, 1), "flag")


def test_chord_waits_for_all_targets_even_if_partial_frame_repeats():
    before = position([[FLAG, 1, COVERED], [1, 1, COVERED]], 0)
    partial = position([[FLAG, 1, 1], [1, 1, COVERED]], 0)
    complete = position([[FLAG, 1, 1], [1, 1, 1]], 0)
    frames = iter([partial, partial, complete, complete])
    from types import SimpleNamespace
    port = SimpleNamespace(read=lambda: next(frames))
    result = settled(port, before, timeout=1, validate=lambda candidate:
                     verify_change(before, candidate, (0, 1), "chord", [(0, 2), (1, 2)], during_update=True))
    assert result.matches(complete)


@pytest.mark.parametrize("early", ["unchanged", "partial", "unreadable"])
def test_first_chord_shortens_only_a_continuously_unchanged_wait(early, fast_clock, monkeypatch):
    import time
    from types import SimpleNamespace
    monkeypatch.setattr(time, "monotonic", fast_clock.perf_counter)
    start = time.monotonic()
    before = position([[FLAG, 1, COVERED], [1, 1, COVERED]], 0)
    partial = position([[FLAG, 1, 1], [1, 1, COVERED]], 0)
    complete = position([[FLAG, 1, 1], [1, 1, 1]], 0)
    def read():
        elapsed = time.monotonic() - start
        if early != "unchanged" and elapsed >= 1.4:
            return complete
        if .12 <= elapsed < .3:
            if early == "partial":
                return partial
            if early == "unreadable":
                raise Unreadable("展开动画")
        return before
    result = settled(SimpleNamespace(read=read), before, allow_unchanged=True, unchanged_timeout=.4,
                     validate=lambda candidate: verify_change(before, candidate, (0, 1), "chord",
                                                              [(0, 2), (1, 2)], during_update=True))
    if early == "unchanged":
        assert result.matches(before) and .4 <= time.monotonic() - start < .5
    else:
        assert result.matches(complete) and time.monotonic() - start >= 1.4


def test_only_monotone_reveals_can_resync_before_input():
    from ms.play_web import sync_before_input
    before = position([[1, COVERED, COVERED]], 1)
    advance = position([[1, 1, COVERED]], 1)
    assert sync_before_input(None, before, lambda _: advance).matches(advance)
    for bad in (before, position([[2, 1, COVERED]], 1), position([[1, FLAG, COVERED]], 0)):
        with pytest.raises(Stuck):
            sync_before_input(None, before, lambda _: bad)


def test_wave_waits_for_every_dispatched_target_and_rejects_a_counter_change(fast_clock, monkeypatch):
    import time
    from contextlib import nullcontext
    from types import SimpleNamespace
    from ms.chording import Action
    from ms.play_web import execute_wave
    from ms.web_chrome import InputTiming

    monkeypatch.setattr(time, "monotonic", fast_clock.perf_counter)
    before = position([[1, COVERED, COVERED, COVERED, COVERED]], 1)
    partial = position([[1, 1, COVERED, COVERED, COVERED]], 1)
    complete = position([[1, 1, 2, COVERED, COVERED]], 1)
    actions = [Action("open", (0,c), ((0,c),)) for c in (1, 2, 3)]
    port = SimpleNamespace(open_wave=lambda *_: nullcontext(lambda a: a.cell != (0,3)),
                           timing=InputTiming())
    frames = iter([partial, partial, complete, complete])
    port.read = lambda: next(frames)
    result, sent, _ = execute_wave(port, before, actions, (0,0), settled, lambda *a, **kw: None)
    assert result.matches(complete) and sent == actions[:2]

    for wrong in (position([[1, 1, 2, COVERED, COVERED]], 0), Frame(before.layout, "lost")):
        port.read = lambda: wrong
        with pytest.raises(Stuck):
            execute_wave(port, before, actions, (0,0), settled, lambda *a, **kw: None)


def test_an_unchanged_wave_returns_to_checked_single_inputs():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from ms.solver import Solver

    before = position([[0, COVERED], [COVERED, COVERED]], 0)
    waves, clicks = [], []
    def open_wave(frame, witness, targets):
        assert frame.matches(before) and witness == (0,0)
        waves.append(targets)
        return nullcontext(lambda _: False)  # e.g. every covered tile has a hover effect
    port = SimpleNamespace(open_wave=open_wave, click=lambda _, p, key: clicks.append((p,key)))
    status, _ = play(port, SimpleNamespace(act=Solver().decide), before, 1, lambda *a, **kw: None,
                     read_after=lambda *_args, **_kw: Frame(before.layout, "won") if clicks else before)
    assert status == "won" and len(waves) == len(clicks) == 1
    assert clicks[0][1] == "left"


def test_settle_adapts_only_from_confirmed_changed_frames(fast_clock, monkeypatch):
    import time
    from types import SimpleNamespace
    from ms.web_chrome import InputTiming

    monkeypatch.setattr(time, "monotonic", fast_clock.perf_counter)
    before = position([[0, COVERED, COVERED]], 1)
    after = position([[0, 1, COVERED]], 1)
    port = SimpleNamespace(timing=InputTiming(), read=lambda: after)
    settled(port)
    assert not port.timing.samples
    settled(port, before=before)
    assert port.timing.intervals() == (.003, .006)
    started = time.monotonic()
    port.read = lambda: before if time.monotonic() - started < .09 else after
    settled(port, before=before)
    assert port.timing.intervals() == (.045, .045)
    samples = list(port.timing.samples)
    settled(port, before=after, allow_unchanged=True, unchanged_timeout=.11)
    assert list(port.timing.samples) == samples and not InputTiming().samples

    # A slow capture itself separates successive samples, with a positive
    # remaining gap between the end of one read and the start of the next.
    def slow_read():
        fast_clock.sleep(.040)
        return after
    port.read = slow_read
    fast_clock.sleeps.clear()
    settled(port, before=before)
    assert fast_clock.sleeps == pytest.approx([.040, .005, .040])


def test_one_retry_for_a_swallowed_open():
    before = position([[COVERED, COVERED]], 1)
    class Delayed:
        clicks = 0
        def click(self, frame, cell, button):
            assert frame.matches(before) and button == "left"
            self.clicks += 1
        def read(self):
            return Frame(before.layout, "won") if self.clicks == 2 else before
    port = Delayed()
    events = []
    play(port, None, before, 1, lambda event, **data: events.append(event),
         read_after=lambda io, **kwargs: io.read())
    assert port.clicks == 2 and events.count("input_retry") == 1


@pytest.mark.parametrize("succeeds", [True, False])
def test_desktop_longer_press_only_retained_after_confirmation(succeeds):
    from ms.desktop_grid import DesktopGame
    before = position([[COVERED, COVERED]], 1)
    port = DesktopGame.__new__(DesktopGame)
    holds = []
    port.click = lambda frame, cell, button: holds.append(port.left_hold)
    def read_after(io, **kw):
        return Frame(before.layout, "won") if succeeds and len(holds) == 2 else before
    if succeeds:
        play(port, None, before, 1, lambda *args, **kw: None, read_after=read_after)
    else:
        with pytest.raises(Stuck, match="仍无变化"):
            play(port, None, before, 1, lambda *args, **kw: None, read_after=read_after)
    assert holds == [.012, .045]
    assert port.left_hold == (.045 if succeeds else .012)


def test_unreadable_frame_disables_unchanged_retry(monkeypatch):
    from ms import web_chrome
    from ms.board import Unreadable

    frame = position([[1, COVERED, COVERED]], 1)
    times = iter(n / 20 for n in range(10))
    monkeypatch.setattr(web_chrome.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(web_chrome.time, "sleep", lambda _: None)
    class Flicker:
        first = True
        def read(self):
            if self.first:
                self.first = False
                raise Unreadable("动画帧")
            return frame
    with pytest.raises(web_chrome.ReadbackError, match="动画帧"):
        settled(Flicker(), frame, timeout=.25, allow_unchanged=True)


def test_changed_but_unreadable_input_reports_feedback_without_repeat():
    from types import SimpleNamespace
    from ms.web_chrome import ReadbackError
    before = position([[COVERED, COVERED]], 1)
    clicked, events = [], []
    port = SimpleNamespace(click=lambda frame, cell, key: clicked.append(cell),
                           target_changed=lambda cell: cell == clicked[-1])
    def unreadable(port, **kw):
        raise ReadbackError("无法确认符号")
    with pytest.raises(ReadbackError, match="左键已发出，目标格画面已变"):
        play(port, None, before, 1, lambda name, **d: events.append((name, d)), read_after=unreadable)
    assert len(clicked) == 1 and events[-1][0] == "input_unconfirmed"
    assert events[-1][1]["target_pixels_changed"] is True


def test_native_mouse_up_flags_for_single_click_and_cleanup():
    mouse = WindowsMouse.__new__(WindowsMouse)
    mouse._down = set()
    sent = []
    mouse._send = sent.extend
    mouse.press("right")
    mouse.release("right")
    mouse.pressed_together(("left", "middle"))
    mouse.release_all()
    assert [flag for flag, _ in sent] == [8, 16, 2, 32, 4, 64]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows session mutex")
def test_simultaneous_players_cannot_click_the_same_game():
    port = ChromeGame.__new__(ChromeGame)
    with port.one_player(), pytest.raises(Stuck), port.one_player():
        pytest.fail("second player acquired the mouse")
    with port.one_player():
        pass


def test_chord_requires_a_proved_flag_and_all_safe_targets():
    f = position([[FLAG,1,COVERED], [1,1,COVERED]], 0)
    safe = [(0,2),(1,2)]
    anchor, opens = best_chord(f.board, f.board, safe)
    assert set(opens) == set(safe)
    logical = position([[COVERED,1,COVERED],[1,1,COVERED]], 1)
    assert best_chord(logical.board, f.board, safe) is None
    with pytest.raises(Stuck):
        verify_change(f, position([[FLAG,1,1],[1,1,COVERED]],0), anchor, "chord", opens)
    with pytest.raises(Stuck):
        verify_change(f, Frame(f.layout, "lost"), anchor, "chord", opens)


class SimulatedPort:
    def __init__(self, seed):
        self.field = Minefield(INTERMEDIATE, np.random.default_rng(seed * 1_000_003 + 7))
        self.layout = Layout((0, 30, 404, 434), (100, 0, 125, 25), (0, 0, 39, 23))

    def click(self, frame, cell, button):
        row, col = cell
        index = row * self.field.cfg.cols + col
        actions = {"left": self.field.click, "right": self.field.flag, "chord": self.field.chord}
        actions[button](index)

    def read(self):
        if self.field.won:
            return Frame(self.layout, "won")
        if self.field.exploded:
            return Frame(self.layout, "lost")
        return Frame(self.layout, "playing", self.field.board())


def test_hybrid_prices_a_confirmed_flag_against_one_more_click_in_a_wave(monkeypatch, fast_clock):
    from contextlib import contextmanager
    from ms import play_web
    from ms.policy import ExactSolverPolicy

    class Port(SimulatedPort):
        last_button = None

        def click(self, before, cell, button):
            self.last_button = button
            if button == "right":
                assert self.field.mines[cell[0]*self.field.cfg.cols + cell[1]]
            super().click(before, cell, button)

        @contextmanager
        def open_wave(self, before, witness, targets):
            assert self.read().matches(before)
            def dispatch(action):
                frame = self.read()
                if frame.board is None or all(frame.board.cells[p] >= 0 for p in action.opens):
                    return False
                fast_clock.sleep(.001)
                self.click(frame, action.cell, "chord" if action.kind == "chord" else "left")
                return True
            yield dispatch

    prices = []
    original = play_web.economical_chord
    def priced(board, physical, cells, flag_cost, chord_cost, **kw):
        prices.append(flag_cost)
        return original(board, physical, cells, flag_cost, chord_cost, **kw)
    monkeypatch.setattr(play_web, "economical_chord", priced)
    def read_after(port, **kw):
        fast_clock.sleep(.030 if port.last_button == "right" else .006)
        return port.read()
    seed = 6_610_000
    port = Port(seed)
    play(port, ExactSolverPolicy(seed), port.read(), seed, lambda *a, **kw: None,
         hybrid=True, adapt_to_latency=True, read_after=read_after)
    assert max(prices) == pytest.approx(30)


def test_blind_and_chord_on_identical_layouts():
    pytest.importorskip("torch")
    for seed in (660000, 660001):
        results = []
        for mode in ("single", "chord", "blind"):
            port, events = SimulatedPort(seed), []
            def emit(event, **data):
                events.append((event, data))
            outcome, counts = play(port, load_policy(seed), port.read(), seed, emit,
                                   chords=mode=="chord", blind=mode=="blind",
                                   read_after=lambda io, **kw: io.read())
            results.append(outcome)
            if mode == "chord":
                assert counts["chords"] > 0
            if mode == "blind":
                assert any(e == "remembered" for e,d in events)
                assert any(d.get("memory") for _,d in events)
                assert all(d.get("action") not in ("chord","flag") for _,d in events)
                assert not np.any(port.field.visible == FLAG)
        assert len(set(results)) == 1


def test_noop_chord_falls_back_to_single_clicks():
    pytest.importorskip("torch")
    port = SimulatedPort(660000)
    click = port.click
    attempts = []
    reads = []
    def no_chord(frame, cell, button):
        attempts.append(button)
        if button != "chord":
            click(frame,cell,button)
    port.click = no_chord
    def read_after(io, **kw):
        reads.append((attempts[-1], kw.get("unchanged_timeout")))
        return io.read()
    play(port,load_policy(1),port.read(),660000,lambda *a,**k: None,
         read_after=read_after)
    assert attempts.count("chord") == 1 and "left" in attempts[attempts.index("chord")+1:]
    assert [button for button, timeout in reads if timeout is not None] == ["chord"]
    assert .4 <= next(timeout for button, timeout in reads if button == "chord") <= 3


def test_ignored_flag_is_remembered_without_toggling_or_chording():
    port = SimulatedPort(660000)
    original = port.click
    attempts = []
    def no_flag(frame, cell, button):
        attempts.append(button)
        if button != "right":
            original(frame, cell, button)
    port.click = no_flag
    events = []
    play(port, load_policy(1), port.read(), 660000, lambda name, **kw: events.append(name),
         read_after=lambda io, **kw: io.read())
    assert events.count("flag_unavailable") == 1
    assert set(attempts[attempts.index("right")+1:]) == {"left"}
    assert attempts.count("right") == 1


def test_session_restarts_terminal_once_and_resets_game_statistics(monkeypatch):
    import ms.play_web as player
    f = position([[COVERED, COVERED]], 1)
    class Port:
        restarts = 0
        def guard(self):
            raise RestartRound()
        def restart(self):
            self.restarts += 1
            return f
    port, logs = Port(), []
    requests = []
    def load(seed, rules, *, strategy, partition_worlds):
        requests.append((seed, rules, strategy, partition_worlds))
        return type("Policy", (), {"name": "test"})()
    monkeypatch.setattr(player, "load_policy", load)
    monkeypatch.setattr(player, "play", lambda *a,**kw: ("won", {}))
    run_rounds(port, Frame(f.layout,"lost"), 3, lambda event,**d: logs.append((event,d)),
               controls=Controls(),games=1)
    assert port.restarts == 1
    assert [d["seed"] for e,d in logs if e=="attached"] == [3,4]
    assert requests == [(4, "classic", player.DEFAULT_STRATEGY, 2048)]
    loaded, = [d for e, d in logs if e == "policy_loaded"]
    assert (loaded["strategy"], loaded["weights"]) == (player.DEFAULT_STRATEGY,"belief_counterfactual.pt")


def test_round_records_the_selected_checkpoint_and_honors_native_fallback(monkeypatch):
    from types import SimpleNamespace
    from hashlib import sha256
    from ms import frontier, play_web
    from ms.frontier import SHAPE_WEIGHTS, WEIGHTS as FRONTIER_WEIGHTS, native_ready

    monkeypatch.setattr(play_web,"play",lambda *a,**kwargs:("won",{}))
    availability=native_ready()
    for rows,cols,mines,expected in [(9,9,10,SHAPE_WEIGHTS),(16,30,99,FRONTIER_WEIGHTS)]:
        start=position(np.full((rows,cols),COVERED,dtype=np.int8),mines)
        events=[]
        run_rounds(SimpleNamespace(),start,19,lambda name,**kw:events.append((name,kw)),
                   strategy="frontier",games=1)
        meta=next(d for name,d in events if name=="policy_loaded")
        if not availability:
            expected=play_web.DISTILLED_WEIGHTS
        assert meta["weights"]==expected.name
        assert meta["sha256"]==sha256(expected.read_bytes()).hexdigest()
    monkeypatch.setattr(frontier,"core",None)
    assert play_web.load_policy(2,"triangular",strategy="frontier").name=="exact"


def test_r_is_edge_triggered_scoped_and_ignores_edit_fields():
    from types import SimpleNamespace
    g = ChromeGame.__new__(ChromeGame)
    state = {ord("R"): 0x8001}
    g.hwnd, g.controls, g.restarting, g.r_down = 3, Controls(), False, False
    g.mouse = SimpleNamespace(foreground_window=lambda:3,user32=SimpleNamespace(GetAsyncKeyState=lambda k:state.get(k,0)))
    focused = SimpleNamespace(CurrentControlType=5)
    g.ui = SimpleNamespace(GetFocusedElement=lambda:focused)
    g.u = SimpleNamespace(UIA_EditControlTypeId=7)
    g._host_ok = lambda: True
    with pytest.raises(RestartRound):
        g.guard()
    g.guard()
    state.clear()
    g.guard()
    focused.CurrentControlType = 7
    state[ord("R")] = 0x8001
    g.guard()
    g._host_ok = lambda: False
    with pytest.raises(Stuck):
        g.guard()


def test_monitor_is_outside_board_and_guess_rounding_preserves_uncertainty():
    pytest.importorskip("tkinter")
    from ms.web_monitor import placement, risk_text
    for bounds, work in [((300,100,750,700),(0,0,1280,800)),
                         ((-900,10,-300,580),(-1280,0,0,800))]:
        w,h,x,y = placement(bounds,work)
        assert x+w <= bounds[0] or x >= bounds[2] or y+h <= bounds[1] or y >= bounds[3]
    assert placement((0,0,990,890),(0,0,1000,900)) is None
    assert [risk_text(x) for x in (.00001,.5,.9999)] == ["<0.1%","50.0%",">99.9%"]
