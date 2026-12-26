import numpy as np
import pytest

from ms.board import COVERED, FLAG, QUESTION, UNREADABLE, Board, Unreadable
from ms.solver import NEIGHBOURS, Solver, _nbrs
from ms.symbol_constraints import unique_digits
from ms.topology import neighbourhood
from ms.web_vision import Frame, GridLayout


def test_digit_assignment_does_not_assume_a_human_flag_is_a_mine():
    cells = np.array([[FLAG, UNREADABLE, COVERED, COVERED]], np.int8)
    assert unique_digits(cells, {(0, 1): b"ink"}, 1, NEIGHBOURS) == {}
    # A registered open face between two forced mines must read two.
    cells = np.array([[1, COVERED, UNREADABLE, COVERED, 1]], np.int8)
    assert unique_digits(cells, {(0, 2): b"ink"}, 2, NEIGHBOURS) == {(0, 2): 2}


def test_counter_difference_requires_two_independent_numeric_readings():
    from PIL import Image, ImageDraw, ImageFont

    from ms.hud_counter import find_counter, read_counter

    def window(value):
        im = Image.new("RGB", (255, 150), "white")
        ImageDraw.Draw(im).text(
            (20, 7), value, fill="black", font=ImageFont.truetype("arialbd.ttf", 23)
        )
        return np.asarray(im)

    a, b = window("19"), window("18")
    box = find_counter(a, b, (5, 50, 245, 140), 19)
    assert box is not None
    x, y, r, t = box
    assert read_counter(b[y:t, x:r]) == 18
    assert find_counter(a, b, (5, 50, 245, 140), 29) is None
    overlay = b.copy()
    overlay[8:12, 200:205] = 0
    assert find_counter(a, overlay, (5, 50, 245, 140), 19) is None


@pytest.mark.parametrize("kind,degree", [("hexagonal", 6), ("triangular", 12)])
def test_alternating_topology_is_reciprocal_and_solver_proves_safe(kind, degree):
    offsets = neighbourhood(kind)
    p = (3, 3)
    adjacent = set(_nbrs(8, 8, *p, offsets))
    assert len(adjacent) == degree
    assert all(p in set(_nbrs(8, 8, *q, offsets)) for q in adjacent)
    cells = np.full((8, 8), COVERED, np.int8)
    cells[p] = 0
    move = Solver(offsets=offsets).deduce(Board(8, 8, cells, 6))
    assert move.kind == "open" and set(move.cells) == adjacent


def test_generic_dom_preserves_question_and_ignores_hidden_mine_attributes(chrome_page):
    from ms.web_browser import discover

    page = chrome_page
    page.route(
        "http://matrix.test/**",
        lambda r: r.fulfill(
            content_type="text/html",
            body="""
    <style>main{display:grid;grid-template-columns:repeat(6,25px);width:max-content}
    button{height:25px}</style><main></main><script>
    for(let i=0;i<36;i++){let b=document.createElement('button');b.className='tile closed secret-mine';
    b.dataset.mine='yes';if(i===0){b.className='tile opened';b.textContent='1'}
    if(i===1){b.className='tile questioned';b.textContent='?'}document.querySelector('main').append(b)}
    </script>""",
        ),
    )
    page.goto("http://matrix.test/")
    port = discover(lambda: [page], 0, 6)
    frame = port.read()
    assert frame.board.cells[0, :3].tolist() == [1, QUESTION, COVERED]
    page.locator("main button").nth(2).evaluate(
        "e=>{e.textContent='ambiguous';e.className='tile'}"
    )
    with pytest.raises(Unreadable):
        port.read()


def test_generic_canvas_uses_intrinsic_pixels_and_hit_tests_css_coordinates(
    chrome_page,
):
    import base64
    from pathlib import Path

    from ms.web_browser import discover

    page = chrome_page
    png = Path(__file__).with_name("fixtures") / "classic-stalled.png"
    page.set_content(
        '<canvas width="216" height="216" style="width:324px;height:324px"></canvas>'
    )
    page.locator("canvas").evaluate(
        """async (e, png) => {
        const im = new Image(); im.src = "data:image/png;base64," + png;
        await im.decode(); e.getContext('2d').drawImage(im, 0, 0);
        e.onclick = event => e.dataset.xy = [event.offsetX, event.offsetY];
    }""",
        base64.b64encode(png.read_bytes()).decode("ascii"),
    )
    port = discover(lambda: [page], 0, 10)
    frame = port.read()
    assert frame.board.cells.shape == (9, 9)
    assert frame.board.cells[0, :5].tolist() == [COVERED, COVERED, 2, 1, 0]
    port.click(frame, (0, 0), "left")
    assert page.locator("canvas").get_attribute("data-xy") == "18,18"
    page.evaluate("""() => {
        const o = document.createElement('div');
        o.style = 'position:absolute;top:10px;left:13px;width:26px;height:25px;background:red;pointer-events:none';
        document.body.append(o);
    }""")
    with pytest.raises(Unreadable):
        port.read()


@pytest.mark.parametrize("solid", [False, True])
def test_no_hud_proof_binds_only_the_coordinate(solid):
    from pathlib import Path

    from PIL import Image

    from ms.desktop_grid import DesktopReader
    from ms.perception import Calibration
    from ms.play_web import verify_change

    with Image.open(Path(__file__).with_name("fixtures") / "classic-stalled.png") as im:
        pixels = np.asarray(im.convert("RGB")).copy()
    layout = GridLayout((0, 0, 216, 216), 9, 9)
    target = (6, 4)
    x, y, right, bottom = layout.tile_box(target)
    pixels[y:bottom, x:right] = pixels[:24, :24]
    reader = DesktopReader(
        pixels,
        (9, 9),
        (0, 0),
        10,
        calibration=Calibration(9, 9, 0, 0, 24, 24),
        partial=True,
    )
    before = reader.decode(pixels, layout)
    marked = pixels.copy()
    if solid:
        marked[y + 7 : y + 17, x + 7 : x + 17] = (93, 145, 119)
    else:
        marked[y + 7 : y + 19 : 3, x + 5 : x + 19] = (20, 50, 90)
    assert not reader.learn_flag(target, pixels, marked, marked, (None, None, None))
    assert reader.learn_flag(
        target, pixels, marked, marked, (None, None, None), proved=True
    )
    after = reader.decode(marked, layout, (pixels, before.board.cells))
    assert after.proved_marks == {target} and after.board.cells[target] == UNREADABLE
    assert after.board.mines_left == before.board.mines_left
    verify_change(before, after, target, "flag")
    assert not any(reader.session_flags.values())
    elsewhere = marked.copy()
    elsewhere[:24, :24] = marked[y:bottom, x:right]
    readback = reader.decode(elsewhere, layout)
    assert readback.board.cells[0, 0] == UNREADABLE and readback.proved_marks == {
        target
    }


def test_scroll_viewport_stitches_and_verifies_target(chrome_page):
    from ms.web_topology import IndexedBoard

    page = chrome_page
    page.set_content("""<style>#grid {width:245px;height:150px;overflow:auto}
    section{display:grid;grid-template-columns:repeat(15,30px);width:max-content}
    button{width:30px;height:27px}</style>
    <div id=grid aria-rowcount=12 aria-colcount=15><section></section></div>
    <script>for(let r=0;r<12;r++)for(let c=0;c<15;c++){let e=document.createElement('button');
    e.setAttribute('aria-rowindex',r+1);e.setAttribute('aria-colindex',c+1);
    e.setAttribute('aria-label',(r===3&&c===4)?'1':'closed');e.onclick=()=>e.setAttribute('aria-label','2');
    document.querySelector('section').append(e)}</script>""")
    port = IndexedBoard(page, page.locator("#grid").element_handle(), 20, "classic")
    start = port.read()
    assert start.board.cells.shape == (12, 15) and start.board.cells[3, 4] == 1
    port.click(start, (11, 14), "left")
    assert port.read().board.cells[11, 14] == 2


@pytest.mark.parametrize("kind", ["hexagonal", "triangular"])
def test_indexed_topology_through_browser_discovery(chrome_page, kind):
    from ms.play_web import load_policy
    from ms.web_browser import discover

    page = chrome_page
    page.set_content(
        '<main aria-rowcount="7" aria-colcount="7" style="position:relative;width:200px;height:220px"></main>'
    )
    page.locator("main").evaluate(
        """(root, kind) => {
        for(let r=0;r<7;r++) for(let c=0;c<7;c++) {
            const e = document.createElement('button');
            let x=24*c, y=24*r;
            if(kind==='hexagonal') x += 12*(r%2);
            else y += (r+c)%2 ? 8:16;
            Object.assign(e.style,{position:'absolute',left:x+'px',top:y+'px',width:'12px',height:'12px',padding:0});
            e.setAttribute('aria-rowindex',r+1); e.setAttribute('aria-colindex',c+1);
            e.setAttribute('aria-label',r===3&&c===3?'0':'closed');
            root.append(e);
        }
    }""",
        kind,
    )
    port = discover(lambda: [page], 0, 7, indexed_rules=kind)
    first = port.read()
    move = load_policy(3, kind).act(first.board)
    expected = set(_nbrs(7, 7, 3, 3, neighbourhood(kind)))
    assert move.kind == "open" and set(move.cells) == expected


def test_large_indexed_grid_stitches_all_2500_labels(chrome_page):
    from ms.web_browser import discover

    page = chrome_page
    page.set_content("""<style>main{width:420px;height:410px;overflow:auto}
        section{width:500px;display:grid;grid-template-columns:repeat(50,10px)}
        i{height:10px;width:10px}</style>
        <main aria-rowcount=50 aria-colcount=50><section></section></main>
        <script>for(let i=0;i<2500;i++) {
          const e=document.createElement('i');e.setAttribute('aria-rowindex',1+Math.floor(i/50));
          e.setAttribute('aria-colindex',1+i%50);e.setAttribute('aria-label',i===2499?'1':'covered');
          document.querySelector('section').append(e);
        }</script>""")
    port = discover(lambda: [page], 0, 400, indexed_rules="classic")
    frame = port.read()
    assert frame.board.cells.shape == (50, 50) and frame.board.cells[-1, -1] == 1
    assert int(frame.board.covered().sum()) == 2499


@pytest.mark.parametrize("kind", ["hexagonal", "triangular"])
def test_polygon_board_derives_coordinates_without_cell_indices(chrome_page, kind):
    from ms.web_browser import discover

    page = chrome_page
    page.set_content('<svg width="248" height="210" viewBox="0 0 180 150"></svg>')
    page.locator("svg").evaluate(
        """(svg,kind) => {
        for(let r=0;r<6;r++) for(let c=0;c<7;c++) {
            let p;
            if(kind==="hexagonal") {
                const x=12+20*c+10*(r%2), y=13+18*r;
                p=[[0,-12],[10,-6],[10,6],[0,12],[-10,6],[-10,-6]].map(([u,v])=>[x+u,y+v]);
            } else {
                const x=12*c+1,y=22*r+1;
                p=(r+c)%2 ? [[x,y],[x+24,y],[x+12,y+22]] : [[x+12,y],[x,y+22],[x+24,y+22]];
            }
            const e=document.createElementNS(svg.namespaceURI,"polygon");
            e.setAttribute("points",p.map(x=>x.join(",")).join(" "));
            e.setAttribute("aria-label",r===2&&c===3?"1":"covered");
            e.setAttribute("fill","gray"); e.onclick=()=>e.setAttribute("aria-label","2"); svg.append(e);
        }
    }""",
        kind,
    )
    port = discover(lambda: [page], 0, 7, indexed_rules=kind)
    first = port.read()
    assert first.board.cells.shape == (6, 7) and first.board.cells[2, 3] == 1
    port.click(first, (4, 6), "left")
    assert port.read().board.cells[4, 6] == 2
    page.locator("polygon").nth(17).evaluate("e=>e.remove()")
    with pytest.raises(Unreadable):
        port.read()


def test_scroll_solver_recounts_only_changed_components_and_recombines_the_global_budget():
    from unittest.mock import patch

    from ms import solver
    from ms.web_topology import ViewportSolver

    cells = np.array([[COVERED, 1, COVERED, COVERED, COVERED, 1, COVERED]], np.int8)
    cached = ViewportSolver(Solver())
    with patch.object(
        solver, "_count_component", wraps=solver._count_component
    ) as count:
        cached.measure(Board(1, 7, cells, 3), exact_only=True)
        assert count.call_count == 2
        cells[0, 1] = 2
        board = Board(1, 7, cells, 4)
        probs, _ = cached.measure(board, exact_only=True)
        # The changed clue splits into two pinned singletons; the second
        # two-cell component keeps its original count.
        recounted = [call.args[0][0].cells for call in count.call_args_list[2:]]
        assert set(recounted) == {(0,), (2,)}
    assert probs == Solver().measure(board, exact_only=True)[0]


def test_question_unflag_open_and_three_state_right_click():
    from ms.play_web import verify_change

    layout = GridLayout((0, 0, 90, 90), 3, 3)

    def frame(v, remaining):
        a = np.full((3, 3), COVERED, np.int8)
        a[0, 0] = v
        return Frame(layout, "playing", Board(3, 3, a, remaining))

    verify_change(frame(FLAG, 1), frame(QUESTION, 2), (0, 0), "unflag")
    verify_change(frame(QUESTION, 2), frame(COVERED, 2), (0, 0), "flag")
    verify_change(frame(QUESTION, 2), frame(1, 2), (0, 0), "open")


def test_single_protection_table_only_uses_the_sessions_unmarked_expert_corner():
    from ms.rule_prior import corner_second

    cells = np.full((16, 30), COVERED, np.int8)
    board = Board(16, 30, cells, 99)
    for r, c in ((0, 0), (15, 0), (0, 29), (15, 29)):
        cells.fill(COVERED)
        first = r * 30 + c
        for digit in (0, 1, 2, 3):
            cells[r, c] = digit
            move = corner_second(board, first)
            if digit in (1, 2):
                assert move.kind == "guess" and move.cells == ((15 - r, 29 - c),)
                assert move.p_mine == (99 - digit) / 476
            else:
                assert move is None
        cells[r, c] = 1
        cells[7, 7] = FLAG
        assert corner_second(board, first) is None
    assert corner_second(board, None) is None


def test_sparse_word_partitions_with_more_than_2048_worlds():
    from ms.native import core

    if not hasattr(core, "fixed_worlds"):
        pytest.skip("stage 3 extension required")
    mask = (1 << 3000) - 1
    a = (1 << 3) | (1 << 1217)
    b = 1 << 2900
    safe = [mask ^ a, mask ^ b, mask]
    groups = [[safe[0]], [safe[1]], [a, mask ^ a]]
    tree = core.Partitions(safe, groups)
    subset = a | b
    # Compare identical inputs after a cutoff and with an independent cold table.
    tree.compare(0, [0, 1, 2], subset, 4)
    assert tree.compare(0, [0, 1, 2], subset, 10000) == core.Partitions(
        safe, groups, True
    ).compare(0, [0, 1, 2], subset, 10000)


def test_path_scores_match_full_observation_tree_on_disconnected_and_relabelled_paths():
    from itertools import combinations

    from ms.native import core

    if not hasattr(core, "path_search"):
        pytest.skip("stage 3 extension required")
    rng = np.random.default_rng(6_550_201)
    for n in range(3, 10):
        for k in range(1, min(4, n)):
            for split in (0, n // 2):
                masks = [0] * n
                order = rng.permutation(n).tolist()
                for j in range(1, n):
                    if j != split:
                        a, b = order[j - 1 : j + 1]
                        masks[a] |= 1 << b
                        masks[b] |= 1 << a
                worlds = [sum(1 << i for i in p) for p in combinations(range(n), k)]
                marked = rng.integers(0, 3, n).tolist()
                safe, groups, _ = core.make_parts(masks, marked, worlds)
                ref = core.Partitions(safe, groups)
                path = core.path_search(masks, worlds)
                for first in order:
                    got = path.compare(first, order, 5_000_000)
                    assert got[:4] == ref.compare(
                        first, order, (1 << len(worlds)) - 1, 5_000_000
                    )
                assert core.path_search(masks, [worlds[0]] * len(worlds)) is None
