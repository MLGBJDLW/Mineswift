"""Capture a bound Chrome document using its rendered grid or classic canvas."""

from contextlib import contextmanager
import base64
import io
import json
from pathlib import Path
import time
import os
import subprocess
import shutil
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from .board import Board, Stuck, Unreadable
from .topology import POLYGONS
from .web_chrome import BoardChanged, InputTiming, RestartRound, StopRequested, settled
from .web_vision import Frame, GridLayout, Layout, pixel_wave_check

GRID = Path(__file__).with_name("web_grid.js").read_text(encoding="utf-8")
ROOTS = '#game:has(.square), #game:has(#CellsBlock .cell), [role="grid"]:has([role="gridcell"]), canvas#paf'
GENERIC_ROOTS = """() => [...document.querySelectorAll('*')].filter(e => {
    if (e.tagName === 'CANVAS') return e.width>=40 && e.height>=40;
    if (e.children.length<25 || e.children.length>10000) return false;
    const first=e.firstElementChild;
    return [...e.children].every(c=>c.tagName===first.tagName) &&
        e.getBoundingClientRect().width>=40 && e.getBoundingClientRect().height>=40;
})"""
CANVAS_RECT = """e => {
    const b=e.getBoundingClientRect(), style=getComputedStyle(e);
    for(let p=e;p;p=p.parentElement){
        const s=getComputedStyle(p);
        if(s.transform!=="none" || s.filter!=="none" || Number(s.opacity)!==1)
            throw Error("画布含有未校准的视觉变换");
    }
    if(b.left<0 || b.top<0 || b.right>innerWidth || b.bottom>innerHeight ||
       ['paddingLeft','paddingRight','paddingTop','paddingBottom','borderLeftWidth','borderRightWidth',
        'borderTopWidth','borderBottomWidth'].some(k=>parseFloat(style[k])>0))
        throw Error("画布边界未完整显示");
    // Hit testing skips pointer-events:none overlays. Reject intersecting
    // painted siblings before interpreting the canvas's uncomposited pixels.
    for(const o of document.querySelectorAll("body *")) {
        if(o===e || o.contains(e) || e.contains(o) ||
           !o.checkVisibility({checkOpacity:true,checkVisibilityCSS:true})) continue;
        const a=o.getBoundingClientRect();
        if(a.width>0 && a.height>0 && a.left<b.right && a.top<b.bottom && a.right>b.left && a.bottom>b.top)
            throw Error("画布区域与其他页面元素重叠");
    }
    return [b.left,b.top,b.right,b.bottom];
}"""
KEYS = """root => {
    if (!window.__msKeys) {
        window.__msKeys = {value:""};
        addEventListener("keydown", e => {
            if (e.repeat || e.ctrlKey || e.altKey || e.metaKey || e.shiftKey ||
                e.target.closest?.("input,textarea,[contenteditable=true]")) return;
            if (e.key === "Escape" || e.key.toLowerCase() === "r") window.__msKeys.value=e.key.toLowerCase();
        }, true);
    }
    const key = window.__msKeys.value; window.__msKeys.value="";
    return {connected: !root || root.isConnected, visible: !document.hidden, key};
}"""


class BrowserBoard:
    defer_digits = False
    verify_readings = True
    wrapped = False

    def __init__(self, page, frame, root, mines=None, *, rules="classic", wrapped=False):
        self.page, self.frame, self.root = page, frame, root
        self.mines = mines
        self.rules = rules
        self.wrapped = wrapped
        self.controls = None
        self.input_guard = None
        self.timing = InputTiming()
        self.canvas = root.evaluate("e => e.matches('canvas')")
        self.generic_canvas = self.canvas and not root.evaluate("e => e.matches('canvas#paf')")
        self.digits = {}
        self.pixel_reader = None
        self.name = "canvas" if self.canvas else "dom"
        self.sprites = None
        self.top_url = page.url

    def close(self):
        self.root.dispose()

    def guard(self):
        if self.input_guard is not None:
            self.input_guard()
        if (
            self.page.is_closed()
            or self.frame.is_detached()
            or self.page.url != self.top_url
        ):
            raise Stuck("绑定的标签或框架已经离开棋盘。")
        states = [self.root.evaluate(KEYS)]
        if self.frame != self.page.main_frame:
            states.append(self.page.main_frame.evaluate(KEYS))
        if any(not state["connected"] for state in states):
            raise Stuck("网页替换了棋盘，请重新连接。")
        if any(not s["visible"] for s in states):
            raise Stuck("棋盘标签已经切到后台。")
        if any(s["key"] == "escape" for s in states) or (
            self.controls and self.controls.stop.is_set()
        ):
            raise StopRequested("已停止。")
        if self.controls and (
            any(s["key"] == "r" for s in states) or self.controls.again.is_set()
        ):
            self.controls.again.clear()
            raise RestartRound

    def _canvas_layout(self):
        if self.frame != self.page.main_frame:
            raise Unreadable("画布模式需要顶层页面。")
        rects = self.root.evaluate("""grid => [grid, document.querySelector('#face'), document.querySelector('#rm')].map(e => {
            if (!e) throw Error('缺少画布指示器');
            const b=e.getBoundingClientRect();
            if (b.left<0 || b.top<0 || b.right>innerWidth || b.bottom>innerHeight ||
                document.elementFromPoint(b.x+b.width/2,b.y+b.height/2)!==e) throw Error('画布未完整显示');
            return [b.left,b.top,b.right,b.bottom].map(Math.round);
        })""")
        return Layout(*(tuple(b) for b in rects))

    def _canvas_frame(self):
        from .web_vision import Sprites, decode, read_canvas
        layout = self._canvas_layout()
        if self.sprites is None:
            try:
                self.sprites = Sprites.load()
            except (OSError, ValueError, KeyError) as exc:
                raise NoBrowserBoard("未能加载经典画布的图块模板。") from exc
        with Image.open(io.BytesIO(self.page.screenshot(scale="css"))) as image:
            crop = image.crop(layout.bounds()).convert("RGB")
            self.last_pixels = np.asarray(crop)
            try:
                return read_canvas(self, crop, layout, self.sprites)
            except Unreadable:
                # Read only the actual, visible pixel buffer. A transparent
                # canvas, CSS overlay, motion or resized board invalidates it.
                rows, cols, *_ = layout.geometry()
                self.root.evaluate(CANVAS_RECT)
                data = self.root.evaluate("""(e,[rows,cols]) => {
                    if (e.width!==25*cols+4 || e.height!==25*rows+4 || e.width*e.height>10000000)
                        return null;
                    const box=e.getBoundingClientRect();
                    for(let r=0;r<rows;r++) for(let c=0;c<cols;c++){
                        const x=box.left+(14.5+c*25)*box.width/e.width;
                        const y=box.top+(14.5+r*25)*box.height/e.height;
                        if(document.elementFromPoint(x,y)!==e)return null;
                    }
                    try{return e.toDataURL('image/png').split(',')[1]}catch{return null}
                }""", [rows,cols])
                if not data:
                    raise
                with Image.open(io.BytesIO(base64.b64decode(data,validate=True))) as bitmap:
                    rgba = bitmap.convert("RGBA")
                    if rgba.getchannel("A").getextrema() != (255,255):
                        raise
                    original = rgba.convert("RGB")
                if self._canvas_layout() != layout:
                    raise Unreadable("复核时画布位置已改变")
                with Image.open(io.BytesIO(self.page.screenshot(scale="css"))) as second:
                    if not np.array_equal(self.last_pixels, np.asarray(second.crop(layout.bounds()).convert("RGB"))):
                        raise Unreadable("复核时画布像素已改变")
                result = decode(crop,layout,self.sprites,source_grid=original,rules=self.rules,
                                allow_deferred=self.defer_digits,wrapped=self.wrapped)
                if not result.deferred:
                    self.failed_grid = None
                    self.failed_tile = None
                return result

    def _generic_canvas_frame(self):
        from .desktop_grid import DesktopReader, locate_lattices
        from .periodic_grid import periodic_lattices
        from .perception import Calibration
        if self.frame != self.page.main_frame or self.mines is None:
            raise Unreadable("通用画布需要顶层页面与总雷数。")
        bounds = self.root.evaluate(CANVAS_RECT)
        data = self.root.evaluate("""e => {
            if (e.width*e.height>10000000) return null;
            try { return e.toDataURL('image/png').split(',')[1]; } catch { return null; }
        }""")
        image = None
        if data:
            with Image.open(io.BytesIO(base64.b64decode(data,validate=True))) as raw:
                rgba = raw.convert("RGBA")
                if rgba.getchannel("A").getextrema() == (255,255):
                    image = np.asarray(rgba.convert("RGB"))
        if image is None:
            with Image.open(io.BytesIO(self.root.screenshot(scale="css"))) as raw:
                image = np.asarray(raw.convert("RGB"))
        h,w = image.shape[:2]
        tight = {(size,box) for _,size,box in periodic_lattices(image,tight=True)}
        matches = set(locate_lattices(image))
        if len(matches) == 1:
            size, box = next(iter(matches))
            # Colour/line localisation distinguishes the actual pitch from
            # harmonic peaks. Use exact canvas edges when both locators agree.
            if (size,(0,0,w,h)) in tight and max(abs(a-b) for a,b in zip(box,(0,0,w,h))) <= 1.6:
                matches = {(size,(0,0,w,h))}
        elif not matches:
            matches = tight
        if len(matches) != 1:
            raise Unreadable("未能在画布中唯一定位棋盘。")
        (rows,cols),(x,y,r,b) = matches.pop()
        sx,sy = (bounds[2]-bounds[0])/w,(bounds[3]-bounds[1])/h
        layout = GridLayout((bounds[0]+x*sx,bounds[1]+y*sy,bounds[0]+r*sx,bounds[1]+b*sy),rows,cols)
        if not self.root.evaluate("""(e,[l,t,r,b,rows,cols]) => {
            for(let y=0;y<rows;y++) for(let x=0;x<cols;x++)
                if(document.elementFromPoint(l+(x+.5)*(r-l)/cols,t+(y+.5)*(b-t)/rows)!==e) return false;
            return true;
        }""",[*layout.grid,rows,cols]):
            raise Unreadable("画布棋盘被遮挡。")
        crop = image[y:b,x:r]
        geometry = (rows,cols,x,y,r,b,w,h)
        if self.pixel_reader is None:
            cal = Calibration(rows,cols,0,0,(r-x)/cols,(b-y)/rows)
            self.pixel_reader = DesktopReader(crop,(rows,cols),None,self.mines,calibration=cal,
                                              chroma=True,rules=self.rules,wrapped=self.wrapped)
            self.canvas_geometry = geometry
        if self.canvas_geometry != geometry:
            raise Unreadable("画布棋盘位置或尺寸已改变。")
        try:
            return self.pixel_reader.decode(crop,layout)
        except Unreadable:
            self.failed_grid = Image.fromarray(crop)
            raise

    def read(self):
        from playwright.sync_api import Error

        self.failed_grid = None
        self.guard()
        try:
            if self.canvas:
                return self._generic_canvas_frame() if self.generic_canvas else self._canvas_frame()
            # Transfer one JSON string. Playwright otherwise wraps every cell
            # separately on both sides of the protocol for every expert-board read.
            self.digits = {}
            options = dict(mines=self.mines,rules=self.rules,wrapped=self.wrapped,json=True)
            data = json.loads(self.root.evaluate(GRID, {**options, "infer": True}))
            if "unresolved" in data:
                from .symbol_constraints import unique_digits
                from .wrapping import board_offsets
                if self.mines is None:
                    raise Unreadable("未知图块需要独立指定的总雷数。")
                shape = data["rows"],data["cols"]
                cells = np.array([-4 if v is None else v for v in data["values"]],np.int8).reshape(shape)
                ink = {divmod(i,shape[1]):s for i,s in enumerate(data["unresolved"]) if s is not None}
                result = unique_digits(cells,ink,self.mines,board_offsets(self.rules,*shape,self.wrapped))
                if len(result)!=len(ink):
                    raise Unreadable("网页图块有多个可能的数字。")
                self.digits = {ink[pos]:v for pos,v in result.items()}
                data = json.loads(self.root.evaluate(GRID, {**options,"digits":self.digits}))
        except Error as exc:
            raise Unreadable(str(exc).splitlines()[0]) from exc
        self.snapshot = data
        rows, cols = data["rows"], data["cols"]
        layout = GridLayout(tuple(data["grid"]), rows, cols)
        if data["status"] != "playing":
            return Frame(layout, data["status"])
        cells = np.array(data["values"], dtype=np.int8).reshape(rows, cols)
        return Frame(layout, "playing", Board(rows, cols, cells, data["remaining"]))

    def _checked_handle(self, before, **options):
        from playwright.sync_api import Error
        board = before.board
        expected = dict(rows=board.rows, cols=board.cols, grid=before.layout.grid,
                        status=before.status, remaining=board.mines_left,
                        values=board.cells.ravel().tolist())
        try:
            return self.root.evaluate_handle(GRID, {"mines": self.mines, "expected": json.dumps(expected),
                                                    "rules":self.rules,"digits":self.digits,"wrapped":self.wrapped,**options})
        except Error as exc:
            if "决定落子后棋盘发生变化" in str(exc):
                raise BoardChanged("落子前棋盘发生变化。") from exc
            raise Unreadable(str(exc).splitlines()[0]) from exc

    def click(self, before, cell, button):
        self.guard()
        if before.status != "playing" or before.board is None:
            raise Stuck("只能在进行中的棋盘落子。")
        idx = cell[0] * before.board.cols + cell[1]
        if self.frame == self.page.main_frame:
            # Include hover-induced changes in the preflight. Press at the checked
            # point without dispatching another mousemove after verification.
            point = before.layout.center(cell)
            self.page.mouse.move(*point)
            self.guard()
            if self.canvas:
                if not self.read().matches(before):
                    raise BoardChanged("落子前棋盘发生变化。")
                if not self.root.evaluate("(e,p)=>document.elementFromPoint(...p)===e", point):
                    raise Stuck("画布落点被遮挡。")
            else:
                self._checked_handle(before, target=idx, point=point).dispose()
            self._press(button)
            return

        target = self._checked_handle(before, target=idx)
        try:
            if button != "chord":
                target.as_element().click(button=button, timeout=1200)
            else:
                target.as_element().hover(timeout=1200)
                self.guard()
                self._press(button)
        finally:
            target.dispose()

    def _press(self, button):
        if self.input_guard is not None:
            self.input_guard()
        if self.controls and self.controls.stop.is_set():
            raise StopRequested("已停止。")
        mouse = self.page.mouse
        first = "left" if button == "chord" else button
        mouse.down(button=first)
        try:
            if button == "chord":
                mouse.down(button="right")
                mouse.up(button="right")
        finally:
            mouse.up(button=first)

    @contextmanager
    def open_wave(self, before, witness, targets):
        self.guard()
        mouse = self.page.mouse
        if self.canvas:
            if not self.read().matches(before):
                raise BoardChanged("批次开始前棋盘发生了变化。")
            def grab(box):
                x, y, r, b = box
                clip = dict(x=x, y=y, width=r-x, height=b-y)
                with Image.open(io.BytesIO(self.page.screenshot(clip=clip, scale="css"))) as image:
                    return np.asarray(image.convert("RGB"))
            check = pixel_wave_check(before, self.last_pixels, before.layout.bounds(), grab, witness)
            def canvas_click(action):
                self.guard()
                point = before.layout.center(action.cell)
                mouse.move(*point)
                if self._canvas_layout() != before.layout or not check(action):
                    return False
                self.guard()
                if not self.root.evaluate("(e,p)=>document.elementFromPoint(...p)===e", point):
                    raise Stuck("画布落点被遮挡。")
                self._press("chord" if action.kind == "chord" else "left")
                return True
            yield canvas_click
            return

        check = self._checked_handle(before, wave=witness[0] * before.board.cols + witness[1])
        try:
            def dom_click(action):
                self.guard()
                r, c = action.cell
                args = dict(row=r, col=c, chord=action.kind == "chord")
                if self.frame == self.page.main_frame:
                    point = before.layout.center(action.cell)
                    mouse.move(*point)
                    self.guard()
                    if not check.evaluate("(test,args)=>!!test(args)", {**args, "point": point}):
                        return False
                    self._press("left" if action.kind == "open" else "chord")
                    return True
                # Playwright also hit-tests ancestors of an embedded frame.
                target = check.evaluate_handle("(test,args)=>test(args)", args)
                try:
                    element = target.as_element()
                    if element is None:
                        return False
                    element.hover(timeout=1200)
                    self.guard()
                    if not check.evaluate("(test,args)=>!!test(args)", args):
                        return False
                    if action.kind == "open":
                        element.click(timeout=1200)
                    else:
                        self._press("chord")
                    return True
                finally:
                    target.dispose()
            yield dom_click
        finally:
            check.dispose()

    def restart(self):
        previous = settled(self)
        if self.generic_canvas:
            raise Stuck("此画布没有已识别的重开按钮。")
        online = not self.canvas and self.root.evaluate(
            "e => !!e.querySelector('#CellsBlock .cell')"
        )
        if previous.board is not None and previous.board.covered().all():
            return previous
        if self.canvas:
            self.frame.locator("#face").click(timeout=1200)
        else:
            face = self.root.evaluate_handle(
                GRID,
                {"expected": self.snapshot, "mines": self.mines, "target": "restart",
                 "rules": self.rules, "digits": self.digits,"wrapped":self.wrapped},
            )
            try:
                if face.as_element() is None:
                    raise Stuck("此棋盘没有已识别的重开按钮。")
                face.as_element().click(timeout=1200)
            finally:
                face.dispose()
        if online:
            # A new round on minesweeper.online has a new permalink and can replace
            # the root element. Only this explicit face click may switch our binding.
            previous_url = urlsplit(self.top_url)
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                current_url = urlsplit(self.page.url)
                if (current_url.scheme, current_url.netloc) != (
                    previous_url.scheme,
                    previous_url.netloc,
                ):
                    raise Stuck("重开后页面离开了原站点。")
                roots = self.frame.locator(
                    "#game:visible:has(#CellsBlock .cell)"
                ).element_handles()
                if (
                    len(roots) == 1
                    and self.page.url != self.top_url
                    and "/game/" in current_url.path
                ):
                    self.root.dispose()
                    self.root, self.top_url = roots[0], self.page.url
                    break
                for root in roots:
                    root.dispose()
                time.sleep(0.08)
            else:
                raise Stuck("未确认同一标签已进入新的一局。")
        fresh = settled(self, before=previous)
        if (
            fresh.board is None
            or not fresh.board.covered().all()
            or fresh.layout.geometry()[:2] != previous.layout.geometry()[:2]
        ):
            raise Stuck("重开后未读到同尺寸新棋盘。")
        return fresh

    def screen_bounds(self, layout):
        return display_bounds(self.page, self.root)


def display_bounds(page, root):
    """Physical screen coordinates used for positioning the optional desktop monitor."""
    box = root.bounding_box()
    if not box:
        raise Unreadable("棋盘已离开可见区域。")
    ox, oy, scale = page.evaluate(
        "()=>[screenX+(outerWidth-innerWidth)/2,screenY+outerHeight-innerHeight,devicePixelRatio]"
    )
    return tuple(
        round(v * scale) for v in (
            ox + box["x"], oy + box["y"],
            ox + box["x"] + box["width"], oy + box["y"] + box["height"],
        )
    )


class NoBrowserBoard(Stuck):
    pass


def discover(pages, wait, mines, *, indexed_rules=None, region_rules="classic", wrapped=False):
    from playwright.sync_api import Error

    deadline = time.monotonic() + wait
    while True:
        found = []
        for page in pages():
            if not page.url.startswith(("http://", "https://")) or page.is_closed():
                continue
            if not page.evaluate("()=>!document.hidden"):
                continue
            if indexed_rules is not None:
                roots = page.locator('[aria-rowcount][aria-colcount]:has([aria-rowindex][aria-colindex])').element_handles()
                if not roots and indexed_rules in POLYGONS:
                    from .web_topology import IndexedBoard
                    for grid in page.locator("svg:has(polygon)").element_handles():
                        try:
                            IndexedBoard(page,grid,mines,indexed_rules,wrapped=wrapped).read()
                        except (Error,Unreadable):
                            grid.dispose()
                        else:
                            roots.append(grid)
                for root in roots:
                    if root.is_visible():
                        found.append((page,page.main_frame,root))
                    else:
                        root.dispose()
                continue
            for frame in page.frames:
                try:
                    roots = frame.locator(ROOTS).element_handles()
                    if not roots and mines is not None:
                        candidates = frame.evaluate_handle(GENERIC_ROOTS)
                        try:
                            for candidate in candidates.get_properties().values():
                                root = candidate.as_element()
                                if root is None or not root.is_visible():
                                    candidate.dispose()
                                    continue
                                port = BrowserBoard(page,frame,root,mines,rules=region_rules,wrapped=wrapped)
                                try:
                                    port.read()
                                except (Error,Unreadable):
                                    root.dispose()
                                    continue
                                roots.append(root)
                        finally:
                            candidates.dispose()
                    for root in roots:
                        if root.is_visible():
                            found.append((page, frame, root))
                        else:
                            root.dispose()
                except Error:
                    if not frame.is_detached():
                        raise
        if len(found) == 1:
            if indexed_rules is not None:
                from .web_topology import IndexedBoard
                page,_,root = found[0]
                return IndexedBoard(page,root,mines,indexed_rules,wrapped=wrapped)
            return BrowserBoard(*found[0], mines,rules=region_rules,wrapped=wrapped)
        if found:
            for _, _, root in found:
                root.dispose()
            raise Stuck("找到多个可见棋盘，请只保留要操作的棋盘。")
        if time.monotonic() >= deadline:
            raise NoBrowserBoard("没有找到可识别的格子或画布。可改用 --desktop 框选棋盘。")
        time.sleep(0.2)


@contextmanager
def browser_session(url, cdp, wait, mines, *, indexed_rules=None, region_rules="classic", wrapped=False):
    from playwright.sync_api import sync_playwright

    options = dict(indexed_rules=indexed_rules,region_rules=region_rules,wrapped=wrapped)
    with sync_playwright() as api:
        if cdp:
            address = urlsplit(cdp)
            if address.scheme != "http" or address.hostname not in {
                "127.0.0.1",
                "localhost",
                "::1",
            }:
                raise ValueError("--cdp 需要本机 Chrome 的 HTTP 调试地址")
            browser = api.chromium.connect_over_cdp(cdp, timeout=5000)
            yield discover(
                lambda: [p for c in browser.contexts for p in c.pages], wait, mines, **options
            )
        else:
            if urlsplit(url).scheme not in {"http", "https"}:
                raise ValueError("--url 需要 HTTP 或 HTTPS 网页地址")
            browser = api.chromium.launch(channel="chrome", headless=False)
            try:
                page = browser.new_page(no_viewport=True)
                page.goto(url, wait_until="domcontentloaded")
                yield discover(lambda: [page], wait, mines, **options)
            finally:
                browser.close()


@contextmanager
def player_tab(url):
    """Keep the user's game open after the assistant releases the tab."""
    from playwright.sync_api import sync_playwright

    profile = Path(os.environ["LOCALAPPDATA"]) / "Mineswift" / "Chrome"
    profile.mkdir(parents=True, exist_ok=True)
    active = profile / "DevToolsActivePort"
    with sync_playwright() as api:

        def connect():
            try:
                port, endpoint = active.read_text().splitlines()[:2]
                if not port.isdigit() or not endpoint.startswith("/devtools/browser/"):
                    return None
                return api.chromium.connect_over_cdp(
                    f"ws://127.0.0.1:{int(port)}{endpoint}", timeout=1200
                )
            except (OSError, ValueError):
                return None
            except Exception as exc:
                from playwright.sync_api import Error

                if isinstance(exc, Error):
                    return None
                raise

        browser = connect()
        if browser is None:
            paths = [
                Path(os.getenv(k, "")) / "Google/Chrome/Application/chrome.exe"
                for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
            ]
            executable = next(
                (str(p) for p in paths if p.is_file()), shutil.which("chrome")
            )
            if not executable:
                raise Stuck(
                    "未找到桌面 Chrome。请在自己的浏览器打开网页后，从窗口列表选择。"
                )
            subprocess.Popen(
                [
                    executable,
                    "--user-data-dir=" + str(profile),
                    "--remote-debugging-port=0",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "about:blank",
                ]
            )
            deadline = time.monotonic() + 15
            while browser is None and time.monotonic() < deadline:
                time.sleep(0.2)
                browser = connect()
            if browser is None:
                raise Stuck("未能连接游戏专用 Chrome。")
        context = browser.contexts[0]
        page = next((p for p in context.pages if p.url == url), None)
        if page is None:
            page = (
                next((p for p in context.pages if p.url == "about:blank"), None)
                or context.new_page()
            )
            page.goto(url, wait_until="domcontentloaded", timeout=25000)
        page.bring_to_front()
        yield page
