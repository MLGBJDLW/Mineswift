"""Verified public, indexed DOM grids with affine geometry and overlapping scroll views."""

import json
import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from .board import COVERED, FLAG, QUESTION, Board, Stuck, Unreadable
from .solver import Inconsistent, Solver, raw_constraints
from .topology import POLYGONS, neighbourhood
from .web_chrome import BoardChanged, InputTiming, StopRequested
from .web_vision import Frame

VIEW = """root => {
    const box=root.getBoundingClientRect();
    if(!root.isConnected || !root.checkVisibility({checkOpacity:true,checkVisibilityCSS:true}) ||
       box.left<0 || box.top<0 || box.right>innerWidth || box.bottom>innerHeight) throw Error("棋盘视口被裁切");
    const rows=Number(root.getAttribute("aria-rowcount")), cols=Number(root.getAttribute("aria-colcount"));
    const entries=[];
    for(const e of root.querySelectorAll('[aria-rowindex][aria-colindex]')) {
        const r=e.getBoundingClientRect();
        if(!r.width||!r.height || !e.checkVisibility({checkOpacity:true,checkVisibilityCSS:true})) continue;
        let x=r.x+r.width/2,y=r.y+r.height/2;
        if(e instanceof SVGPolygonElement && e.points.numberOfItems) {
            const pts=Array.from(e.points,p=>new DOMPoint(p.x,p.y).matrixTransform(e.getScreenCTM()));
            x=pts.reduce((s,p)=>s+p.x,0)/pts.length; y=pts.reduce((s,p)=>s+p.y,0)/pts.length;
        }
        if(x<box.left+root.clientLeft || y<box.top+root.clientTop ||
           x>=box.left+root.clientLeft+root.clientWidth || y>=box.top+root.clientTop+root.clientHeight) continue;
        if(!e.contains(document.elementFromPoint(x,y))) throw Error("棋盘视口被遮挡");
        const value=(e.innerText || e.getAttribute("aria-label") || e.textContent || "").trim().toLowerCase();
        entries.push([Number(e.getAttribute("aria-rowindex"))-1,Number(e.getAttribute("aria-colindex"))-1,
            value,x-box.x+root.scrollLeft,y-box.y+root.scrollTop,x,y]);
    }
    return JSON.stringify({rows,cols,entries,scroll:[root.scrollLeft,root.scrollTop],
        viewport:[root.clientWidth,root.clientHeight], extent:[root.scrollWidth,root.scrollHeight],
        box:[box.left,box.top,box.right,box.bottom]});
}"""


SVG_VIEW = """(root, kind) => {
    const box = root.getBoundingClientRect();
    if (!root.isConnected || box.left < 0 || box.top < 0 || box.right > innerWidth || box.bottom > innerHeight)
        throw Error("异形棋盘未完整显示");
    const inverse = root.getScreenCTM().inverse(), tiles = [], groups = new WeakMap();
    const degree = kind.startsWith("hexagonal") ? 6 : 3;
    const columns = kind.endsWith("-q") || kind === "triangular-left" || kind === "triangular-right";
    for (const e of root.querySelectorAll("polygon")) {
        if (!e.checkVisibility({checkOpacity:true,checkVisibilityCSS:true})) continue;
        if (e.points.numberOfItems !== degree) throw Error("棋盘内有不同形状的多边形");
        const matrix = e.getScreenCTM();
        const screen = Array.from(e.points, p => new DOMPoint(p.x,p.y).matrixTransform(matrix));
        const local = screen.map(p => p.matrixTransform(inverse))
            .map(p => columns ? {x:p.y,y:p.x} : p);
        const x = screen.reduce((s,p)=>s+p.x,0)/degree, y = screen.reduce((s,p)=>s+p.y,0)/degree;
        const group = e.parentElement;
        if (!groups.has(group)) groups.set(group, group.matches("g") && group.querySelectorAll("polygon").length === 1);
        const grouped = groups.get(group);
        const hit = document.elementFromPoint(x,y);
        const textNode = grouped ? group.querySelector("text") : null;
        if (hit !== e && !(textNode && textNode.contains(hit))) throw Error("多边形格心被遮挡");
        const printed = textNode && textNode.checkVisibility({checkOpacity:true,checkVisibilityCSS:true})
            ? textNode.textContent.trim() : "";
        const label = printed || e.getAttribute("aria-label") || (grouped && group.getAttribute("aria-label")) ||
            ["covered","closed","flagged","question","empty"].find(name=>e.classList.contains(name)) || "";
        const top = Math.min(...local.map(p=>p.y)), bottom = Math.max(...local.map(p=>p.y));
        tiles.push({x,y,sortX:local.reduce((s,p)=>s+p.x,0)/degree,top,height:bottom-top,
                    text:label.toLowerCase().trim()});
    }
    if (tiles.length < 6 || tiles.length > 10000) throw Error("未找到完整的多边形矩阵");
    const heights = tiles.map(t=>t.height).sort((a,b)=>a-b), height=heights[Math.floor(heights.length/2)];
    if (!(height>0) || tiles.some(t=>Math.abs(t.height-height)>height*.10)) throw Error("多边形高度不一致");
    const lines=[];
    for (const tile of tiles.sort((a,b)=>a.top-b.top)) {
        let row=lines.at(-1);
        if (!row || Math.abs(tile.top-row[0].top) > height*.09) {row=[];lines.push(row);}
        row.push(tile);
    }
    const cols=lines[0].length;
    if (lines.some(row=>row.length!==cols)) throw Error("多边形行列数不一致");
    const entries=[];
    lines.forEach((row,r)=>row.sort((a,b)=>a.sortX-b.sortX).forEach((t,c)=>
        entries.push([columns ? c : r, columns ? r : c,t.text,t.x-box.x,t.y-box.y,t.x,t.y])));
    const viewport=[root.clientWidth,root.clientHeight];
    return JSON.stringify({rows:columns ? cols : lines.length,cols:columns ? lines.length : cols,
                           entries,scroll:[0,0],viewport,extent:viewport,
                           box:[box.left,box.top,box.right,box.bottom]});
}"""


@dataclass(frozen=True)
class IndexedLayout:
    grid: tuple
    rows: int
    cols: int

    def geometry(self):
        return self.rows, self.cols

    def bounds(self):
        return self.grid


def axis_views(length, viewport):
    if viewport <= 0 or length < viewport:
        raise Unreadable("无效棋盘视口")
    return sorted(
        {*range(0, length - viewport, max(1, viewport // 2)), length - viewport}
    )


def public_value(text, degree):
    text = unicodedata.normalize("NFKC", text).strip().lower()
    text = re.sub("[\ufe0e\ufe0f\u20e3]", "", text)
    chinese = ("零","一","二","三","四","五","六","七","八","九","十","十一","十二")
    if text in chinese:
        text = str(chinese.index(text))
    labels = {
        "covered": COVERED,
        "closed": COVERED,
        "未开": COVERED,
        "未翻开": COVERED,
        "unopened": COVERED,
        "hidden": COVERED,
        "flag": FLAG,
        "flagged": FLAG,
        "🚩": FLAG,
        "⚑": FLAG,
        "⚐": FLAG,
        "旗": FLAG,
        "旗子": FLAG,
        "已标记": FLAG,
        "已插旗": FLAG,
        "?": QUESTION,
        "？": QUESTION,
        "question": QUESTION,
        "questioned": QUESTION,
        "问号": QUESTION,
        "empty": 0,
        "blank": 0,
        "空白": 0,
    }
    if text in labels:
        return labels[text]
    number = re.fullmatch(r"(?:number |open |revealed |数字\s*)?(\d{1,2})(?: (?:adjacent )?mines?|\s*颗?地?雷)?",text)
    if number and int(number[1]) <= degree:
        return int(number[1])
    raise Unreadable("滚动棋盘包含未识别的可见格子")


def verify_affine(points, kind):
    design = []
    for r, c in points:
        x, y = float(c), float(r)
        if kind in POLYGONS:
            x,y = POLYGONS[kind].location(r,c)
        design.append([1.0, x, y])
    pos = np.asarray(list(points.values()))
    design = np.asarray(design)
    basis, _, rank, _ = np.linalg.lstsq(design, pos, rcond=None)
    pitch = min(np.linalg.norm(basis[1]), np.linalg.norm(basis[2]))
    if rank != 3 or pitch < 4 or abs(np.linalg.det(basis[1:])) < 0.30 * pitch**2:
        raise Unreadable("棋盘仿射基矢退化")
    if np.linalg.norm(design @ basis - pos, axis=1).max() > max(0.85, 0.065 * pitch):
        raise Unreadable("公开行列编号与所选网格几何不符")


class ViewportSolver(Solver):
    """Carry exact counts for unchanged clue components across stitched observations."""

    def __init__(self, solver):
        super().__init__(
            solver.seed, solver.max_nodes, solver.max_samples, offsets=solver.offsets
        )
        self.rng = solver.rng
        self.shape = None
        self.counts = {}

    def measure(
        self,
        board,
        stats=None,
        *,
        mine_counts=None,
        exact_only=False,
        component_cache=None,
        open_without_clues=(),
    ):
        if self.shape != board.cells.shape or len(self.counts) > min(
            1024, board.cells.size
        ):
            self.counts.clear()
            self.shape = board.cells.shape
        return super().measure(
            board,
            stats,
            mine_counts=mine_counts,
            exact_only=exact_only,
            component_cache=self.counts if component_cache is None else component_cache,
            open_without_clues=open_without_clues,
        )


class IndexedBoard:
    verify_readings = True
    supports_chord = False
    wrapped = False

    def __init__(self, page, root, total, kind, *, wrapped=False):
        self.page, self.root, self.total, self.kind = page, root, total, kind
        self.rules = kind
        self.wrapped = wrapped
        self.top_url = page.url
        self.timing = InputTiming()
        self.name = "indexed-dom"
        self.controls = self.input_guard = None
        self.polygon_grid = root.evaluate("e => e.matches('svg:not([aria-rowcount])')")

    def guard(self):
        from .web_browser import KEYS

        if self.input_guard is not None:
            self.input_guard()
        if self.page.is_closed() or self.page.url != self.top_url:
            raise Stuck("绑定的网页已导航")
        state = self.root.evaluate(KEYS)
        if not state["visible"] or not state["connected"]:
            raise Stuck("棋盘视口已隐藏或被替换")
        if state["key"] == "escape" or self.controls and self.controls.stop.is_set():
            raise StopRequested("已停止")

    def _scroll(self, xy):
        if self.polygon_grid:
            return
        self.root.evaluate(
            """(e,[x,y])=>new Promise(resolve=>{
            e.scrollTo({left:x,top:y,behavior:"instant"});
            requestAnimationFrame(()=>requestAnimationFrame(resolve));
        })""",
            list(xy),
        )

    def _view(self):
        from playwright.sync_api import Error

        self.guard()
        try:
            data = (
                self.root.evaluate(SVG_VIEW, self.kind)
                if self.polygon_grid
                else self.root.evaluate(VIEW)
            )
            return json.loads(data)
        except Error as exc:
            raise Unreadable(str(exc).splitlines()[0]) from exc

    def read(self):
        start = self._view()
        rows, cols = start["rows"], start["cols"]
        if not (
            isinstance(rows, int)
            and isinstance(cols, int)
            and 2 <= rows <= 100
            and 2 <= cols <= 100
            and 0 < self.total < rows * cols
        ):
            raise Unreadable("公开行列总数或总雷数无效")
        xs, ys = [axis_views(n, v) for n, v in zip(start["extent"], start["viewport"])]
        points, values, views = {}, {}, {}
        from .wrapping import board_offsets

        offsets = board_offsets(self.kind, rows, cols, self.wrapped)
        layout = IndexedLayout(tuple(start["box"]), rows, cols)
        moved = False
        try:
            for j, y in enumerate(ys):
                for x in xs if j % 2 == 0 else reversed(xs):
                    if len(xs) * len(ys) == 1:
                        data = start
                    else:
                        self._scroll((x, y))
                        moved = True
                        data = self._view()
                    if (
                        data["rows"],
                        data["cols"],
                        data["box"],
                        data["extent"],
                        data["viewport"],
                    ) != (rows, cols, start["box"], start["extent"], start["viewport"]):
                        raise Unreadable("滚动过程中棋盘边界已变化")
                    block = {}
                    for r, c, text, px, py, *_ in data["entries"]:
                        key = r, c
                        if not 0 <= r < rows or not 0 <= c < cols or key in block:
                            raise Unreadable("公开格子编号重复或越界")
                        if text in ("exploded", "💥", "踩雷"):
                            return Frame(layout, "lost")
                        block[key] = public_value(text, len(offsets))
                        if key in values and (
                            block[key] != values[key]
                            or np.linalg.norm(np.asarray(points[key]) - [px, py]) > 1
                        ):
                            raise Unreadable("滚动重叠区的内容或格心发生变化")
                        points[key] = (px, py)
                        views[key] = tuple(data["scroll"])
                    if values and not (values.keys() & block.keys()):
                        raise Unreadable("连续视口没有可核对的重叠区")
                    values.update(block)
        finally:
            if moved:
                self._scroll(start["scroll"])
        if len(values) != rows * cols:
            raise Unreadable("拼接后仍有缺格")
        verify_affine(points, self.kind)
        cells = np.array(
            [values[divmod(i, cols)] for i in range(rows * cols)], np.int8
        ).reshape(rows, cols)
        self.views, self.cache = views, values
        if (cells < 0).sum() == self.total:
            trial = np.where(cells < 0, FLAG, cells).astype(np.int8)
            try:
                raw_constraints(
                    Board(rows, cols, trial, 0), strict=True, offsets=offsets
                )
            except Inconsistent as exc:
                raise Unreadable("终局线索不相容") from exc
            return Frame(layout, "won")
        return Frame(
            layout,
            "playing",
            Board(rows, cols, cells, self.total - int((cells == FLAG).sum())),
        )

    def click(self, before, cell, button):
        if button == "chord":
            raise Stuck("此棋盘需要逐格操作")
        if not self.read().matches(before):
            raise BoardChanged("拼接棋盘已变化")
        self._scroll(self.views[cell])
        self.guard()
        for r, c, _, _, _, x, y in self._view()["entries"]:
            if (r, c) == cell:
                self.page.mouse.move(x, y)
                view = self._view()
                for rr, cc, text, _, _, px, py in view["entries"]:
                    if self.cache.get((rr, cc)) != public_value(
                        text, len(neighbourhood(self.kind))
                    ):
                        raise BoardChanged("落点视口内容已变化")
                if not any(
                    (v[0], v[1], v[5], v[6]) == (r, c, x, y) for v in view["entries"]
                ):
                    raise BoardChanged("目标格心已变化")
                self.guard()
                self.page.mouse.down(button=button)
                self.page.mouse.up(button=button)
                return
        raise Unreadable("未能核验目标格的公开编号")

    def restart(self):
        raise Stuck("请通过页面的重开控件开始新局")

    def close(self):
        self.root.dispose()

    def screen_bounds(self, layout):
        from .web_browser import display_bounds

        return display_bounds(self.page, self.root)
