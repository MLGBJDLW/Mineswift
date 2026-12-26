"""Read the classic minesweeper.cn canvas, face and counter from desktop pixels."""
from __future__ import annotations

import base64
import io
import os
import re
import tempfile
import urllib.request
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .board import Board, COVERED, FLAG, UNREADABLE, Unreadable

Rect = tuple[int, int, int, int]
SPRITES = "https://www.minesweeper.cn/gfs1.js"


@dataclass(frozen=True)
class UnresolvedTile:
    layout: "Layout"
    cell: tuple[int,int]
    tile: Image.Image

    def contains(self, x, y):
        # A manual correction applies only to the cell named in the stop.
        gx,gy,_,_ = self.layout.grid
        l,t,r,b = self.layout.tile_box(self.cell)
        return (l+.1*(r-l) <= gx+x < r-.1*(r-l) and
                t+.1*(b-t) <= gy+y < b-.1*(b-t))


class TileReadError(Unreadable):
    def __init__(self,layout,cell,tile,detail):
        r,c=cell
        super().__init__(f"第 {r+1} 行第 {c+1} 列：{detail}")
        self.observation=UnresolvedTile(layout,cell,tile)


def _features(image):
    return np.asarray(image.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32)


class Templates:
    def __init__(self, images):
        self.labels = tuple(images)
        self.templates = np.stack([_features(images[k]) for k in self.labels])
        self.reference = np.stack([np.asarray(images[k].convert("RGB")) for k in self.labels])
        self._project = lru_cache(maxsize=12)(self._rasterize)

    def _rasterize(self, width, height, count, pad):
        import cv2

        bank = []
        for rgb in self.reference:
            strip = np.tile(np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge"), (1, count, 1))
            bank.append([cv2.resize(strip, (width, height), interpolation=method)
                         for method in (cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC)])
        return np.asarray(bank, np.uint8)

    def projected(self, image, count=1, pad=0):
        """Use the same raster phase and interpolation across the full HUD.

        Scaling three digits separately changes which thin segments survive
        rounding. Resample each reference strip as a whole, then slice.
        """
        full = self._score_strip(image,count,pad)
        if full is not None:
            return full[1]
        # Windows accessibility rounds the start down and the end up.
        # Each of the four sides may enclose an extra raster pixel.
        w,h = image.size
        fits = []
        for left in range(2):
            for top in range(2):
                for right in range(2):
                    for bottom in range(2):
                        if not (left or top or right or bottom):
                            continue
                        view = image.crop((left,top,w-right,h-bottom))
                        fit = self._score_strip(view,count,pad)
                        if fit is not None:
                            fits.append(fit)
        if fits:
            error, result = min(fits,key=lambda f:f[0])
            if all(values == result or e > error+4 for e,values in fits):
                return result
        return None

    def _score_strip(self, image, count, pad):
        width, height = image.size
        if width < 6*count or height < 10 or width * height > 100000:
            return None
        ref = self._project(width, height, count, pad)
        diff = (ref - np.asarray(image.convert("RGB"), np.float32))**2
        edge = round(pad * height / 25 + .5) if pad else 0
        errors = []
        for i in range(count):
            a, b = round(i*width/count), round((i+1)*width/count)
            strip = diff[:, :, edge:height-edge, a+edge:b-edge]
            if strip.size == 0:
                return None
            errors.append(strip.mean(axis=(2,3,4)))
        scores = np.asarray(errors)
        method = scores.min(1).sum(0).argmin()
        result = []
        for i, row in enumerate(np.sqrt(scores[:, :, method])):
            a,b = np.argsort(row)[:2]
            # At half zoom the mouth on two faces can differ by just
            # a few pixels. Require a near-pixel-perfect match in that case.
            near_exact = row[a] <= 1.5 and row[b] >= max(4*row[a], row[a]+3)
            exact = row[a] == 0 and np.min(np.delete(scores[i], a, axis=0)) > 1.
            if row[a] > 14 or (row[b] < row[a] + 7 and not (near_exact or exact)):
                return None
            result.append(self.labels[a])
        return float(np.sqrt(scores[:,:,method].min(1).mean())), result

    def read(self, image, alternatives=()):
        distances = np.min([np.sqrt(np.mean((_features(view) - self.templates) ** 2, axis=(1, 2, 3)))
                            for view in (image, *alternatives)], axis=0)
        a, b = np.argsort(distances)[:2]
        if distances[a] > 37 or distances[b] - distances[a] < 3:
            raise Unreadable(f"图案不清晰（匹配误差 {distances[a]:.1f}，次近 {distances[b]:.1f}）")
        return self.labels[a]


class CanvasTiles(Templates):
    """Register glyphs independently of the fractional canvas crop.

    The reference palette comes from the local skin, including its two
    neutral digits. The covered bevel is a separate observation: a covered
    cell with a translated white rim must never become a blank clue.
    """
    def __init__(self, images):
        super().__init__(images)
        raw = np.stack([np.asarray(images[k], dtype=np.float32) for k in self.labels])
        self.bg = np.median(raw[0, 4:-4, 4:-4], axis=(0, 1))
        self.classic = (
            np.max(np.abs(raw[0, 4:-4, 4:-4] - self.bg)) < 8
            and np.max(np.abs(raw[self.labels.index(COVERED), 6:-6, 6:-6] - self.bg)) < 8
            and np.mean(raw[self.labels.index(COVERED), :2, 5:-5] - self.bg) > 30
        )
        self.ink = np.stack([self._colour(patch[3:-3, 3:-3]) for patch in raw[:9]])
        self.projections = []
        if self.classic:
            for im in images.values():
                variants = []
                for n in (16, 15, 17, 14, 18):
                    resize = im.resize((n, n), Image.Resampling.BILINEAR)
                    k = (n - 11)//2
                    variants.append(np.asarray(resize, np.float32)[k:k+11, k:k+11].copy())
                self.projections.append(variants)
        self._cached = lru_cache(maxsize=2048)(self._match)
        self.registration = None
        self.lattice = None
        self.annotations = {}

    def annotate(self, tile, value):
        """User-supplied reading, scoped to this binding and exact tile bytes."""
        if value not in self.labels or not isinstance(value,int):
            raise ValueError("请选择数字、旗子或未开格")
        patch=tile.convert("RGB")
        key=(patch.size,patch.tobytes())
        self.annotations[key]=value
        return key

    def _colour(self, face):
        pixels = face.reshape(-1, 3)
        power = np.sum((pixels - self.bg) ** 2, axis=1)
        n = max(2, len(pixels) // 20)
        return pixels[np.argpartition(power, -n)[-n:]].mean(axis=0)

    def align(self, crop, layout, *, score=False):
        """Fit the two axes to the visible raster, without moving click points.

        Use a distributed sample of the whole lattice. A single uncertain
        tile cannot choose its own convenient interpretation of the grid.
        """
        rows,cols,*_ = layout.geometry()
        x,y,r,b = layout.grid
        witnesses = [(i,j) for i in np.linspace(0,rows-1,min(4,rows),dtype=int)
                     for j in np.linspace(0,cols-1,min(6,cols),dtype=int)]
        fits = []
        for k in range(16):
            l,t = x+(k&1), y+((k>>1)&1)
            w,h = r-l-((k>>2)&1), b-t-((k>>3)&1)
            dx,dy = w/(25*cols+4), h/(25*rows+4)
            probes = []
            for i,j in witnesses:
                u,v = l+(2+25*j)*dx,t+(2+25*i)*dy
                probes.append(_features(crop(u,v,u+25*dx,v+25*dy)))
            diff = np.stack(probes)[:,None]-self.templates[None]
            cost = np.sqrt(np.mean(diff*diff,axis=(2,3,4)).min(axis=1))
            fits.append((float(np.minimum(cost,50).mean()),(l,t,dx,dy)))
        best = min(fits,key=lambda pair:pair[0])
        if score:
            return best
        return best[1] if best[0]+.5 < fits[0][0] else None

    def resolve(self, crop, layout):
        """Disambiguate dimensions before selecting tile boxes or click centers."""
        if self.lattice is not None and self.lattice == layout:
            return self.lattice
        candidates = layout.geometries()
        self.registration = None
        if len(candidates) == 1:
            self.lattice = layout
            return layout
        rankings = []
        for option in candidates:
            resolved = replace(layout, fitted=option)
            cost, box = self.align(crop,resolved,score=True)
            rankings.append((cost, box, resolved))
        rankings.sort(key=lambda row: row[0])
        cost, box, best = rankings[0]
        if cost > 36 or rankings[1][0] < cost+2:
            raise Unreadable("画布存在多种可能的行列数，无法核对格心")
        self.lattice = best
        self.registration = best,box
        return best

    def raster_match(self, tile, layout, cell):
        """Test nearest-neighbor raster phases when a small glyph is aliased.

        Reconstruct the actual source pixel of each sample at every admissible
        outward rounding of the two canvas edges. One winning label must fit
        the entire registered patch, including the bevel.
        """
        if not self.classic or min(tile.size) < 10 or max(tile.size) > 40:
            return None
        rows, cols, _, _ = layout.geometry()
        gx, gy, right, bottom = layout.grid
        left, top, _, _ = layout.tile_box(cell)

        def phases(p, width, cells, j, length):
            source = 25*cells+4
            points = np.arange(p, p+length)
            tables = set()
            for start in range(2):
                for end in range(2):
                    x = (points-start) * source / (width-start-end)
                    indices = np.floor(x).astype(np.int32) - 2 - 25*j
                    tables.add(tuple(indices))
            for values in sorted(tables):
                indices = np.array(values)
                ok = (indices >= 0) & (indices < 25)
                if ok.sum() >= length-2:
                    yield np.flatnonzero(ok), indices[ok]

        rgb = np.asarray(tile.convert("RGB"), np.float32)
        xphase = list(phases(left-gx, right-gx, cols, cell[1], tile.width))
        err = np.full(len(self.labels), np.inf)
        for y, sy in phases(top-gy, bottom-gy, rows, cell[0], tile.height):
            for x, sx in xphase:
                diff = self.reference[:, sy[:,None], sx] - rgb[y[:,None], x]
                err = np.minimum(err, np.mean(diff**2, axis=(1, 2, 3)))
        best, second = np.argsort(err)[:2]
        if err[best] <= 10**2 and err[second] > (np.sqrt(err[best])+8)**2:
            return self.labels[best]
        return None

    def read(self, image, alternatives=()):
        if self.annotations:
            key = (image.size,image.convert("RGB").tobytes())
            if key in self.annotations:
                return self.annotations[key]
        if not self.classic or alternatives:
            return super().read(image, alternatives)
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        label, reason = self._cached(rgb.size, rgb.tobytes())
        if label is None:
            raise Unreadable(reason)
        return label

    def _match(self, size, pixels):
        if min(size) < 10:
            return None, "图块尺寸不足"
        image = Image.frombytes("RGB", size, pixels)
        patch = _features(image)
        distances = np.sqrt(np.mean((patch - self.templates)**2, axis=(1,2,3)))
        a, b = np.argsort(distances)[:2]
        label = self.labels[a]
        if distances[a] <= 11 and distances[b] - distances[a] >= 8:
            return label, ""
        # Verify chroma AND shape. A small margin between raw templates is
        # particularly common for 6/8 and 0/8 after UIA rounds CSS bounds.
        core = patch[3:-3, 3:-3]
        colour = self._colour(core)
        delta = np.linalg.norm(self.ink - colour, axis=1)
        primary, runner = np.argsort(delta)[:2]
        tone = (patch - self.bg).mean(axis=2)
        light = (tone > 19) & (np.ptp(patch, axis=2) < 18)
        top = light[:4, 3:-3].sum(axis=1).max()
        left = light[3:-3, :4].sum(axis=0).max()
        bevel = top >= 6 or left >= 6
        inside = patch[4:-4, 4:-4]
        if np.abs(inside - self.bg).max() < 24:
            if (min(top, left) >= 7 and np.abs(inside - self.bg).max() < 8
                    and tone[-2:, 4:-4].min(axis=0).mean() < -12
                    and tone[4:-4, -2:].min(axis=1).mean() < -12):
                return COVERED, ""
            if bevel and distances[self.labels.index(COVERED)] <= 50:
                return COVERED, ""
            if not bevel and delta[0] < 22 and distances[0] < 28:
                return 0, ""
            if (not bevel and distances[0] < 18 and np.abs(inside-self.bg).max()<6
                    and not light[:3,3:-3].any() and not light[3:-3,:3].any()
                    and np.ptp(core,axis=2).max() < 8):
                return 0, ""
        # A shifted glyph can move a few normalized pixels, but must still
        # match the *interior* of its reference better than competing digits.
        import cv2
        def registered(index, threshold):
            for ref in self.projections[index]:
                diff = cv2.matchTemplate(patch, ref, cv2.TM_SQDIFF)
                if diff.min() < threshold ** 2 * ref.size:
                    return True
            return False
        red = (core[..., 0] > 150) & (core[..., 1] < 115) & (core[..., 2] < 115)
        flag = self.labels.index(FLAG)
        if bevel and red.sum() >= 3 and (np.max(core, axis=2) < 105).sum() >= 3:
            if registered(flag, 47):
                return FLAG, ""
        if primary and delta[primary] < 62 and delta[runner] - delta[primary] >= 12:
            if not (primary in (7, 8) and red.any()) and registered(primary, 43 if primary != 8 else 21):
                return int(primary), ""
        if label in ("hit", "mine") and distances[a] < 37 and distances[b] - distances[a] >= 4:
            return label, ""
        return None, (f"图案不清晰（模板 {label}/{self.labels[b]}，误差 {distances[a]:.1f}/{distances[b]:.1f}，"
                      f"颜色候选 {primary}，色差 {delta[primary]:.1f}）")


class Sprites:
    def __init__(self, data):
        # Parse only the static image literals. Page code is never evaluated.
        images = {}
        for group, idx, encoded in re.findall(
            rb'(sgf|bgf|fgf|dgf)\[(\d+)\](?:\.src)?="data:img/gif;base64,([^"]+)"', data
        ):
            expected = {b"sgf": (25, 25), b"bgf": (25, 25), b"fgf": (21, 21), b"dgf": (13, 23)}
            with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
                if image.format != "GIF" or image.size != expected[group]:
                    raise ValueError("网页图块尺寸已变更")
                images[group, int(idx)] = image.convert("RGB")
        tiles = {n: images[b"bgf", n] for n in range(9)}
        tiles.update({COVERED: images[b"sgf", 0], FLAG: images[b"sgf", 1],
                      "hit": images[b"sgf", 2], "mine": images[b"sgf", 3]})
        self.tiles = CanvasTiles(tiles)
        self.faces = Templates({name: images[b"fgf", i] for i, name in enumerate(("playing", "won", "lost"))})
        self.digits = Templates({n: images[b"dgf", n] for n in range(10)})

    @classmethod
    def load(cls):
        folder = Path(os.getenv("LOCALAPPDATA", Path.home() / ".cache")) / "Mineswift"
        path = folder / "classic-sprites-v1.txt"
        if path.exists():
            return cls(path.read_bytes())
        with urllib.request.urlopen(SPRITES, timeout=12) as response:
            data = response.read(256_001)
        if len(data) > 256_000:
            raise ValueError("网页图块资源过大")
        result = cls(data)
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
        return result


@dataclass(frozen=True)
class Layout:
    grid: Rect
    face: Rect
    counter: Rect
    # Physical UIA rectangles are compared directly by pre-click guards.
    # The fitted shape is independently compared in Frame.matches.
    fitted: tuple | None = field(default=None, compare=False, repr=False)

    def geometry(self):
        return self.fitted or self.geometries()[0]

    @lru_cache(maxsize=64)
    def geometries(self):
        x, y, right, bottom = self.grid
        width, height = right - x, bottom - y
        counter_height = self.counter[3] - self.counter[1]
        estimate = counter_height / 23
        if not 0.45 <= estimate <= 5:
            raise Unreadable("计数器尺寸异常")
        # UIA rounds rectangles outwards. A one-pixel error on the small counter
        # would otherwise remove an entire column on a zoomed-out expert board.
        def possible(span):
            lo = max(1, int((span / ((counter_height + 2)/23) - 4)/25))
            hi = min(150, int((span / ((counter_height - 2)/23) - 4)/25) + 1)
            return range(lo, hi + 1)

        fw, fh = self.face[2] - self.face[0], self.face[3] - self.face[1]
        cw = self.counter[2] - self.counter[0]
        digits = max(1, round(cw / (13*estimate)))
        candidates = []
        for rows in possible(height):
            for cols in possible(width):
                sx, sy = width / (25*cols + 4), height / (25*rows + 4)
                errors = (abs(sx-sy)*25*min(rows, cols), fw-25*sx, fh-25*sy,
                          cw-13*digits*sx, counter_height-23*sy)
                if max(map(abs, errors)) > 2.75:
                    continue
                fit = sum(e*e for e in errors)
                candidates.append((fit,rows,cols,sx,sy))
        if not candidates:
            raise Unreadable("棋盘与计数器缩放不一致")
        return tuple(row[1:] for row in sorted(candidates))

    def center(self, cell):
        _, _, sx, sy = self.geometry()
        r, c = cell
        return (round(self.grid[0] + (14.5 + 25*c)*sx), round(self.grid[1] + (14.5 + 25*r)*sy))

    def tile_box(self, cell):
        _, _, sx, sy = self.geometry()
        r, c = cell
        x, y = self.grid[0] + (2 + 25*c)*sx, self.grid[1] + (2 + 25*r)*sy
        return round(x), round(y), round(x + 25*sx), round(y + 25*sy)

    def bounds(self):
        boxes = self.grid, self.face, self.counter
        return (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))


@dataclass
class Frame:
    layout: Layout
    status: str
    board: Board | None = None
    proved_marks: frozenset = frozenset()
    # Exact pixel evidence for a changed face whose numeral has not
    # resolved yet. Do not conflate this with an arbitrary obstruction.
    deferred: tuple = field(default_factory=tuple,repr=False)

    def matches(self, other):
        if (self.layout != other.layout or self.status != other.status
                or self.proved_marks!=other.proved_marks or self.deferred!=other.deferred):
            return False
        if self.board is None or other.board is None:
            return self.board is other.board
        return self.board.mines_left == other.board.mines_left and np.array_equal(self.board.cells, other.board.cells)


@dataclass(frozen=True)
class GridLayout:
    grid: Rect
    rows: int
    cols: int

    def bounds(self):
        return self.grid

    def geometry(self):
        return self.rows, self.cols

    def center(self, cell):
        x, y, right, bottom = self.grid
        r, c = cell
        return (round(x + (c+.5)*(right-x)/self.cols), round(y + (r+.5)*(bottom-y)/self.rows))

    def tile_box(self, cell):
        x, y, right, bottom = self.grid
        r, c = cell
        dx, dy = (right-x)/self.cols, (bottom-y)/self.rows
        return round(x+c*dx), round(y+r*dy), round(x+(c+1)*dx), round(y+(r+1)*dy)


def pixel_wave_check(frame, pixels, bounds, grab, witness):
    """Compare live patches with the exact capture used to verify the wave."""
    ox, oy, right, bottom = bounds
    def unchanged(box):
        x, y, r, b = box
        if not (ox <= x < r <= right and oy <= y < b <= bottom):
            return False
        return np.array_equal(pixels[y-oy:b-oy, x-ox:r-ox], np.asarray(grab(box)))

    tile = frame.layout.tile_box
    clue = tile(witness)
    def check(action):
        r, c = action.cell
        if action.kind == "chord":
            # Check every physical flag as well as the anchor and intended opens.
            first = tile((max(0, r-1), max(0, c-1)))
            last = tile((min(frame.board.rows-1, r+1), min(frame.board.cols-1, c+1)))
            box = (*first[:2], *last[2:])
        else:
            box = tile(action.cell)
        return unchanged(clue) and unchanged(box)
    return check


def read_canvas(port, image, layout, sprites, *, rules=None, allow_deferred=False):
    """Keep the grid of the failing read only. Never store page or desktop pixels."""
    port.failed_grid = None
    port.failed_tile = None
    options = {"wrapped":True} if getattr(port,"wrapped",False) else {}
    try:
        return decode(image, layout, sprites, rules=rules or getattr(port,"rules","classic"),**options)
    except Unreadable as exc:
        ox, oy, _, _ = layout.bounds()
        x, y, right, bottom = layout.grid
        if 0 <= x-ox < right-ox <= image.width and 0 <= y-oy < bottom-oy <= image.height:
            port.failed_grid = image.crop((x-ox, y-oy, right-ox, bottom-oy))
            if isinstance(exc,TileReadError):
                port.failed_tile = exc.observation
                if allow_deferred:
                    return decode(image,layout,sprites,rules=rules or getattr(port,"rules","classic"),
                                  allow_deferred=True,**options)
        raise


def record_failed_grid(port, log_path, emit):
    grid = getattr(port, "failed_grid", None)
    if grid is None:
        return
    path = Path(log_path).with_suffix(".png")
    try:
        with path.open("xb") as out:
            grid.save(out, format="PNG")
    except OSError:
        # A diagnostic must never hide the original reason for stopping.
        return
    emit("readback_failed", board_image=path.name)


def decode(image, layout, sprites, *, source_grid=None, rules="classic",allow_deferred=False,wrapped=False):
    """image is a screenshot cropped to layout.bounds(), in physical pixels."""
    ox, oy, _, _ = layout.bounds()

    def crop(x1, y1, x2, y2):
        return image.crop((round(x1) - ox, round(y1) - oy, round(x2) - ox, round(y2) - oy))

    def read_indicator(templates, x1, y1, x2, y2):
        # Accessibility encloses fractional CSS pixels. Allow a one-pixel raster offset.
        sample = crop(x1, y1, x2, y2)
        nearby = [crop(x1+i, y1+j, x2+i, y2+j) for i in (-1,0,1) for j in (-1,0,1) if i or j]
        try:
            return templates.read(sample, nearby)
        except Unreadable:
            # Fractional window origins can also include an extra border pixel.
            nearby.extend(crop(x1+i+k, y1+j+k, x2+i-k, y2+j-k)
                          for k in (-1,1) for i in (-1,0,1) for j in (-1,0,1))
            return templates.read(sample, nearby)

    x, y, right, bottom = layout.face
    dx, dy = (right-x) * 2/25, (bottom-y) * 2/25
    status = sprites.faces.projected(crop(x,y,right,bottom), pad=2) if sprites.tiles.classic else None
    status = status[0] if status else read_indicator(sprites.faces, x+dx, y+dy, right-dx, bottom-dy)
    if status != "playing":
        if sprites.tiles.classic and sprites.tiles.lattice == layout:
            layout = sprites.tiles.lattice
        return Frame(layout, status)
    if sprites.tiles.classic:
        layout = sprites.tiles.resolve(crop,layout)
    rows, cols, sx, sy = layout.geometry()
    x, y, right, bottom = layout.counter
    n = round((right-x) / (13*sx))
    if not 1 <= n <= 5:
        raise Unreadable("无法确定剩余雷数的位数")
    width = (right-x) / n
    counter = 0
    digits = sprites.digits.projected(crop(x,y,right,bottom), n) if sprites.tiles.classic else None
    for i in range(n):
        digit = digits[i] if digits else read_indicator(sprites.digits, x+i*width, y, x+(i+1)*width, bottom)
        counter = counter * 10 + digit
    gx, gy, _, _ = layout.grid
    grid_layout = layout
    if source_grid is not None:
        # The visible unscaled canvas can corroborate a tiny CSS rendering.
        # The HUD and all physical click coordinates remain in screen space.
        if source_grid.size != (25*cols+4,25*rows+4):
            raise Unreadable("画布原始像素与显示行列不匹配")
        gx = gy = 0
        sx = sy = 1
        grid_layout = Layout((0,0,*source_grid.size), (0,0,25,25), (0,0,39,23))
    deferred={}
    def read_grid(left,top,dx,dy,*,native_bounds):
        deferred.clear()
        cells = np.empty((rows, cols), dtype=np.int8)
        unknown = {}
        for r, c in np.ndindex(rows, cols):
            x,y = left+(2+25*c)*dx,top+(2+25*r)*dy
            tile = (crop(x,y,x+25*dx,y+25*dy) if source_grid is None
                    else source_grid.crop((x,y,x+25,y+25)))
            try:
                value = sprites.tiles.read(tile)
            except Unreadable as exc:
                value = sprites.tiles.raster_match(tile,grid_layout,(r,c)) if native_bounds else None
                if value is None:
                    unknown[r,c] = (tile,str(exc))
                    if len(unknown)>4:
                        first=next(iter(unknown))
                        raise TileReadError(layout,first,*unknown[first]) from exc
                    cells[r,c] = UNREADABLE
                    continue
            if not isinstance(value,int):
                raise Unreadable(f"第 {r+1} 行第 {c+1} 列：表情与雷格状态不一致")
            cells[r,c] = value
        if unknown:
            first = next(iter(unknown))
            failed = TileReadError(layout,first,*unknown[first])
            if not sprites.tiles.classic:
                raise failed
            from .wrapping import board_offsets
            offsets=board_offsets(rules,rows,cols,wrapped)
            from .symbol_constraints import unique_digits
            evidence = {}
            plausible = {}
            for pos,(tile,_) in unknown.items():
                x = _features(tile)
                errors = np.sqrt(np.mean((x - sprites.tiles.templates)**2,axis=(1,2,3)))
                # All non-digit states, including a hidden square and a
                # mine, must be well separated before assuming an open face.
                if errors[:9].min()>30 or errors[9:].min() < errors[:9].min()+15:
                    raise failed
                plausible[pos]=set(np.flatnonzero(errors[:9] <= errors[:9].min()+10))
                evidence[pos]=(tile.size,tile.tobytes())
            proofs=unique_digits(cells,evidence,counter+int((cells==FLAG).sum()),offsets)
            for pos in unknown:
                if pos in proofs:
                    if proofs[pos] not in plausible[pos]:
                        raise failed
                elif (allow_deferred and 0 not in plausible[pos] and len(plausible[pos])<=3):
                    deferred[pos]=evidence[pos]
                else:
                    raise failed
            for pos,v in proofs.items():
                cells[pos]=v
            if deferred:
                from .symbol_constraints import feasible_reading
                if not feasible_reading(cells,counter+int((cells==FLAG).sum()),
                                        offsets,counter):
                    raise failed
        return cells

    registration = sprites.tiles.registration
    if source_grid is None and registration is not None and registration[0]==layout:
        try:
            cells = read_grid(*registration[1],native_bounds=False)
        except Unreadable:
            sprites.tiles.registration = None
            registration = None
    else:
        registration = None
    if registration is None:
        try:
            cells = read_grid(gx,gy,sx,sy,native_bounds=True)
        except Unreadable:
            if source_grid is not None or not sprites.tiles.classic:
                raise
            fit = sprites.tiles.align(crop,layout)
            if fit is None:
                raise
            cells = read_grid(*fit,native_bounds=False)
            sprites.tiles.registration = layout,fit
    if counter > int((cells == COVERED).sum()):
        raise Unreadable("剩余雷数超过未标记格数")
    return Frame(layout, status, Board(rows, cols, cells, counter),
                 deferred=tuple(sorted(deferred.items())))
