"""Pixel-only staggered hexagons and vertex-sharing triangular grids.

A known row/column count is required. Check every footprint against the
screenshot before using a polygon center for input. No rectangular fallback.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import sqrt
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .board import COVERED, FLAG, QUESTION, UNREADABLE, Board, Unreadable
from .solver import Inconsistent, raw_constraints
from .symbol_constraints import unique_digits
from .topology import POLYGONS
from .web_vision import Frame

KINDS = tuple(POLYGONS)
WEIGHTS = Path(__file__).resolve().parents[1] / "models/tile_polygon.pt"


@dataclass(frozen=True)
class PolygonLayout:
    grid: tuple[int, int, int, int]
    rows: int
    cols: int
    kind: str

    def geometry(self):
        return self.rows, self.cols

    def bounds(self):
        return self.grid

    def pitch(self):
        x, y, r, b = self.grid
        spec = POLYGONS[self.kind]
        extra_x, extra_y = spec.axes(0.5, 1 / 3) if spec.hexagon else spec.axes(1, 0)
        return (r - x) / (self.cols + extra_x), (b - y) / (self.rows + extra_y)

    def validate(self):
        if self.kind not in KINDS or min(self.rows, self.cols) < 3 or self.rows * self.cols > 10000:
            raise Unreadable("异形盘需要明确的行列数和邻域规则")
        spec = POLYGONS[self.kind]
        dx, dy = spec.axes(*self.pitch())
        target = (2 if spec.hexagon else 1) / sqrt(3)
        if min(dx, dy) < 11 or abs(dx / max(1, dy) / target - 1) > 0.12:
            raise Unreadable("异形盘格距或长宽比不符，请框选完整外轮廓")
        return self

    def centroid(self, cell):
        r, c = cell
        if not 0 <= r < self.rows or not 0 <= c < self.cols:
            raise Unreadable("格子超出棋盘")
        dx, dy = self.pitch()
        x, y = self.grid[:2]
        u, v = POLYGONS[self.kind].location(r, c)
        return x + u * dx, y + v * dy

    def center(self, cell):
        return tuple(round(v) for v in self.centroid(cell))

    def polygon(self, cell):
        r, c = cell
        x, y = self.centroid(cell)
        dx, dy = self.pitch()
        spec = POLYGONS[self.kind]
        if spec.hexagon:
            vertices = (
                (0, -2 / 3),
                (0.5, -1 / 3),
                (0.5, 1 / 3),
                (0, 2 / 3),
                (-0.5, 1 / 3),
                (-0.5, -1 / 3),
            )
        else:
            sign = -1 if (r + c + spec.phase) % 2 else 1
            vertices = ((0, -sign * 2 / 3), (1, sign / 3), (-1, sign / 3))
        return tuple((x + a * dx, y + b * dy) for a, b in (spec.axes(*p) for p in vertices))

    def tile_box(self, cell):
        x, y = self.centroid(cell)
        dx, dy = self.pitch()
        # The inscribed rectangle is strictly inside the clickable polygon.
        spec = POLYGONS[self.kind]
        a, b = (0.35, 0.35) if spec.hexagon else spec.axes(0.38, 0.205)
        w, h = a * dx, b * dy
        return round(x - w), round(y - h), round(x + w), round(y + h)

    def cell_at(self, x, y):
        cell = min(
            np.ndindex(self.geometry()),
            key=lambda p: sum((a - b) ** 2 for a, b in zip((x, y), self.centroid(p))),
        )
        l, t, r, b = self.tile_box(cell)
        if not (l <= x < r and t <= y < b):
            raise Unreadable("请点在多边形格心附近")
        return cell

    def translated(self, x, y):
        l, t, r, b = self.grid
        return PolygonLayout((l + x, t + y, r + x, b + y), self.rows, self.cols, self.kind)


@lru_cache(maxsize=8)
def _edge_points(layout):
    """Sample each sloping edge away from corners, excluding the ROI border."""
    x, y, r, b = layout.grid
    samples = []
    for pos in np.ndindex(layout.geometry()):
        vertices = layout.polygon(pos)
        points = []
        for (x0, y0), (x1, y1) in zip(vertices, (*vertices[1:], vertices[0])):
            for mix in (0.23, 0.4, 0.6, 0.77):
                u = round(x0 + (x1 - x0) * mix - 0.5)
                v = round(y0 + (y1 - y0) * mix - 0.5)
                points.append((v, u))
        samples.append(points)
    v, u = np.asarray(samples).transpose(2, 0, 1)
    valid = (v > y + 1) & (u > x + 1) & (v < b - 2) & (u < r - 2)
    return v.clip(y, b - 1), u.clip(x, r - 1), valid


def verify_edges(pixels, layout):
    h, w = pixels.shape[:2]
    if pixels.shape != (h, w, 3) or layout.grid != (0, 0, w, h):
        raise Unreadable("异形棋盘大小已改变")
    # Retain isoluminant color edges. A scalar grayscale conversion can
    # completely erase the boundary between two equally bright colors.
    edges = cv2.Canny(np.ascontiguousarray(pixels), 24, 55, L2gradient=True)
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    v, u, valid = _edge_points(layout)
    tolerance = max(1.6, min(layout.pitch()) * 0.062)
    matches = valid & (distance[v, u] <= tolerance)
    support = matches.sum(axis=1) / valid.sum(axis=1).clip(min=1)
    if support.mean() < 0.82 or support.min() < 0.40:
        raise Unreadable("未能逐格核对异形棋盘边界，请检查框选、朝向或遮挡")
    return float(support.mean())


def _center_fit(boxes, shape, kind, w, h):
    """Extrapolate missing rim cells from the fitted centers of interior ones."""
    rows, cols = shape
    spec = POLYGONS[kind]
    is_hex = spec.hexagon
    lines = []
    for item in sorted(boxes, key=lambda b: b[1]):
        if not lines or item[1] - lines[-1][0][1] > max(4, h * 0.25):
            lines.append([])
        lines[-1].append(item)
    lines = [g for g in lines if len(g) >= max(1, cols // 5)]
    if len(lines) != rows:
        return None
    gaps = []
    step = w if is_hex else w / 2
    for line in lines:
        xs = sorted(b[4] for b in line)
        gaps.extend(d for d in np.diff(xs) if 0.8 * step < d < 1.35 * step)
    if len(gaps) < max(3, cols // 2):
        return None
    dx = np.median(gaps)

    def phase(row):
        return spec.location(row, 0)[0]

    ox = min(min(b[4] for b in line) - phase(i) * dx for i, line in enumerate(lines))
    points = {}
    for i, line in enumerate(lines):
        for *_, x, y in line:
            j = round((x - ox) / dx - phase(i))
            if 0 <= j < cols:
                points.setdefault((i, j), []).append((x, y))
    if len(points) < rows * cols * 0.44:
        return None
    coords = np.array([spec.location(r, c) for r, c in points])
    centers = np.array([np.median(p, axis=0) for p in points.values()])
    slope, origin = [], []
    for j in range(2):
        design = np.column_stack((coords[:, j], np.ones(len(points))))
        scale, offset = np.linalg.lstsq(design, centers[:, j], rcond=None)[0]
        slope.append(scale)
        origin.append(offset)
    residual = np.max(np.abs(centers - coords * slope - origin), axis=1)
    if np.quantile(residual, 0.95) > max(1.5, min(slope) * 0.08):
        return None
    x, y = origin
    return tuple(
        map(
            round,
            (
                x,
                y,
                x + slope[0] * (cols + (0.5 if is_hex else 1)),
                y + slope[1] * (rows + (1 / 3 if is_hex else 0)),
            ),
        )
    )


@lru_cache(16)
def _internal_lines(rows, cols, kind):
    """Normalized samples along internal edges, independent of text or screen origin."""
    grid = PolygonLayout((0, 0, 1, 1), rows, cols, kind)
    points = []
    for pos in np.ndindex(rows, cols):
        vertices = grid.polygon(pos)
        for (x, y), (u, v) in zip(vertices, (*vertices[1:], vertices[0])):
            for fraction in (0.18, 0.32, 0.48, 0.65, 0.81):
                s, t = x + (u - x) * fraction, y + (v - y) * fraction
                if 0.035 < s < 0.965 and 0.035 < t < 0.965:
                    points.append((s, t))
    samples = np.asarray(points, np.float32)
    if len(samples) > 2048:
        samples = samples[np.linspace(0, len(samples) - 1, 2048, dtype=int)]
    return samples.T


def _outer_bounds(pixels, shape, kind, box):
    """Resolve a one-pixel outline ambiguity using the uninterrupted outer margin."""

    def aspect_error(coords):
        dx, dy = PolygonLayout(coords, *shape, kind).pitch()
        ratio = (2 if POLYGONS[kind].hexagon else 1) / sqrt(3)
        return abs(dx - dy * ratio)

    x, y, r, b = box
    candidate = list(box)
    for axis in (0, 1):
        # Work from the boundary perpendicular to the axis being fitted.
        a = pixels.transpose(1, 0, 2)[:, y:b] if axis == 0 else pixels[:, x:r]
        for end, sign in ((axis, 1), (axis + 2, -1)):
            for delta in (-1, 1):
                boundary = box[end] + delta
                i = boundary if sign > 0 else boundary - 1
                if min(i, i - 2 * sign) < 0 or max(i, i - 2 * sign) >= len(a):
                    continue
                margin = a[[i - sign, i - 2 * sign]].astype(np.int16)
                # A continuous flat surrounding panel and a full-width
                # contrast transition must corroborate the geometric fit.
                if np.ptp(margin, axis=(0, 1)).max() > 2:
                    continue
                step = np.abs(a[i] - margin[0]).max(1)
                if np.mean(step >= 22) > 0.94:
                    candidate[end] = boundary
                    break
    proposed = tuple(candidate)
    return proposed if aspect_error(proposed) < aspect_error(box) else box


def _refine_edges(pixels, shape, kind, box):
    """Fit the grid's line centers after connected components find the cells.

    Text can bias the centroid of a small triangle by two pixels. Maximize
    contrast on the shared edges while varying the two ends of each axis.
    All centers use this one fit. A digit cannot choose its own location.
    """
    h, w = pixels.shape[:2]
    x, y, r, b = box
    l, t = max(x - 8, 0), max(y - 8, 0)
    rgb = pixels[t : b + 8, l : r + 8].astype(np.float32)
    ridge = np.max(abs(rgb - cv2.GaussianBlur(rgb, (0, 0), 1.65)), axis=2)
    ridge = np.minimum(ridge, 96.0)
    u, v = _internal_lines(*shape, kind)
    current = np.asarray(box, np.int32)
    for axis in (0, 1, 0, 1):
        options = []
        for a in (0, -1, 1, -2, 2, -3, 3):
            for d in (0, -1, 1, -2, 2, -3, 3):
                candidate = current.copy()
                candidate[axis] = box[axis] + a
                candidate[axis + 2] = box[axis + 2] + d
                if candidate[axis] >= 0 and candidate[axis + 2] <= (w, h)[axis]:
                    options.append(candidate)
        if not options:
            return box
        x, y, r, b = np.asarray(options, np.float32).T[:, :, None]
        sx = x - l - 0.5 + (r - x) * u
        sy = y - t - 0.5 + (b - y) * v
        values = cv2.remap(ridge, sx, sy, cv2.INTER_LINEAR)
        current = options[int(values.mean(1).argmax())]
    candidate = _outer_bounds(pixels, shape, kind, tuple(map(int, current)))
    if candidate == box:
        return box
    x, y, r, b = candidate
    try:
        fitted = PolygonLayout((0, 0, r - x, b - y), *shape, kind).validate()
        verify_edges(pixels[y:b, x:r], fitted)
    except Unreadable:
        return box
    return candidate


def locate_polygons(pixels, shape, kind):
    """Locate complete repeated polygon contours. Ambiguous candidates stay manual."""
    if not shape or None in shape or kind not in KINDS:
        return []
    spec = POLYGONS[kind]
    if spec.columns:
        # Fit edges on canonical axes. Return physical row/column order.
        # Keep the original pixels for OCR so text stays upright.
        canonical = next(
            k
            for k, v in POLYGONS.items()
            if not v.columns and (v.hexagon, v.phase) == (spec.hexagon, spec.phase)
        )
        matches = locate_polygons(
            np.ascontiguousarray(pixels.transpose(1, 0, 2)), shape[::-1], canonical
        )
        return [(tuple(shape), (t, l, b, r)) for _, (l, t, r, b) in matches]
    edges = cv2.Canny(np.ascontiguousarray(pixels), 24, 55, L2gradient=True)
    found = _locate(pixels, shape, kind, edges)
    if found:
        return found
    # On tightly joined tiles a corner can connect adjacent Canny traces.
    # Recover each flat interior as a connected region instead. The full
    # independent edge test still applies to the extrapolated lattice.
    kernel = np.ones((3, 3), np.uint8)
    spread = cv2.dilate(pixels, kernel) - cv2.erode(pixels, kernel)
    return _locate(pixels, shape, kind, np.uint8(spread.max(axis=2) <= 14) * 255)


def _locate(pixels, shape, kind, edges):
    rows, cols = shape
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sides = 6 if POLYGONS[kind].hexagon else 3
    boxes = []
    for contour in contours:
        length = cv2.arcLength(contour, True)
        if length < 36:
            continue
        polygon = cv2.approxPolyDP(contour, 0.045 * length, True)
        if len(polygon) != sides or not cv2.isContourConvex(polygon):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        target = sqrt(3) / 2 if sides == 6 else 2 / sqrt(3)
        if min(w, h) >= 10 and abs(w / h / target - 1) < 0.23:
            moments = cv2.moments(contour)
            if moments["m00"] > 0:
                cx = moments["m10"] / moments["m00"] + 0.5
                cy = moments["m01"] / moments["m00"] + 0.5
                boxes.append((x, y, w, h, cx, cy))
    hits = set()
    tested = set()
    for w, h in sorted({b[2:4] for b in boxes}):
        same = [b for b in boxes if abs(b[2] - w) <= 2 and abs(b[3] - h) <= 2]
        if len(same) < rows * cols * 0.44:
            continue
        fitted = _center_fit(same, shape, kind, w, h)
        if fitted:
            candidates = [fitted]
        else:
            extents = [(x, y, x + a, y + b) for x, y, a, b, _, _ in same]
            x, y = np.min(extents, axis=0)[:2]
            r, b = np.max(extents, axis=0)[2:]
            candidates = [
                tuple(map(int, (x - pad, y - pad, r + pad, b + pad))) for pad in (0, 1, 2)
            ]
        for box in candidates:
            if box in tested:
                continue
            tested.add(box)
            l, t, right, bottom = box
            if min(l, t) < 0 or right > pixels.shape[1] or bottom > pixels.shape[0]:
                continue
            try:
                layout = PolygonLayout((0, 0, right - l, bottom - t), rows, cols, kind).validate()
                evidence = verify_edges(pixels[t:bottom, l:right], layout)
            except Unreadable:
                continue
            hits.add((evidence + 0.05 * int(fitted is not None), box))
    if not hits:
        return []
    _, box = max(hits)
    if any(max(abs(a - b) for a, b in zip(box, other)) > 4 for _, other in hits):
        return []
    return [(tuple(shape), _refine_edges(pixels, shape, kind, box))]


@lru_cache(1)
def classifier():
    import torch

    from .tile_expert import FusedGlyphNet

    torch.set_num_threads(1)
    state = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    if state["classes"] != 17:
        raise ValueError("invalid polygon glyph checkpoint")
    net = FusedGlyphNet(17)
    net.load_state_dict(state["model"])
    return net.eval()


@lru_cache(1)
def contrast_reader():
    import torch

    from .tile_expert import ContrastNet

    state = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    if "contrast" not in state:
        return None
    model = ContrastNet(17)
    model.load_state_dict(state["contrast"])
    return model.eval()


def single_stem(ink):
    """A tall, continuous stroke, as opposed to the two stems of 11."""
    for threshold in (80, 120, 155):
        y, x = np.where(ink >= threshold)
        if len(y) < 14:
            continue
        glyph = ink[y.min() : y.max() + 1, x.min() : x.max() + 1] >= threshold
        h, w = glyph.shape
        if (
            h >= 12
            and w <= 0.78 * h
            and glyph.any(1).all()
            and glyph.sum(0).max() >= 0.70 * h
            and not double_one(ink)
        ):
            return True
    return False


def _classify(samples):
    import torch

    from .tile_expert import scores, tile_rgb

    if not samples:
        return []
    inputs = np.stack([np.dstack((ink, tile_rgb(tile))) for _, tile, ink in samples])
    with torch.inference_mode():
        x = torch.from_numpy(inputs).permute(0, 3, 1, 2)
        probabilities = torch.cat(
            [classifier()(batch).softmax(1) for batch in x.split(384)]
        ).numpy()
        results = [(int(p.argmax()), float(p.max()), None) for p in probabilities]
        uncertain = np.flatnonzero(probabilities.max(1) < 0.995)
        if not len(uncertain) or contrast_reader() is None:
            return results
        alternate = torch.cat(
            [contrast_reader()(batch).softmax(1) for batch in x[uncertain].split(384)]
        ).numpy()
        symbols = [samples[i][2] for i in uncertain]
        views = scores(symbols, [samples[i][1] for i in uncertain])
        if views is None:
            return results
        for i, p, mask, stroke, rgb in zip(uncertain, alternate, symbols, *views, strict=True):
            n, confidence, _ = results[i]
            digit = int(p.argmax())
            if not 1 <= digit <= 8 or max(probabilities[i, 9:13]) > 0.1:
                continue
            upright = (
                digit == 1
                and single_stem(mask)
                and stroke[1] >= 0.93
                and (
                    (p[1] >= 0.96 and probabilities[i, 1] >= 0.10 and rgb[1] >= 0.55)
                    or (p[1] >= 0.995 and probabilities[i, 1] >= 0.99 and rgb[1] >= 0.20)
                )
            )
            consensus = (
                p[digit] >= 0.999
                and probabilities[i, digit] >= 0.65
                and min(stroke[digit], rgb[digit]) >= 0.90
            )
            if upright or consensus:
                results[i] = (n, confidence, digit)
    return results


def double_one(ink):
    """Corroborate two separate full-height stems, with a gap between them."""
    witnesses = 0
    for threshold in (74, 106, 138, 170):
        pixels = ink >= threshold
        y, x = np.where(pixels)
        if len(y) == 0:
            continue
        glyph = pixels[y.min() : y.max() + 1, x.min() : x.max() + 1]
        h, w = glyph.shape
        strokes = glyph.sum(0)
        if h < 8 or w < 10 or not (strokes == 0).any():
            continue
        groups = np.flatnonzero(np.diff(np.r_[0, strokes > 0, 0]) != 0)
        if len(groups) != 4:
            continue
        a, b, c, d = groups
        if (
            b - a <= 0.70 * h
            and d - c <= 0.70 * h
            and min(b - a, d - c) >= 2
            and min(strokes[a:b].max(), strokes[c:d].max()) >= 0.90 * h
            and abs((b - a) - (d - c)) <= 3
        ):
            witnesses += 1
    return witnesses >= 3


def _similar(colour, palette):
    return any(np.max(np.abs(colour - other)) <= 9 for other in palette)


class PolygonReader:
    """Reader for outlined, flat-color polygon keys. Unverified surfaces block input."""

    def __init__(
        self,
        frame,
        shape,
        covered,
        total,
        tiles=None,
        rules="hexagonal",
        *,
        partial=False,
        wrapped=False,
    ):
        from .desktop_grid import _tile

        if not shape or None in shape:
            raise Unreadable("异形截图需要指定行数、列数与总雷数")
        self.rows, self.cols = shape
        self.total, self.partial = total, partial
        from .wrapping import board_offsets

        self.wrapped = wrapped
        self.offsets = board_offsets(rules, self.rows, self.cols, wrapped)
        self.cal = PolygonLayout((0, 0, frame.shape[1], frame.shape[0]), *shape, rules).validate()
        verify_edges(frame, self.cal)
        if not 0 < total < self.rows * self.cols:
            raise ValueError("异形盘总雷数无效")
        self.templates = {}
        self.proved_marks = {}
        self.covers = []
        self.opened = []
        if covered is not None:
            key = self.crop(frame, *covered)
            self.templates[COVERED] = [_tile(key)]
            self.covers.append(np.median(key, axis=(0, 1)))
        if tiles:
            for name, value in self.names().items():
                p = Path(tiles) / (name + ".png")
                if p.is_file():
                    with Image.open(p) as im:
                        patch = np.asarray(im.convert("RGB"))
                    self.templates.setdefault(value, []).append(_tile(patch))
                    if value == COVERED:
                        self.covers.append(np.median(patch, axis=(0, 1)))

    def names(self):
        return {
            **{str(i): i for i in range(len(self.offsets) + 1)},
            "covered": COVERED,
            "flag": FLAG,
            "question": QUESTION,
            "mine": "lost",
            "hit": "lost",
        }

    def crop(self, image, r, c):
        x, y, right, bottom = self.cal.tile_box((r, c))
        return image[y:bottom, x:right]

    def learn_flag(self, *args, **kwargs):
        # A polygon key may have a custom click cycle. Never turn a novel
        # symbol into a chordable flag on the evidence of the gesture alone.
        return False

    def save_samples(self, pixels, folder, samples):
        folder.mkdir(parents=True, exist_ok=True)
        for name, r, c in samples:
            if name not in self.names():
                raise ValueError("图块标签不适用于所选邻域")
            with (folder / (name + ".png")).open("xb") as f:
                Image.fromarray(self.crop(pixels, int(r) - 1, int(c) - 1)).save(f, format="PNG")

    def decode(self, pixels, layout, previous=None, *, final_targets=(), counter=None):
        from .desktop_grid import _tile
        from .tile_vision import mine_silhouette, observe

        verify_edges(pixels, self.cal)
        marked, blank, missing = [], [], {}
        cells = np.full((self.rows, self.cols), UNREADABLE, np.int8)
        opened = self.opened.copy()
        covers = self.covers.copy()
        colors = {}
        for pos in np.ndindex(cells.shape):
            tile = self.crop(pixels, *pos)
            if min(tile.shape[:2]) < 7:
                raise Unreadable("异形棋盘文字太小，请放大游戏")
            if self.templates:
                key = _tile(tile)
                matches = [
                    v
                    for v, b in self.templates.items()
                    if any(ref.shape == key.shape and np.max(np.abs(ref - key)) <= 3 for ref in b)
                ]
                if len(matches) > 1:
                    raise Unreadable("异形棋盘图块标注互相冲突")
                if matches:
                    v = matches[0]
                    if v == "lost":
                        return Frame(layout, "lost")
                    cells[pos] = v
                    if v >= 0:
                        opened.append(observe(tile)[0])
                    continue
            colour, ink = observe(tile)
            colors[pos] = colour
            if ink is None:
                blank.append(pos)
            elif ink.any():
                marked.append((pos, tile, ink))
        proposals = {}
        for (pos, tile, ink), (n, prob, candidate) in zip(marked, _classify(marked)):
            colour = colors[pos]
            confirmed = prob >= 0.995 or (n == 11 and prob >= 0.90 and double_one(ink))
            if confirmed and 1 <= n <= len(self.offsets) and not _similar(colour, covers):
                cells[pos] = n
                if not _similar(colour, opened):
                    opened.append(colour)
            elif prob >= 0.999 and n == 15 and mine_silhouette(ink):
                return Frame(layout, "lost")
            elif prob >= 0.999 and n in (13, 16) and not _similar(colour, opened):
                cells[pos] = FLAG if n == 13 else QUESTION
            else:
                missing[pos] = ink.tobytes()
                if candidate is not None and candidate <= len(self.offsets):
                    proposals[pos] = candidate

        # Infer a closed palette only from repeated unmarked keys. Printed
        # clues identify the open background; color alone is not a numeral.
        by_parity = {}
        for pos in blank:
            colour = colors[pos]
            if _similar(colour, opened):
                if _similar(colour, covers):
                    raise Unreadable("已开和未开格的底色冲突")
                cells[pos] = 0
                continue
            if _similar(colour, covers):
                cells[pos] = COVERED
                continue
            parity = sum(pos) % 2
            if parity in by_parity and not _similar(colour, [by_parity[parity][0]]):
                raise Unreadable("异形盘存在多个未知底色，请标记未开格")
            by_parity.setdefault(parity, (colour, []))[1].append(pos)
        for colour, places in by_parity.values():
            if (self.covers and not _similar(colour, covers)) or len(places) < 2:
                raise Unreadable("未确认异形棋盘的未开格样本")
            if not _similar(colour, covers):
                covers.append(colour)
            for pos in places:
                cells[pos] = COVERED
        if missing:
            from .symbol_constraints import feasible_reading

            evidence = {p: k for p, k in missing.items() if _similar(colors[p], opened)}
            for pos, digit in unique_digits(cells, evidence, self.total, self.offsets).items():
                cells[pos] = digit
            trial = cells.copy()
            for pos, value in proposals.items():
                if (
                    pos in evidence
                    and cells[pos] == UNREADABLE
                    and not _similar(colors[pos], covers)
                    and value not in self.templates
                ):
                    trial[pos] = value
            if not np.array_equal(cells, trial) and feasible_reading(
                trial, self.total, self.offsets, counter
            ):
                cells = trial
        if np.any(cells == UNREADABLE) and not self.partial:
            r, c = map(int, np.argwhere(cells == UNREADABLE)[0])
            raise Unreadable(f"无法确认异形盘第 {r + 1} 行第 {c + 1} 列的符号")
        marked_count = int((cells == FLAG).sum())
        if counter is not None and counter != self.total - marked_count:
            raise Unreadable("实体旗子与计数器不符")
        if np.count_nonzero(cells < 0) < self.total:
            raise Unreadable("异形盘未开格少于总雷数")
        if np.count_nonzero(cells < 0) == self.total and not np.any(cells == UNREADABLE):
            if any(cells[p] < 0 for p in final_targets):
                raise Unreadable("最后开格尚未显示")
            solved = Board(
                self.rows, self.cols, np.where(cells < 0, FLAG, cells).astype(np.int8), 0
            )
            try:
                raw_constraints(solved, strict=True, offsets=self.offsets)
            except Inconsistent as exc:
                raise Unreadable("异形盘终局与雷数不符") from exc
            return Frame(layout, "won")
        if final_targets:
            raise Unreadable("异形盘尚未结束")
        if not np.any(cells == UNREADABLE):
            self.opened, self.covers = opened, covers
        return Frame(
            layout, "playing", Board(self.rows, self.cols, cells, self.total - marked_count)
        )
