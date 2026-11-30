"""Read a user-selected rectangular lattice in physical screen coordinates."""

from pathlib import Path
from contextlib import contextmanager
from urllib.parse import urlsplit
import ctypes
from ctypes import wintypes
import re
import time

import numpy as np
from PIL import Image, ImageGrab

from .board import Board, COVERED, FLAG, UNREADABLE, Stuck, Unreadable
from .executor import WindowsMouse, _window_at
from .perception import Calibration, GridFitError, Rect, fit_grid
from .solver import Inconsistent, NEIGHBOURS, ORTHOGONAL, raw_constraints
from .web_chrome import BoardChanged, StopRequested, settled
from .web_vision import Frame, GridLayout


def _tile(pixels):
    import cv2

    return cv2.resize(pixels, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def _axis_lines(centres, tolerance):
    values = np.sort(centres)
    groups = np.split(values, np.flatnonzero(np.diff(values) > tolerance) + 1)
    return np.array([np.median(group) for group in groups])


def forced_flag_clusters(unknown,signatures,missing):
    """Physical counter feasibility for repeated identical ink on a known closed face."""
    groups={}
    for cell in unknown:
        signature=signatures.get(cell)
        key=("glyph",signature) if signature is not None else ("opaque",cell)
        groups.setdefault(key,[]).append(cell)
    blocks=list(groups.items())
    if not 0<=missing<=len(unknown):
        return set()
    # Bit k means that some assignment to the other clusters can account for k flags.
    def totals(exclude):
        possible=1
        for j,(_,places) in enumerate(blocks):
            if j!=exclude:
                possible |= possible<<len(places)
        return possible
    if not (totals(None)>>missing)&1:
        return set()
    certain=set()
    for j,(key,places) in enumerate(blocks):
        if key[0]=="glyph" and not ((totals(j)>>missing)&1):
            certain.update(places)
    return certain


def spectral_shape(pixels,shape):
    """Cross-check both lattice frequencies on a tight board ROI."""
    gray = pixels.astype(np.float32).mean(axis=2)
    h,w = gray.shape
    if min(h,w)<24:
        return None
    spectrum = np.abs(np.fft.rfft2(gray-gray.mean()))
    rgb=pixels.astype(np.float32)
    profiles=(np.abs(np.diff(rgb,axis=1)).mean(axis=(0,2)),np.abs(np.diff(rgb,axis=0)).mean(axis=(1,2)))
    def count(axis,size,expected):
        band = (spectrum[:3,:].sum(0)+spectrum[-2:,:].sum(0) if axis==0
                else spectrum[:h//2+1,:3].sum(1))
        ids = np.arange(3,min(61,size//6+1,len(band)-1))
        if expected is not None:
            ids=ids[ids==expected]
        # Repeated artwork may have a stronger spectral peak than the lattice.
        # Each predicted internal boundary must also carry a spatial edge.
        def has_rulings(n):
            profile=profiles[axis]
            boundaries=(round(j*size/n)-1 for j in range(1,n))
            return all(profile[max(0,x-2):x+3].max()>=profile.mean() for x in boundaries)
        peaks=[int(i) for i in ids if band[i]>max(band[i-1],band[i+1],6*np.median(band[2:])) and has_rulings(i)]
        if not peaks:
            return None
        strongest=max(band[i] for i in peaks)
        return min(i for i in peaks if band[i]>=.45*strongest)
    rows,cols=count(1,h,shape[0]),count(0,w,shape[1])
    if rows and cols and abs((w/cols)/(h/rows)-1)<.12:
        return rows,cols
    return None


def locate_lattices(pixels, shapes=None):
    """Fit maximal rectangular groups of tile interiors, including mixed open/closed boards."""
    import cv2

    height, width = pixels.shape[:2]
    matches = []
    if shapes is not None:
        shapes = set(shapes)
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY) // 8
        colors = np.argsort(np.bincount(gray.ravel(), minlength=32))[-8:]
        for colour in colors:
            matches.extend(_tile_lattices(_square_regions(gray == colour), height, width, shapes))
    if not matches:
        # Equal-luminance hues disappear in greyscale. Pool square interiors
        # from different colours so open and alternating faces can share a lattice.
        red, green, blue = (pixels[..., :3].astype(np.uint16) >> 4).transpose(2, 0, 1)
        bins = (red << 8) | (green << 4) | blue
        counts = np.bincount(bins.ravel(), minlength=4096)
        groups = [_square_regions(bins == colour) for colour in np.argsort(counts)[-16:]
                  if counts[colour] >= 25]
        if groups:
            matches = _tile_lattices(np.concatenate(groups), height, width, shapes)
    if not matches:
        matches = _ruled_lattices(pixels, shapes)
    unique = []
    for _, shape, box in sorted(matches, reverse=True):
        if not any(
            shape == other and max(abs(a - b) for a, b in zip(box, b2)) <= 3
            for other, b2 in unique
        ):
            unique.append((shape, box))
    return unique


def _ruled_lattices(pixels, shapes):
    """Find complete, regularly spaced rulings when textured faces have no solid fill."""
    import cv2

    edges = cv2.Canny(np.ascontiguousarray(pixels), 22, 65)
    length = max(16, min(54, min(edges.shape) // 9))
    horizontal = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    vertical = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    joined = cv2.dilate(horizontal | vertical, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    matches = []
    for x, y, w, h, _ in stats[1:]:
        if min(w, h) < 32:
            continue
        lines = []
        for mask, axis in ((vertical, 0), (horizontal, 1)):
            projection = np.mean(mask[y:y+h, x:x+w] != 0, axis=axis)
            strong = np.flatnonzero(projection >= .78)
            if not len(strong):
                break
            lines.append(_axis_lines(strong, 3))
        if len(lines) != 2:
            continue
        xs, ys = lines
        rows, cols = len(ys)-1, len(xs)-1
        if not (3 <= rows <= 60 and 3 <= cols <= 60):
            continue
        if (shapes is not None and (rows, cols) not in shapes) or (shapes is None and min(rows, cols) < 5):
            continue
        dx, dy = np.mean(np.diff(xs)), np.mean(np.diff(ys))
        if not (7 <= dx <= 150 and .91 < dx/dy < 1.1):
            continue
        if any(np.max(np.abs(np.diff(axis) - pitch)) > max(1.5, .08*pitch)
               for axis, pitch in ((xs, dx), (ys, dy))):
            continue
        box = tuple(round(n) for n in (x+xs[0], y+ys[0], x+xs[-1], y+ys[-1]))
        matches.append((rows*cols, (rows, cols), box))
    return matches


def _square_regions(mask):
    import cv2

    _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask), connectivity=4)
    x, y, w, h, area = stats[1:].T
    keep = ((w >= 5) & (h >= 5) & (w <= 150) & (h <= 150)
            & (w > 0.75 * h) & (w < 1.33 * h) & (area >= 0.42 * w * h))
    return stats[1:][keep]


def _tile_lattices(tiles, height, width, shapes):
    import cv2

    matches = []
    if len(tiles) < 6:
        return []
    sizes, counts = np.unique(tiles[:, 2], return_counts=True)
    for size in sizes[counts >= 4]:
        similar = tiles[(tiles[:, 2] >= 0.73 * size) & (tiles[:, 2] <= 1.39 * size)]
        centres = similar[:, :2] + similar[:, 2:4] / 2
        # Join neighbouring centres locally. A toolbar elsewhere in the same
        # window must not add an extra row or column to a valid board.
        cx, cy = (centres / 3).astype(int).T
        mask = np.zeros((height // 3 + 1, width // 3 + 1), np.uint8)
        mask[cy, cx] = 1
        k = int(np.ceil(size * 1.65 / 3))
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
        _, groups = cv2.connectedComponents(mask)
        ids = groups[cy, cx]
        for group in np.unique(ids):
            pts = centres[ids == group]
            if len(pts) < (30 if shapes is None else 0.65 * min(r * c for r, c in shapes)):
                continue
            tol = max(1.6, size * 0.11)
            xs, ys = (_axis_lines(axis, tol) for axis in pts.T)
            rows, cols = len(ys), len(xs)
            if shapes is None:
                if not (5 <= rows <= 60 and 5 <= cols <= 60):
                    continue
            elif (rows, cols) not in shapes:
                continue
            dx, dy = (axis[-1] - axis[0] for axis in (xs, ys))
            dx, dy = dx / (cols - 1), dy / (rows - 1)
            if not (size * 0.9 <= dx <= size * 1.85 and 0.91 < dx / dy < 1.1):
                continue
            occupied = np.unique(np.rint((pts - (xs[0], ys[0])) / (dx, dy)), axis=0)
            if len(occupied) < (0.90 if shapes is None else 0.65) * rows * cols:
                continue
            if any(
                np.max(np.abs(axis - np.linspace(axis[0], axis[-1], len(axis))))
                > tol
                for axis in (xs, ys)
            ):
                continue
            box = tuple(
                round(v)
                for v in (
                    xs[0] - dx / 2,
                    ys[0] - dy / 2,
                    xs[-1] + dx / 2,
                    ys[-1] + dy / 2,
                )
            )
            if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
                continue
            matches.append((len(occupied), (rows, cols), box))
    return matches


def find_lattice(pixels, rows, cols):
    if not (3 <= rows <= 60 and 3 <= cols <= 60):
        raise ValueError("自动找盘支持 3 至 60 行和列")
    matches = locate_lattices(pixels, [(rows, cols)])
    if not matches:
        raise Unreadable("窗口中没有找到完整棋盘，可以在预览中框选边缘。")
    if len(matches) > 1:
        raise Unreadable("窗口内找到多个棋盘，请在预览中指定。")
    return matches[0][1]


def _plain_bevel(patch):
    """A plain face with a raised top/left highlight and bottom/right shadow."""
    # At fractional zoom the first row may include the dark grid line just
    # outside the highlight. Compare parallel scan lines inside each strip.
    centre = patch[4:-4, 4:-4]
    level = centre.mean()
    highlight = min(patch[:3, 4:-4].mean(axis=(1, 2)).max(),
                    patch[4:-4, :3].mean(axis=(0, 2)).max())
    shadow = max(patch[-3:, 4:-4].mean(axis=(1, 2)).min(),
                 patch[4:-4, -3:].mean(axis=(0, 2)).min())
    if highlight - level < 5 or level - shadow < 12 or highlight - shadow <= 38:
        return False
    # Measure spatial variation per channel. A flat tinted surface can have
    # a large range across channels even when every pixel is identical.
    low, high = np.percentile(centre, (2, 95), axis=(0, 1))
    return (high - low).max() <= 23


def online_face(pixels, box, cols):
    """Find the single yellow reset face, centred just above the Online grid."""
    import cv2

    left, top, right, _ = box
    pitch = (right - left) / cols
    mid = (left + right) / 2
    x, y = max(0, round(mid - pitch)), max(0, round(top - 3 * pitch))
    crop = pixels[y:top, x : round(mid + pitch)]
    if not crop.size:
        return None
    red, green, blue = crop.astype(np.int16).transpose(2, 0, 1)
    yellow = (red > 170) & (green > 110) & (red - blue > 90) & (green - blue > 50)
    _, _, stats, _ = cv2.connectedComponentsWithStats(yellow.astype(np.uint8))
    faces = [
        (x + int(xx + w / 2), y + int(yy + h / 2))
        for xx, yy, w, h, area in stats[1:]
        if 0.54 * pitch <= w <= 1.38 * pitch
        and 0.78 < w / h < 1.25
        and area > 0.38 * w * h
        and abs(x + xx + w / 2 - mid) < 0.28 * pitch
    ]
    return faces[0] if len(faces) == 1 else None


def _new_online_round(old, new):
    pattern = r"^(.*?#)\d+( - Minesweeper Online - .+)$"
    before, after = re.fullmatch(pattern, old, re.I), re.fullmatch(pattern, new, re.I)
    return bool(before and after and before.groups() == after.groups())


def _score_message(text):
    return re.fullmatch(
        r"(?:\d+ is a new (?:daily|weekly|monthly|all-time) high score! Please enter your name"
        r"|Please enter your name to submit your score \(\d+\))", text
    ) is not None


def _classic_marker(crop):
    """Windows classic colours, gated by a matching grey bevel on the reference tile."""
    pixels = crop.astype(np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    scarlet = (red > 204) & (red - green > 140) & (red - blue > 140)
    black = pixels.max(axis=2) < 45
    if scarlet.mean() > 0.30 and black.mean() > 0.10:
        return "lost"
    red_ink = (red > 155) & (red - green > 95) & (red - blue > 85)
    if 0.02 < red_ink.mean() < 0.30 and 0.015 < black.mean() < 0.32:
        flag_y, flag_x = np.nonzero(red_ink)
        pole_y, pole_x = np.nonzero(black)
        if (
            flag_y.mean() + 0.13 * len(crop) < pole_y.mean()
            and np.ptp(flag_x) >= 2
            and pole_x.min() <= flag_x.mean() + 2
            and pole_x.max() >= flag_x.mean() - 2
        ):
            return FLAG
    return None


def _same_surface(colour, palette):
    return any(np.max(np.abs(colour - other)) <= 7 for other in palette)


def _outlined_grid(pixels, rows, cols):
    """Verify a tightly selected board by the outlines of individual keycaps."""
    import cv2

    height, width = pixels.shape[:2]
    px, py = width / cols, height / rows
    if min(rows, cols) < 3 or min(px, py) < 8 or not .92 < px/py < 1.08:
        return False
    edges = cv2.Canny(np.ascontiguousarray(pixels), 15, 40)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    present = np.zeros((rows, cols), bool)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (.52 * px <= w <= px and .52 * py <= h <= py and .7 < w/h < 1.4):
            continue
        cx, cy = (x + w/2) / px, (y + h/2) / py
        if abs(cx % 1 - .5) <= .16 and abs(cy % 1 - .5) <= .18:
            present[int(cy), int(cx)] = True
    return present.mean() >= .75 and present.any(axis=0).all() and present.any(axis=1).all()


class DesktopReader:
    def __init__(
        self,
        frame,
        shape,
        covered,
        total,
        tiles=None,
        rules="classic",
        classic_colors=False,
        calibration=None,
        partial=False,
        chroma=False,
    ):
        height, width = frame.shape[:2]
        self.cal = calibration if calibration is not None else self.fit(frame, shape)
        self.rows, self.cols = self.cal.rows, self.cal.cols
        cal = self.cal
        first_x, first_y = cal.cell_center(0, 0)
        last_x, last_y = cal.cell_center(self.rows - 1, self.cols - 1)
        if not (0 <= first_x <= last_x < width and 0 <= first_y <= last_y < height):
            raise Unreadable("拟合的格子中心超出所选棋盘。")
        # With a tight ROI, the two selected outer boundaries constrain the pitch
        # better than a least-squares fit to the centres of asymmetric bevels.
        if (
            max(
                abs(cal.x0),
                abs(cal.y0),
                abs(cal.x0 + cal.cols * cal.pitch_x - width),
                abs(cal.y0 + cal.rows * cal.pitch_y - height),
            )
            < 1.6
        ):
            self.cal = Calibration(
                cal.rows,
                cal.cols,
                0,
                0,
                width / cal.cols,
                height / cal.rows,
                cal.quality,
            )
        if not 0 < total < self.rows * self.cols:
            raise ValueError("总雷数必须在 1 与棋盘格数之间")
        self.total = total
        self.partial, self.chroma = partial, chroma
        self.session_flags = {0:[],1:[]}
        self.offsets = ORTHOGONAL if rules == "orthogonal" else NEIGHBOURS
        self.open_faces = []
        self.templates = {}
        self.surfaces = None
        if tiles:
            folder = Path(tiles)
            if not folder.is_dir():
                raise ValueError("没有找到所选皮肤图块目录")
            for name, value in [
                ("covered", COVERED),
                ("flag", FLAG),
                ("hit", "lost"),
                ("mine", "lost"),
                *((str(n), n) for n in range(9)),
            ]:
                path = folder / (name + ".png")
                if path.is_file():
                    with Image.open(path) as im:
                        self.templates[value] = self.templates.get(value, []) + [
                            _tile(np.array(im.convert("RGB")))
                        ]
        if covered is None and COVERED not in self.templates:
            for cell in np.ndindex((self.rows, self.cols)):
                if _plain_bevel(_tile(self.crop(frame, *cell))):
                    covered = cell
                    break
        if covered is None and COVERED not in self.templates:
            samples = self.covered_samples(frame)
            if not samples:
                self.surfaces = self._tile_surfaces(frame)
                if self.surfaces is not None:
                    samples = self.surfaces.samples
            for cell in samples:
                self.templates.setdefault(COVERED, []).append(_tile(self.crop(frame, *cell)))
        if covered is not None:
            r, c = covered
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise ValueError("请指定棋盘内的一个实际未开格")
            sample = self.crop(frame, r, c)
            self.templates.setdefault(COVERED, []).append(_tile(sample))
            if not _plain_bevel(_tile(sample)) and self.observation(frame, r, c)[1] is not None:
                surfaces = self._tile_surfaces(frame)
                if surfaces is not None and surfaces.observe(self.surface_crop(frame,r,c), (r + c) % 2)[0] is True:
                    self.surfaces = surfaces
        if COVERED not in self.templates:
            raise Unreadable("请在预览里点一个未开格作为皮肤样本。")
        ref = self.templates[COVERED][0]
        self.flat = self.surfaces is not None or not _plain_bevel(ref)
        self.classic = (classic_colors and not self.flat and np.ptp(ref, axis=2).mean() < 4
                        and 130 < np.median(ref) < 252)
        self.cover_faces = [np.median(tile[5:-5, 5:-5], axis=(0, 1))
                            for tile in self.templates[COVERED]]

    def _tile_surfaces(self, frame):
        from .tile_surfaces import TileSurfaces
        fractional=max(abs(k-round(k)) for k in (self.cal.pitch_x,self.cal.pitch_y,self.cal.x0,self.cal.y0))>.035
        return TileSurfaces.discover(lambda r, c: self.surface_crop(frame,r,c), (self.rows, self.cols),
                                     fractional=fractional)

    def observation(self, pixels, r, c):
        from .tile_surfaces import interior
        from .tile_vision import observe, SIZE

        patch = self.crop(pixels, r, c)
        if self.surfaces is not None:
            on_cover, symbol = self.surfaces.observe(self.surface_crop(pixels,r,c), (r + c) % 2)
            if on_cover is None:
                symbol = np.zeros((SIZE, SIZE), np.uint8)
            return np.median(patch, axis=(0, 1)), symbol
        return observe(interior(patch))

    def covered_samples(self, pixels):
        """A numbered face identifies the open background, irrespective of its hue."""
        from .tile_vision import classify

        blanks = []
        symbols = []
        for cell in np.ndindex(self.rows, self.cols):
            background, symbol = self.observation(pixels, *cell)
            if symbol is None:
                blanks.append((cell, background))
            else:
                symbols.append((cell, background, symbol))
        for (_, colour, _), label in zip(symbols, classify([entry[2] for entry in symbols])):
            if 1 <= label <= 8 and not _same_surface(colour, self.open_faces):
                self.open_faces.append(colour)
        if symbols and not self.open_faces:
            return []
        # Solid and checkerboard skins have at most one covered surface on each
        # square parity. Refuse competing candidates even when one is much more common.
        samples = {}
        for cell, colour in blanks:
            if _same_surface(colour, self.open_faces):
                continue
            parity = sum(cell) % 2
            if parity in samples and not _same_surface(colour, [samples[parity][1]]):
                return []
            samples.setdefault(parity, (cell, colour))
        return [cell for cell, _ in samples.values()]

    def surface_crop(self, image, r, c):
        cal = self.cal
        x, y = cal.x0 + c * cal.pitch_x, cal.y0 + r * cal.pitch_y
        if max(abs(k-round(k)) for k in (cal.pitch_x,cal.pitch_y,cal.x0,cal.y0)) > .035:
            import cv2
            h,w=round(cal.pitch_y),round(cal.pitch_x)
            xs=x+(np.arange(w,dtype=np.float32)+.5)*(cal.pitch_x/w)-.5
            ys=y+(np.arange(h,dtype=np.float32)+.5)*(cal.pitch_y/h)-.5
            mx,my=np.meshgrid(xs,ys)
            return cv2.remap(image,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        return self.crop(image,r,c)

    def crop(self, image,r,c):
        cal=self.cal
        x,y=cal.x0+c*cal.pitch_x,cal.y0+r*cal.pitch_y
        return image[
            max(0, round(y)) : round(y + cal.pitch_y),
            max(0, round(x)) : round(x + cal.pitch_x),
        ]

    @staticmethod
    def fit(pixels, shape):
        height, width = pixels.shape[:2]
        try:
            return fit_grid(pixels, Rect(0, 0, width, height), *shape)
        except GridFitError:
            inferred = spectral_shape(pixels,shape)
            if inferred is not None:
                rows,cols=inferred
                return Calibration(rows,cols,0,0,width/cols,height/rows)
            if None in shape:
                raise
            rows, cols = shape
            padded = np.pad(pixels, ((3, 3), (3, 3), (0, 0)), mode="edge")
            try:
                box = find_lattice(padded, rows, cols)
            except Unreadable:
                if _outlined_grid(pixels, rows, cols):
                    return Calibration(rows, cols, 0, 0, width / cols, height / rows)
                raise
            if max(abs(a - b) for a, b in zip(box, (3, 3, width + 3, height + 3))) > 2:
                raise Unreadable("OpenCV 检测的格线与框选边界不相符")
            return Calibration(rows, cols, 0, 0, width / cols, height / rows)

    def save_samples(self, pixels, folder, samples):
        allowed = {str(n) for n in range(9)} | {"covered", "flag", "hit", "mine"}
        destinations = []
        for label, row, col in samples:
            r, c = int(row) - 1, int(col) - 1
            if label not in allowed or not (0 <= r < self.rows and 0 <= c < self.cols):
                raise ValueError("图块标签或行列无效")
            path = folder / (label + ".png")
            if path.exists() or any(p == path for p, _ in destinations):
                raise ValueError(f"已有同名图块：{path.name}")
            destinations.append((path, self.crop(pixels, r, c)))
        folder.mkdir(parents=True, exist_ok=True)
        for path, pixels in destinations:
            with path.open("xb") as out:
                Image.fromarray(pixels).save(out, format="PNG")

    def learn_flag(self,cell,before,after,stable,counters):
        old,new,again=counters
        if old is None or new is None or again!=new or new!=old-1:
            return False
        if not np.array_equal(after,stable) or before.shape!=after.shape:
            return False
        r,c=cell
        a,b=self.crop(before,r,c),self.crop(after,r,c)
        if a.shape!=b.shape or np.mean(np.abs(a.astype(float)-b))<2:
            return False
        x,y=round(self.cal.x0+c*self.cal.pitch_x),round(self.cal.y0+r*self.cal.pitch_y)
        right,bottom=round(self.cal.x0+(c+1)*self.cal.pitch_x),round(self.cal.y0+(r+1)*self.cal.pitch_y)
        different=np.any(before!=after,axis=2)
        different[max(0,y):bottom,max(0,x):right]=False
        if different.any():
            return False
        self.session_flags[(r+c)%2].append(_tile(b))
        return True

    def decode(self, pixels, layout, previous=None, *, final_targets=(), counter=None):
        # Each live port holds one verified frame from this calibration. Compare
        # the entire tile, including bevel and ink, before reusing any reading.
        if previous is not None and np.any(previous[1]==UNREADABLE):
            previous=None
        cells = (np.empty((self.rows, self.cols), dtype=np.int8)
                 if previous is None else previous[1].copy())
        old_pixels = None if previous is None else previous[0]
        same = old_pixels is not None and np.array_equal(pixels, old_pixels)
        from .tile_vision import FLAG_CLASS, MINE_CLASS, classify

        unknown = []
        marked = []
        closed_marks = {}
        blanks = []
        open_faces = self.open_faces.copy()
        for r, c in (() if same else np.ndindex(cells.shape)):
            crop = self.crop(pixels, r, c)
            if old_pixels is not None and np.array_equal(crop, self.crop(old_pixels, r, c)):
                continue
            patch = _tile(crop)
            if any(np.abs(patch-ref).max()<=2 for ref in self.session_flags[(r+c)%2]):
                cells[r,c]=FLAG
                continue
            scores = sorted(
                (
                    (
                        min(float(np.mean((patch - t) ** 2)) ** 0.5 for t in examples),
                        label,
                    )
                    for label, examples in self.templates.items()
                ),
                key=lambda pair: pair[0],
            )
            distance, label = scores[0]
            if distance <= 11 and (len(scores) == 1 or scores[1][0] - distance >= 3):
                if label == "lost":
                    return Frame(layout, "lost")
                if label != COVERED or not self.flat or np.array_equal(patch, self.templates[COVERED][0]):
                    cells[r, c] = label
                    if self.flat and label >= 0:
                        colour, _ = self.observation(pixels, r, c)
                        if not _same_surface(colour, open_faces):
                            open_faces.append(colour)
                    continue
            if not self.flat and _plain_bevel(patch):
                cells[r, c] = COVERED
                continue
            x, y, w, h = self.cal.cell_box(r, c)
            interior = pixels[max(0, y) : y + h, max(0, x) : x + w]
            marker = _classic_marker(interior) if self.classic else None
            if marker == "lost":
                return Frame(layout, "lost")
            if marker == FLAG and FLAG not in self.templates:
                cells[r, c] = FLAG
                continue
            if self.surfaces is not None:
                on_cover, symbol = self.surfaces.observe(self.surface_crop(pixels,r,c), (r + c) % 2)
                if on_cover is None:
                    unknown.append((r + 1, c + 1))
                elif symbol is None:
                    cells[r, c] = COVERED if on_cover else 0
                else:
                    marked.append((r, c, None, symbol, on_cover))
                continue
            colour, symbol = self.observation(pixels, r, c)
            if symbol is None:
                blanks.append((r, c, colour))
            else:
                marked.append((r, c, colour, symbol, self.flat and _same_surface(colour, self.cover_faces)))

        labels=classify([entry[3] for entry in marked])
        if self.chroma:
            from .tile_vision import OTHER, chroma_symbol, corroborate_chroma
            from .tile_surfaces import interior
            undecided=[i for i,label in enumerate(labels) if label==OTHER]
            features=[]
            for i in undecided:
                r,c,_,_,on_cover=marked[i]
                ref=None
                if self.surfaces is not None:
                    parity=(r+c)%2
                    idx=self.surfaces.cover_indices[parity]
                    ref=self.surfaces.refs[parity][idx if on_cover else 1-idx]
                crop_rgb = self.surface_crop(pixels,r,c) if ref is not None else self.crop(pixels,r,c)
                features.append(chroma_symbol(interior(crop_rgb),ref))
            for i,label in zip(undecided,corroborate_chroma([marked[i][3] for i in undecided],features)):
                labels[i]=label
        for (r, c, colour, symbol, on_cover), label in zip(marked, labels):
            if label == MINE_CLASS:
                return Frame(layout, "lost")
            if label == FLAG_CLASS and (on_cover or not self.flat) and FLAG not in self.templates:
                cells[r, c] = FLAG
            elif 1 <= label <= 8 and not on_cover and label not in self.templates:
                cells[r, c] = label
                if colour is not None and not _same_surface(colour, open_faces):
                    open_faces.append(colour)
            else:
                unknown.append((r + 1, c + 1))
                if on_cover and symbol.any():
                    closed_marks[r+1,c+1]=((r+c)%2,symbol.tobytes(),self.crop(pixels,r,c).tobytes())
        for r, c, colour in blanks:
            if self.flat and _same_surface(colour, self.cover_faces):
                cells[r, c] = COVERED
            elif not self.flat or _same_surface(colour, open_faces):
                cells[r, c] = 0
            else:
                unknown.append((r + 1, c + 1))
        if unknown:
            if counter is not None and closed_marks:
                # Nonflags (including a marked covered cell or a digit) stay possible
                # until the independent physical flag count excludes every alternative.
                for r,c in unknown:
                    cells[r-1,c-1]=UNREADABLE
                missing = self.total-counter-int((cells==FLAG).sum())
                proved=forced_flag_clusters(unknown,closed_marks,missing)
                if proved:
                    trial=np.where((cells==FLAG)|(cells==UNREADABLE),COVERED,cells).astype(np.int8)
                    from .solver import Solver, BudgetExceeded
                    try:
                        Solver(max_nodes=12000,offsets=self.offsets).measure(
                            Board(self.rows,self.cols,trial,self.total),exact_only=True)
                    except (Inconsistent,BudgetExceeded):
                        pass
                    else:
                        for r,c in proved:
                            cells[r-1,c-1]=FLAG
                        unknown=[p for p in unknown if p not in proved]
        if unknown:
            if self.surfaces is not None and self.surfaces.all_closed:
                learned = self._tile_surfaces(pixels)
                if learned is not None and not learned.all_closed and all(
                    learned.refs[k][idx].shape == self.surfaces.refs[k][0].shape and
                    np.max(np.abs(learned.refs[k][idx] - self.surfaces.refs[k][0])) <= 2
                    for k, idx in enumerate(learned.cover_indices)
                ):
                    self.surfaces = learned
                    return self.decode(pixels, layout, final_targets=final_targets,counter=counter)
            if self.partial and not final_targets and len(unknown)<=max(4,cells.size//5):
                for r,c in unknown:
                    cells[r-1,c-1]=UNREADABLE
                return Frame(layout,"playing",Board(self.rows,self.cols,cells,self.total-int((cells==FLAG).sum())))
            raise Unreadable(
                f"无法确认 {len(unknown)} 格，首个为 {unknown[0]}；可为当前皮肤提供图块"
            )
        closed = int(np.count_nonzero(cells < 0))
        if np.any(cells==UNREADABLE):
            return Frame(layout,"playing",Board(self.rows,self.cols,cells,self.total-int((cells==FLAG).sum())))
        if closed < self.total:
            raise Unreadable("未开格少于总雷数，请核对皮肤和总雷数")
        if final_targets and closed != self.total:
            raise Unreadable("仍有未确认的安全格")
        if closed == self.total:
            if any(cells[cell] < 0 for cell in final_targets):
                raise Unreadable("末次操作的安全格仍未全部展开")
            solved = Board(
                self.rows,
                self.cols,
                np.where(cells < 0, FLAG, cells).astype(np.int8),
                0,
            )
            try:
                raw_constraints(solved, strict=True, offsets=self.offsets)
            except Inconsistent as exc:
                raise Unreadable("终局线索与剩余雷的位置不相符") from exc
            return Frame(layout, "won")
        self.open_faces = open_faces
        return Frame(
            layout,
            "playing",
            Board(self.rows, self.cols, cells, self.total - int((cells == FLAG).sum())),
        )


class DesktopGame:
    name = "desktop"
    left_hold = .012

    @contextmanager
    def longer_left_press(self):
        previous = self.left_hold
        self.left_hold = .045
        try:
            yield
        except BaseException:
            self.left_hold = previous
            raise

    def target_changed(self, cell):
        """Compare captures already made for this input, including unclassified pixels."""
        if self.last_pixels is None or self._before_input.shape != self.last_pixels.shape:
            return None
        return not np.array_equal(self.reader.crop(self._before_input, *cell),
                                  self.reader.crop(self.last_pixels, *cell))

    @classmethod
    def calibrated(cls, hwnd, window_rect, title, box, reader, restart_point=None):
        self = cls.__new__(cls)
        self.mouse = WindowsMouse()
        self.hwnd, self.window_rect, self.title = hwnd, window_rect, title
        self.controls = None
        self.restart_point = restart_point
        self.region = box
        x, y, _, _ = box
        c = reader.cal
        self.reader = reader
        self.layout = GridLayout(
            (
                x + c.x0,
                y + c.y0,
                x + c.x0 + c.cols * c.pitch_x,
                y + c.y0 + c.rows * c.pitch_y,
            ),
            c.rows,
            c.cols,
        )
        self.mouse.user32.GetAsyncKeyState(0x1B)
        self.mouse.user32.GetAsyncKeyState(ord("R"))
        return self

    def __init__(self, args):
        self.mouse = WindowsMouse()
        self.controls = None
        self.restart_point = args.restart_point
        sample = covered = None
        self.mouse.user32.GetAsyncKeyState(0x1B)
        if args.window:
            self.hwnd = self.find_window(args.window)
            self.window_rect, self.title = self.window_identity()
            if self.mouse.foreground_window() != self.hwnd:
                self.mouse.user32.SetForegroundWindow(self.hwnd)
            deadline = time.monotonic() + max(0, args.wait)
            while self.mouse.foreground_window() != self.hwnd:
                if time.monotonic() >= deadline:
                    raise Stuck("请将目标游戏窗口切到前台。")
                if self.mouse.user32.GetAsyncKeyState(0x1B) & 0x8001:
                    raise StopRequested("已取消。")
                time.sleep(0.08)
            view = ImageGrab.grab(
                bbox=self.window_rect, all_screens=True, include_layered_windows=True
            )
            left, top, right, bottom = find_lattice(
                np.asarray(view.convert("RGB")), *args.shape
            )
            x, y = self.window_rect[0] + left, self.window_rect[1] + top
            w, h = right - left, bottom - top
            covered = tuple(v - 1 for v in args.covered) if args.covered else None
            if covered is None and not (
                args.tiles and (args.tiles / "covered.png").is_file()
            ):
                sample = self.pick("已找到棋盘，把鼠标放在任意未开格中心，按 F8")
        elif args.region:
            x, y, w, h = args.region
            covered = tuple(v - 1 for v in args.covered) if args.covered else None
        else:
            x, y = self.pick("把鼠标放在棋盘左上边缘，按 F8")
            right, bottom = self.pick("把鼠标放在棋盘右下边缘，按 F8")
            w, h = right - x, bottom - y
            sample = self.pick("把鼠标放在任意未开格中心，按 F8")
        if w < 12 or h < 12:
            raise ValueError("框选的棋盘太小或边缘顺序有误")
        self.region = (x, y, x + w, y + h)
        at_grid = _window_at(self.mouse.user32, x + w // 2, y + h // 2)
        if args.window and at_grid != self.hwnd:
            raise Stuck("检测到的棋盘被其他窗口遮挡。")
        self.hwnd = at_grid
        self.window_rect, self.title = self.window_identity()
        self.mouse.user32.GetAsyncKeyState(ord("R"))
        self.guard()
        frame = self.capture()
        if sample is not None:
            cal = DesktopReader.fit(frame, args.shape or (None, None))
            covered = (
                int(np.floor((sample[1] - y - cal.y0) / cal.pitch_y)),
                int(np.floor((sample[0] - x - cal.x0) / cal.pitch_x)),
            )
        folder = args.tiles
        if args.sample_tile and not folder.exists():
            folder = None
        self.reader = DesktopReader(
            frame,
            args.shape or (None, None),
            covered,
            args.mines,
            folder,
            args.rules,
            args.classic_colors,
            partial=getattr(args,"partial",False),
            chroma=getattr(args,"chroma",False),
        )
        self.counter_region=getattr(args,"counter_region",None)
        if args.sample_tile:
            self.reader.save_samples(frame, args.tiles, args.sample_tile)
        cal = self.reader.cal
        self.layout = GridLayout(
            (
                x + cal.x0,
                y + cal.y0,
                x + cal.x0 + cal.cols * cal.pitch_x,
                y + cal.y0 + cal.rows * cal.pitch_y,
            ),
            cal.rows,
            cal.cols,
        )

    def find_window(self, name):
        handles = []
        user = self.mouse.user32

        @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
        def visit(hwnd, _):
            if user.IsWindowVisible(hwnd) and not user.IsIconic(hwnd):
                title = ctypes.create_unicode_buffer(1024)
                user.GetWindowTextW(hwnd, title, len(title))
                if title.value.casefold() == name.casefold():
                    handles.append(hwnd)
            return True

        user.EnumWindows(visit, 0)
        if len(handles) != 1:
            raise Stuck("需要唯一且未最小化的匹配窗口，请核对完整标题或用 F8 框选。")
        return handles[0]

    def pick(self, prompt):
        print(prompt + "。Esc 取消。", flush=True)
        key = self.mouse.user32.GetAsyncKeyState
        while key(0x77) & 0x8000:
            time.sleep(0.03)
        while True:
            if key(0x1B) & 0x8001:
                raise StopRequested("已取消框选。")
            if key(0x77) & 0x8000:
                return self.mouse.cursor()
            time.sleep(0.03)

    def window_identity(self):
        user = self.mouse.user32
        rect = wintypes.RECT()
        title = ctypes.create_unicode_buffer(1024)
        user.GetWindowTextW(self.hwnd, title, len(title))
        if not user.GetWindowRect(self.hwnd, ctypes.byref(rect)):
            raise Stuck("选定的窗口已关闭。")
        return (rect.left, rect.top, rect.right, rect.bottom), title.value

    def guard(self):
        user = self.mouse.user32
        if user.GetAsyncKeyState(0x1B) & 0x8001 or (
            self.controls and self.controls.stop.is_set()
        ):
            raise StopRequested("已停止。")
        rect, title = self.window_identity()
        if self.mouse.foreground_window() != self.hwnd or rect != self.window_rect:
            raise Stuck("目标窗口、标题或位置已经改变，请重新框选。")
        page = getattr(self, "page", None)
        if page is not None:
            if page.is_closed() or page.evaluate("document.hidden"):
                raise Stuck("已离开绑定的扫雷标签，请重新识别。")
            if page.url != self.page_url:
                if not getattr(self, "restarting", False) or urlsplit(page.url)[:2] != urlsplit(self.page_url)[:2]:
                    raise Stuck("扫雷标签已导航，请重新识别。")
        elif title != self.title:
            if not getattr(self, "restarting", False) or not _new_online_round(
                self.title, title
            ):
                raise Stuck("游戏窗口标题已改变，请重新识别游戏。")
            self.title = title
        if any(user.GetAsyncKeyState(v) & 0x8000 for v in (1, 2, 4)):
            raise StopRequested("检测到鼠标按键，已交还控制。")
        if self.controls and (
            self.controls.again.is_set() or user.GetAsyncKeyState(ord("R")) & 1
        ):
            from .web_chrome import RestartRound

            self.controls.again.clear()
            raise RestartRound

    def capture(self):
        self.guard()
        x, y, r, b = self.region
        points = [
            (x + 1, y + 1),
            (x + 1, b - 2),
            (r - 2, y + 1),
            (r - 2, b - 2),
            ((x + r) // 2, (y + b) // 2),
        ]
        if hasattr(self, "layout"):
            points.extend(
                self.layout.center(cell)
                for cell in np.ndindex((self.layout.rows, self.layout.cols))
            )
        for px, py in points:
            if _window_at(self.mouse.user32, px, py) != self.hwnd:
                raise Stuck("棋盘被其他窗口遮挡。")
        # Pillow on Windows grabs all monitors before cropping. GDI can copy
        # just this rectangle, including layered windows, in physical pixels.
        try:
            from mss import MSS
            from mss.exception import ScreenShotError
        except ImportError:
            pass
        else:
            import cv2
            try:
                with MSS() as screen:
                    return cv2.cvtColor(np.asarray(screen.grab(self.region)), cv2.COLOR_BGRA2RGB)
            except (OSError, ScreenShotError):
                pass
        return np.asarray(
            ImageGrab.grab(
                bbox=self.region, all_screens=True, include_layered_windows=True
            ).convert("RGB")
        )

    def independent_counter(self):
        selector=getattr(self,"counter_selector",None)
        if getattr(self,"page",None) is not None:
            selector=selector or "#mines-left"
            elem=self.page.locator(selector)
            if elem.count()==1 and elem.is_visible():
                text=elem.inner_text().strip()
                if re.fullmatch(r"-?\d{1,4}",text):
                    return int(text)
        box=getattr(self,"counter_region",None)
        if box:
            from .web_vision import Sprites
            if not hasattr(self,"counter_digits"):
                self.counter_digits=Sprites.load().digits
            image=ImageGrab.grab(bbox=tuple(box),all_screens=True).convert("RGB")
            w,h=image.size
            count=round(w/h*23/13)
            if 1<=count<=4:
                try:
                    return int("".join(str(self.counter_digits.read(image.crop(
                        (round(i*w/count),0,round((i+1)*w/count),h)))) for i in range(count)))
                except Unreadable:
                    return None
        return None

    def read(self):
        self.last_pixels = None
        self.last_pixels = self.capture()
        previous = getattr(self, "_verified", None)
        counter=self.independent_counter()
        candidate=getattr(self,"_flag_change",None)
        if candidate is not None:
            pos,old,prior,second=candidate
            if second is not None and self.reader.learn_flag(pos,old,second[0],self.last_pixels,(prior,second[1],counter)):
                self._flag_change=None
                previous=None
            else:
                self._flag_change=(pos,old,prior,(self.last_pixels.copy(),counter))
        try:
            frame = (self.reader.decode(self.last_pixels,self.layout,previous,counter=counter) if counter is not None
                     else self.reader.decode(self.last_pixels,self.layout,previous))
        except Unreadable:
            frame = self.final_reveal(self.last_pixels)
            if frame is None:
                raise
        if frame.board is not None and "minesweeper online" in self.title.casefold():
            cells = frame.board.cells
            padded = np.pad(cells == COVERED, 1)
            for dr, dc in NEIGHBOURS:
                if np.any(
                    (cells == 0)
                    & padded[
                        1 + dr : 1 + dr + frame.board.rows,
                        1 + dc : 1 + dc + frame.board.cols,
                    ]
                ):
                    raise Unreadable("空白格旁仍有未展开的格子，正在等待网页完成落子")
        self._verified = ((self.last_pixels.copy(), frame.board.cells.copy())
                          if frame.board is not None else None)
        return frame

    def final_reveal(self, pixels):
        """Use already confirmed clues only to verify a win under a result banner."""
        snapshot = getattr(self, "_last_reveal", None)
        if snapshot is None:
            return None
        original, cells, targets = snapshot
        known = list(zip(*np.where(cells >= 0)))
        if not known or pixels.shape != original.shape:
            return None
        unchanged = sum(np.array_equal(self.reader.crop(pixels, *cell), self.reader.crop(original, *cell))
                        for cell in known)
        if unchanged < .75 * len(known):
            return None
        # Every previously covered cell must still be read from the *new* image.
        # Any missed target, mine icon or inconsistent final clue rules out a win.
        merged = original.copy()
        for cell in zip(*np.where(cells == COVERED)):
            self.reader.crop(merged, *cell)[:] = self.reader.crop(pixels, *cell)
        try:
            result = self.reader.decode(merged, self.layout, (original, cells), final_targets=targets)
        except Unreadable:
            return None
        return result if result.status == "won" else None

    def score_prompt(self):
        """Recognize Chrome's native score prompt on the bound .com window."""
        if not self.title.startswith("Minesweeper Online - Play Free Online Minesweeper"):
            return None
        from comtypes import COMError
        from comtypes.client import CreateObject, GetModule

        try:
            u = GetModule("UIAutomationCore.dll")
            ui = CreateObject(u.CUIAutomation, interface=u.IUIAutomation)
            edit = ui.GetFocusedElement()
            if not edit or edit.CurrentControlType != u.UIA_EditControlTypeId or not _score_message(edit.CurrentName):
                return None
            root = ui.ElementFromHandle(self.hwnd)
            node = edit
            modal = origin = None
            for _ in range(12):
                if not node:
                    break
                if ui.CompareElements(node, root):
                    if modal and origin:
                        return ui, u, origin
                    break
                if node.CurrentClassName == "JavaScriptTabModalDialogViewViews":
                    modal = node
                if modal and node.CurrentControlType == u.UIA_WindowControlTypeId and re.match(
                    r"^(?:https://)?(?:www\.)?minesweeperonline\.com(?:\s|$)", node.CurrentName, re.I
                ):
                    origin = node
                node = ui.ControlViewWalker.GetParentElement(node)
        except (COMError, OSError):
            pass
        return None

    def covered_terminal(self):
        if self.score_prompt() is not None:
            self.guard()
            return Frame(self.layout, "won")
        return None

    def press(self, point, button):
        self.guard()
        if _window_at(self.mouse.user32, *point) != self.hwnd:
            raise Stuck("点击位置不属于绑定的游戏窗口。")
        self.mouse.move(*point)
        self.guard()
        if (
            self.mouse.cursor() != point
            or _window_at(self.mouse.user32, *point) != self.hwnd
        ):
            raise Stuck("点击位置发生变化。")
        with self.mouse.grabbed():
            if button == "chord":
                self.mouse.pressed_together(("left", "right"))
                time.sleep(0.012)
                self.mouse.released_together(("right", "left"))
            else:
                self.mouse.press(button)
                time.sleep(self.left_hold if button == "left" else .012)
                self.mouse.release(button)
        # Leave the pointer here. Readback observes mouseup and the new board.

    def click(self, before, cell, button):
        if not self.read().matches(before):
            raise BoardChanged("落子前棋盘发生变化。")
        self._before_input = self.last_pixels
        self._last_reveal = None
        board = before.board
        self._flag_change=None
        if button=="right" and board.cells[cell]==COVERED:
            counter=self.independent_counter()
            if counter is not None:
                self._flag_change=(cell,self.last_pixels.copy(),counter,None)
        targets = []
        if button == "left" and board.cells[cell] == COVERED:
            targets = [cell]
        elif button == "chord" and board.cells[cell] > 0:
            r, c = cell
            neighbours = [(r+dr, c+dc) for dr, dc in self.reader.offsets
                          if 0 <= r+dr < board.rows and 0 <= c+dc < board.cols]
            if sum(board.cells[p] == FLAG for p in neighbours) == board.cells[cell]:
                targets = [p for p in neighbours if board.cells[p] == COVERED]
        self.press(self.layout.center(cell), button)
        if targets and len(targets) == int(board.covered().sum()) - board.mines_left:
            self._last_reveal = (*self._verified, targets)

    def restart(self):
        if self.restart_point is None:
            raise Stuck(
                "此窗口未设置重开按钮。可用 --restart-point X Y 指定其屏幕坐标。"
            )
        prompt = self.score_prompt()
        if prompt:
            ui, u, dialog = prompt
            buttons = dialog.FindAll(4, ui.CreatePropertyCondition(u.UIA_ControlTypePropertyId, u.UIA_ButtonControlTypeId))
            cancel = next((b for i in range(buttons.Length) if (b := buttons.GetElement(i)).CurrentName in ("取消", "Cancel")), None)
            if not cancel:
                raise Stuck("网页正在登记成绩。请取消成绩弹窗后重开。")
            self.guard()
            cancel.GetCurrentPattern(u.UIA_InvokePatternId).QueryInterface(u.IUIAutomationInvokePattern).Invoke()
        before = settled(self)
        self._last_reveal = None
        if before.board is not None and before.board.covered().all():
            return before
        self.press(tuple(self.restart_point), "left")
        self.restarting = True
        try:
            after = settled(self, before, timeout=6)
        finally:
            self.restarting = False
        if after.board is None or not after.board.covered().all():
            raise Stuck("重开后没有识别到全新棋盘。")
        if getattr(self, "page", None) is not None:
            self.page_url = self.page.url
        return after
