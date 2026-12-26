"""Two-axis normalized autocorrelation and spatial support of a rendered lattice."""

import cv2
import numpy as np


def _energy(rgb):
    # Preserve isoluminant edges and remove slowly varying window illumination.
    src = rgb[:, :, :3].astype(np.float32)
    dx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(np.max(dx * dx + dy * dy, axis=2))
    return mag - cv2.GaussianBlur(mag, (0, 0), 3)


def _periods(energy):
    h, w = energy.shape
    # Zero padding gives linear correlation even when the board touches an edge.
    shape = (cv2.getOptimalDFTSize(2 * h - 1), cv2.getOptimalDFTSize(2 * w - 1))
    spectrum = np.fft.rfft2(energy, s=shape, axes=(0, 1))
    corr = np.fft.irfft2(spectrum * spectrum.conj(), s=shape, axes=(0, 1))
    power = energy.astype(np.float64) ** 2

    def axis(profile, bins):
        size = len(bins)
        lags = np.arange(min(152, size // 4 + 1))
        cs = np.r_[0, np.cumsum(bins)]
        norm = np.sqrt(np.maximum(1, cs[size - lags] * (cs[-1] - cs[lags])))
        ncc = profile[lags] / norm
        peaks = [
            i
            for i in range(7, len(ncc) - 1)
            if ncc[i] > 0.18 and ncc[i] > ncc[i - 1] and ncc[i] >= ncc[i + 1]
        ]
        pitches = []
        for i in peaks:
            if any(
                abs(i / p - round(i / p)) < 0.045 and ncc[i] < best * 1.3 for best, p in pitches
            ):
                continue
            d = ncc[i - 1] - 2 * ncc[i] + ncc[i + 1]
            pitches.append((ncc[i], i + 0.5 * (ncc[i - 1] - ncc[i + 1]) / d))
        return sorted(pitches, reverse=True)[:5]

    return axis(corr[0], power.sum(0)), axis(corr[:, 0], power.sum(1))


def periodic_lattices(pixels, shapes=None, *, tight=False):
    h, w = pixels.shape[:2]
    if min(h, w) < 35:
        return []
    energy = _energy(pixels)
    if energy.std() < 3:
        return []
    xs, ys = _periods(energy)
    found = []
    if tight and shapes:
        for rows, cols in shapes:
            dx, dy = w / cols, h / rows
            if min(rows, cols) < 5 or not 0.90 < dx / dy < 1.11 or min(dx, dy) < 7:
                continue
            px, py = round(dx), round(dy)

            def correlation(a, b):
                return float(np.mean(a * b) / max(1, np.sqrt(np.mean(a * a) * np.mean(b * b))))

            # Checkerboard caps recur after a diagonal shift or two orthogonal
            # pitches even when adjacent caps have little correlation.
            diagonal = min(
                correlation(energy[py:, px:], energy[:-py, :-px]),
                correlation(energy[py:, :-px], energy[:-py, px:]),
            )
            doubled = min(
                correlation(energy[2 * py :], energy[: -2 * py]),
                correlation(energy[:, 2 * px :], energy[:, : -2 * px]),
            )
            if min(diagonal, doubled) > 0.22 and registered_glyphs(pixels, rows, cols):
                found.append((min(diagonal, doubled), (rows, cols), (0, 0, w, h)))
    for sx, dx in xs:
        for sy, dy in ys:
            if not 0.90 < dx / dy < 1.11:
                continue
            if tight:
                sizes = shapes if shapes else [(round(h / dy), round(w / dx))]
                for nr, nc in sizes:
                    if (
                        5 <= nr <= 100
                        and 5 <= nc <= 100
                        and abs(dx - w / nc) <= max(0.28, 0.025 * dx)
                        and abs(dy - h / nr) <= max(0.28, 0.025 * dy)
                    ):
                        found.append((min(sx, sy), (nr, nc), (0, 0, w, h)))
                continue
            px, py = round(dx), round(dy)

            def support(x_shift, y_shift, pitch=(px, py)):
                shifted = np.roll(energy, (y_shift, x_shift), (0, 1))

                def smooth(a):
                    return cv2.boxFilter(a, -1, pitch, normalize=True)

                denom = np.sqrt(np.maximum(1, smooth(energy**2) * smooth(shifted**2)))
                score = smooth(shifted * energy) / denom
                if x_shift:
                    score[:, :x_shift] = 0
                if y_shift:
                    score[:y_shift] = 0
                # Either neighbouring tile may corroborate a boundary tile.
                return np.maximum(score, np.roll(score, (-y_shift, -x_shift), (0, 1)))

            periodic = np.uint8((support(px, 0) > 0.46) & (support(0, py) > 0.46))
            kernel = np.ones((max(3, py // 2), max(3, px // 2)), np.uint8)
            mask = cv2.morphologyEx(periodic, cv2.MORPH_CLOSE, kernel)
            _, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
            for x, y, bw, bh, area in boxes[1:]:
                nr, nc = round(bh / dy), round(bw / dx)
                if not (5 <= nr <= 100 and 5 <= nc <= 100 and area > 0.65 * bw * bh):
                    continue
                if shapes and (nr, nc) not in shapes:
                    continue
                if abs(bw - nc * dx) > 0.38 * dx or abs(bh - nr * dy) > 0.38 * dy:
                    continue
                x0, y0 = x + (bw - nc * dx) / 2, y + (bh - nr * dy) / 2
                box = tuple(round(k) for k in (x0, y0, x0 + nc * dx, y0 + nr * dy))
                if 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h:
                    found.append((min(sx, sy), (nr, nc), box))
    return sorted(found, reverse=True)


def choose_period(pixels, hypotheses):
    """Disambiguate correlated pitches using the support of every internal seam.

    A bevel can produce several nearby peaks in autocorrelation. A lower
    Fourier harmonic can even pick every fourth row and column. Require a
    dominant peak in both axes and edge support throughout the actual crop.
    """
    if not hypotheses:
        return None
    ranked = sorted(hypotheses, reverse=True)
    score, (rows, cols), _ = ranked[0]

    # The half-frequency peak is supported by every second seam. The
    # finer lattice must independently pass the checks on every odd seam.
    def competing(s, shape):
        r, c = shape
        margin = 1.16 if (rows, cols) == (2 * r, 2 * c) else 1.22
        return shape != (rows, cols) and s * margin > score

    if score < 0.34 or any(competing(s, shape) for s, shape, _ in ranked[1:]):
        return None
    h, w = pixels.shape[:2]
    if not 0.95 <= (h / rows) / (w / cols) <= 1.05:
        return None
    rgb = pixels.astype(np.int16)
    for axis, n in enumerate((rows, cols)):
        pitch = pixels.shape[axis] / n
        profile = np.abs(np.diff(rgb, axis=axis)).max(axis=2).mean(axis=1 - axis)
        k = max(1, min(5, round(0.075 * pitch)))
        seams = np.rint(pitch * np.arange(1, n)).astype(int) - 1
        peaks = np.max(profile[seams[:, None] + np.arange(-k, k + 1)], axis=1)
        if peaks.min() < max(5.0, 0.65 * profile.mean()) or np.median(peaks) < max(
            9.0, 1.5 * profile.mean()
        ):
            return None
    return rows, cols


def separator_shape(pixels):
    """Count complete, intersecting strips of a shared grid colour.

    The curved edges of a key cover only part of a scan line. Looking at
    their gradients alone can alias a checkerboard into 2x2 macro cells.
    Count the actual separators, including the pair of outer boundaries.
    """
    h, w = pixels.shape[:2]
    if min(h, w) < 40:
        return None
    rgb = pixels[:, :, :3].astype(np.int16)
    diff = np.max(np.abs(rgb - rgb[0, 0]), axis=2)
    line = diff <= 2

    def count(profile):
        size = len(profile)
        if not profile[0] or not profile[-1]:
            return None
        edges = np.diff(np.pad(profile.astype(np.int8), 1))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        n = len(starts) - 1
        if not 5 <= n <= 100 or size / n < 8:
            return None
        pitch = size / n
        if (ends - starts).max() > 0.30 * pitch:
            return None
        midpoints = (starts[1:-1] + ends[1:-1]) * 0.5
        if np.max(np.abs(midpoints - np.arange(1, n) * pitch)) > max(1.05, 0.04 * pitch):
            return None
        return n

    rows = count(line.mean(axis=1) >= 0.985)
    cols = count(line.mean(axis=0) >= 0.985)
    if not rows or not cols or not 0.96 < (w / cols) / (h / rows) < 1.04:
        return None
    # Exclude dashed line fragments and a plain background with a few marks.
    # Every tile must have an interior distinct from its border.
    ys = np.rint(np.arange(rows + 1) * h / rows).astype(int)
    xs = np.rint(np.arange(cols + 1) * w / cols).astype(int)
    sums = np.add.reduceat(np.add.reduceat(diff >= 7, ys[:-1], axis=0), xs[:-1], axis=1)
    if np.any(sums < 0.38 * np.outer(np.diff(ys), np.diff(xs))):
        return None
    return rows, cols


def ruled_shape(pixels, shape, *, _widen=True):
    """Find the finest complete set of seams in a tight board crop.

    With nearest-neighbor enlargement the pixel phases may only repeat
    every second cell. A strong autocorrelation at twice the pitch must
    not silently merge four real cells into a single clickable tile.
    """
    h, w = pixels.shape[:2]
    if min(h, w) < 40:
        return None
    separated = separator_shape(pixels)
    if separated is not None:
        if all(k is None or k == actual for k, actual in zip(shape, separated)):
            return separated
        return None
    rgb = pixels.astype(np.int16)

    def sizes(axis, size):
        delta = np.max(np.abs(np.diff(rgb, axis=axis)), axis=2)
        profile = delta.mean(axis=1 - axis)
        threshold = profile.mean()
        support = delta > 8
        faint = delta >= 3
        if axis:
            support = support.T
            faint = faint.T
        result, subtle = [], []
        for n in range(5, min(100, size // 8) + 1):
            if shape[axis] is not None and shape[axis] != n:
                continue
            # The browser rounds both the CSS cell and the clipped board.
            # Their phases can differ by one physical pixel. Losing only
            # the odd seams would halve both dimensions of an expert board.
            radius = max(1, min(4, round(0.06 * size / n) + int(_widen and size % n != 0)))
            seams = np.rint(np.arange(1, n) * size / n).astype(int) - 1
            bins = seams[:, None] + np.arange(-radius, radius + 1)
            peaks = profile[bins].max(1)
            # Desaturation can leave fewer than eight RGB levels between
            # adjacent alternating faces. Require support along every seam
            # and concentration of the edges at the *predicted* positions.
            if np.median(peaks) >= max(4.0, 1.55 * threshold) and peaks.min() >= max(
                2.5, 0.45 * threshold
            ):
                lines = faint[bins].any(axis=1).mean(1)
                # A diagonal stripe can cross nearly every row of a wide
                # search band. One straight line must carry the edge too.
                straight = faint[bins].mean(axis=2).max(axis=1)
                if lines.mean() >= 0.81 and lines.min() >= 0.58 and straight.min() >= 0.55:
                    subtle.append(n)
            if np.median(peaks) < max(10.0, 1.65 * threshold) or peaks.min() < 0.78 * threshold:
                continue
            continuity = support[bins].any(axis=1).mean(1)
            if continuity.mean() > 0.82 and continuity.min() > 0.48:
                result.append(n)
        return result, subtle

    strong, fine = zip(sizes(0, h), sizes(1, w))
    fits = []
    for vertical, horizontal in (strong, fine):
        pairs = [(r, c) for r in vertical for c in horizontal if 0.96 < (w / c) / (h / r) < 1.04]
        if not pairs:
            continue
        rows, cols = max(pairs)
        # Non-harmonic candidates indicate a textured or damaged crop.
        if any(rows % r or cols % c or rows // r != cols // c for r, c in pairs):
            continue
        fits.append((rows, cols))
    if not fits:
        if _widen:
            # Textured tiles can generate competing periods only in the
            # wider sampling band. Test the nominal seam independently.
            return ruled_shape(pixels, shape, _widen=False)
        return None
    rows, cols = max(fits)
    return (
        (rows, cols)
        if all(rows % r == cols % c == 0 and rows // r == cols // c for r, c in fits)
        else None
    )


def registered_glyphs(pixels, rows, cols):
    """Check repeated centred artwork spans both dimensions of a nominated tight ROI."""
    h, w = pixels.shape[:2]
    patches = {}
    for r, c in np.ndindex((rows, cols)):
        tile = pixels[
            round(r * h / rows) : round((r + 1) * h / rows),
            round(c * w / cols) : round((c + 1) * w / cols),
        ]
        th, tw = tile.shape[:2]
        if min(th, tw) < 7:
            return False
        # Crop the rim, then require the ink to be wholly contained by the face.
        tile = tile[
            max(1, th // 9) : th - max(1, th // 9),
            max(1, tw // 9) : tw - max(1, tw // 9),
        ]
        border = np.concatenate([tile[0], tile[-1], tile[1:-1, 0], tile[1:-1, -1]])
        bg = np.median(border, axis=0)
        if np.percentile(abs(border - bg), 90) > 8:
            continue
        ink = np.max(abs(tile.astype(float) - bg), axis=2) > 24
        yy, xx = np.where(ink)
        if len(xx) < 4 or not (
            0.12 * tw < xx.mean() < 0.85 * tile.shape[1]
            and 0.13 * th < yy.mean() < 0.85 * tile.shape[0]
        ):
            continue
        if ink[0].any() or ink[-1].any() or ink[:, 0].any() or ink[:, -1].any():
            continue
        key = (ink.shape, np.packbits(ink).tobytes())
        patches.setdefault(key, []).append((r, c))
    repeated = [p for places in patches.values() if len(places) >= 2 for p in places]
    return (
        len(repeated) >= max(6, 0.08 * rows * cols)
        and len({r for r, c in repeated}) >= max(3, rows // 3)
        and len({c for r, c in repeated}) >= max(3, cols // 3)
    )


def framed_lattices(pixels):
    """Locate complete ruled rectangles surrounded by a flat window panel.

    A checkerboard with low-contrast colors or diagonal texture need not
    have a single connected tile interior. The outside frame is independent
    of the glyphs. Test all four margins and the interior grid together.
    """
    height, width = pixels.shape[:2]
    if min(height, width) < 42:
        return []
    rgb = pixels[:, :, :3].astype(np.uint32)
    packed = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]
    stride = max(1, int(np.sqrt(height * width / 200000)))
    sample = packed[::stride, ::stride]
    colors, counts = np.unique(sample, return_counts=True)
    boxes = set()
    for index in np.argsort(counts)[-5:]:
        if counts[index] < 0.035 * sample.size:
            continue
        panel = packed == colors[index]
        _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(~panel), connectivity=4)
        x, y, w, h, area = stats[1:].T
        visible = (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
        keep = visible & (w >= 40) & (h >= 40) & (area >= 0.84 * w * h)
        for l, t, bw, bh, _ in stats[1:][keep]:
            left, top, right, bottom = int(l), int(t), int(l + bw), int(t + bh)
            sides = (
                panel[top - 1, left:right],
                panel[bottom, left:right],
                panel[top:bottom, left - 1],
                panel[top:bottom, right],
            )
            if min(side.mean() for side in sides) >= 0.93:
                boxes.add((left, top, right, bottom))
    found = []
    for box in sorted(boxes):
        left, top, right, bottom = box
        region = pixels[top:bottom, left:right]
        shape = ruled_shape(region, (None, None))
        if shape is not None and min(shape) >= 5 and max(shape) <= 60:
            found.append((shape, box))
    return found
