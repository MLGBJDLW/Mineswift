"""Learn recurring empty keycaps from a single, aligned screenshot."""

from collections import defaultdict

import numpy as np

from .tile_vision import SIZE, classify, normalize_symbol


def interior(tile):
    h, w = tile.shape[:2]
    dy, dx = max(1, round(h * 0.10)), max(1, round(w * 0.10))
    return tile[dy:-dy, dx:-dx]


def _smooth_centre(face):
    h, w = face.shape[:2]
    if min(h, w) < 8:
        return False
    core = face[h // 3 : h - h // 3, w // 3 : w - w // 3].astype(np.int16)
    # A plain cap may slope vertically. Look for local strokes across the
    # slope and steps along it. Repetition alone would also select digits.
    return np.ptp(core, axis=1).max() <= 2 and np.abs(np.diff(core.mean(axis=1), axis=0)).max() <= 4


def _residual(face, refs, tolerance=None):
    if face.shape != refs[0].shape:
        return None, None
    diffs = [np.abs(face - ref) for ref in refs]
    if tolerance is not None:
        diffs = [np.maximum(0, d - t) for d, t in zip(diffs, tolerance)]
    if len(refs) == 1:
        d = diffs[0]
        if d.max() <= 2:
            return 0, None
        # A flag may appear before the first open blank. Require the
        # original rim and most of the key to remain visible, then extract
        # the ink against the registered texture, including a thin pole.
        stable = d.max(axis=2) <= 2
        rim = np.concatenate((stable[0], stable[-1], stable[1:-1, 0], stable[1:-1, -1]))
        if rim.mean() >= 0.88 and stable.mean() >= 0.60:
            return 0, residual_symbol(d)
        return None, None
    # The character may occupy the middle. Its surrounding surface must
    # still agree pixel for pixel, including the shape of the rim.
    scores = [np.mean(d.max(axis=2) <= 2) for d in diffs]
    index = int(np.argmax(scores))
    if scores[index] - min(scores) < 0.15:
        return None, None
    d = diffs[index]
    if scores[index] < 0.60:
        # A heavy glyph at non-integral DPI can occupy more than 40% of
        # the interior. Demand independent support from all four sides.
        valid = d.max(axis=2) <= 2
        edges = (valid[0], valid[-1], valid[1:-1, 0], valid[1:-1, -1])
        if (
            scores[index] < 0.40
            or min(side.mean() for side in edges) < 0.76
            or np.concatenate(edges).mean() < 0.90
        ):
            return None, None
    return index, residual_symbol(d)


def residual_symbol(d):
    """Normalise only the ink left after subtracting the registered face."""
    if d.max() <= 2:
        return None
    distance = np.linalg.norm(d, axis=2)
    contrast = np.percentile(distance, 98)
    if contrast < 12:
        return np.zeros((SIZE, SIZE), np.uint8)
    # The reference already accounts for lighting. Only remove the RGB
    # quantisation noise. A relative cutoff erases antialiased one-pixel poles.
    noise = np.sqrt(3) * 2
    ink = np.clip((distance - noise) * (255 / (contrast - noise)), 0, 255).astype(np.uint8)
    return normalize_symbol(ink)


def appeared_flag(before, after):
    """Check just the new ink on a previously verified closed key."""
    from .tile_expert import scores
    from .tile_vision import FLAG_CLASS

    if before.shape != after.shape or min(before.shape[:2]) < 10:
        return False
    _, ink = _residual(interior(after), [interior(before).astype(np.int16)])
    if ink is None or not ink.any() or classify([ink]) != [FLAG_CLASS]:
        return False
    evidence = scores([ink], [after])
    return evidence is not None and all(view[0, FLAG_CLASS] >= 0.999 for view in evidence)


class TileSurfaces:
    def __init__(self, refs, cover_indices, samples, tolerances=None):
        self.refs = refs
        self.cover_indices = cover_indices
        self.samples = samples
        self.tolerances = tolerances

    @classmethod
    def discover_texture(cls, crop, shape, *, fractional=False):
        """Bootstrap a closed board with no exposed blank or numeral yet."""
        refs, samples, limits = [], [], []
        for parity in (0, 1):
            places = [p for p in np.ndindex(shape) if sum(p) % 2 == parity]
            patches = [interior(crop(*p)) for p in places]
            if (
                len(patches) < 8
                or min(patches[0].shape[:2]) < 7
                or any(patch.shape != patches[0].shape for patch in patches)
            ):
                return None
            stack = np.stack(patches).astype(np.int16)
            ref = np.rint(np.median(stack, axis=0)).astype(np.int16)
            delta = np.abs(stack - ref)
            # A rounded bevel may occupy different fractions of a pixel in
            # alternating rows. Its contrast is confined to the outer rim.
            # Do not let these phases enlarge the tolerance for a faint mark
            # in the middle, even when there are many copies of that mark.
            rounded = np.ptp(ref, axis=(0, 1)).max() > 30
            if rounded:
                inset = max(2, min(ref.shape[:2]) // 6)
                core = ref[inset:-inset, inset:-inset]
                if not fractional or not _smooth_centre(ref) or np.ptp(core, axis=(0, 1)).max() > 4:
                    return None
                clean = np.flatnonzero(
                    (delta.max(axis=(1, 2, 3)) <= 36)
                    & (delta[:, inset:-inset, inset:-inset].max(axis=(1, 2, 3)) <= 2)
                )
            else:
                clean = np.flatnonzero(delta.max(axis=(1, 2, 3)) <= (12 if fractional else 2))
            if (
                len(clean) < 0.90 * len(places)
                or len({places[i][0] for i in clean}) < 2
                or len({places[i][1] for i in clean}) < 2
            ):
                return None
            # A single covered exception cannot enlarge the pixel envelope.
            common = np.percentile(delta[clean], 90, axis=0).astype(np.int16)
            if rounded:
                common[inset:-inset, inset:-inset] = 0
            limits.append([common if fractional else np.zeros_like(ref)])
            refs.append([ref])
            samples.append(places[clean[0]])
        return cls(refs, [0, 0], samples, limits)

    def first_mark(self, patch, parity):
        """Use the known closed surface to read the very first opened glyph.

        There is no second background sample yet. Require a broad rim change
        and a visible stroke. A clean blank is only a proposal. The caller
        must independently verify an open background and its neighborhood.
        """
        from .tile_vision import observe

        face = interior(patch)
        ref = self.refs[parity][0]
        if not self.all_closed or face.shape != ref.shape:
            return None

        def perimeter(p):
            return np.concatenate((p[0], p[-1], p[1:-1, 0], p[1:-1, -1]))

        rim = np.abs(perimeter(face).astype(np.int16) - perimeter(ref))
        if np.mean(rim.max(axis=1) > 20) < 0.70:
            return None
        bg, symbol = observe(face)
        if symbol is not None and not symbol.any():
            return None
        return bg, symbol

    @classmethod
    def discover_palette(cls, crop, shape, *, fractional=False):
        """Separate tiled textures by their rims, then subtract aligned backgrounds.

        The two parities are learned independently. The open side must have
        multiple different recognized digits and the closed side must have
        recurrent unmarked examples in different rows and columns. No color
        or relative frequency by itself decides which side is open.
        """
        from .tile_vision import observe

        refs, covers, samples, tolerances = [], [], [], []
        weak = []
        sparse = []
        for parity in (0, 1):
            places = [pos for pos in np.ndindex(shape) if sum(pos) % 2 == parity]
            faces = [interior(crop(*p)) for p in places]
            if (
                len(faces) < 8
                or min(faces[0].shape[:2]) < 7
                or any(f.shape != faces[0].shape for f in faces)
            ):
                return None
            stack = np.stack(faces).astype(np.int16)
            rim = np.concatenate(
                (stack[:, 0], stack[:, -1], stack[:, 1:-1, 0], stack[:, 1:-1, -1]), axis=1
            )
            colours = np.median(rim, axis=1)
            # The very outer row of a rounded key may alternate between
            # shadow and face. Its next inner ring is much less sensitive
            # to phase and still outside the center of the character.
            if fractional and min(stack.shape[1:3]) >= 14:
                inner = np.concatenate(
                    (stack[:, 1, 1:-1], stack[:, -2, 1:-1], stack[:, 2:-2, 1], stack[:, 2:-2, -2]),
                    axis=1,
                )
                second = np.median(inner, axis=1)
                coherent = (np.abs(inner - second[:, None, :]).max(axis=2) <= 3).mean(axis=1)
                if np.median(coherent) > 0.65:
                    colours = np.where((coherent > 0.60)[:, None], second, colours)

            # Bin by Chebyshev distance so one-level raster noise cannot
            # split every copy of the same repeated texture into a new key.
            def group_rims(levels):
                bins = []
                for i, colour in enumerate(levels):
                    for group in bins:
                        if np.max(np.abs(colour - levels[group[0]])) <= 10:
                            group.append(i)
                            break
                    else:
                        bins.append([i])
                # A just-opened number can be the only visible example on
                # this parity. Its label and opposite palette must agree.
                if (
                    fractional
                    and len(bins) == 2
                    and max(map(len, bins)) >= 8
                    and np.max(np.abs(levels[bins[0][0]] - levels[bins[1][0]])) >= 40
                ):
                    return bins
                return [g for g in bins if len(g) >= 3]

            groups = group_rims(colours)
            if len(groups) != 2 and fractional and min(stack.shape[1:3]) >= 14:
                interior_groups = group_rims(second)
                if len(interior_groups) == 2 and sum(map(len, interior_groups)) == len(faces):
                    colours, groups = second, interior_groups
            muted = (
                len(groups) != 2
                or np.max(np.abs(colours[groups[0][0]] - colours[groups[1][0]])) < 26
            )
            if muted:
                # Gray display filters can map an open shade to the covered
                # shade of the *other* parity. Only accept two exact, flat
                # rim colours with nonoverlapping two-level neighbourhoods.
                colours = np.median(rim, axis=1)
                palette, owners = np.unique(colours, axis=0, return_inverse=True)
                if len(palette) != 2 or np.max(np.abs(palette[0] - palette[1])) < 7:
                    return None
                groups = [np.flatnonzero(owners == i).tolist() for i in range(2)]
                support = (np.abs(rim - colours[:, None, :]).max(axis=2) <= 2).mean(axis=1)
                if min(map(len, groups)) < 3 or support.min() < 0.75 or np.median(support) < 0.97:
                    return None
            marks = [observe(face)[1] for face in faces]
            labels = classify(
                [m if m is not None else np.zeros((SIZE, SIZE), np.uint8) for m in marks]
            )
            pad = max(2, int(np.ceil(0.205 * min(stack.shape[1:3]))))
            center = stack[:, pad:-pad, pad:-pad]
            plain = np.ptp(center, axis=(1, 2)).max(axis=1) <= 2
            if fractional:
                # Stray rim ink cannot be a centered numeral if the
                # entire center of the key is identically colored.
                labels = [0 if plain[i] else label for i, label in enumerate(labels)]
            clues = [{labels[i] for i in g if 1 <= labels[i] <= 8} for g in groups]
            opened = [j for j, digits in enumerate(clues) if len(digits) >= 1]
            if len(opened) != 1 or clues[1 - opened[0]]:
                return None
            cover = 1 - opened[0]
            weak.append(len(clues[opened[0]]) < 2 or len(groups[opened[0]]) < 3)
            if weak[-1] and (muted or not fractional):
                return None
            pair, limits = [], []
            for j, group in enumerate(groups):
                median = np.median(colours[group], axis=0)
                # An ink-free exemplar may be a gradient or a striped tile.
                # Only low-contrast copies can supply a background. For a
                # solid open face without any zeros, use the flat rim itself.
                inset = max(2, min(stack.shape[1:3]) // 8)
                clean = [
                    i
                    for i in group
                    if not 1 <= labels[i] <= 10
                    and (
                        np.max(np.abs(stack[i, inset:-inset, inset:-inset] - median))
                        <= (2 if muted else 22)
                        or (
                            fractional
                            and not muted
                            and plain[i]
                            and np.max(np.abs(center[i] - median)) <= 8
                        )
                    )
                ]
                if j == cover:
                    if (
                        len(clean) < 3
                        or len({places[i][0] for i in clean}) < 2
                        or len({places[i][1] for i in clean}) < 2
                    ):
                        return None
                    samples.append(places[clean[0]])
                if not clean:
                    if fractional and len(group) < 3 and all(1 <= labels[i] <= 8 for i in group):
                        # Only the other parity can supply the unprinted
                        # texture. Wait until both sides are registered.
                        sparse.append((parity, j, median))
                        ref = np.broadcast_to(median, stack.shape[1:]).astype(np.int16)
                        pair.append(ref)
                        limits.append(np.zeros_like(ref))
                        continue
                    if muted:
                        ref = np.broadcast_to(median, stack.shape[1:]).astype(np.int16)
                        pair.append(ref)
                        limits.append(np.zeros_like(ref))
                        continue
                    # An open background may have no blank examples at all.
                    # Use the median of pixels lying within the rim's color
                    # band, excluding localized ink. A shared rounded border
                    # is allowed outside the band only where copies agree.
                    samples_here = stack[group]
                    near = (np.abs(samples_here - median) <= 22).all(axis=3)
                    repeated = np.ptp(samples_here, axis=0).max(axis=2) <= 2
                    repeated[inset:-inset, inset:-inset] = False
                    allowed = near | repeated
                    # Rounded corners are confined to the ends of the rim.
                    # Estimate flatness by the central parts of all four sides.
                    rims = np.concatenate(
                        (
                            samples_here[:, 0, inset:-inset],
                            samples_here[:, -1, inset:-inset],
                            samples_here[:, inset:-inset, 0],
                            samples_here[:, inset:-inset, -1],
                        ),
                        axis=1,
                    )
                    flat_rim = np.mean(np.max(np.abs(rims - median), axis=2) <= 2) >= 0.90
                    whole_marks = len(group) >= 5 and all(1 <= labels[i] <= 8 for i in group)
                    if len(group) < 4 or allowed.any(axis=0).mean() < (
                        0.62 if flat_rim else 0.76 if whole_marks else 0.92
                    ):
                        return None
                    mask = np.broadcast_to(~allowed[..., None], samples_here.shape)
                    estimate = np.ma.median(np.ma.array(samples_here, mask=mask), axis=0)
                    ref = np.rint(
                        np.where(np.ma.getmaskarray(estimate), median, estimate.data)
                    ).astype(np.int16)
                    allowance = np.zeros_like(ref)
                    if fractional:
                        variation = np.abs(samples_here - ref)
                        allowance = np.minimum(
                            12, np.percentile(np.where(mask, 0, variation), 75, axis=0)
                        ).astype(np.int16)
                else:
                    ref = np.rint(np.median(stack[clean], axis=0)).astype(np.int16)
                    # Learn only observed raster variation. Stable pixel
                    # locations retain the strict two-level residual check.
                    variation = np.abs(stack[clean] - ref)
                    delta = np.max(variation, axis=0)
                    if delta.max() > (20 if fractional else 3):
                        if not fractional or muted or delta.max() > 40 or len(clean) < 4:
                            return None
                        if delta[pad:-pad, pad:-pad].max() > 12:
                            return None
                    # A single modified cell cannot enlarge the per-pixel
                    # tolerance, including on an otherwise uniform key.
                    if fractional and len(clean) >= 2:
                        repeated = np.partition(variation, -2, axis=0)[-2]
                        # The same subpixel phase can quantize differently
                        # by one level at both ends of its measured range.
                        delta = np.minimum(delta, np.where(repeated > 0, repeated + 2, 0))
                    allowance = np.where(delta > 2, delta, 0) if fractional else np.zeros_like(ref)
                pair.append(ref)
                limits.append(allowance)
            refs.append(pair)
            covers.append(cover)
            tolerances.append(limits)
        if any(weak):
            # A sparse parity can have just one visible number. Require the
            # other parity to identify both surfaces and match the two pairs.
            if all(weak):
                return None
            for opened in (False, True):
                levels = [
                    np.median(pair[cover ^ opened], axis=(0, 1))
                    for pair, cover in zip(refs, covers)
                ]
                if np.max(np.abs(levels[0] - levels[1])) > 12:
                    return None
        for parity, j, median in sparse:
            other = 1 - parity
            template = refs[other][1 - covers[other]]
            shift = median - np.median(template, axis=(0, 1))
            if weak[other] or np.max(np.abs(shift)) > 12:
                return None
            refs[parity][j] = np.rint(template + shift).clip(0, 255).astype(np.int16)
        return cls(refs, covers, samples, tolerances)

    @classmethod
    def discover_repeated(cls, crop, shape):
        """A recurrent face may be textured. Its rim and pixelwise median must corroborate it."""
        refs, covers, samples = [], [], []
        for parity in (0, 1):
            bins = defaultdict(list)
            for pos in np.ndindex(shape):
                if sum(pos) % 2 != parity:
                    continue
                face = interior(crop(*pos))
                if not face.size or min(face.shape[:2]) < 7:
                    return None
                rim = np.concatenate((face[0], face[-1], face[1:-1, 0], face[1:-1, -1]))
                bins[(face.shape, rim.tobytes())].append((pos, face))
            anchors = []
            for entries in sorted(bins.values(), key=len, reverse=True):
                if len(entries) < 4:
                    continue
                stack = np.stack([im for _, im in entries])
                ref = np.median(stack, axis=0).astype(np.int16)
                equals = np.max(np.abs(stack - ref), axis=(1, 2, 3)) <= 2
                places = [p for (p, _), same in zip(entries, equals) if same]
                if len({r for r, c in places}) < 2 or len({c for r, c in places}) < 2:
                    continue
                anchors.append((ref, places[0]))
            if len(anchors) != 2 or anchors[0][0].shape != anchors[1][0].shape:
                return None
            pair = [v[0] for v in anchors]
            symbols, owners = [], []
            for entries in bins.values():
                for _, face in entries:
                    idx, symbol = _residual(face, pair)
                    if idx is not None and symbol is not None:
                        owners.append(idx)
                        symbols.append(symbol)
            digits = [set(), set()]
            for idx, label in zip(owners, classify(symbols)):
                if 1 <= label <= 8:
                    digits[idx].add(label)
            opened = [i for i in range(2) if len(digits[i]) >= 2]
            if len(opened) != 1 or digits[1 - opened[0]]:
                return None
            cover = 1 - opened[0]
            refs.append(pair)
            covers.append(cover)
            samples.append(anchors[cover][1])
        return cls(refs, covers, samples)

    @classmethod
    def discover(cls, crop, shape, *, fractional=False):
        refs, cover_indices, samples, tolerances = [], [], [], []
        for parity in (0, 1):
            cells = [pos for pos in np.ndindex(shape) if sum(pos) % 2 == parity]
            faces = [interior(crop(*pos)) for pos in cells]
            # Refuse fractional phases or extra recurring surfaces instead of
            # subtracting a shifted border or learning an overlay as a class.
            if not faces or any(face.shape != faces[0].shape for face in faces):
                return None
            first = faces[0].astype(np.int16)
            if _smooth_centre(first) and all(np.abs(face - first).max() <= 2 for face in faces):
                refs.append([first])
                cover_indices.append(0)
                samples.append(cells[0])
                tolerances.append([np.zeros_like(first)])
                continue
            locations = defaultdict(list)
            representatives = {}
            for cell, face in zip(cells, faces):
                if _smooth_centre(face):
                    key = face.tobytes()
                    if fractional:
                        signed = face.astype(np.int16)
                        for prior, ref in representatives.items():
                            delta = np.abs(signed - ref)
                            if delta.mean() <= 2.5 and np.max(delta) <= 18:
                                key = prior
                                break
                        representatives.setdefault(key, signed)
                    locations[key].append(cell)
            pair = []
            allowance = []
            samples_by_class = []
            for key, places in sorted(locations.items(), key=lambda item: -len(item[1])):
                # A toolbar edge may repeat across one row. A game surface
                # must recur independently in both directions.
                if len({r for r, _ in places}) < 2 or len({c for _, c in places}) < 2:
                    continue
                ref = np.frombuffer(key, np.uint8).reshape(faces[0].shape).astype(np.int16)
                if all(np.abs(ref - other).max() > 2 for other in pair):
                    if fractional:
                        # Only stable, recurrent phases define a per-pixel envelope.
                        stack = np.stack([faces[cells.index(p)] for p in places]).astype(np.int16)
                        ref = np.median(stack, axis=0).astype(np.int16)
                        allowance.append(np.minimum(12, np.max(np.abs(stack - ref), axis=0)))
                    else:
                        allowance.append(np.zeros_like(ref))
                    pair.append(ref)
                    samples_by_class.append(places[0])
                if len(pair) > 2:
                    return None
            if len(pair) != 2:
                return None
            symbols, indices = [], []
            for face in faces:
                index, symbol = _residual(face, pair, allowance if fractional else None)
                if symbol is not None:
                    symbols.append(symbol)
                    indices.append(index)
            clues = [set(), set()]
            for index, label in zip(indices, classify(symbols)):
                if 1 <= label <= 8:
                    clues[index].add(label)
            opened = {index for index, labels in enumerate(clues) if len(labels) >= 2}
            if len(opened) != 1:
                return None
            cover = 1 - opened.pop()
            refs.append(pair)
            cover_indices.append(cover)
            samples.append(samples_by_class[cover])
            tolerances.append(allowance)
        if len(refs[0]) != len(refs[1]):
            return None
        return cls(refs, cover_indices, samples, tolerances if fractional else None)

    @property
    def all_closed(self):
        return len(self.refs[0]) == 1

    def same_ink(self, first, parity, other, peer, *, covered):
        """Check a full-resolution mark against its rendering on the other shade.

        For common foreground ink and opacity, the observed difference
        equals the difference of the two backgrounds times (1 - alpha).
        Also require shared, visible strokes at the same coordinates.
        """
        if self.all_closed or (covered and parity == peer):
            return False
        a, b = interior(first).astype(np.int16), interior(other).astype(np.int16)
        x, y = (self.refs[i][self.cover_indices[i] ^ (not covered)] for i in (parity, peer))
        if not a.shape == b.shape == x.shape == y.shape:
            return False
        base = (x - y).astype(np.float32)
        seen = (a - b).astype(np.float32)
        coef = ((seen * base).sum(2) / (base * base).sum(2).clip(1)).clip(0, 1)
        error = np.abs(seen - base * coef[..., None])
        if error.max() > 2 and (covered or error.max() > 12 or error.mean() > 0.60):
            return False
        contrast = np.minimum(np.abs(a - x).max(2), np.abs(b - y).max(2))
        if contrast.max() < 26 or np.count_nonzero(contrast >= 12) < max(5, 0.04 * contrast.size):
            return False
        return np.count_nonzero((coef < 0.35) & (contrast >= 12)) >= 3

    def digit_templates(self, images, ink):
        """Group exact tiles and antialiased copies on alternating backgrounds."""
        templates = {}
        representatives = {}
        for pos, patch in images.items():
            key = (patch.shape, patch.tobytes(), ink[pos])
            if key not in representatives:
                parity = sum(pos) % 2
                for other in list(representatives.values())[:32]:
                    a, b = (np.frombuffer(ink[p], np.uint8) for p in (pos, other))
                    # Keep the contour check independent of signed pigment.
                    # A similar color alone cannot connect a 1 and a 7.
                    if (
                        np.count_nonzero((a >= 96) != (b >= 96)) > 4
                        or np.abs(a.astype(np.int16) - b).mean() > 2
                    ):
                        continue
                    if self.same_ink(patch, parity, images[other], sum(other) % 2, covered=False):
                        representatives[key] = other
                        break
                else:
                    representatives[key] = pos
            templates[pos] = representatives[key]
        return templates

    def shifted_open_texture(self, patch, parity):
        """Match a displaced print pattern, pending a separate zero-neighbor check."""
        if self.all_closed or self.tolerances is None:
            return False
        cover = self.cover_indices[parity]
        opened, closed = self.refs[parity][1 - cover], self.refs[parity][cover]
        face = interior(patch)
        if (
            face.shape != opened.shape
            or min(opened.shape[:2]) < 12
            or np.max(np.abs(face - opened)) > 16
            or np.ptp(opened, axis=(0, 1)).max() > 22
            or np.median(np.abs(opened - closed).max(2)) < 48
        ):
            return False
        # Subpixel alignment can move a stripe by one raster pixel. Every
        # interior pixel must match the *same* translation, so a local ink
        # stroke cannot enlarge the permissible range of an entire tile.
        if not all(np.mean(np.abs(np.diff(opened, axis=k)).max(2) > 3) > 0.14 for k in (0, 1)):
            return False
        h, w = face.shape[:2]
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            shifted = opened[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
            delta = np.abs(face[1:-1, 1:-1] - shifted)
            if delta.max() <= 3 and delta.mean() <= 1.25:
                return True
        return False

    def faint_open_texture(self, patch, parity):
        """A candidate for a blank, pending confirmation by every neighbor."""
        if self.all_closed or not self.tolerances:
            return False
        index = 1 - self.cover_indices[parity]
        ref = self.refs[parity][index]
        other = self.refs[parity][1 - index]
        tol = self.tolerances[parity][index]
        delta = np.abs(interior(patch) - ref)
        excess = np.maximum(0, delta - tol).max(2)
        inset = max(1, min(excess.shape) // 6)
        textured = all(np.mean(np.abs(np.diff(ref, axis=k)).max(2) > 3) > 0.14 for k in (0, 1))
        widespread = (excess > 2).any(axis=1).mean() > 0.65 and (excess > 2).any(
            axis=0
        ).mean() > 0.65
        if (
            textured
            and widespread
            and delta.max() <= 10
            and np.mean(excess > 2) < 0.36
            and np.median(np.abs(ref - other).max(2)) > 48
        ):
            return True
        return (
            np.median(np.abs(ref - other).max(2)) > 28
            and (np.mean(tol.max(2) > 2) > 0.12 or textured)
            and delta.max() <= 24
            and excess.max() <= 6
            and np.mean(excess > 2) < (0.32 if textured else 0.09)
            and excess[inset:-inset, inset:-inset].max() <= (5 if textured else 3)
        )

    def open_ink(self, aligned, native, parity):
        """Corroborate native ink and texture-subtracted ink after a phase change."""
        from .tile_vision import observe

        if self.all_closed:
            return None
        cover = self.cover_indices[parity]
        opened, closed = self.refs[parity][1 - cover], self.refs[parity][cover]
        face = interior(aligned)
        if opened.shape != face.shape or np.median(np.abs(opened - closed).max(2)) < 32:
            return None
        diff = np.abs(face - opened)
        agrees = diff.max(2) <= 12
        rim = np.concatenate((agrees[0], agrees[-1], agrees[1:-1, 0], agrees[1:-1, -1]))
        if (
            rim.mean() < 0.70
            or agrees.mean() < 0.42
            or np.mean(np.abs(face - closed).max(2) <= 12) > 0.15
        ):
            return None
        direct = observe(interior(native))[1]
        removed = residual_symbol(diff)
        if direct is None or removed is None or not direct.any() or not removed.any():
            return None
        a, b = classify([direct, removed])
        if a == b and 1 <= a <= 8:
            return direct
        return None

    def observe(self, patch, parity):
        tolerance = self.tolerances[parity] if self.tolerances else None
        index, symbol = _residual(interior(patch), self.refs[parity], tolerance)
        if index is None:
            return None, None
        if index == self.cover_indices[parity] and symbol is not None and not symbol.any():
            # Chrome may rerasterize a rounded outer corner after painting a
            # flag elsewhere. Keep all central rows AND columns protected.
            d = np.abs(interior(patch) - self.refs[parity][index]).max(axis=2)
            inset = max(1, min(d.shape) // 6)
            if d.max() <= 10 and d[inset:-inset, :].max() <= 2 and d[:, inset:-inset].max() <= 2:
                symbol = None
            elif tolerance is not None and d.max() <= 40:
                # An antialiased horizontal relief may shift by a fraction
                # of a pixel at the top or bottom. Never absorb a local dot,
                # a central stroke, or a line on an untextured key.
                ref = self.refs[parity][index]
                tol = tolerance[index]
                err = np.maximum(0, np.abs(interior(patch) - ref) - tol).max(2)
                effect = err > 2
                corner = not effect[inset:-inset, :].any() and not effect[:, inset:-inset].any()
                if (
                    effect.sum() <= 2
                    and not effect[1:-1, 1:-1].any()
                    and (
                        err.max() <= 3
                        or (corner and err.max() <= 5 and tol.max(2)[effect].min(initial=20) >= 4)
                    )
                ):
                    symbol = None
                if (
                    d.max() <= 22
                    and err.max() <= 6
                    and not effect[inset:-inset, inset:-inset].any()
                    and np.count_nonzero(effect[inset:-inset]) <= 2
                    and err[inset:-inset].max() <= 3
                    and effect.sum(1).max() >= 0.55 * effect.shape[1]
                    and np.mean(tol.max(2)[effect] > 2) >= 0.90
                ):
                    symbol = None
        return index == self.cover_indices[parity], symbol
