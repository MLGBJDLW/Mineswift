"""Learn recurring empty keycaps from a single, aligned screenshot."""
from collections import defaultdict

import numpy as np

from .tile_vision import SIZE, classify, normalize_symbol


def interior(tile):
    h, w = tile.shape[:2]
    dy, dx = max(1, round(h * .10)), max(1, round(w * .10))
    return tile[dy:-dy, dx:-dx]


def _smooth_centre(face):
    h, w = face.shape[:2]
    if min(h, w) < 8:
        return False
    core = face[h//3:h-h//3, w//3:w-w//3].astype(np.int16)
    # A plain cap may slope vertically. Look for local strokes across the
    # slope and steps along it. Repetition alone would also select digits.
    return (np.ptp(core, axis=1).max() <= 2 and
            np.abs(np.diff(core.mean(axis=1), axis=0)).max() <= 4)


def _residual(face, refs, tolerance=None):
    if face.shape != refs[0].shape:
        return None, None
    diffs = [np.abs(face - ref) for ref in refs]
    if tolerance is not None:
        diffs=[np.maximum(0,d-t) for d,t in zip(diffs,tolerance)]
    if len(refs) == 1:
        return (0, None) if diffs[0].max() <= 2 else (None, None)
    # The character may occupy the middle. Its surrounding surface must
    # still agree pixel for pixel, including the shape of the rim.
    scores = [np.mean(d.max(axis=2) <= 2) for d in diffs]
    index = int(np.argmax(scores))
    if scores[index] < .60 or scores[index] - min(scores) < .15:
        return None, None
    d = diffs[index]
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


class TileSurfaces:
    def __init__(self, refs, cover_indices, samples, tolerances=None):
        self.refs = refs
        self.cover_indices = cover_indices
        self.samples = samples
        self.tolerances = tolerances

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
            representatives={}
            for cell, face in zip(cells, faces):
                if _smooth_centre(face):
                    key=face.tobytes()
                    if fractional:
                        signed=face.astype(np.int16)
                        for prior,ref in representatives.items():
                            delta=np.abs(signed-ref)
                            if delta.mean()<=2.5 and np.max(delta)<=18:
                                key=prior
                                break
                        representatives.setdefault(key,signed)
                    locations[key].append(cell)
            pair = []
            allowance=[]
            samples_by_class=[]
            for key, places in sorted(locations.items(), key=lambda item: -len(item[1])):
                # A toolbar edge may repeat across one row. A game surface
                # must recur independently in both directions.
                if len({r for r, _ in places}) < 2 or len({c for _, c in places}) < 2:
                    continue
                ref = np.frombuffer(key, np.uint8).reshape(faces[0].shape).astype(np.int16)
                if all(np.abs(ref - other).max() > 2 for other in pair):
                    if fractional:
                        # Only stable, recurrent phases define a per-pixel envelope.
                        stack=np.stack([faces[cells.index(p)] for p in places]).astype(np.int16)
                        ref=np.median(stack,axis=0).astype(np.int16)
                        allowance.append(np.minimum(12,np.max(np.abs(stack-ref),axis=0)))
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
                index, symbol = _residual(face, pair,allowance if fractional else None)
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
        return cls(refs, cover_indices, samples,tolerances if fractional else None)

    @property
    def all_closed(self):
        return len(self.refs[0]) == 1

    def observe(self, patch, parity):
        tolerance=self.tolerances[parity] if self.tolerances else None
        index, symbol = _residual(interior(patch), self.refs[parity],tolerance)
        if index is None:
            return None, None
        return index == self.cover_indices[parity], symbol
