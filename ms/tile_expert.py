"""Independent stroke and RGB checks for rare marks on a registered face."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .tile_vision import FLAG_CLASS, OTHER, SIZE, load_classifier

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "tile_expert.pt"
QUESTION_CLASS = OTHER + 1
CLASSES = QUESTION_CLASS + 1
SCHEMA = "paired-glyph-1"


def tile_rgb(tile):
    """Keep position, signed ink colour, bevel and background in the RGB view."""
    method = cv2.INTER_AREA if min(tile.shape[:2]) > SIZE else cv2.INTER_LINEAR
    return cv2.resize(tile, (SIZE, SIZE), interpolation=method)


class GlyphNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        layers = []
        inputs = channels
        for width in (24, 48, 72):
            for _ in range(2):
                layers.extend(
                    (
                        nn.Conv2d(inputs, width, 3, padding=1, bias=False),
                        nn.BatchNorm2d(width),
                        nn.SiLU(),
                    )
                )
                inputs = width
            layers.append(nn.MaxPool2d(2))
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(72 * 3 * 3, 96),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(96, CLASSES),
        )

    def forward(self, x):
        x = x.float() / 255
        if self.channels == 3:
            bg = x[:, :, 4:-4, 4:-4].mean((2, 3), keepdim=True)
            # Preserve pale grey strokes and differences between red and maroon.
            x = (x - bg) * 3 + 0.35 * (bg - 0.5)
        return self.head(self.encoder(x))


class FusedGlyphNet(nn.Module):
    """Recognize rare digits from ink contours and the intact colored key."""

    @staticmethod
    def stem(channels, width):
        return nn.Sequential(
            nn.Conv2d(channels, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )

    def __init__(self, classes=CLASSES):
        super().__init__()
        self.ink = self.stem(1, 16)
        self.rgb = self.stem(3, 16)
        self.classify = nn.Sequential(
            self.stem(32, 48),
            self.stem(48, 80),
            nn.Flatten(),
            nn.Linear(80 * 3 * 3, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, classes),
        )

    def forward(self, x):
        x = x.float() / 255.0
        ink, rgb = x[:, :1], x[:, 1:]
        delta = rgb - rgb[:, :, 4:-4, 4:-4].mean((2, 3), keepdim=True)
        # A pale eight and a black seven must both retain their contours,
        # even on low contrast skins with unfamiliar colors.
        norm = delta.square().mean((1, 2, 3), keepdim=True).clamp_min(0.001).rsqrt()
        return self.classify(torch.cat((self.ink(ink), self.rgb(delta * norm)), 1))


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return nn.functional.silu(self.block(x) + x)


class ContrastNet(nn.Module):
    """Check the cropped character against local contrast on the entire tile."""

    def __init__(self, classes=CLASSES):
        super().__init__()
        layers = []
        channels = 5
        for width in (24, 48, 80):
            layers.extend(
                (
                    nn.Conv2d(channels, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                    ResidualBlock(width),
                    nn.MaxPool2d(2),
                )
            )
            channels = width
        self.classifier = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(80 * 9, 128),
            nn.SiLU(),
            nn.Dropout(0.14),
            nn.Linear(128, classes),
        )

    def forward(self, x):
        x = x.float() / 255.0
        ink, rgb = x[:, :1], x[:, 1:]
        core = rgb[:, :, 4:-4, 4:-4]
        centered = rgb - core.mean((2, 3), keepdim=True)
        inv = (
            centered[:, :, 4:-4, 4:-4]
            .square()
            .mean((1, 2, 3), keepdim=True)
            .clamp_min(0.0004)
            .rsqrt()
        )
        signed = (centered * inv).clamp(-4.0, 4.0)
        # The normalized edge map remains visible on dark and inverted
        # tiles, even when foreground and background have equal luminance.
        blur = nn.functional.avg_pool2d(signed, 3, 1, 1, count_include_pad=False)
        edges = (signed - blur).abs().amax(1, keepdim=True)
        return self.classifier(torch.cat((ink, signed, edges), dim=1))


class StructureNet(nn.Module):
    """Check shape independently of which color the skin assigns to a digit."""

    def __init__(self):
        super().__init__()
        self.mask = FusedGlyphNet.stem(1, 16)
        self.strokes = FusedGlyphNet.stem(3, 16)
        self.head = nn.Sequential(
            FusedGlyphNet.stem(32, 48),
            ResidualBlock(48),
            FusedGlyphNet.stem(48, 80),
            ResidualBlock(80),
            nn.Flatten(),
            nn.Linear(80 * 9, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, CLASSES),
        )

    def forward(self, x):
        x = x.float() / 255.0
        ink, rgb = x[:, :1], x[:, 1:]
        # The image branch keeps the unsliced silhouette and both gradient
        # axes. Permuting RGB or inverting the entire skin preserves them.
        core = rgb[:, :, 4:-4, 4:-4]
        diff = rgb - core.mean((2, 3), keepdim=True)
        magnitude = diff.square().sum(1, keepdim=True).clamp_min(1.0e-7).sqrt()
        inv = (
            magnitude[:, :, 4:-4, 4:-4]
            .square()
            .mean((2, 3), keepdim=True)
            .clamp_min(0.0009)
            .rsqrt()
        )
        tone = (magnitude * inv).clamp_max(4.0)
        dy = nn.functional.pad(tone[:, :, 2:] - tone[:, :, :-2], (0, 0, 1, 1))
        dx = nn.functional.pad(tone[:, :, :, 2:] - tone[:, :, :, :-2], (1, 1, 0, 0))
        detail = self.strokes(torch.cat((tone, dx, dy), dim=1))
        return self.head(torch.cat((self.mask(ink), detail), dim=1))


@lru_cache(maxsize=1)
def _weights(path):
    blob = torch.load(path, weights_only=True, map_location="cpu")
    if blob["schema"] != SCHEMA:
        raise ValueError("incompatible glyph model")
    return blob


@lru_cache(maxsize=1)
def load():
    if not WEIGHTS.is_file():
        return None
    blob = _weights(WEIGHTS)
    nets = [GlyphNet(1), GlyphNet(3)]
    for model, state in zip(nets, blob["models"], strict=True):
        model.load_state_dict(state)
        model.eval()
    return nets, blob["thresholds"]


@lru_cache(maxsize=1)
def previous_rgb():
    if not WEIGHTS.is_file():
        return None
    blob = _weights(WEIGHTS)
    if "previous_rgb" not in blob:
        return None
    model = GlyphNet(3)
    model.load_state_dict(blob["previous_rgb"])
    return model.eval()


@lru_cache(maxsize=1)
def fused():
    if not WEIGHTS.is_file():
        return None
    blob = _weights(WEIGHTS)
    if "fused" not in blob:
        return None
    model = FusedGlyphNet()
    model.load_state_dict(blob["fused"])
    return model.eval()


@lru_cache(maxsize=1)
def contrast():
    if not WEIGHTS.is_file():
        return None
    blob = _weights(WEIGHTS)
    if "contrast" not in blob:
        return None
    model = ContrastNet()
    model.load_state_dict(blob["contrast"])
    return model.eval()


@torch.inference_mode()
def scores(inks, tiles):
    loaded = load()
    if not inks or loaded is None:
        return None
    models, _ = loaded
    inputs = (
        torch.from_numpy(np.stack(inks))[:, None],
        torch.from_numpy(np.stack([tile_rgb(t) for t in tiles])).permute(0, 3, 1, 2),
    )
    return [model(x).softmax(1).numpy() for model, x in zip(models, inputs)]


@torch.inference_mode()
def registered_flag(ink, tile):
    """Second opinion on an unclassified mark on a verified, closed face."""
    if load() is None or fused() is None or contrast() is None or not ink.any():
        return False
    strokes = torch.from_numpy(ink)[None, None]
    rgb = torch.from_numpy(tile_rgb(tile))[None].permute(0, 3, 1, 2)
    mask, _ = load()[0]
    if mask(strokes).softmax(1)[0, FLAG_CLASS].item() < 0.999:
        return False
    pair = torch.cat((strokes, rgb), 1)
    return all(
        model(pair).softmax(1)[0, FLAG_CLASS].item() >= 0.9995 for model in (fused(), contrast())
    )


@torch.inference_mode()
def repeated_votes(groups, ink, crop):
    """Restricted proposals for identical registered numerals on a single board.

    Repetition is a check on rendering consistency. It does not turn several
    copies of one uncertain neural output into independent votes.
    """
    from collections import defaultdict

    from .tile_surfaces import interior
    from .tile_vision import classify, observe

    if (
        not groups
        or load() is None
        or any(net is None for net in (previous_rgb(), fused(), contrast()))
    ):
        return {}
    templates = defaultdict(list)
    for p, template in groups.items():
        templates[template].append(p)
    templates = {
        k: v
        for k, v in templates.items()
        if len(v) >= 3 and len({p[0] for p in v}) >= 2 and len({p[1] for p in v}) >= 2
    }
    if not templates:
        return {}
    positions = [p for cells in templates.values() for p in cells]
    ids = {p: i for i, p in enumerate(positions)}
    images = [crop(*p) for p in positions]
    symbols = np.stack([np.frombuffer(ink[p], np.uint8).reshape(SIZE, SIZE) for p in positions])
    masks = torch.from_numpy(symbols)[:, None]
    rgb = torch.from_numpy(np.stack([tile_rgb(im) for im in images])).permute(0, 3, 1, 2)
    pair = torch.cat((masks, rgb), 1)
    raw = [observe(interior(im))[1] for im in images]
    direct = np.asarray(
        classify([x if x is not None else np.zeros((SIZE, SIZE), np.uint8) for x in raw])
    )
    readers = (load_classifier(), *load()[0], previous_rgb(), fused(), contrast())
    inputs = (masks.float() / 255, masks, rgb, rgb, pair, pair)
    scores = np.stack(
        [net(x).softmax(1).numpy()[:, :OTHER] for net, x in zip(readers, inputs, strict=True)], 1
    )
    proposals = {}
    for cells in templates.values():
        index = [ids[p] for p in cells]
        n = int(scores[index, 4].mean(0).argmax())
        # Never override a competing digit, a possible seven, or a mark
        # with less evidence on its native crop.
        if not 1 <= n <= 6 or np.any((direct[index] != OTHER) & (direct[index] != n)):
            continue
        values = scores[index, :, n]
        legacy, stroke, color, prior, joint, edge = values.min(0)
        agreement = (values >= 0.84).all() and (values >= 0.96).sum(1).min() >= 3
        native = (
            (direct[index] == n).all()
            and min(legacy, joint) >= 0.90
            and min(stroke, color, edge) >= 0.50
        )
        anchored = (
            min(legacy, joint) >= 0.995
            and color >= 0.90
            and min(prior, edge) >= 0.60
            and stroke >= 0.25
        )
        if agreement or native or anchored:
            proposals.update(dict.fromkeys(cells, n))
    return proposals


def decide(strokes, colors, legacy, thresholds, auxiliary=None):
    """Check agreement before proposing a provisional digit for the CSP."""
    choices = []
    for i, (stroke, colour, original) in enumerate(zip(strokes, colors, legacy, strict=True)):
        n = int(stroke.argmax())
        if not 1 <= n <= 8:
            choices.append(None)
            continue
        paired = (
            n == colour.argmax()
            and min(stroke[n], colour[n]) >= thresholds[n]
            and (
                original[n] >= 0.70
                or (
                    auxiliary is not None
                    and original[n] >= 0.15
                    and min(colour[n], auxiliary[i, n]) >= 0.9995
                )
            )
        )
        # Low-resolution color crops sometimes straddle two classes. Only a
        # confident independent RGB reader and both stroke readers can rescue one.
        corroborated = (
            auxiliary is not None
            and original[n] >= 0.90
            and stroke[n] >= 0.999
            and colour[n] >= 0.20
            and auxiliary[i, n] >= 0.99
        )
        choices.append(n if paired or corroborated else None)
    return choices


def supported(stroke, rgb):
    return (np.maximum(stroke, rgb) >= 0.9995) & (np.minimum(stroke, rgb) >= 0.10)


def two_counters(ink):
    """Two separate enclosed spaces, one above the other, at several thresholds."""
    witnesses = 0
    for level in (48, 72, 96, 120, 144, 168):
        _, _, stats, centers = cv2.connectedComponentsWithStats(
            np.uint8(ink < level), connectivity=4
        )
        holes = sorted(
            (cy, cx)
            for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:])
            if x > 0 and y > 0 and x + w < ink.shape[1] and y + h < ink.shape[0] and area >= 3
        )
        if len(holes) == 2:
            (top, x1), (bottom, x2) = holes
            if top < SIZE / 2 < bottom and bottom - top >= 4 and abs(x1 - x2) <= 4:
                witnesses += 1
        if witnesses >= 2:
            return True
    return False


def descending_seven(ink):
    """Wide cap plus a stem descending from the right, unlike a hook and dot."""
    mask = ink >= 84
    y, x = np.where(mask)
    if len(y) < 24:
        return False
    glyph = mask[y.min() : y.max() + 1, x.min() : x.max() + 1]
    h, w = glyph.shape
    if h < 10 or w < 7 or glyph[: h // 4].mean(1).max() < 0.82:
        return False
    stem = glyph[2 * h // 5 :]
    if (stem.sum(1) == 0).any():
        return False
    centers = np.array([np.flatnonzero(row).mean() for row in stem])
    k = max(2, len(stem) // 4)
    straight = (
        centers[:k].mean() > 0.57 * w
        and centers[-k:].mean() < 0.48 * w
        and centers[:k].mean() - centers[-k:].mean() > 0.24 * w
        and np.mean(np.diff(centers) <= 0.5) >= 0.75
    )
    # In a small sans-serif seven, the diagonal can already be near
    # the middle by 40% of its height. Verify the entire slope below
    # the cap. A one with a foot cannot have this uninterrupted stroke.
    body = glyph[3 * h // 10 :]
    lengths = body.sum(1)
    if lengths.min() == 0 or lengths.max() > 0.60 * w:
        return straight
    start = body.argmax(1)
    end = w - body[:, ::-1].argmax(1)
    mid = (start + end) / 2
    return straight or bool(
        np.all(end - start == lengths)
        and mid[0] > 0.58 * w
        and mid[-1] < 0.40 * w
        and mid[0] - mid[-1] > 0.28 * w
        and np.max(np.diff(mid)) <= 1.0
        and np.ptp(mid[:2]) < w * 0.15
    )


def serif_one(ink):
    """Check the two ledges and the straight shared stem of a tiny serif 1."""
    mask = ink >= 115
    y, x = np.where(mask)
    if not len(y):
        return False
    face = mask[y.min() : y.max() + 1, x.min() : x.max() + 1]
    h, w = face.shape
    if min(h, w) < 8 or not face.any(1).all():
        return False
    middle = face[h // 4 : 3 * h // 4]
    width = middle.sum(1)
    return bool(
        0.20 * w <= width.min()
        and width.max() <= 0.70 * w
        and middle.all(0).sum() >= 0.8 * width.max()
        and face[: h // 4].sum(1).max() >= 0.72 * w
        and face[-h // 4 :].sum(1).max() >= 0.9 * w
    )


def stepped_one(ink):
    """Very small serif numerals can have a four-pixel-high stepped cap."""
    mask = ink >= 115
    y, x = np.where(mask)
    if not len(y):
        return False
    glyph = mask[y.min() : y.max() + 1, x.min() : x.max() + 1]
    h, w = glyph.shape
    if min(w, h) < 8 or not glyph.any(1).all():
        return False
    stem = glyph[2 * h // 5 : 3 * h // 4]
    ends = stem.all(0)
    return bool(
        0.26 * w <= ends.sum() <= 0.59 * w
        and np.array_equal(stem.any(0), ends)
        and abs(np.flatnonzero(ends).mean() - (w - 1) / 2) < 0.12 * w
        and ends[w // 2]
        and glyph[0].sum() < 0.43 * w
        and glyph[: 2 * h // 5].sum(1).max() >= 0.71 * w
        and glyph[-h // 5 :].all(0).sum() >= 0.90 * w
    )


def review(
    inks,
    labels,
    stroke,
    rgb,
    legacy,
    thresholds,
    auxiliary=None,
    joint=None,
    edge=None,
    open_surfaces=None,
):
    """Separate trusted reads from new digits that need an integer feasibility check."""
    pending = decide(stroke, rgb, legacy, thresholds, auxiliary)
    accepted = np.asarray(labels, dtype=np.int64).copy()
    area = (np.asarray(inks) >= 80).mean(axis=(1, 2))
    for i, old in enumerate(labels):
        if old != OTHER:
            pending[i] = None
        if 1 <= old <= 8 and not supported(stroke[i, old], rgb[i, old]):
            accepted[i] = OTHER
        if auxiliary is not None and joint is not None:
            a, b, c, f = stroke[i, 7], rgb[i, 7], auxiliary[i, 7], joint[i, 7]
            # A strongly corroborated seven can recover from a weak older
            # contour model, even when this is the only open cell on the board.
            seven = (
                (f >= 0.9995 and min(a, b) >= 0.15 and max(a, b) >= 0.75 and c >= 0.10)
                or (f >= 0.98 and min(a, b) >= 0.999 and c >= 0.99)
                or (f >= 0.98 and min(b, c) >= 0.999 and a >= 0.80)
                or (
                    old == 7
                    and f >= 0.98
                    and a >= 0.99
                    and b >= 0.50
                    and c >= 0.90
                    and legacy[i, 7] >= 0.999
                    and descending_seven(inks[i])
                )
            )
            if seven and 0.035 <= area[i] <= 0.70:
                if old != 7:
                    accepted[i] = OTHER
                    pending[i] = 7
                else:
                    accepted[i] = 7
            elif old == 7 or pending[i] == 7:
                accepted[i], pending[i] = OTHER, None
            if (
                old in (OTHER, 8)
                and accepted[i] == OTHER
                and pending[i] is None
                and min(rgb[i, 8], auxiliary[i, 8]) >= 0.9995
                and stroke[i, 8] >= 0.95
                and legacy[i, 8] >= 0.80
                and joint[i, 8] >= 0.9
                and two_counters(inks[i])
            ):
                pending[i] = 8
        if not 0.035 <= area[i] <= 0.70:
            pending[i] = None
    if edge is not None and auxiliary is not None and joint is not None:
        earlier = np.asarray([a if b is None else b for a, b in zip(accepted, pending)])
        # The six views share pixels. Treat their clipped log odds as a
        # ranking score calibrated on held-out glyphs, never a probability.
        n = joint.argmax(1)
        rows = np.arange(len(n))
        col = n.clip(max=OTHER)
        votes = np.stack(
            [a[rows, col] for a in (stroke, rgb, auxiliary, joint, edge, legacy)], axis=1
        )
        bounded = np.clip(votes, 1e-6, 1.0 - 1e-6)
        odds = np.clip(np.log(bounded / (1.0 - bounded)), -10.0, 10.0)
        score = np.average(odds, axis=1, weights=[1.0, 1.0, 0.7, 1.4, 1.1, 0.4])
        for i, digit in enumerate(n):
            old = pending[i] if pending[i] is not None else accepted[i]
            a, b, c, f, g, base = votes[i]
            sized = 0.035 <= area[i] <= 0.70
            matched = old == digit and f >= 0.95 and g >= 0.90
            recovered = sized and a >= 0.70 and b >= 0.60 and c >= 0.55 and min(f, g) >= 0.99
            if digit == 7:
                shaped = (
                    old == 7
                    and base >= 0.999
                    and a >= 0.998
                    and min(b, c) >= 0.70
                    and f >= 0.99
                    and g >= 0.95
                    and descending_seven(inks[i])
                )
                ok = sized and (
                    shaped or (min(f, g) >= 0.99 and a >= 0.60 and b >= 0.30 and c >= 0.20)
                )
            elif (
                digit == 1
                and old == 1
                and sized
                and (
                    (min(a, base) >= 0.999 and min(b, c) >= 0.96 and min(f, g) >= 0.98)
                    or (min(a, b, base) >= 0.995 and c >= 0.35 and f >= 0.95 and g >= 0.90)
                )
                and serif_one(inks[i])
            ):
                ok = True
            else:
                ok = 1 <= digit <= 8 and score[i] >= 7.0 and (matched or recovered)
            if ok and accepted[i] != digit:
                # A changed proposal still has to pass the board equations.
                accepted[i], pending[i] = OTHER, int(digit)
            elif not ok and 1 <= old <= 8:
                accepted[i], pending[i] = OTHER, None
        if open_surfaces is not None:
            # An independently identified open face can have a very
            # different RGB distribution from a complete square crop.
            # Keep any recovery provisional for the integer check. The
            # seven has a stricter gate and cannot bypass it here.
            confirmed = np.bincount(accepted, minlength=CLASSES)
            for i, previous in enumerate(earlier):
                if (
                    labels[i] == 1
                    and accepted[i] == OTHER
                    and pending[i] is None
                    and open_surfaces[i]
                    and legacy[i, 1] >= 0.9999
                    and stroke[i, 1] >= 0.997
                    and min(rgb[i, 1], auxiliary[i, 1]) >= 0.99
                    and joint[i, 1] >= 0.9995
                    and edge[i, 1] >= 0.80
                    and stepped_one(inks[i])
                ):
                    pending[i] = 1
                    continue
                if (
                    accepted[i] != OTHER
                    or pending[i] is not None
                    or not 1 <= previous <= 8
                    or previous == 7
                ):
                    continue
                d = int(previous)
                f, g = joint[i, d], edge[i, d]
                paired = f >= 0.95 and g >= 0.80 and max(f, g) >= 0.99
                repeated = (
                    confirmed[d] >= 2
                    and g >= 0.98
                    and f >= 0.20
                    and min(legacy[i, d], rgb[i, d]) >= 0.995
                    and min(stroke[i, d], auxiliary[i, d]) >= 0.90
                )
                if (open_surfaces[i] and paired) or repeated:
                    pending[i] = d
    return accepted.tolist(), pending


def _matches_repeats(i, digit, inks, images, accepted):
    """Compare foreground pigment and shape to signed-off marks in this frame."""
    rows = np.flatnonzero(np.asarray(accepted) == digit)
    if len(rows) < 2:
        return False

    def pigment(j):
        tile = images[j][4:-4, 4:-4].astype(np.float32)
        border = np.concatenate([tile[0], tile[-1], tile[1:-1, 0], tile[1:-1, -1]])
        residual = tile - np.median(border, axis=0)
        power = (residual**2).sum(axis=2)
        return (residual * power[:, :, None]).sum((0, 1)) / max(1.0, power.sum())

    current = pigment(i)
    strength = np.linalg.norm(current)
    if strength < 16:
        return False
    marked = inks[i] > 104
    peers = np.stack([inks[j] for j in rows]) > 104
    overlap = 2 * (peers & marked).sum((1, 2)) / (marked.sum() + peers.sum((1, 2))).clip(1)
    matches = 0
    for j in np.argsort(-overlap)[:16]:
        if overlap[j] < (0.84 if not matches else 0.72):
            break
        other = pigment(rows[j])
        power = np.linalg.norm(other)
        if (
            0.55 * strength <= power <= 1.8 * strength
            and current @ other >= 0.97 * power * strength
        ):
            matches += 1
            if matches >= 2:
                return True
    return False


@torch.inference_mode()
def numeral_family(inks, tiles):
    """Verify the class of a mark without committing to a specific digit."""
    if not inks or load() is None or fused() is None or contrast() is None:
        return False
    ink = torch.from_numpy(np.stack(inks))[:, None]
    rgb = torch.from_numpy(np.stack([tile_rgb(t) for t in tiles])).permute(0, 3, 1, 2)
    both = torch.cat((ink, rgb), 1)
    readers, _ = load()
    for model, batch in zip((*readers, fused(), contrast()), (ink, rgb, both, both), strict=True):
        mass = model(batch).softmax(1)[:, 1:9].sum(1)
        if not (mass >= 0.99).all().item():
            return False
    return True


@torch.inference_mode()
def read_marks(inks, tiles, labels, *, flag_shapes=None, open_surfaces=None):
    if not inks or load() is None:
        return list(labels), [None] * len(labels)
    (stroke_net, rgb_net), thresholds = load()
    # Classic boards can contain hundreds of copies of just a few glyphs.
    # Memoize byte-identical inputs only within this one capture.
    table, first, ids = {}, [], []
    images = [tile_rgb(t) for t in tiles]
    for i, (mask, rgb) in enumerate(zip(inks, images, strict=True)):
        key = mask.tobytes(), rgb.tobytes()
        if key not in table:
            table[key] = len(first)
            first.append(i)
        ids.append(table[key])
    ink = torch.from_numpy(np.stack([inks[i] for i in first]))[:, None]
    rgb = torch.from_numpy(np.stack([images[i] for i in first])).permute(0, 3, 1, 2)
    both = torch.cat((ink, rgb), dim=1)

    def run(model, batch):
        if model is None:
            return None
        return torch.cat([model(x).softmax(1) for x in batch.split(384)]).numpy()[ids]

    stroke = run(stroke_net, ink)
    colour = run(rgb_net, rgb)
    legacy = run(load_classifier(), ink.float() / 255)
    auxiliary = run(previous_rgb(), rgb)
    joint = run(fused(), both)
    edge = run(contrast(), both)
    accepted, pending = review(
        inks, labels, stroke, colour, legacy, thresholds, auxiliary, joint, edge, open_surfaces
    )
    if (
        open_surfaces is not None
        and edge is not None
        and auxiliary is not None
        and joint is not None
    ):
        for i, registered in enumerate(open_surfaces):
            if not registered or accepted[i] != OTHER or pending[i] is not None:
                continue
            d = int(colour[i].argmax())
            if (
                1 <= d <= 6
                and min(stroke[i, d], legacy[i, d], auxiliary[i, d]) >= 0.93
                and colour[i, d] >= 0.995
                and edge[i, d] >= 0.97
                and joint[i, d] >= 0.4
                and _matches_repeats(i, d, inks, images, accepted)
            ):
                # Do not count recovered marks as new reference examples.
                pending[i] = d
    if flag_shapes is not None and auxiliary is not None:
        for i, shape in enumerate(flag_shapes):
            if (
                shape
                and accepted[i] == OTHER
                and pending[i] is None
                and (
                    stroke[i, FLAG_CLASS] >= 0.75
                    or (
                        stroke[i, FLAG_CLASS] >= 0.60
                        and edge is not None
                        and joint is not None
                        and min(edge[i, FLAG_CLASS], joint[i, FLAG_CLASS]) >= 0.9995
                    )
                )
                and min(colour[i, FLAG_CLASS], auxiliary[i, FLAG_CLASS]) >= 0.99
            ):
                accepted[i] = FLAG_CLASS
    return accepted, pending


@torch.inference_mode()
def match_proved_ink(evidence, proofs, crop):
    """Transfer only near-identical antialias phases of an established digit.

    The anchor requires repeated integer-certified examples. Both learned
    views and the actual pigment must corroborate the match.
    """
    from collections import Counter

    repeats = Counter(proofs.values())
    anchors = [p for p, d in proofs.items() if 1 <= d <= 8 and repeats[d] >= 2]
    unresolved = [p for p in evidence if p not in proofs]
    if not anchors or not unresolved:
        return {}

    def ink(p):
        return np.frombuffer(evidence[p], np.uint8).reshape(SIZE, SIZE)

    def pigment(p):
        tile = crop(*p)
        y, x = max(1, tile.shape[0] // 6), max(1, tile.shape[1] // 6)
        face = tile[y:-y, x:-x].reshape(-1, 3).astype(np.int16)
        residual = face - np.median(face, axis=0)
        dist = np.linalg.norm(residual, axis=1)
        # Subpixel text can use different RGB weights at an edge. Integrate
        # the foreground instead of comparing individual darkest pixels.
        return np.average(residual, axis=0, weights=dist**2 + 1e-8)

    def same_ink(p, q):
        a, b = pigment(p), pigment(q)
        left, right = np.linalg.norm(a), np.linalg.norm(b)
        return (
            min(left, right) >= max(12.0, 0.75 * max(left, right)) and a @ b >= 0.985 * left * right
        )

    views = scores([ink(p) for p in unresolved], [crop(*p) for p in unresolved])
    if views is None:
        return {}
    out = {}
    legacy = load_classifier()(
        torch.from_numpy(np.stack([ink(p) for p in unresolved]))[:, None].float() / 255
    )
    for p, stroke, rgb, original in zip(unresolved, *views, legacy.softmax(1).numpy(), strict=True):
        near = []
        for q in anchors:
            diff = np.abs(ink(q).astype(int) - ink(p))
            if diff.mean() < 2 and np.array_equal(ink(q) >= 128, ink(p) >= 128) and same_ink(p, q):
                near.append(q)
        if len(near) < 2 or len({proofs[q] for q in near}) != 1:
            continue
        d = proofs[near[0]]
        if min(stroke[d], rgb[d]) >= 0.9 or (
            original[d] >= 0.95 and rgb[d] >= 0.65 and stroke[d] >= 0.20
        ):
            out[p] = d
    return out
