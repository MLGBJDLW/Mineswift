"""Legal polygon-board recognition and click-center checks using independent rasterization."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ms.board import FLAG, Unreadable
from ms.engine import Config, Minefield
from ms.polygon_vision import KINDS, PolygonReader, locate_polygons
from ms.symbol_constraints import ReadingCheck
from ms.topology import neighbourhood

PALETTES = [
    ("#50858d", "#f7e7c5", "#37424b", ["#285098", "#255b38", "#a53125", "#493080"]),
    ("#58749c", "#222945", "#0a1224", ["#ffb97b", "#94def9", "#aafbb0", "#e8b7ff"]),
    ("#888888", "#ededed", "#424242", ["#303030"]),
]


def shapes(rows, cols, size, kind):
    # Define the vertices in independent lattice coordinates.
    vertical = kind in (
        "hexagonal-odd-q",
        "hexagonal-even-q",
        "triangular-left",
        "triangular-right",
    )
    for pos in np.ndindex(rows, cols):
        r, c = pos[::-1] if vertical else pos
        if kind.startswith("hexagonal"):
            offset = int((r % 2 == 1) != ("-even-" in kind))
            cx = (2 * c + 1 + offset) * size / 2
            cy = (3 * r + 2) * size / np.sqrt(12)
            points = [
                (
                    cx + size / np.sqrt(3) * np.sin(k * np.pi / 3),
                    cy - size / np.sqrt(3) * np.cos(k * np.pi / 3),
                )
                for k in range(6)
            ]
        else:
            dx = size / 2
            dy = size * np.sqrt(3) / 2
            cx = (c + 1) * dx
            ty, by = r * dy, (r + 1) * dy
            if (r + c) % 2 != int(kind in ("triangular-down", "triangular-right")):
                ty, by = by, ty
            cy = (ty + 2 * by) / 3
            points = [(cx, ty), (cx + dx, by), (cx - dx, by)]
        if vertical:
            cx, cy = cy, cx
            points = [(y, x) for x, y in points]
        yield pos, (cx, cy), points


def render(values, kind, size, font_name, palette):
    scale = 3
    polygons = list(shapes(*values.shape, scale * size, kind))
    w, h = np.max(np.array([v for _, _, points in polygons for v in points]), axis=0)
    width, height = round(w / scale), round(h / scale)
    covered, opened, line, ink = PALETTES[palette]
    image = Image.new("RGB", (width * scale, height * scale), line)
    pen = ImageDraw.Draw(image)
    font_size = round(scale * size * (0.46 if kind.startswith("hexagonal") else 0.285))
    font = ImageFont.truetype(str(Path(os.environ["WINDIR"]) / "Fonts" / font_name), font_size)
    truth = {}
    for pos, (x, y), points in polygons:
        value = int(values[pos])
        truth[pos] = x / scale, y / scale
        pen.polygon(points, fill=covered if value < 0 else opened, outline=line, width=scale)
        if value > 0:
            text = str(value)
            x1, y1, x2, y2 = font.getbbox(text)
            pen.text(
                (x - (x1 + x2) / 2, y - (y1 + y2) / 2), text, font=font, fill=ink[value % len(ink)]
            )
        if value == FLAG:
            d = font_size / 2.8
            pen.line(
                (x - d * 0.55, y - d, x - d * 0.55, y + d),
                fill="#151d25",
                width=max(2, round(d * 0.35)),
            )
            pen.polygon(
                [(x - d * 0.55, y - d), (x + d, y - d * 0.5), (x - d * 0.55, y)], fill="#ff4438"
            )
    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS)), truth


def scenario(kind, seed):
    rng = np.random.default_rng(seed)
    rule = neighbourhood(kind)
    rows, cols = 9, 14
    mines = rng.random(rows * cols) < 0.22
    pos = 4 * cols + 6
    game = Minefield(Config(rows, cols, 1), rng, offsets=rule)
    ring = game.nb[pos]
    ring = ring[ring >= 0]
    mines[pos] = False
    mines[ring] = False
    mines[rng.choice(ring, seed % len(rule) + 1, replace=False)] = True
    n = int(mines.sum())
    game = Minefield(Config(rows, cols, n), rng, offsets=rule)
    game.load(mines)
    game.click(pos)
    for cell in rng.permutation(np.flatnonzero(~mines)):
        if (game.visible >= 0).sum() >= 50:
            break
        game.click(int(cell))
    return game.observation(), n, mines


def evaluate(args):
    totals = {}
    errors = {}
    fonts = ("tahomabd.ttf", "constanb.ttf") if args.test else ("arialbd.ttf", "segoeuib.ttf")
    for kind in args.kinds:
        counts = Counter()
        labels = Counter()
        for i in range(args.count):
            seed = (7_490_000 if args.test else 7_480_000) + i
            board, total, mines = scenario(kind, seed)
            # Different pitches and a rotating ink palette at every density.
            side = (
                (32, 41, 50, 60)[(i // 3) % 4]
                if kind.startswith("hexagonal")
                else (42, 48, 60, 72)[(i // 3) % 4]
            )
            if args.flags:
                board.ravel()[np.flatnonzero(mines)[:2]] = FLAG
            pixels, centers = render(board, kind, side, fonts[(i // 12) % len(fonts)], i % 3)
            counts["boards"] += 1
            h, w = pixels.shape[:2]
            if args.locate:
                padded = np.pad(pixels, ((12, 12), (12, 12), (0, 0)), mode="constant")
                hits = locate_polygons(padded, board.shape, kind)
                if len(hits) == 1:
                    _, box = hits[0]
                    delta = tuple(int(a - b) for a, b in zip(box, (12, 12, 12 + w, 12 + h)))
                    if max(map(abs, delta)) > 3:
                        raise ValueError("wrong automatic bounds")
                    counts["located"] += 1
                    l, t, r, b = box
                    roi = padded[t:b, l:r]
                    try:
                        auto = PolygonReader(roi, board.shape, None, total, rules=kind)
                        rec = auto.decode(roi, auto.cal)
                        if rec.board is None or not np.array_equal(rec.board.cells, board):
                            counts["auto_wrong"] += 1
                            errors[f"auto-{kind}-{i}"] = dict(box_delta=delta, wrong=True)
                        else:
                            counts["auto_correct"] += 1
                    except Unreadable as exc:
                        counts["auto_rejected"] += 1
                        errors[f"auto-{kind}-{i}"] = dict(box_delta=delta, reason=str(exc))
                else:
                    errors[f"auto-{kind}-{i}"] = dict(found=len(hits))
            try:
                reader = PolygonReader(pixels, board.shape, None, total, rules=kind, partial=True)
                for pos, (x, y) in centers.items():
                    if max(abs(a - b) for a, b in zip(reader.cal.center(pos), (x, y))) > 1:
                        raise ValueError("wrong center")
                result = reader.decode(pixels, reader.cal)
                if result.board is None:
                    raise ValueError("unexpected terminal")
                cells = result.board.cells
                bad = np.argwhere(cells != board)
                known = cells != -4
                counts["read"] += int(known.sum())
                counts["wrong"] += int(((cells != board) & known).sum())
                counts["unknown"] += int((~known).sum())
                if len(bad):
                    errors[f"{kind}-{i}"] = [
                        [int(r), int(c), int(board[r, c]), int(cells[r, c])] for r, c in bad
                    ]
                    labels.update(int(board[r, c]) for r, c in bad)
                else:
                    ReadingCheck(neighbourhood(kind)).verify(result.board)
                    counts["perfect"] += 1
            except (Unreadable, ValueError) as exc:
                counts["rejected"] += 1
                errors[f"{kind}-{i}"] = str(exc)
        totals[kind] = dict(counts)
        print(kind, counts, labels, flush=True)
    args.out.write_text(
        json.dumps(dict(totals=totals, errors=errors), indent=2, ensure_ascii=False),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--locate", action="store_true")
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--flags", action="store_true")
    cv2.setNumThreads(1)
    evaluate(parser.parse_args())
