"""Test classic canvas reads against known sprite indices under rasterization.
Reads the user's existing local template cache. Never fetches or exports artwork.
"""

import argparse
import base64
import io
import json
import os
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ms.board import COVERED, FLAG, Unreadable
from ms.web_vision import Layout, Sprites, decode

SCALES = (0.5, 0.625, 0.67, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.375, 1.5, 1.75, 2.0, 2.5, 3.0)
MODES = (cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA, cv2.INTER_NEAREST)
LABELS = [0, 1, 2, 3, 4, 5, 6, 7, 8, COVERED, FLAG]


def local_sprites():
    path = (
        Path(os.getenv("LOCALAPPDATA", Path.home() / ".cache")) / "Mineswift/classic-sprites-v1.txt"
    )
    data = path.read_bytes()
    images = {}
    for group, idx, encoded in re.findall(
        rb'(sgf|bgf|fgf|dgf)\[(\d+)\](?:\.src)?="data:img/gif;base64,([^"]+)"', data
    ):
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            images[group, int(idx)] = np.asarray(image.convert("RGB"))
    return Sprites(data), images


def boards(images, seed, scales=SCALES, modes=MODES, phases=4, shape=(16, 30)):
    rows, cols = shape
    rng = np.random.default_rng(seed)
    # Each crop contains every digit many times. This is a recognition test,
    # not a solvable game. The counter and face are independent targets.
    labels = np.resize(LABELS, rows * cols)
    rng.shuffle(labels)
    labels = labels.reshape(rows, cols)
    width, height = cols * 25 + 4, rows * 25 + 4
    grid = np.full((height, width, 3), 141, np.uint8)
    for r, c in np.ndindex(labels.shape):
        val = labels[r, c]
        key = (b"bgf", val) if val >= 0 else (b"sgf", int(val == FLAG))
        grid[2 + r * 25 : 27 + r * 25, 2 + c * 25 : 27 + c * 25] = images[key]
    face = np.full((25, 25, 3), 195, np.uint8)
    face[2:23, 2:23] = images[b"fgf", 0]
    counter = np.concatenate([images[b"dgf", i] for i in (0, 1, 7)], axis=1)
    for scale in scales:
        for mode in modes:
            for phase in range(phases):
                # The visible bitmap is rasterized at rounded physical bounds.
                # UI Automation can report outward-enclosing edges one pixel away.
                fx, fy = rng.random(2)
                w = round(width * scale + fx) - round(fx)
                h = round(height * scale + fy) - round(fy)
                sx, sy = ((phase >> 1) & 1, phase & 1)
                extra_x = 0 if phase == 0 else 1 if phase < 3 else 2
                extra_y = 0 if phase == 0 else 1 if phase < 3 else 2
                top = round(38 * scale)
                ff, cw, ch = round(25 * scale), round(39 * scale), round(23 * scale)
                cx = (w - ff) // 2
                layout = Layout(
                    (0, top, w + extra_x, top + h + extra_y), (cx, 0, cx + ff, ff), (0, 0, cw, ch)
                )
                screen = np.full((top + h + extra_y, w + extra_x, 3), 155, np.uint8)
                screen[:ff, cx : cx + ff] = cv2.resize(face, (ff, ff), interpolation=mode)
                screen[:ch, :cw] = cv2.resize(counter, (cw, ch), interpolation=mode)
                screen[top + sy : top + sy + h, sx : sx + w] = cv2.resize(
                    grid, (w, h), interpolation=mode
                )
                yield (scale, mode, phase), labels, layout, Image.fromarray(screen)


def indicators(sprites, images, scales=SCALES):
    status = ("playing", "won", "lost")
    face_stats, digits = Counter(), Counter()
    for scale in scales:
        for mode in MODES:
            side = round(25 * scale)
            for n in range(3):
                face = np.full((25, 25, 3), 195, np.uint8)
                face[2:23, 2:23] = images[b"fgf", n]
                rgb = cv2.resize(face, (side, side), interpolation=mode)
                label = sprites.faces.projected(Image.fromarray(rgb), pad=2)
                state = (
                    "correct" if label == [status[n]] else "rejected" if label is None else "wrong"
                )
                face_stats[state] += 1
            for n in range(10):
                sequence = [n, (n + 3) % 10, (n + 7) % 10]
                counter = np.concatenate([images[b"dgf", i] for i in sequence], axis=1)
                rgb = cv2.resize(
                    counter, (round(39 * scale), round(23 * scale)), interpolation=mode
                )
                seen = sprites.digits.projected(Image.fromarray(rgb), 3)
                state = "correct" if seen == sequence else "rejected" if seen is None else "wrong"
                digits[state] += 1
    return {"faces": face_stats, "counters": digits}


def report(seed, phases, scales=SCALES):
    sprites, images = local_sprites()
    totals = Counter()
    groups = {}
    examples = {}
    by_scale = {}
    for tag, labels, layout, image in boards(images, seed, scales=scales, phases=phases):
        scale = str(tag[0])
        counts = by_scale.setdefault(scale, Counter())
        counts["boards"] += 1
        try:
            frame = decode(image, layout, sprites)
        except Unreadable as exc:
            counts["rejected"] += 1
            examples.setdefault(scale, str(exc))
        else:
            if (
                frame.board is not None
                and frame.board.mines_left == 17
                and np.array_equal(frame.board.cells, labels)
            ):
                counts["perfect"] += 1
                continue
            counts["wrong_boards"] += 1
        for r, c in np.ndindex(labels.shape):
            tile = image.crop(layout.tile_box((r, c)))
            expected = int(labels[r, c])
            state = groups.setdefault(str(expected), Counter())
            try:
                actual = sprites.tiles.read(tile)
            except Unreadable:
                actual = (
                    sprites.tiles.raster_match(tile, layout, (r, c))
                    if hasattr(sprites.tiles, "raster_match")
                    else None
                )
            if actual is None:
                state["rejected"] += 1
            else:
                if actual != expected:
                    state["wrong"] += 1
                    state[f"as_{actual}"] += 1
                else:
                    state["correct"] += 1
    for counts in by_scale.values():
        totals.update(counts)
    # Completed boards contribute correct reads of every label.
    per_board = Counter(map(str, labels.ravel().tolist()))
    for k, v in per_board.items():
        groups.setdefault(k, Counter())["correct"] += totals["perfect"] * v
    hud = indicators(sprites, images, scales) if hasattr(sprites.faces, "projected") else None
    return dict(
        seed=seed,
        phases=phases,
        totals=totals,
        by_scale=by_scale,
        by_label=groups,
        projections=hud,
        examples=examples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=7_400_001)
    parser.add_argument("--phases", type=int, default=4)
    parser.add_argument("--scales", type=float, nargs="+", default=SCALES)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = report(args.seed, args.phases, args.scales)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(result["totals"], result["by_label"])
