"""Generate center crops with the aspect ratios and subpixel phases of polygon tiles."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ms.tile_expert import tile_rgb
from ms.tile_vision import SIZE, observe

from .glyph_data import bank, palette
from .polygon_train import digits


def generate(args):
    cv2.setNumThreads(1)
    output = args.folder / "orientations"
    output.mkdir(exist_ok=True)
    spec = dict(seed=args.seed, count=args.count)
    path = output / "config.json"
    if path.exists() and json.loads(path.read_bytes()) != spec:
        raise ValueError("different polygon augmentation settings")
    path.write_text(json.dumps(spec), encoding="ascii")
    faces = {}
    for source in ("train", "extra", "variants"):
        single = bank(source)
        for n in range(1, 9):
            faces.setdefault(n, []).extend(single[n])
        for n, items in digits(source).items():
            faces.setdefault(n, []).extend(items)
        faces.setdefault(16, []).extend(single[12])
        faces.setdefault(14, []).extend(single[11])
    mix = [*range(1, 13)] * 3 + [1] * 4 + [7, 8, 10, 11, 11, 12, 14, 14, 16]
    for first in range(0, args.count, 5000):
        path = output / f"tiles-{first:07}.npz"
        if path.exists():
            continue
        rng = np.random.default_rng([args.seed, first])
        records = []
        for label in rng.choice(mix, min(5000, args.count - first)):
            g = faces[label]
            glyph = g[int(rng.integers(len(g)))]
            box = cv2.boundingRect(np.uint8(glyph >= 56))
            x, y, w, h = box
            if not min(w, h):
                raise ValueError("empty glyph")
            glyph = glyph[y : y + h, x : x + w]
            if rng.random() < 0.22:
                glyph = cv2.dilate(glyph, np.ones((2, 2), np.uint8))
            width = int(rng.integers(14, 35))
            height = round(width * rng.uniform(0.79, 1.24))
            scale = min(height * rng.uniform(0.41, 0.74) / h, width * rng.uniform(0.60, 0.91) / w)
            dx = round(width * 3 / 2) - round(w * scale * 3 / 2) + int(rng.integers(-4, 5))
            dy = round(height * 3 / 2) - round(h * scale * 3 / 2) + int(rng.integers(-4, 5))
            mat = np.float32([[scale * 3, 0, dx], [0, scale * 3, dy]])
            ink = cv2.warpAffine(glyph, mat, (width * 3, height * 3), flags=cv2.INTER_LINEAR)
            alpha = (
                cv2.resize(ink, (width, height), interpolation=cv2.INTER_AREA)[..., None] / 255.0
            )
            bg, fg = palette(int(rng.integers(1, 9)), rng)
            tile = np.uint8(np.clip(bg + (fg - bg) * alpha, 0, 255))
            _, mask = observe(tile)
            records.append(
                (np.zeros((SIZE, SIZE), np.uint8) if mask is None else mask, tile_rgb(tile), label)
            )
        inks, images, labels = zip(*records)
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f, ink=np.stack(inks), rgb=np.stack(images), labels=np.asarray(labels, np.int64)
            )
        path.with_suffix(".tmp").replace(path)
        print(first + len(records), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=7_406_501)
    p.add_argument("--count", type=int, default=185000)
    generate(p.parse_args())
