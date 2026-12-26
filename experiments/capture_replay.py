"""Local-only past capture audit, with no screenshots or filenames in its report.

Supply a private JSON list of {file, rows, cols, mines, playing} entries.
The playing boolean indicates whether the board is unobstructed. Optional
same-stem JSONL logs provide an independent check of earlier visible digits.
Scale testing checks consistency with the unscaled reading, not ground truth.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ms.board import Unreadable
from ms.desktop_grid import DesktopReader
from ms.solver import NEIGHBOURS
from ms.symbol_constraints import ReadingCheck
from ms.web_vision import GridLayout


def read(image, total, size=None):
    reader = DesktopReader(image, size or (None, None), None, total)
    h, w = image.shape[:2]
    actual = reader.rows, reader.cols
    frame = reader.decode(image, GridLayout((0, 0, w, h), *actual))
    if frame.board is None:
        raise Unreadable("terminal")
    ReadingCheck(NEIGHBOURS).verify(frame.board)
    return frame.board.cells


def known_digits(path, shape):
    observed = np.full(shape, -1, np.int8)
    if path.exists():
        for line in reversed(path.read_text(encoding="utf8").splitlines()):
            if not line:
                continue
            rows = json.loads(line).get("board")
            if rows and len(rows) == shape[0] and all(len(s) == shape[1] for s in rows):
                for r, row in enumerate(rows):
                    for c, digit in enumerate(row):
                        if digit in "012345678":
                            observed[r, c] = int(digit)
                break
    return observed


def resample(image, scale, kernel):
    if scale == 1:
        return image
    h, w = image.shape[:2]
    target = round(w * scale), round(h * scale)
    return cv2.resize(image, target, interpolation=kernel)


def audit(args):
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    kernel = {
        "linear": cv2.INTER_LINEAR,
        "area": cv2.INTER_AREA,
        "cubic": cv2.INTER_CUBIC,
        "nearest": cv2.INTER_NEAREST,
    }[args.kernel]
    stats = Counter()
    levels = {str(s): Counter() for s in args.scales}
    failed = {}
    originals = set()
    for index, entry in enumerate(json.loads(args.manifest.read_bytes())):
        path = args.folder / entry["file"]
        with Image.open(path) as im:
            image = np.asarray(im.convert("RGB"))
        shape = entry["rows"], entry["cols"]
        total = entry["mines"]
        playing = entry["playing"]
        key = (image.shape, sha256(image.tobytes()).digest())
        duplicate = key in originals
        originals.add(key)
        stats["captures"] += 1
        if not duplicate:
            stats["unique_playing" if playing else "unique_overlays"] += 1
        base = None
        try:
            base = read(image, total, shape)
        except Unreadable:
            pass
        if playing:
            stats["playing"] += 1
            if base is not None:
                history = known_digits(path.with_suffix(".jsonl"), shape)
                stats.update(
                    accepted=1,
                    visible_digits=int((history >= 0).sum()),
                    conflicts=int(((base != history) & (history >= 0)).sum()),
                )
            else:
                stats["rejected"] += 1
        else:
            stats.update(overlays=1, blocked=int(base is None))
        if duplicate:
            continue
        for scale in args.scales:
            outcome = levels[str(scale)]
            pixels = resample(image, scale, kernel)
            outcome["playing" if playing else "overlays"] += 1
            try:
                current = read(pixels, total, shape if args.known_size else None)
            except Unreadable as err:
                outcome["rejected" if playing else "blocked"] += 1
                if playing:
                    failed.setdefault(index, {})[scale] = str(err)
                continue
            if not playing:
                outcome["exposed"] += 1
                failed.setdefault(index, {})[scale] = "unblocked overlay"
            elif current.shape != shape:
                outcome["wrong_shape"] += 1
                failed.setdefault(index, {})[scale] = str(current.shape)
            elif base is None:
                outcome["unverified"] += 1
            elif not np.array_equal(current, base):
                outcome["disagreed"] += 1
                failed.setdefault(index, {})[scale] = dict(
                    changed=int((current != base).sum()),
                    pairs=Counter(
                        f"{int(a)}->{int(b)}"
                        for a, b in zip(base.ravel(), current.ravel())
                        if a != b
                    ),
                )
            else:
                outcome.update(consistent=1, cells=int(base.size))
        print(index, "failures", len(failed.get(index, {})), flush=True)
    totals = sum(levels.values(), Counter())
    result = dict(
        captures=stats,
        kernel=args.kernel,
        known_size=args.known_size,
        total=totals,
        scales=levels,
        failures=failed,
    )
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(stats, totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--known-size", action="store_true")
    p.add_argument("--kernel", choices=("linear", "area", "nearest", "cubic"), default="linear")
    p.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=[0.4, 0.5, 0.6, 0.67, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75],
    )
    audit(p.parse_args())
