"""Paired evaluation on disjoint font families, skin recipes and board seeds."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.benchmark_tile_skins import read_board
from experiments.small_board_screens import screens
from ms import tile_vision
from ms.board import Unreadable
from ms.desktop_grid import DesktopReader
from ms.web_vision import GridLayout


def fitted_read(pixels, cells, total):
    """Production binding from the board rectangle and dimensions alone."""
    h, w = pixels.shape[:2]
    try:
        reader = DesktopReader(pixels, cells.shape, None, total)
        frame = reader.decode(pixels, GridLayout((0, 0, w, h), *cells.shape))
    except Unreadable:
        return "rejected"
    return "exact" if frame.board is not None and np.array_equal(frame.board.cells, cells) else "wrong"


def summary(boards):
    return {"boards": len(boards), "known_grid": dict(Counter(b["board"] for b in boards)),
            "fitted_grid": dict(Counter(b["fitted_grid"] for b in boards)),
            "digits": {key: sum(b[key] for b in boards) for key in ("correct", "wrong", "rejected")},
            "flags": {key: sum(b["flag"][key] for b in boards) for key in ("correct", "wrong", "rejected")}}


def compare(baseline, weights, seed, caldera=None):
    # Render once. Both checkpoints receive exactly the same RGB arrays, including
    # subpixel rasterisation, checkerboard parity, flags and blank surfaces.
    if caldera:
        from experiments.caldera_screens import REVISION, cover_probe, screens as caldera_screens
        frames = list(caldera_screens(caldera, seed))
        source = "https://github.com/platret/caldera-minesweeper/tree/" + REVISION
    else:
        frames = list(screens(False, 0, seed))
        source = "small_board_screens.TEST_SKINS"
    digest = sha256()
    for pixels, cells, _, _ in frames:
        digest.update(pixels.tobytes())
        digest.update(cells.tobytes())
    report = {"seed": seed, "source": source, "chrome": frames[0][3]["chrome"],
              "pixels_and_labels_sha256": digest.hexdigest()}
    if caldera:
        report["unmarked_cover_probe"] = cover_probe(frames)
    for name, path in (("before_training", baseline), ("after_training", weights)):
        tile_vision.WEIGHTS = path
        tile_vision.load_classifier.cache_clear()
        cases = []
        for pixels, cells, total, info in frames:
            result, _ = read_board(pixels, cells, total)
            cases.append({**{k: info[k] for k in ("font", "pitch", "skin", "layout_seed")}, **result,
                          "fitted_grid": fitted_read(pixels, cells, total)})
        stats = {"weights_sha256": sha256(path.read_bytes()).hexdigest(), **summary(cases)}
        for key in ("pitch", "skin", "font"):
            stats["by_" + key] = {str(value): summary([b for b in cases if b[key] == value])
                                  for value in sorted({b[key] for b in cases})}
        report[name] = {**stats, "cases": cases}
        print(name, summary(cases), flush=True)
    old, new = (report[k]["cases"] for k in ("before_training", "after_training"))
    report["paired_known_grid"] = dict(Counter(f"{a['board']}->{b['board']}" for a, b in zip(old, new)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=tile_vision.WEIGHTS)
    parser.add_argument("--seed", type=int, default=735901)
    parser.add_argument("--caldera", type=Path, help="Evaluate a pinned third-party Caldera checkout")
    parser.add_argument("--report", type=Path, default=Path("reports/local/small-holdout.json"))
    args = parser.parse_args()
    result = compare(args.baseline, args.weights, args.seed, args.caldera)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
