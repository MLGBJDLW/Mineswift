"""Score complete boards and physical target geometry, including stopped cases."""

import json
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from ms.board import COVERED, FLAG, UNREADABLE, Board, Unreadable
from ms.desktop_grid import DesktopReader, locate_lattices
from ms.perception import GridFitError
from ms.rule_prior import masked_move
from ms.solver import Inconsistent, Solver
from ms.web_vision import GridLayout

from .evaluate_tile_surfaces import SETS


def retain(summary, values, label, observed):
    for key in [COVERED, FLAG, *range(9)]:
        target = label == key
        summary.setdefault(str(key), Counter()).update(
            total=int(target.sum()),
            correct=int((observed[target] == key).sum()),
            refused=int((observed[target] == UNREADABLE).sum()),
            incorrect=int(((observed[target] != UNREADABLE) & (observed[target] != key)).sum()),
        )
    values.update(
        frames=1,
        cells=label.size,
        exact=int(np.array_equal(observed, label)),
        read=int((observed != UNREADABLE).sum()),
        wrong=int(((observed != UNREADABLE) & (observed != label)).sum()),
    )


def inspect(pixels, shape, total, partial):
    h, w = pixels.shape[:2]
    reader = DesktopReader(pixels, shape, None, total, partial=partial, classic_colors=True)
    layout = GridLayout((0, 0, w, h), reader.rows, reader.cols)
    return reader.decode(pixels, layout)


def verify_masked(board, truth, n):
    # All reported sure steps must also be forced by the full public board,
    # with human flags still untrusted in both versions.
    cells = np.where(board.cells == FLAG, COVERED, board.cells).astype(np.int8)
    mask = Board(*cells.shape, cells, n)
    certified = masked_move(mask, budgets=[n], targets=board.cells == COVERED)
    if certified is None:
        return 0
    full = Board(*truth.shape, np.where(truth < 0, COVERED, truth).astype(np.int8), n)
    totals, counts = {}, {}
    Solver(max_nodes=None).measure(full, totals, mine_counts=counts, exact_only=True)
    required = 0 if certified.kind == "open" else totals["solutions"]
    for pos in certified.cells:
        if counts.get(pos) != required:
            raise AssertionError("proof does not survive restoration of hidden tiles")
    return len(certified.cells)


def archived(folder):
    result = {}
    for prefix, set_name in SETS.items():
        stats = Counter()
        labels = {}
        failures = {}
        paths = sorted(folder.glob(prefix + "[0-9]*.npz"))
        if len(paths) != {"b": 12, "m": 24, "c": 24, "u": 24, "s": 128}[prefix]:
            raise ValueError("incomplete archive")
        digest = sha256()
        for path in paths:
            with np.load(path) as sample:
                p, t, n = sample["p"], sample["y"], int(sample["n"])
            digest.update(p.tobytes() + t.tobytes())
            read = np.full_like(t, UNREADABLE)
            if prefix == "c":
                try:
                    inspect(p, t.shape, n, False)
                except (Unreadable, GridFitError):
                    stats["strict_rejected"] += 1
            try:
                current = inspect(p, t.shape, n, prefix == "c")
                if current.board is None:
                    failures[path.name] = current.status
                    stats["unexpected_terminal"] += 1
                else:
                    read = current.board.cells
                    if prefix == "c":
                        count = verify_masked(current.board, t, n)
                        stats.update(available=int(count > 0), guaranteed_targets=count)
                    if np.any((read != t) & (read != UNREADABLE)):
                        failures[path.name] = "wrong"
            except (Unreadable, Inconsistent, GridFitError) as exc:
                stats["rejected"] += 1
                failures[path.name] = str(exc)
            retain(labels, stats, t, read)
        result[set_name] = dict(
            counts=stats, labels=labels, sha256=digest.hexdigest(), issues=failures
        )
        print(set_name, stats, flush=True)
    return result


def window(folder):
    """Embed generated, labeled crops in neutral panels with an unrelated toolbar."""
    counts = Counter()
    issues = {}
    digest = sha256()
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as sample:
            p, t = sample["p"], sample["y"]
        h, w = p.shape[:2]
        pixels = np.full((h + 132, w + 163, 3), [237, 236, 231], np.uint8)
        pixels[:42] = [28, 31, 40]
        pixels[51:75, 67:123] = [49, 46, 78]
        pixels[92 : 92 + h, 69 : 69 + w] = p
        digest.update(p.tobytes() + t.tobytes())
        expected = (69, 92, 69 + w, 92 + h)
        detected = locate_lattices(pixels)
        counts["windows"] += 1
        if not detected:
            result = "not_found"
        elif len(detected) > 1:
            result = "ambiguous"
        elif detected[0][0] != t.shape:
            result = "wrong_shape"
        elif detected[0][1] != expected:
            result = "different_extent"
        else:
            result = "exact"
        counts[result] += 1
        if result != "exact":
            issues[path.name] = dict(issue=result, expected=expected, actual=detected)
    if not counts["windows"]:
        raise ValueError("empty reference folder")
    print(folder.name, counts, flush=True)
    return dict(counts=counts, issues=issues, sha256=digest.hexdigest())


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--windows", type=Path, nargs="+")
    args = p.parse_args()
    cv2.setNumThreads(1)
    data = {}
    if args.archive:
        data["archive"] = archived(args.archive)
    if args.windows:
        data["windows"] = {f.name: window(f) for f in args.windows}
    args.out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=int), encoding="utf8"
    )
