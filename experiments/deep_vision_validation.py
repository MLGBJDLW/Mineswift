"""Check strict and partially masked decisions against labeled independent game screenshots."""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

from ms.board import Board, COVERED, FLAG, UNREADABLE, Unreadable
from ms.desktop_grid import DesktopReader
from ms.rule_prior import masked_move
from ms.solver import Solver, Inconsistent
from ms.web_vision import GridLayout


def evaluate(path, chroma):
    with np.load(path) as data:
        pixels, truth, total = data["p"], data["y"], int(data["n"])
    rows, cols = truth.shape
    h, w = pixels.shape[:2]
    try:
        reader = DesktopReader(
            pixels, truth.shape, None, total, partial=True, chroma=chroma
        )
        frame = reader.decode(pixels, GridLayout((0, 0, w, h), rows, cols))
    except Unreadable:
        return {"rejected": 1}
    if frame.board is None:
        return {"unexpected_terminal": 1}
    cells = frame.board.cells
    known = cells != UNREADABLE
    different = np.argwhere(known & (cells != truth))
    result = dict(
        visible=int(known.sum()),
        cells=int(cells.size),
        wrong_visible=len(different),
        partial=int(not known.all()),
        full=int(known.all() and not len(different)),
    )
    if len(different):
        result["mismatch"] = [
            (list(map(int, p)), int(cells[tuple(p)]), int(truth[tuple(p)]))
            for p in different
        ]
    if not known.all():
        # Human flags may be wrong. The oracle receives only the unobscured labels.
        visible = np.where(cells == FLAG, COVERED, cells).astype(np.int8)
        true_cells = np.where(truth == FLAG, COVERED, truth).astype(np.int8)
        try:
            move = masked_move(
                Board(rows, cols, visible, total), targets=cells == COVERED
            )
        except Inconsistent:
            result["inconsistent"] = 1
            return result
        if move:
            counts, stats = {}, {}
            Solver(max_nodes=None).measure(
                Board(rows, cols, true_cells, total),
                stats,
                mine_counts=counts,
                exact_only=True,
            )
            result.update(
                boards_with_proof=1,
                proved_cells=len(move.cells),
                incorrect_proofs=sum(
                    counts.get(p) != (0 if move.kind == "open" else stats["solutions"])
                    for p in move.cells
                ),
            )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    groups = {}
    for ch in (False, True):
        for prefix in ("c", "u", "s", "m", "b"):
            totals, errors = Counter(), {}
            for path in sorted(args.frames.glob(prefix + "[0-9]*.npz")):
                result = evaluate(path, ch)
                mismatch = result.pop("mismatch", None)
                if mismatch:
                    errors[path.stem] = mismatch
                totals.update(result)
                totals["frames"] += 1
            groups[("chroma" if ch else "gray") + "_" + prefix] = dict(
                counts=totals, errors=errors
            )
            print(prefix, ch, dict(totals), flush=True)
    args.out.write_text(json.dumps(groups, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
