"""Four-neighbor complete games and fractional-pitch resampling of labeled captures."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import cv2
import numpy as np
from ms.board import UNREADABLE, Unreadable
from ms.desktop_grid import DesktopReader, spectral_shape
from ms.engine import BEGINNER, Minefield
from ms.opening import first_cell
from ms.solver import ORTHOGONAL
from ms.web_vision import GridLayout


def orthogonal(seed):
    from experiments.midgame_returns import frozen_actor
    from ms.verified_search import VerifiedActor
    import torch

    torch.set_num_threads(1)
    policy = VerifiedActor(frozen_actor(), seed, offsets=ORTHOGONAL)
    field = Minefield(
        BEGINNER, np.random.default_rng(seed * 1000003 + 7), offsets=ORTHOGONAL
    )
    field.click(first_cell(BEGINNER, seed, "random"))
    outcome = "stuck"
    for _ in range(300):
        if field.won:
            outcome = "win"
            break
        move = policy.act(field.board())
        if not move.cells:
            break
        for r, c in move.cells:
            i = r * BEGINNER.cols + c
            if move.kind == "flag":
                if not field.mines[i]:
                    raise AssertionError("incorrect four-neighbor flag")
                field.flag(i)
            elif field.click(i) == "boom":
                outcome = "guess" if move.kind == "guess" else "logic"
                break
        if field.exploded:
            break
    return outcome, policy.checked


def fractional():
    results = []
    for path in sorted(Path(".nexa/surface-data").glob("u*.npz")):
        with np.load(path) as f:
            p, y, n = f["p"], f["y"], int(f["n"])
        rows, cols = y.shape
        for ratio in (1.25, 1.5):
            # Include a noninteger base CSS cell width before device scaling.
            pitch = (p.shape[1] / cols + 0.5) * ratio
            w, h = round(cols * pitch), round(rows * pitch)
            img = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
            layout = GridLayout((0, 0, w, h), rows, cols)
            entry = dict(
                frame=path.stem,
                zoom=ratio,
                pitch=w / cols,
                fft=spectral_shape(img, (None, None)),
            )
            try:
                reader = DesktopReader(img, y.shape, None, n, partial=True)
                frame = reader.decode(img, layout)
                if frame.board is None:
                    entry["unexpected_terminal"] = True
                else:
                    known = frame.board.cells != UNREADABLE
                    entry.update(
                        known=int(known.sum()),
                        wrong=int(np.sum(known & (frame.board.cells != y))),
                    )
            except Unreadable:
                entry["rejected"] = True
            results.append(entry)
    return results


def main():
    from collections import Counter

    with ProcessPoolExecutor(4) as pool:
        games = list(pool.map(orthogonal, range(5840000, 5840256), chunksize=4))
    rows = fractional()
    report = dict(
        orthogonal=dict(
            seed=5840000,
            games=len(games),
            reviews=sum(r[1] for r in games),
            outcomes=Counter(r[0] for r in games),
        ),
        fractional=rows,
    )
    Path("reports/deep_variants.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(
        report["orthogonal"],
        dict(
            frames=len(rows),
            accepted=sum("known" in r for r in rows),
            wrong=sum(r.get("wrong", 0) for r in rows),
        ),
    )


if __name__ == "__main__":
    main()
