"""Read high clues on complete browser-rendered grids at fractional device scales.

Cases vary font, chromatic shift, accessible contrast, layout and screen scale
without changing any labels. Store only the generated board crop. No users'
windows, screen content or browser profiles participate in this experiment.
"""

import json
from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ms.board import COVERED, FLAG, UNREADABLE, Unreadable
from ms.desktop_grid import DesktopReader
from ms.engine import Config, Minefield
from ms.perception import GridFitError
from ms.web_vision import GridLayout

from .vision_matrix import STYLES, markup

SHAPES = ((8, 8), (9, 9), (12, 20), (16, 16), (16, 30), (30, 16))
FONTS = (
    (("Arial", 700), ("Times New Roman", 600), ("Consolas", 600), ("Microsoft YaHei", 500)),
    (("Georgia", 700), ("Calibri", 600), ("Segoe UI", 500), ("Courier New", 700)),
    (("Tahoma", 600), ("Cambria", 700), ("Verdana", 400), ("Trebuchet MS", 700)),
)
# CSS pitches and DPI are crossed to test both tiny and large numbers.
METRICS = (
    ((12, 1), (14, 1.25), (17, 1.5), (21, 1.25), (24, 1.75), (29, 2)),
    ((13, 1), (15, 1.25), (15, 1.5), (23, 1.25), (18, 1.75), (26, 2)),
    ((14, 1), (17, 1.25), (13, 1.5), (19, 1.25), (22, 1.75), (23, 2)),
)
FILTERS = ("none", "grayscale(1)", "hue-rotate(127deg)", "invert(1)", "contrast(.75) saturate(.55)")
PHASES = ("dev", "test", "confirm")


def position(shape, rng):
    rows, cols = shape
    while True:
        mines = rng.random(shape) < rng.uniform(0.14, 0.23)
        a, b = (2, 2), (rows - 3, cols - 3)
        mines[1:4, 1:4] = True
        mines[a] = False
        near = [p for p in np.ndindex(3, 3) if p != (1, 1)]
        i, j = near[int(rng.integers(len(near)))]
        mines[i + 1, j + 1] = False
        mines[rows - 4 : rows - 1, cols - 4 : cols - 1] = True
        mines[b] = False
        total = int(mines.sum())
        game = Minefield(Config(rows, cols, total), rng)
        game.load(mines)
        for p in (a, b):
            game.click(p[0] * cols + p[1])
        for k in rng.choice(
            np.flatnonzero(game.mines), min(total, max(2, total // 6)), replace=False
        ):
            game.flag(k)
        for k in rng.permutation(np.flatnonzero(~game.mines)):
            if (game.visible >= 0).sum() >= 0.40 * game.total_safe():
                break
            game.click(k)
        if not game.won:
            view = game.observation()
            if view[a] != 7 or view[b] != 8:
                raise AssertionError("missing high clues")
            return view, total


def capture(folder, phase):
    from playwright.sync_api import sync_playwright

    folder.mkdir(parents=True, exist_ok=True)
    group = PHASES.index(phase)
    fonts = FONTS[group]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        info = dict(
            phase=phase,
            fonts=fonts,
            metrics=METRICS[group],
            filters=FILTERS,
            shapes=SHAPES,
            browser=browser.version,
            seed=7_820_000 + group * 10_000,
        )
        settings = folder / "capture.json"
        if settings.exists() and settings.read_text(encoding="utf8") != json.dumps(info, indent=2):
            raise ValueError("capture settings changed")
        settings.write_text(json.dumps(info, indent=2), encoding="utf8")
        for j, (pitch, dpi) in enumerate(METRICS[group]):
            page = browser.new_page(
                viewport={"width": 1000, "height": 1000}, device_scale_factor=dpi
            )
            for name, _ in fonts:
                if not page.evaluate(
                    """async family=>{try{
                    await new FontFace(family,'local("'+family+'")').load();return true
                }catch{return false}}""",
                    name,
                ):
                    raise RuntimeError("missing font " + name)
            for s, skin in enumerate(STYLES):
                for t, transform in enumerate(FILTERS):
                    path = folder / f"{skin}-{j}-{t}.npz"
                    if path.is_file():
                        continue
                    shape = SHAPES[(s + j + t) % len(SHAPES)]
                    font, weight = fonts[(s + 2 * j + t) % len(fonts)]
                    rng = np.random.default_rng(info["seed"] + s * 100 + j * 10 + t)
                    cells, total = position(shape, rng)
                    shift = int(rng.integers(0, 8))
                    html = markup(cells, skin, pitch, font, weight, rng, shift)
                    page.set_content(html + f"<style>main{{filter:{transform}}}</style>")
                    snap = page.screenshot(
                        clip=dict(x=0, y=0, width=shape[1] * pitch, height=shape[0] * pitch)
                    )
                    with Image.open(BytesIO(snap)) as image:
                        pixels = np.array(image.convert("RGB"))
                    np.savez_compressed(
                        path,
                        p=pixels,
                        y=cells,
                        n=total,
                        pitch=pitch * dpi,
                        font=font,
                        transform=transform,
                        shift=shift,
                    )
            page.close()
            print(phase, pitch, dpi, flush=True)
        browser.close()


def inspect(path, *, auto=True, partial=False):
    with np.load(path) as data:
        pixels, truth, total = data["p"], data["y"], int(data["n"])
    h, w = pixels.shape[:2]
    result = Counter(frames=1, cells=truth.size)
    observed = np.full_like(truth, UNREADABLE)
    issue = None
    try:
        reader = DesktopReader(
            pixels,
            (None, None) if auto else truth.shape,
            None,
            total,
            partial=partial,
            classic_colors=True,
        )
        if (reader.rows, reader.cols) != truth.shape:
            result.update(shape_errors=1)
            issue = dict(shape=[reader.rows, reader.cols])
        else:
            result.update(fit=1)
            read = reader.decode(pixels, GridLayout((0, 0, w, h), reader.rows, reader.cols))
            if read.board is None:
                result.update(false_terminal=1)
                issue = read.status
            else:
                observed = read.board.cells
                for r, c in np.ndindex(truth.shape):
                    cx, cy = reader.cal.cell_center(r, c)
                    if not (int(cx * reader.cols / w) == c and int(cy * reader.rows / h) == r):
                        result.update(bad_target=1)
                delta = observed != truth
                wrong = delta & (observed != UNREADABLE)
                exact = not delta.any() and not result["bad_target"]
                result.update(
                    exact=int(exact),
                    wrong=int(wrong.sum()),
                    partial=int(np.any(observed == UNREADABLE)),
                )
                if not exact:
                    issue = dict(
                        cells=[
                            [int(r), int(c), int(truth[r, c]), int(observed[r, c])]
                            for r, c in np.argwhere(delta)
                        ]
                    )
    except (GridFitError, Unreadable) as exc:
        result.update(rejected=1)
        issue = str(exc)
    return result, issue, truth, observed


def audit(folder, out, auto=True, partial=False):
    cv2.setNumThreads(1)
    report = dict(
        metadata=json.loads((folder / "capture.json").read_bytes()),
        automatic_shape=auto,
        partial=partial,
        summary=Counter(),
        skin={},
        display={},
        filter={},
        by_digit={},
        issues={},
    )
    for path in sorted(folder.glob("*.npz")):
        skin, display, variant = path.stem.split("-")
        result, problem, truth, pred = inspect(path, auto=auto, partial=partial)
        for key, item in [("skin", skin), ("display", display), ("filter", FILTERS[int(variant)])]:
            report[key].setdefault(item, Counter()).update(result)
        for i in (COVERED, FLAG, *range(9)):
            q = truth == i
            report["by_digit"].setdefault(str(i), Counter()).update(
                count=int(q.sum()),
                correct=int((pred[q] == i).sum()),
                unread=int((pred[q] == UNREADABLE).sum()),
                wrong=int(((pred[q] != i) & (pred[q] != UNREADABLE)).sum()),
            )
        report["summary"].update(result)
        if problem is not None:
            report["issues"][path.name] = problem
        if report["summary"]["frames"] % 30 == 0:
            print(skin, report["summary"], flush=True)
    if report["summary"]["frames"] != len(FILTERS) * len(STYLES) * len(METRICS[0]):
        raise ValueError("missing cases")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(report["summary"], report["by_digit"]["7"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--capture", choices=PHASES)
    p.add_argument("--out", type=Path)
    p.add_argument("--known", action="store_true")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    if args.capture:
        capture(args.folder, args.capture)
    if args.out:
        audit(args.folder, args.out, not args.known, args.partial)
