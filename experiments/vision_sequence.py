"""Continuously follow a high-number transition in local Chrome screenshots."""

import argparse
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ms.board import FLAG, Unreadable
from ms.desktop_grid import DesktopReader
from ms.engine import Config, Minefield
from ms.solver import NEIGHBOURS
from ms.symbol_constraints import ReadingCheck
from ms.web_vision import GridLayout

from .vision_matrix import DEV, FINAL, PITCHES, STYLES, markup

STEPS = ("closed", "seven", "eight", "in_play", "flags")


def sequence(seed):
    rng = np.random.default_rng(seed)
    rows, cols = 10, 12
    mines = rng.random((rows, cols)) < 0.21
    for r, c, digit in ((2, 2, 7), (7, 8, 8)):
        patch = np.ones((3, 3), bool)
        patch[1, 1] = False
        if digit == 7:
            patch.flat[int(rng.choice([0, 1, 2, 3, 5, 6, 7, 8]))] = False
        mines[r - 1 : r + 2, c - 1 : c + 2] = patch
    total = int(mines.sum())
    field = Minefield(Config(rows, cols, total), rng)
    field.load(mines)
    frames = [field.observation()]
    for r, c in ((2, 2), (7, 8)):
        field.click(r * cols + c)
        frames.append(field.observation())
    for cell in rng.permutation(np.flatnonzero(~field.mines)):
        if np.sum(field.visible >= 0) >= 37:
            break
        field.click(cell)
    frames.append(field.observation())
    for i in rng.choice(np.flatnonzero(field.mines), 3, replace=False):
        field.flag(i)
    frames.append(field.observation())
    assert frames[1][2, 2] == 7 and frames[2][7, 8] == 8 and (frames[-1] == FLAG).sum() == 3
    return np.stack(frames), total


def capture(folder, testing):
    from playwright.sync_api import sync_playwright

    folder.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1600, "height": 1200})
        for k, skin in enumerate(STYLES):
            for j, pitch in enumerate(PITCHES):
                seed = (7_452_000 if testing else 7_450_000) + k * 10 + j
                font, weight = (FINAL if testing else DEV)[(k + j) % 4]
                truth, total = sequence(seed)
                frames = []
                for i, cells in enumerate(truth):
                    # Reset the rendering stream, so only the cell states change.
                    page.set_content(
                        markup(
                            cells,
                            skin,
                            pitch,
                            font,
                            weight,
                            np.random.default_rng(seed),
                            3 if k % 2 else 0,
                        )
                    )
                    buf = page.locator("main").screenshot()
                    with Image.open(BytesIO(buf)) as image:
                        frames.append(np.array(image.convert("RGB")))
                np.savez_compressed(
                    folder / f"{skin}-{j}.npz",
                    p=np.stack(frames),
                    y=truth,
                    n=total,
                    pitch=pitch,
                    seed=seed,
                    font=font,
                    version=browser.version,
                )
            print(skin, flush=True)
        browser.close()


def evaluate(folder, out):
    by_skin, by_step, failures, stats = {}, {}, {}, Counter()
    for path in sorted(folder.glob("*.npz")):
        skin = path.stem.split("-")[0]
        with np.load(path) as data:
            images, truth, total = data["p"], data["y"], int(data["n"])
        h, w = images[0].shape[:2]
        layout = GridLayout((0, 0, w, h), *truth[0].shape)
        previous = reader = None
        check = ReadingCheck(NEIGHBOURS)
        complete = True
        for step, image, expected in zip(STEPS, images, truth, strict=True):
            record = Counter(frames=1)
            try:
                if reader is None:
                    reader = DesktopReader(image, expected.shape, None, total)
                result = reader.decode(image, layout, previous)
                if result.board is not None:
                    check.verify(result.board)
            except Unreadable as exc:
                record["rejected"] = 1
                failures.setdefault(path.name, {})[step] = str(exc)
                previous = None
                complete = False
            else:
                if (
                    result.board is None
                    or not np.array_equal(result.board.cells, expected)
                    or result.board.mines_left != total - int((expected == FLAG).sum())
                ):
                    failures.setdefault(path.name, {})[step] = (
                        "terminal"
                        if result.board is None
                        else [
                            [int(r), int(c), int(expected[r, c]), int(result.board.cells[r, c])]
                            for r, c in np.argwhere(result.board.cells != expected)
                        ]
                    )
                    record["wrong"] = 1
                    previous = None
                    complete = False
                else:
                    record["correct"] = 1
                    previous = (image, result.board.cells)
            by_skin.setdefault(skin, Counter()).update(record)
            by_step.setdefault(step, Counter()).update(record)
            stats.update(record)
        stats.update(sequences=1, uninterrupted=int(complete))
    out.write_text(
        json.dumps(
            dict(totals=stats, by_skin=by_skin, by_step=by_step, failures=failures),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf8",
    )
    print(stats, by_step, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--testing", action="store_true")
    p.add_argument("--out", type=Path)
    opts = p.parse_args()
    cv2.setNumThreads(1)
    if opts.capture:
        capture(opts.folder, opts.testing)
    if opts.out:
        evaluate(opts.folder, opts.out)
