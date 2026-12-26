"""Exercise screen capture, the application player and action readback on generated boards.

Chrome draws the visible cells. The actor receives only the decoded screenshot.
A separate simulator verifies each submitted coordinate, move and revealed grid.
The test supplies the loss signal after a mine. Wins require a complete visual proof.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from ms.board import Stuck, Unreadable
from ms.desktop_grid import DesktopReader
from ms.engine import Config, Minefield
from ms.frontier import FrontierPolicy
from ms.play_web import play
from ms.web_chrome import InputTiming, settled
from ms.web_vision import Frame, GridLayout

from .vision_matrix import DEV, FINAL, PITCHES, STYLES, markup


class Screen:
    verify_readings = True

    def __init__(self, page, skin, font, pitch, seed, mode):
        self.page, self.skin, self.font, self.pitch = page, skin, font, pitch
        self.mode, self.seed = mode, seed
        rng = np.random.default_rng(seed)
        rows, cols = 10, 12
        mines = rng.random((rows, cols)) < 0.19
        for r, c in [(2, 2), (7, 8)]:
            mines[r - 1 : r + 2, c - 1 : c + 2] = True
            mines[r, c] = False
        dr, dc = divmod(rng.choice([0, 1, 2, 3, 5, 6, 7, 8]), 3)
        mines[1 + dr, 1 + dc] = False
        self.total = int(mines.sum())
        self.field = Minefield(Config(rows, cols, self.total), rng)
        self.field.load(mines)
        self.layout = GridLayout((0, 0, round(cols * pitch), round(rows * pitch)), rows, cols)
        self.reader = None
        self.verified = None
        self.timing = InputTiming()
        self.stats = Counter()
        self.action = None
        self.last_step = "hidden"
        self.render()

    def render(self):
        # Refreshing the render stream leaves unchanged cells byte-identical.
        self.page.set_content(
            markup(
                self.field.observation(),
                self.skin,
                self.pitch,
                *self.font,
                np.random.default_rng(self.seed),
                3 if self.seed % 2 else 0,
            )
        )

    def read(self):
        if self.field.exploded:
            return Frame(self.layout, "lost")
        _, _, width, height = self.layout.grid
        png = self.page.screenshot(clip=dict(x=0, y=0, width=width, height=height))
        with Image.open(BytesIO(png)) as img:
            pixels = np.asarray(img.convert("RGB"))
        self.last_pixels = pixels
        if self.reader is None:
            self.initial = pixels
        if self.reader is None:
            self.reader = DesktopReader(pixels, self.layout.geometry(), None, self.total)
        self.stats["captures"] += 1
        current = self.reader.decode(pixels, self.layout, self.verified)
        if current.board is not None:
            actual = self.field.board()
            if (
                not np.array_equal(current.board.cells, actual.cells)
                or current.board.mines_left != actual.mines_left
                or self.field.won
            ):
                wrong = np.argwhere(current.board.cells != actual.cells)
                raise AssertionError(
                    f"incorrect live observation, differences {wrong[:3].tolist()}"
                )
            self.verified = (pixels.copy(), current.board.cells.copy())
            self.stats["verified_cells"] += actual.cells.size
        elif current.status != "won" or not self.field.won:
            raise AssertionError("spurious terminal")
        return current

    def emit(self, event, **data):
        if event == "decision":
            self.action = data["action"]
            self.stats[self.action] += 1

    def click(self, before, cell, button):
        if not self.read().matches(before):
            raise AssertionError("stale prior to action")
        point = self.layout.center(cell)
        index = self.page.evaluate(
            """([x,y])=>{
            const target=document.elementFromPoint(x,y)?.closest("i");
            return Array.from(document.querySelectorAll("main>i")).indexOf(target);
        }""",
            list(point),
        )
        if index != cell[0] * self.field.cfg.cols + cell[1]:
            raise AssertionError("wrong hit target")
        self.stats["gestures"] += 1
        if button == "right":
            if self.action == "flag" and not self.field.mines[index]:
                raise AssertionError("wrong mine proof")
            self.field.flag(index)
        else:
            status = self.field.chord(index) if button == "chord" else self.field.click(index)
            if status == "noop":
                raise AssertionError("redundant action")
            if status == "boom" and self.action != "guess":
                raise AssertionError("mine hit on a guaranteed action")
        if not self.field.exploded:
            self.render()
        self.last_step = self.action

    def run(self, weights):
        state = settled(self)
        if not state.board.covered().all():
            raise AssertionError("bad initial board")
        for r, c, digit in ((2, 2, 7), (7, 8, 8)):
            self.field.click(r * self.field.cfg.cols + c)
            self.render()
            self.last_step = str(digit)
            state = settled(self, before=state)
            if state.board.cells[r, c] != digit:
                raise AssertionError("missed high clue")
            self.stats[f"read_{digit}"] += 1
        policy = FrontierPolicy(self.seed, weights=weights)
        result, counts = play(
            self,
            policy,
            state,
            self.seed,
            self.emit,
            blind=self.mode == "blind",
            chords=self.mode != "single",
            hybrid=self.mode == "hybrid",
        )
        if result != ("won" if self.field.won else "lost"):
            raise AssertionError("wrong terminal result")
        self.stats[result] += 1
        self.stats["proved_endgames"] += policy.proved
        self.stats["reviews"] += policy.reviews
        self.stats["completed"] += 1


def run(args):
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    report = dict(weights=sha256(args.model.read_bytes()).hexdigest(), totals=Counter(), cases=[])
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        report["chrome"] = browser.version
        page = browser.new_page(viewport={"width": 800, "height": 700})
        pitches = PITCHES
        group = 7_800_000 if args.final else 7_790_000
        fonts = FINAL if args.final else DEV
        if args.novel:
            pitches = (13, 17.5, 22, 29, 45.5)
            group = 7_810_000
            fonts = (
                ("Georgia", 700),
                ("Microsoft YaHei", 600),
                ("Times New Roman", 700),
                ("Bahnschrift", 600),
            )
        for font, _ in fonts:
            if not page.evaluate(
                """async name=>{try{
                await new FontFace(name,'local("'+name+'")').load();return true}catch{return false}}""",
                font,
            ):
                raise RuntimeError(f"missing font {font}")
        for k, skin in enumerate(STYLES):
            if args.skins and skin not in args.skins:
                continue
            for j, side in enumerate(pitches):
                if args.only and side not in args.only:
                    continue
                seed = group + k * 100 + j
                if args.seeds and seed not in args.seeds:
                    continue
                font = fonts[(k + j) % len(fonts)]
                mode = ("single", "hybrid", "blind", "chord")[(k + 2 * j) % 4]
                start = perf_counter()
                port = Screen(page, skin, font, side, seed, mode)
                failure = None
                try:
                    port.run(args.model)
                except (Unreadable, Stuck, AssertionError, ValueError) as exc:
                    failure = f"{type(exc).__name__}: {exc}"
                    port.stats["failed"] += 1
                    if args.failures and port.verified is not None:
                        args.failures.mkdir(exist_ok=True, parents=True)
                        previous, labels = port.verified
                        np.savez_compressed(
                            args.failures / f"{seed}.npz",
                            initial=port.initial,
                            before=previous,
                            labels=labels,
                            pixels=port.last_pixels,
                            expected=port.field.observation(),
                            total=port.total,
                        )
                port.stats["games"] += 1
                report["totals"].update(port.stats)
                report["cases"].append(
                    dict(
                        skin=skin,
                        pitch=side,
                        font=font,
                        seed=seed,
                        mode=mode,
                        stage=port.last_step,
                        counts=port.stats,
                        error=failure,
                    )
                )
                args.out.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
                )
                print(
                    skin,
                    side,
                    port.stats["gestures"],
                    round(perf_counter() - start, 2),
                    failure or "ok",
                    flush=True,
                )
        browser.close()
    print(report["totals"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--final", action="store_true")
    group.add_argument("--novel", action="store_true")
    p.add_argument("--only", nargs="+", type=float)
    p.add_argument("--skins", nargs="+", choices=STYLES)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--failures", type=Path)
    run(p.parse_args())
