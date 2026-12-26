"""Local Chrome raster stress at physical window bounds. Does not contact a website."""

import argparse
import base64
import json
import math
import os
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.canvas_validation import local_sprites
from ms.board import FLAG, Unreadable
from ms.engine import EXPERT, Minefield
from ms.web_vision import Layout, decode


def screens(images, seed):
    # Two high clues at the coordinates of previous readback failures.
    # The mine layouts are synthetic; the original failing images are unknown.
    rng = np.random.default_rng(seed)
    field = Minefield(EXPERT, rng)
    mine = np.zeros(field.n, bool)
    excluded = set()
    centers = [11 * 30 + 17, 12 * 30 + 14]
    for cell, number in zip(centers, (7, 8)):
        ns = field.nb[cell]
        excluded.update([cell, *ns])
        mine[rng.choice(ns, number, replace=False)] = True
    free = np.asarray([v for v in range(field.n) if v not in excluded])
    mine[rng.choice(free, 99 - int(mine.sum()), replace=False)] = True
    field.load(mine)
    for i in rng.permutation(np.flatnonzero(~mine)):
        if int(i) not in centers:
            field.click(i)
        if (field.visible >= 0).sum() >= 140:
            break
    for i in rng.choice(np.flatnonzero(mine), 5, replace=False):
        field.flag(i)
    assert all(field.visible[i] < 0 for i in centers)
    frames = []
    for i in [None, *centers]:
        if i is not None:
            field.click(i)
        cells = field.observation()
        grid = np.full((404, 754, 3), 150, np.uint8)
        for r, c in np.ndindex(16, 30):
            token = int(cells[r, c])
            key = (b"sgf", int(token == FLAG)) if token < 0 else (b"bgf", token)
            grid[2 + 25 * r : 27 + 25 * r, 2 + 25 * c : 27 + 25 * c] = images[key]
        frames.append((grid, cells))
    return frames


def png(rgb):
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def test(args):
    from playwright.sync_api import sync_playwright

    sprites, images = local_sprites()
    readers = [("current", sprites, decode, Unreadable)]
    if args.previous:
        import sys

        from experiments.stage3_pairs import load_package

        load_package("previous", args.previous.resolve() / "ms")
        previous = __import__("previous.web_vision", fromlist=["decode"])
        path = Path(os.environ["LOCALAPPDATA"]) / "Mineswift/classic-sprites-v1.txt"
        readers.append(
            (
                "previous",
                previous.Sprites(path.read_bytes()),
                previous.decode,
                sys.modules["previous.board"].Unreadable,
            )
        )
    face = np.full((25, 25, 3), 195, np.uint8)
    face[2:23, 2:23] = images[b"fgf", 0]
    counter = np.concatenate([images[b"dgf", i] for i in (0, 9, 4)], axis=1)
    totals = {label: Counter() for label, *_ in readers}
    examples, by_scale = {}, {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for j, scale in enumerate((1, 1.25, 1.5, 1.75, 2.0)):
            frames = screens(images, args.seed + j)
            page = browser.new_page(
                viewport=dict(width=1550, height=900), device_scale_factor=scale
            )
            page.set_content("""<style>body{margin:0;background:#acacac}img{position:absolute}</style>
                <img id="grid"><img id="face"><img id="counter">""")
            for k, zoom in enumerate((0.625, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5)):
                left = 15.25 + (k % 3) * 0.125
                top = 6.375 + (j % 3) * 0.125
                for phase, (grid, cells) in enumerate(frames):
                    boxes = page.evaluate(
                        """async ({zoom,left,top,imgs})=>{
                        const out=[];
                        for(const [id,dx,dy] of [['grid',0,37],['face',364,0],['counter',0,1]]){
                            const e=document.getElementById(id);
                            e.src=imgs[id];await e.decode();
                            Object.assign(e.style,{left:left+dx*zoom+'px',top:top+dy*zoom+'px',
                                width:e.naturalWidth*zoom+'px',height:e.naturalHeight*zoom+'px'});
                            const r=e.getBoundingClientRect();
                            out.push([r.left,r.top,r.right,r.bottom].map(x=>x*devicePixelRatio));
                        }
                        return out;
                    }""",
                        dict(
                            zoom=zoom,
                            left=left,
                            top=top,
                            imgs=dict(grid=png(grid), face=png(face), counter=png(counter)),
                        ),
                    )
                    layout = Layout(
                        *(
                            tuple(
                                math.floor(v) if i < 2 else math.ceil(v) for i, v in enumerate(box)
                            )
                            for box in boxes
                        )
                    )
                    with Image.open(BytesIO(page.screenshot(scale="device"))) as shot:
                        crop = shot.crop(layout.bounds()).convert("RGB")
                    tag = f"{scale}x{zoom}"
                    for label, bank, method, exception in readers:
                        reason = None
                        try:
                            result = method(crop, layout, bank)
                        except exception as exc:
                            metric = "rejected"
                            reason = str(exc)
                        else:
                            if (
                                result.board is None
                                or result.board.mines_left != 94
                                or not np.array_equal(cells, result.board.cells)
                            ):
                                metric = "wrong"
                                if result.board is not None:
                                    reason = str(
                                        np.argwhere(cells != result.board.cells).tolist()[:5]
                                    )
                            else:
                                metric = "correct"
                        if metric != "correct":
                            examples[f"{label}-{tag}-{phase}"] = reason
                            if args.diagnostics is not None and label == "current" and phase == 0:
                                args.diagnostics.mkdir(parents=True, exist_ok=True)
                                np.savez_compressed(
                                    args.diagnostics / f"{tag}.npz",
                                    p=np.asarray(crop),
                                    y=cells,
                                    grid=layout.grid,
                                    face=layout.face,
                                    counter=layout.counter,
                                )
                        totals[label][metric] += 1
                        by_scale.setdefault(tag, {}).setdefault(label, Counter())[metric] += 1
            print(scale, totals, flush=True)
            page.close()
        version = browser.version
        browser.close()
    args.out.write_text(
        json.dumps(
            dict(chrome=version, seed=args.seed, summary=totals, scales=by_scale, cases=examples),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path)
    p.add_argument("--diagnostics", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=7_420_000)
    test(p.parse_args())
