"""Read locally rendered Chromium boards using fonts outside the training bank."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from ms import tile_vision
from ms.board import COVERED, FLAG, Unreadable
from ms.desktop_grid import DesktopReader
from ms.perception import Calibration
from ms.web_vision import GridLayout


FONT_SETS = {
    "development": ("Candara", "Comic Sans MS", "Century Gothic", "Bookman Old Style"),
    "holdout": ("Constantia", "Garamond", "Leelawadee UI", "Tw Cen MT"),
}
SKINS = {
    # covered A/B, opened A/B, then eight independently rotated stroke colours
    "blue": ("#699ac9", "#74a4cc", "#e2f2ff", "#effaff",
             "#1545ae #267538 #ae3034 #765498 #146470 #353434 #944617 #455f9d"),
    "green": ("#80b957", "#8ec45c", "#d4dfab", "#e4ecc4",
              "#3a579d #236842 #9d3d25 #674387 #197373 #373635 #975417 #564281"),
    "dark": ("#405269", "#57677c", "#202a38", "#242f41",
             "#65aff8 #7dd896 #e38485 #b594df #6cd8ce #eaeeee #ffaa80 #d393b7"),
}


def board_html(font, pitch, skin):
    cells = np.tile([COVERED, 0, *range(1, 9)], (10, 1))
    cover_a, cover_b, open_a, open_b, colours = skin
    inks = colours.split()
    tiles = []
    for r in range(10):
        cells[r] = np.roll(cells[r], r // 2)
        for c, value in enumerate(cells[r]):
            faces = (cover_a, cover_b) if value == COVERED else (open_a, open_b)
            bg = faces[(c + r) % 2]
            fg = inks[(r + value) % len(inks)]
            glyph = str(value) if value > 0 else ""
            tiles.append(f'<i style="background:{bg};color:{fg}">{glyph}</i>')
    css = f"""*{{box-sizing:border-box}} body{{margin:0}}
      main{{display:grid;grid-template-columns:repeat(10,{pitch}px);width:max-content}}
      i{{width:{pitch}px;height:{pitch}px;border:1px solid #647184;display:grid;place-items:center;
         font: bold {pitch*.76}px/1 "{font}";font-style:normal}}"""
    return f"<style>{css}</style><main>{''.join(tiles)}</main>", cells


def miss_details(reader, pixels, pos, truth):
    """Controlled crop ablation on exactly the pixels the reader rejected."""
    patch = reader.crop(pixels, *pos)
    h, w = patch.shape[:2]
    result = {"row": int(pos[0]+1), "col": int(pos[1]+1), "label": int(truth)}
    for key, dy, dx in (("normal", max(1, round(h*.10)), max(1, round(w*.10))), ("one_pixel", 1, 1)):
        face = patch[dy:-dy, dx:-dx]
        bg, symbol = tile_vision.observe(face)
        distance = np.linalg.norm(face.astype(float) - bg, axis=2)
        y, x = np.where(distance > max(12, .25*np.percentile(distance, 98)))
        detail = {"ink_wh": [int(np.ptp(x)+1), int(np.ptp(y)+1)] if len(x) else [0, 0]}
        if symbol is not None:
            with torch.inference_mode():
                probs = tile_vision.load_classifier()(torch.from_numpy(symbol)[None, None].float()/255).softmax(1)[0]
            detail.update(top_two=probs.topk(2).indices.tolist(), true_score=round(float(probs[truth]), 6))
        result[key] = detail
    return result


def read_board(pixels, expected, total=2, *, diagnose=False):
    h, w = pixels.shape[:2]
    rows, cols = expected.shape
    cal = Calibration(rows, cols, 0, 0, w / cols, h / rows)
    try:
        reader = DesktopReader(pixels, expected.shape, None, total, calibration=cal)
        bound = True
    except Unreadable:
        # Still measure the glyphs when automatic cover discovery fails.
        cover = tuple(np.argwhere(expected == COVERED)[0])
        reader = DesktopReader(pixels, expected.shape, cover, total, calibration=cal)
        bound = False
    predictions = np.full(expected.shape, tile_vision.OTHER)
    targets = np.where(expected == FLAG, tile_vision.FLAG_CLASS, expected)
    positions, symbols = [], []
    for r, c in np.argwhere(targets > 0):
        _, symbol = reader.observation(pixels, r, c)
        if symbol is not None:
            positions.append((r, c))
            symbols.append(symbol)
    for pos, pred in zip(positions, tile_vision.classify(symbols)):
        predictions[pos] = pred

    def counts(mask):
        return {"correct": int((mask & (predictions == targets)).sum()),
                "wrong": int((mask & (predictions != tile_vision.OTHER) & (predictions != targets)).sum()),
                "rejected": int((mask & (predictions == tile_vision.OTHER)).sum())}

    result = {**counts(expected > 0), "six": counts(expected == 6)}
    if (expected == FLAG).any():
        result["flag"] = counts(expected == FLAG)
    if diagnose:
        result["misses"] = [miss_details(reader, pixels, pos, targets[tuple(pos)])
                            for pos in np.argwhere((targets > 0) & (predictions != targets))]
    if not bound:
        return {**result, "board": "rejected", "reason": "cover discovery"}, None
    start = perf_counter()
    try:
        frame = reader.decode(pixels, GridLayout((0, 0, w, h), rows, cols))
        status = "exact" if frame.board is not None and np.array_equal(frame.board.cells, expected) else "wrong"
    except Unreadable as exc:
        status = "rejected"
        result["reason"] = str(exc)
    return {**result, "board": status}, (perf_counter() - start) * 1000


def benchmark(weights, split, *, diagnose=False):
    tile_vision.WEIGHTS = weights
    tile_vision.load_classifier.cache_clear()
    groups = {}
    controls = {}
    times = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        version = browser.version
        for font in FONT_SETS[split]:
            # Detect missing local fonts explicitly instead of benchmarking an
            # unreported browser fallback. No network fonts are used.
            available = page.evaluate("""async name => {
              try {await new FontFace(name, 'local("' + name + '")').load(); return true}
              catch {return false}
            }""", font)
            if not available:
                raise RuntimeError(f"Missing benchmark font: {font}")
            for skin_name, skin in SKINS.items():
                for pitch in (16, 24, 37.5):
                    html, cells = board_html(font, pitch, skin)
                    page.set_content(html)
                    with Image.open(BytesIO(page.locator("main").screenshot())) as im:
                        result, ms = read_board(np.array(im.convert("RGB")), cells, diagnose=diagnose)
                    groups[f"{font}/{skin_name}/{pitch}"] = result
                    if ms is not None:
                        times.append(ms)
                    if diagnose and pitch == 16 and skin_name == "dark" and font in ("Constantia", "Tw Cen MT"):
                        controls[font] = {}
                        for change, css in (("lining_numerals", "font-variant-numeric:lining-nums"),
                                            ("15px_font", "font-size:15px"),
                                            ("white_ink", "color:white!important")):
                            page.set_content(html + "<style>i{" + css + "}</style>")
                            with Image.open(BytesIO(page.locator("main").screenshot())) as im:
                                changed, _ = read_board(np.array(im.convert("RGB")), cells)
                            controls[font][change] = changed["rejected"]
        browser.close()
    report = dict(split=split, chrome=version, weights_sha256=sha256(tile_vision.WEIGHTS.read_bytes()).hexdigest(),
                  boards=dict(Counter(g["board"] for g in groups.values())),
                  digits={k: sum(g[k] for g in groups.values()) for k in ("correct", "wrong", "rejected")},
                  six={k: sum(g["six"][k] for g in groups.values()) for k in ("correct", "wrong", "rejected")},
                  median_cpu_decode_ms_per_100_cells=round(median(times), 2) if times else None, groups=groups)
    if controls:
        report["dark_16px_rejections_after_single_change"] = controls
    print({k: v for k, v in report.items() if k != "groups"})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=tile_vision.WEIGHTS)
    parser.add_argument("--baseline", type=Path, help="Compare an earlier checkpoint on the same boards")
    parser.add_argument("--split", choices=FONT_SETS, default="holdout")
    parser.add_argument("--diagnose", action="store_true", help="Record rejected glyphs, ranks and a crop ablation")
    parser.add_argument("--report", type=Path, default=Path("reports/local/tile_skins.json"))
    args = parser.parse_args()
    report = benchmark(args.weights, args.split, diagnose=args.diagnose)
    if args.baseline:
        report = {"before_training": benchmark(args.baseline, args.split, diagnose=args.diagnose),
                  "after_training": report}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
