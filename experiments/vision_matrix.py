"""Offline Chrome stress boards with exact labels, including rare high clues."""

import argparse
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.small_board_screens import position
from ms.board import COVERED, FLAG, UNREADABLE, Unreadable
from ms.desktop_grid import DesktopReader
from ms.web_vision import GridLayout

# Changes of color, geometry, antialiasing and lighting are orthogonal.
STYLES = {
    "classic": (
        "#c0c0c0",
        "#c0c0c0",
        "#c0c0c0",
        "#c0c0c0",
        "#808080",
        "0000ff 008000 ff0000 000080 800000 008080 000000 808080",
    ),
    "graphite": (
        "#536477",
        "#4a5d73",
        "#212834",
        "#242c38",
        "#151922",
        "83b3ff 81d995 f78787 c9a3ff f5aa69 51e3ed e6ebf3 a2aabc",
    ),
    "paper": (
        "#86b7af",
        "#84b3ab",
        "#fff8e6",
        "#fff6e2",
        "#8faaaa",
        "1d6987 417843 a72147 473d70 7e3514 0a6968 252632 54565e",
    ),
    "grass": (
        "#a2d249",
        "#abd751",
        "#e5c29f",
        "#d7b899",
        "#809954",
        "1976d2 388e3c d32f2f 7b1fa2 ff6f00 00796b 323232 787878",
    ),
    "mono": (
        "#929292",
        "#a4a4a4",
        "#fafafa",
        "#f4f4f4",
        "#808080",
        "181818 181818 181818 181818 181818 181818 181818 181818",
    ),
    "rounded": (
        "#534f82",
        "#655d95",
        "#202037",
        "#252740",
        "#14132c",
        "ffd88f 99c8ff b4fdca f699c2 f9a077 dcd1ff ffffff aaaacc",
    ),
    "textured": (
        "#518eb2",
        "#508aab",
        "#fde4af",
        "#ffe6b7",
        "#457997",
        "127194 8e4020 3b3483 0b662f 943548 226869 21252e 696461",
    ),
    "pastel": (
        "#b7c3d9",
        "#b2bed4",
        "#fff4f8",
        "#f9eff3",
        "#949baf",
        "7e4098 a13737 277355 543e84 348092 9e4513 455264 888899",
    ),
}
DEV = (("Verdana", 600), ("Courier New", 700), ("Trebuchet MS", 400), ("Segoe UI", 700))
FINAL = (("Garamond", 700), ("Malgun Gothic", 700), ("Lucida Sans", 600), ("Lucida Fax", 400))
PITCHES = (14, 16, 20, 25, 32, 37.5)


def markup(cells, skin, pitch, font, weight, rng, shift):
    a, b, c, d, edge, colors = STYLES[skin]
    inks = colors.split()
    base = f"background:{edge};width:max-content;display:grid;grid-template-columns:repeat({cells.shape[1]},{pitch}px)"
    rule = f"box-shadow:inset 0 0 0 1px {edge}"
    closed = ""
    if skin == "classic":
        rule = f"border-top:1px solid {edge};border-left:1px solid {edge}"
        closed = f"border:{max(2, round(pitch * 0.12))}px outset #e0e0e0"
    elif skin == "grass":
        rule = ""
    elif skin == "rounded":
        rule = f"margin:1px;border-radius:21%;height:{pitch - 2}px;width:{pitch - 2}px"
        closed = "box-shadow:inset 0 1px 0 #ffffff44,inset 0 -2px 0 #15122688"
    elif skin == "textured":
        rule += (
            ";background-image:repeating-linear-gradient(135deg,#ffffff15 0 2px,#1713000c 2px 5px)"
        )
    elif skin == "pastel":
        rule += ";background-image:linear-gradient(#fff2,#0001)"
    size = rng.uniform(0.66, 0.80) * pitch
    style = f"""<style>*{{box-sizing:border-box}}body{{margin:0}}
    i{{display:grid;place-items:center;overflow:hidden;height:{pitch}px;width:{pitch}px;
       font: {weight} {size:.3f}px/1 "{font}";{rule}}} .closed{{{closed}}}
    </style>"""
    flag = (
        f'<svg viewBox="0 0 24 24" width="{max(9, round(0.66 * pitch))}">'
        '<path fill="#182337" d="M9 3h3v16h6v3H3v-3h6z"/>'
        '<path fill="#ed3c27" d="M10 2L22 7L10 13z"/></svg>'
    )
    elements = []
    for (r, x), val in np.ndenumerate(cells):
        bg = ((a, b) if val < 0 else (c, d))[(r + x) % 2]
        fg = inks[(int(val) - 1 + shift) % 8]
        glyph = str(val) if val > 0 else flag if val == FLAG else ""
        cls = "closed" if val < 0 else "revealed"
        elements.append(f'<i class="{cls}" style="background-color:{bg};color:#{fg}">{glyph}</i>')
    return f'{style}<main style="{base}">{"".join(elements)}</main>'


def generate(folder, final):
    from playwright.sync_api import sync_playwright

    folder.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 900, "height": 600})
        fonts = FINAL if final else DEV
        info = {"chrome": browser.version, "fonts": fonts, "final": final}
        (folder / "meta.json").write_text(json.dumps(info, indent=2), encoding="utf8")
        for f, (font, weight) in enumerate(fonts):
            if not page.evaluate(
                """async family=>{try{
                await new FontFace(family,'local("'+family+'")').load();return true}catch{return false}}""",
                font,
            ):
                raise ValueError(f"missing font {font}")
            for k, skin in enumerate(STYLES):
                for j, pitch in enumerate(PITCHES):
                    seed = (7_445_000 if final else 7_440_000) + 100 * f + 10 * k + j
                    rng = np.random.default_rng(seed)
                    cells, total = position(rng)
                    shift = (
                        int(rng.integers(1, 8)) if skin not in ("classic", "grass") and f % 2 else 0
                    )
                    page.set_content(markup(cells, skin, pitch, font, weight, rng, shift))
                    buf = page.locator("main").screenshot()
                    with Image.open(BytesIO(buf)) as snapshot:
                        pixels = np.array(snapshot.convert("RGB"))
                    np.savez_compressed(
                        folder / f"{skin}-{f}-{j}.npz",
                        p=pixels,
                        y=cells,
                        n=total,
                        pitch=pitch,
                        font=font,
                        shift=shift,
                        seed=seed,
                    )
                print(font, skin, flush=True)
        browser.close()


def measure(folder, out, chroma):
    summary, by_skin, by_pitch, by_digit = Counter(), {}, {}, {}
    cases = {}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as data:
            image, truth, total, pitch = data["p"], data["y"], int(data["n"]), float(data["pitch"])
        h, w = image.shape[:2]
        skin = path.stem.split("-")[0]
        result = Counter(frames=1, cells=truth.size)
        observed = np.full_like(truth, UNREADABLE)
        try:
            reader = DesktopReader(image, truth.shape, None, total, partial=True, chroma=chroma)
            frame = reader.decode(image, GridLayout((0, 0, w, h), *truth.shape))
        except Unreadable as exc:
            result.update(reject=1)
            cases[path.name] = str(exc)
        else:
            if frame.board is None:
                result.update(unexpected_terminal=1)
                cases[path.name] = frame.status
            else:
                observed = frame.board.cells
                mismatch = (observed != truth) & (observed != UNREADABLE)
                result.update(
                    full=int(np.array_equal(observed, truth)),
                    visible=int((observed != UNREADABLE).sum()),
                    wrong=int(mismatch.sum()),
                    partial=int((observed == UNREADABLE).any()),
                )
                if not result["full"]:
                    cases[path.name] = [
                        [int(r), int(c), int(truth[r, c]), int(observed[r, c])]
                        for r, c in np.argwhere(observed != truth)
                    ]
        for label in [COVERED, FLAG, *range(9)]:
            select = truth == label
            by_digit.setdefault(str(label), Counter()).update(
                total=int(select.sum()),
                correct=int((observed[select] == label).sum()),
                unread=int((observed[select] == UNREADABLE).sum()),
                wrong=int(((observed[select] != label) & (observed[select] != UNREADABLE)).sum()),
            )
        by_skin.setdefault(skin, Counter()).update(result)
        by_pitch.setdefault(str(pitch), Counter()).update(result)
        summary.update(result)
    report = dict(
        metadata=json.loads((folder / "meta.json").read_bytes()),
        chroma=chroma,
        summary=summary,
        by_skin=by_skin,
        by_pitch=by_pitch,
        by_digit=by_digit,
        cases=cases,
    )
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(summary, by_digit["7"], by_digit["8"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--chroma", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.generate:
        generate(args.folder, args.final)
    if args.out:
        measure(args.folder, args.out, args.chroma)
