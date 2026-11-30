"""Labelled, native-resolution Chrome screenshots of partially played minefields."""
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from ms.board import COVERED, FLAG
from ms.engine import Config, Minefield


@dataclass(frozen=True)
class Skin:
    surfaces: str  # two closed, then two open colours
    grid: str
    inks: str
    edges: str
    pennant: str


TRAIN_SKINS = {
    "sand": Skin("#b3a17d #aa9b76 #fff1cf #f7e5c1", "#9d916e", "#173a84 #327845 #a53638 #694b8e", "solid", "right"),
    "fjord": Skin("#45768a #467e96 #cde6e8 #daedef", "#7296a2", "#213d94 #17684d #94382a #634a79", "seams", "left"),
    "charcoal": Skin("#505861 #454c53 #242830 #20242a", "#788390", "#82c9ed #a0db8a #ecc092 #db9fbd", "rim", "base"),
    "orchid": Skin("#9967a6 #9163a2 #f0dcf5 #e8d1ed", "#936d99", "#55346e #875620 #303e9b #276944", "solid", "base"),
    "moss": Skin("#63814d #6b8758 #d3e2bb #e2ebc9", "#78885d", "#293f80 #704c35 #275e53 #792b4e", "seams", "right"),
    "brick": Skin("#bb8175 #c48b7c #f6ddd0 #f3d4c8", "#ad8174", "#63378a #205355 #90432e #344494", "rim", "left"),
}

# These four palettes, edge treatments and fonts are reserved for the final
# comparison. The older Constantia/Tw Cen MT challenge is now a diagnostic set.
TEST_SKINS = {
    "porcelain": Skin("#89aaaa #80a0a0 #fff8e8 #f5eedf", "#809893", "#2c547b #397455 #9b3d45 #644a7f", "dotted", "base"),
    "ember": Skin("#754d42 #825849 #342722 #3b2c27", "#ac8372", "#fbb47d #abe3ac #a3c8f7 #eeb4dc", "rounded", "left"),
    "lavender": Skin("#817592 #8e809e #e0dfef #ece8f6", "#a196aa", "#423a83 #397047 #9e394d #285872", "inset", "right"),
    "lagoon": Skin("#247582 #307e88 #c9eee3 #dcf4ec", "#577f7f", "#2d4e8c #2b6754 #923449 #7d5524", "ruled", "base"),
}

TRAIN_FONTS = ("Constantia", "Tw Cen MT", "Bell MT", "Goudy Old Style", "Californian FB",
               "Century Schoolbook", "Book Antiqua", "Lucida Bright", "Footlight MT Light",
               "Britannic Bold", "Franklin Gothic Book", "Agency FB", "Arial Rounded MT Bold",
               "Microsoft Sans Serif", "Ebrima", "Georgia", "Calibri", "Rockwell")
TEST_FONTS = ("Baskerville Old Face", "High Tower Text", "Berlin Sans FB", "Maiandra GD")
TRAIN_PITCHES = (14, 15, 16, 16, 16, 17, 18, 20, 24, 37.5)
TEST_PITCHES = (14, 16, 20, 24)


def position(rng):
    rows, cols = 10, 12
    # Include rare high clues without inventing impossible neighbours. Each
    # anchor owns its 3x3 neighbourhood; the engine supplies clicks and floods.
    while True:
        mines = rng.random((rows, cols)) < rng.uniform(.12, .31)
        anchors = [(r, c) for r in (2, 7) for c in (2, 6, 10)]
        for r, c in anchors:
            ring = np.ones(9, bool)
            ring[4] = False
            count = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 7, 8]))
            chosen = rng.choice(np.flatnonzero(ring), count, replace=False)
            block = np.zeros(9, bool)
            block[chosen] = True
            mines[r-1:r+2, c-1:c+2] = block.reshape(3, 3)
        total = int(mines.sum())
        game = Minefield(Config(rows, cols, total), rng)
        game.load(mines)
        for i in rng.choice(np.flatnonzero(game.mines), int(rng.integers(1, 5)), replace=False):
            game.flag(i)
        for r, c in anchors:
            game.click(r*cols+c)
        target = int(rng.uniform(.4, .68) * game.total_safe())
        for i in rng.permutation(np.flatnonzero(~game.mines)):
            if (game.visible >= 0).sum() >= target:
                break
            game.click(i)
        if not game.won:
            return game.observation(), total


EDGES = {
    "solid": "border:1px solid var(--grid)",
    "seams": "border-right:1px solid var(--grid);border-bottom:1px solid var(--grid)",
    "rim": "box-shadow:inset 0 0 0 1px var(--grid)",
    "dotted": "border:1px dotted var(--grid)",
    "rounded": "border-radius:12%;border:1px solid var(--grid)",
    "inset": "box-shadow:inset 1px 1px var(--grid),inset -1px -1px #ffffff60",
    "ruled": "border-top:1px solid var(--grid);border-left:1px solid var(--grid)",
}


def board_markup(cells, font, skin, pitch, ratio, weight, variant, offset, colour_shift, flag_char=None):
    closed_a, closed_b, open_a, open_b = skin.surfaces.split()
    inks = skin.inks.split()
    flag_size = round(pitch * .64)
    flip = 'transform="translate(24 0) scale(-1 1)"' if skin.pennant == "left" else ""
    base = '<path d="M3 20h17v3H3z"/>' if skin.pennant == "base" else ""
    flag = (f'<svg width="{flag_size}" height="{flag_size}" viewBox="0 0 24 24"><g {flip} fill="#171b25">'
            f'<path d="M8 2h3v20H8z"/>{base}<path fill="#ee5342" d="M9 2l12 5-12 6z"/></g></svg>')
    tiles = []
    for (r, c), n in np.ndenumerate(cells):
        faces = (closed_a, closed_b) if n in (COVERED, FLAG) else (open_a, open_b)
        bg = faces[(r+c) % 2]
        fg = inks[(int(n)+colour_shift) % len(inks)]
        char = (flag_char or flag) if n == FLAG else str(n) if n > 0 else ""
        cap = ' class="covered"' if n in (FLAG, COVERED) else ''
        tiles.append(f'<i{cap} style="background-color:{bg};color:{fg}"><b>{char}</b></i>')
    css = (f"--grid:{skin.grid};background:var(--grid);grid-template-columns:repeat({cells.shape[1]},{pitch}px);"
           f"font:{weight} {ratio*pitch:.3f}px/1 '{font}';font-variant-numeric:{variant};"
           f"--pitch:{pitch}px;--dy:{offset:.2f}px")
    return (f'<main style="{css}"><style>i{{{EDGES[skin.edges]}}}</style>'
            f'{"".join(tiles)}</main>')


PAGE_CSS = """<style>*{box-sizing:border-box}body{margin:0}
main{display:grid;width:max-content}i{width:var(--pitch);height:var(--pitch);display:grid;
place-items:center;overflow:hidden;font:inherit;font-variant-numeric:inherit}
b{display:block;font:inherit;font-variant-numeric:inherit;transform:translateY(var(--dy))}
svg{display:block}</style>"""


def screens(training, count, seed, *, keycaps=False):
    """Yield full board RGB pixels, simulator labels, total mines and provenance."""
    fonts, skins = (TRAIN_FONTS, TRAIN_SKINS) if training else (TEST_FONTS, TEST_SKINS)
    if keycaps:
        if not training:
            raise ValueError("keycap augmentation is training-only")
        fonts = (*fonts, "Consolas", "Courier New", "Cascadia Mono", "Segoe UI", "Arial")
    draws = np.random.default_rng(seed)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        for font in fonts:
            if not page.evaluate("""async f => {try {await new FontFace(f,'local("'+f+'")').load();return true}
                    catch{return false}}""", font):
                raise RuntimeError(f"Missing board font: {font}")
        combos = [(f, s, p, k) for f in fonts for s in skins for k in range(2) for p in TEST_PITCHES]
        for i in range(count if training else len(combos)):
            if training:
                font = str(draws.choice(fonts))
                name = str(draws.choice(tuple(skins)))
                pitch = float(draws.choice(TRAIN_PITCHES))
                ratio, weight = draws.uniform(.62, .88), int(draws.choice((400, 600, 700, 800)))
                variant = str(draws.choice(("normal", "normal", "oldstyle-nums", "lining-nums")))
                offset = draws.uniform(-.7, .7)
                layout_seed = int(draws.integers(1 << 31))
            else:
                font, name, pitch, k = combos[i]
                # Compare widths on the same layout; each font/skin has two
                # independent positions. Neither label placement nor inks are fitted.
                layout_seed = seed + i // len(TEST_PITCHES)
                ratio, weight, variant, offset = ((.70, 600, "normal", .25), (.80, 700, "normal", 0))[k]
            rng = np.random.default_rng(layout_seed)
            cells, total = position(rng)
            style, flag_char = "", None
            if keycaps:
                pitch = int(draws.choice((14, 15, 16, 16, 18, 20, 24, 28)))
                ratio = draws.uniform(.38, .69)
                inset, radius = int(draws.integers(1, 3)), int(draws.integers(2, 10))
                style = (f"<style>i{{margin:{inset}px;width:calc(var(--pitch) - {2*inset}px);"
                         f"height:calc(var(--pitch) - {2*inset}px);border:0;border-radius:{radius}px;"
                         "box-shadow:inset 0 0 0 1px #6664}i.covered{"
                         "background-image:linear-gradient(#fff3,#0002);box-shadow:0 2px 3px #0006,"
                         "inset 0 -2px 0 #0003}</style>")
                flag_char = draws.choice(("⚑", "⚐", "🚩", None))
            markup = board_markup(cells, font, skins[name], pitch, ratio, weight, variant,
                                  offset, int(rng.integers(4)), flag_char=flag_char)
            page.set_content(PAGE_CSS + markup + style)
            with Image.open(BytesIO(page.locator("main").screenshot())) as im:
                pixels = np.array(im.convert("RGB"))
            info = dict(font=font, skin=name, pitch=pitch, layout_seed=layout_seed, chrome=browser.version)
            if keycaps:
                page.add_style_tag(content="b{visibility:hidden}")
                with Image.open(BytesIO(page.locator("main").screenshot())) as im:
                    info["reference_pixels"] = np.array(im.convert("RGB"))
            yield pixels, cells, total, info
        browser.close()
