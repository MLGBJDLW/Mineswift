"""Train a CPU symbol classifier for screenshots, independent of the playing policy."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn

from ms.perception import _FONT5X7, _SEG7_ON
from ms.tile_vision import (FLAG_CLASS, MINE_CLASS, OTHER, MIN_CONFIDENCE, SIZE,
                            TileNet, WEIGHTS, normalize_symbol, observe)


def font_bank(validation, *, colour_tiles=False):
    styles = ("verdana.ttf", "georgiab.ttf", "tahomabd.ttf") if validation else (
        "arial.ttf", "arialbd.ttf", "ariblk.ttf", "segoeui.ttf", "segoeuib.ttf",
        "consolab.ttf", "impact.ttf", "calibrib.ttf", "timesbd.ttf")
    if colour_tiles:
        styles += (("trebucbd.ttf", "cambriab.ttf", "corbelb.ttf") if validation else
                   ("bahnschrift.ttf", "courbd.ttf", "framd.ttf", "lucon.ttf", "seguisb.ttf"))
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    faces = [ImageFont.truetype(str(fonts / name), 42) for name in styles if (fonts / name).is_file()]
    bank = {n: [] for n in range(1, OTHER + 1)}
    if not validation:
        # Include raster lettering as well as outline fonts. Enlarge before
        # varying stroke width so that counters in small bitmap faces survive.
        for value, rows in _FONT5X7.items():
            face = np.uint8(np.array([list(row) for row in rows]) == "#") * 255
            bank[value].extend([cv2.resize(face, None, fx=5, fy=5,
                                           interpolation=cv2.INTER_NEAREST)] * 5)
        faces.append(ImageFont.load_default(size=42))
    for char in "12345678?X+AZ@%*/":
        label = int(char) if char.isdigit() else OTHER
        for font in faces:
            glyph = Image.new("L", (80, 80))
            ImageDraw.Draw(glyph).text((8, 4), char, font=font, fill=255)
            bank[label].append(np.asarray(glyph))
        for face in ((cv2.FONT_HERSHEY_COMPLEX_SMALL,) if validation else
                     (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX)):
            for weight in (1, 3, 5):
                glyph = np.zeros((80, 80), np.uint8)
                cv2.putText(glyph, char, (8, 61), face, 1.8, 255, weight, cv2.LINE_AA)
                bank[label].append(glyph)
    if not validation:
        # Independent, labelled classic screenshot. Ocean is reserved for regression.
        path = Path(__file__).resolve().parents[1] / "tests/fixtures/classic-stalled.png"
        pixels = np.asarray(Image.open(path).convert("RGB"))
        for label, row, col in ((1, 0, 3), (2, 0, 2), (3, 1, 1), (FLAG_CLASS, 6, 4)):
            tile = pixels[row*24+2:(row+1)*24-2, col*24+2:(col+1)*24-2]
            _, glyph = observe(tile)
            bank[label].extend([glyph] * (12 if label != FLAG_CLASS else 1))
    return bank


def draw_icon(label, rng, *, colour_tiles=False, mix_monochrome=False):
    glyph = np.zeros((48, 48), np.uint8)
    if label == FLAG_CLASS:
        pole = int(rng.integers(12, 35))
        tip = 3 if pole > 24 else 45
        thickness = int(rng.integers(2, 6))
        cv2.line(glyph, (pole, 5), (pole, 42), 255, thickness)
        if rng.random() < .5:
            cloth = [(pole, 4), (tip, rng.integers(5, 22)), (pole, rng.integers(22, 29))]
        else:
            # Rectangular and waving cloth, including single-colour flags without a base.
            floor = int(rng.integers(18, 32))
            tilt = int(rng.integers(-3, 6))
            middle = (pole + tip) // 2
            wave = int(rng.integers(-3, 4))
            cloth = [(pole, 4), (middle, 4 + wave), (tip, 4 + tilt),
                     (tip, floor + tilt), (middle, floor + wave), (pole, floor)]
        # Cloth, pole and base have different contrasts against the face on a
        # colour screenshot. Keep the silhouette connected at their junction.
        shaded = colour_tiles and (not mix_monochrome or rng.random() < .6)
        cloth_ink = int(rng.integers(95, 256)) if shaded else 255
        cv2.fillPoly(glyph, [np.array(cloth, np.int32)], cloth_ink)
        if rng.random() < .65:
            base = int(rng.integers(8, 21)) if colour_tiles else 8
            cv2.rectangle(glyph, (pole-base, 39), (pole+base, 44), 255, -1)
    elif label == MINE_CLASS:
        cv2.circle(glyph, (24, 24), int(rng.integers(9, 16)), 255, -1)
        for angle in np.arange(0, np.pi, np.pi / int(rng.integers(3, 6))):
            dx, dy = np.rint(20 * np.array([np.cos(angle), np.sin(angle)])).astype(int)
            cv2.line(glyph, (24-dx, 24-dy), (24+dx, 24+dy), 255, int(rng.integers(1, 5)))
        cv2.circle(glyph, (20, 19), int(rng.integers(1, 4)), 0, -1)
    else:
        for _ in range(int(rng.integers(1, 6))):
            x, y, xx, yy = rng.integers(2, 46, 4).tolist()
            cv2.line(glyph, (x, y), (xx, yy), 255, int(rng.integers(2, 6)))
    return glyph


# Stroke paths in a 5 x 7 design space for square-ended display lettering.
# Render a new weight, width and slant on each draw; no prototype is used at inference.
_STROKES = {
    1: [[(1,2),(3,0),(3,6)], [(1,6),(5,6)]],
    2: [[(0,1),(1,0),(4,0),(5,1),(5,2),(0,6),(5,6)]],
    3: [[(0,0),(4,0),(5,1),(5,2),(4,3),(1,3)], [(4,3),(5,4),(5,5),(4,6),(0,6)]],
    4: [[(3,0),(0,3.7),(5.2,3.7)], [(4,0),(4,6)]],
    5: [[(5,0),(0,0),(0,3),(4,3),(5,4),(5,5),(4,6),(0,6)]],
    6: [[(4,0),(2,0),(0,2),(0,5),(1,6),(4,6),(5,5),(5,4),(4,3),(0,3)]],
    7: [[(0,0),(5,0),(2,6)]],
    8: [[(1,0),(4,0),(5,1),(5,2),(4,3),(1,3),(0,2),(0,1),(1,0)],
        [(1,3),(0,4),(0,5),(1,6),(4,6),(5,5),(5,4),(4,3)]],
}


def display_digit(label, rng):
    glyph = np.zeros((64, 64), np.uint8)
    for path in _STROKES[label]:
        points = np.array(path, dtype=float) * 7 + [11, 10]
        points += rng.uniform(-1.8, 1.8, points.shape)
        layer = np.zeros_like(glyph)
        cv2.polylines(layer, [points.round().astype(np.int32)], False, 255, 2, cv2.LINE_AA)
        ky, kx = rng.integers(3, 14, 2)
        np.maximum(glyph, cv2.dilate(layer, np.ones((ky, kx), np.uint8)), out=glyph)
    return glyph


def squared_digit(label, rng):
    """Joined horizontal and vertical strokes as in low-resolution display faces."""
    glyph = np.zeros((48, 48), np.uint8)
    x0, x1, y0, y1 = 5, 42, 4, 43
    mid = int(rng.integers(19, 26))
    wx, wy = rng.integers(5, 13, 2)
    bars = {
        "a": (x0, y0, x1, y0+wy), "g": (x0, mid-wy//2, x1, mid+wy//2),
        "d": (x0, y1-wy, x1, y1), "f": (x0, y0, x0+wx, mid),
        "b": (x1-wx, y0, x1, mid), "e": (x0, mid, x0+wx, y1),
        "c": (x1-wx, mid, x1, y1),
    }
    for key in _SEG7_ON[label]:
        x, y, right, bottom = bars[key]
        glyph[y:bottom+1, x:right+1] = 255
    return glyph


# Labels are shuffled independently of ink and face colours. Stratify the
# held-out results by ink family so an entire failing hue is visible.
INKS = {"blue": (42, 93, 215), "green": (47, 158, 64), "cyan": (35, 156, 165),
        "warm": (212, 96, 41), "purple": (147, 62, 176), "neutral": (72, 72, 72)}


def screenshot_symbol(glyph, rng, family):
    """Composite at physical tile resolution, then use the live RGB extractor."""
    side = int(rng.integers(16, 50))
    inset = max(1, round(.10 * side))
    w, h = glyph.shape[1], glyph.shape[0]
    scale = rng.uniform(.47, .79) * side / max(w, h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    alpha = np.zeros((side, side), np.float32)
    x = (side-w)//2 + int(rng.integers(-1, 2))
    y = (side-h)//2 + int(rng.integers(-1, 2))
    alpha[y:y+h, x:x+w] = cv2.resize(glyph, (w, h), interpolation=cv2.INTER_AREA) / 255
    ink = np.clip(np.array(INKS[family]) + rng.integers(-35, 36, 3), 0, 255)
    bg = rng.integers(15, 241, 3)
    while np.linalg.norm(bg - ink) < 48:
        bg = rng.integers(15, 241, 3)
    ramp = np.linspace(-1, 1, side, dtype=np.float32)[:, None, None] * rng.uniform(-3, 3)
    tile = np.clip(bg + ramp + alpha[..., None] * (ink-bg), 0, 255).round().astype(np.uint8)
    _, symbol = observe(tile[inset:-inset, inset:-inset])
    return symbol if symbol is not None else np.zeros((SIZE, SIZE), np.uint8)


def samples(count, seed, validation, *, colour_tiles=False):
    rng = np.random.default_rng(seed)
    bank = font_bank(validation, colour_tiles=colour_tiles)
    labels = np.arange(count) % (OTHER + 1)
    rng.shuffle(labels)
    families = np.arange(count) % len(INKS)
    if colour_tiles:
        rng.shuffle(families)
    inputs = np.zeros((count, SIZE, SIZE), np.uint8)
    for i, label in enumerate(labels):
        if label == 0:
            continue
        if colour_tiles and not validation and 1 <= label <= 8 and rng.random() < .18:
            glyph = squared_digit(label, rng)
        elif not validation and 1 <= label <= 8 and rng.random() < .25:
            glyph = display_digit(label, rng)
        elif bank[label] and (label <= 8 or rng.random() < .45):
            glyph = bank[label][rng.integers(len(bank[label]))]
        else:
            glyph = draw_icon(label, rng, colour_tiles=colour_tiles, mix_monochrome=not validation)
        x, y, w, h = cv2.boundingRect(np.uint8(glyph > 63))
        crop = np.pad(glyph[y:y+h, x:x+w], 2)
        if validation:
            if rng.random() < .55:
                k = int(rng.integers(2, 4))
                crop = cv2.dilate(crop, np.ones((k, k), np.uint8))
        elif rng.random() < .60:
            ky, kx = rng.integers(1, 5, 2)
            crop = cv2.dilate(crop, np.ones((ky, kx), np.uint8))
        if not validation and rng.random() < .30:
            pixels = int(rng.integers(7, 15))
            small = cv2.resize(crop, (max(3, round(pixels * crop.shape[1] / crop.shape[0])), pixels),
                               interpolation=cv2.INTER_AREA)
            crop = cv2.resize(np.uint8(small >= rng.integers(65, 155)) * 255,
                              (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
        height = int(rng.integers(9, 38))
        width = max(3, round(height * crop.shape[1] / crop.shape[0] * rng.uniform(.70, 1.42)))
        glyph = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
        if rng.random() < .45:
            glyph = cv2.GaussianBlur(glyph, (3, 3), rng.uniform(.35, .8))
        glyph = np.uint8(255 * (glyph / 255) ** rng.uniform(.65, 1.6))
        inputs[i] = (screenshot_symbol(glyph, rng, tuple(INKS)[families[i]])
                     if colour_tiles else normalize_symbol(glyph))
    return (torch.from_numpy(inputs[:, None]).float().div_(255),
            torch.from_numpy(labels).long(), torch.from_numpy(families))


def browser_samples(count, seed):
    """Native-size hinted text from an offline Chrome page with known labels."""
    from playwright.sync_api import sync_playwright

    rng = np.random.default_rng(seed)
    inputs = np.zeros((count, SIZE, SIZE), np.uint8)
    labels = np.zeros(count, np.int64)
    fonts = ("Arial", "Segoe UI", "Calibri", "Consolas", "Courier New", "Times New Roman",
             "Bahnschrift", "Franklin Gothic Medium", "Rockwell", "Palatino Linotype", "Lucida Sans",
             "Calisto MT", "Bodoni MT", "Gill Sans MT", "Perpetua", "Yu Gothic", "Eras Demi ITC")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        fonts = [font for font in fonts if page.evaluate("""async name => {
            try { await new FontFace(name, 'local("' + name + '")').load(); return true }
            catch { return false }
        }""", font)]
        if not fonts:
            raise RuntimeError("No training fonts available to Chrome")
        meta = {"chrome": browser.version, "fonts": fonts, "seed": seed}
        pitch_choices = (14, 16, 18, 20, 24, 30, 38)
        columns, batch = 32, 512
        for start in range(0, count, batch):
            pitch = pitch_choices[(start // batch) % len(pitch_choices)]
            end = min(start + batch, count)
            tiles = []
            for i in range(start, end):
                n = int(rng.integers(1, 11))
                labels[i] = n if n <= FLAG_CLASS else OTHER
                bg = rng.integers(10, 246, 3)
                ink = rng.integers(256, size=3)
                while np.linalg.norm(bg - ink) < 50:
                    ink = rng.integers(256, size=3)
                dx, dy = rng.uniform(-.9, .9, 2)
                style = (f"background:rgb{tuple(bg.tolist())};color:rgb{tuple(ink.tolist())};"
                         f"font:{rng.choice([400,600,700,800])} {pitch*rng.uniform(.62,.86):.2f}px/1 "
                         f"'{rng.choice(fonts)}'")
                if n == FLAG_CLASS:
                    ch = browser_flag(rng, ink, bg, pitch)
                else:
                    ch = str(n) if n < 9 else rng.choice(list("09?ZX@%+*/"))
                tiles.append(f'<i style="{style}"><b style="transform:translate({dx:.2f}px,{dy:.2f}px)">'
                             f'{ch}</b></i>')
            css = (f"body{{margin:0}}main{{display:grid;grid-template-columns:repeat({columns},{pitch}px);"
                   f"width:max-content}}i{{height:{pitch}px;display:grid;place-items:center;overflow:hidden}}"
                   "b{font:inherit}")
            page.set_content(f"<style>{css}</style><main>{''.join(tiles)}</main>")
            with Image.open(BytesIO(page.locator("main").screenshot())) as image:
                pixels = np.asarray(image.convert("RGB"))
            inset = max(1, round(pitch * .1))
            for i in range(start, end):
                row, col = divmod(i - start, columns)
                x, y = pitch * col, pitch * row
                _, symbol = observe(pixels[y+inset:y+pitch-inset, x+inset:x+pitch-inset])
                if symbol is not None:
                    inputs[i] = symbol
        browser.close()
    return torch.from_numpy(inputs[:, None]).float().div_(255), torch.from_numpy(labels), meta


def browser_flag(rng, ink, bg, pitch):
    """Two independently coloured, connected materials rasterised at native size."""
    size = round(pitch * rng.uniform(.50, .74))
    pole = int(rng.integers(15, 25))
    width = int(rng.integers(3, 7))
    floor = int(rng.integers(18, 32))
    right = int(rng.integers(37, 48))
    cloth = ink if rng.random() < .35 else rng.integers(256, size=3)
    if np.linalg.norm(cloth - bg) < 50:
        cloth = ink
    base = '<rect x="3" y="40" width="42" height="6"/>' if rng.random() < .55 else ""
    tip = (f"{right},4 {right},{floor}" if rng.random() < .5 else f"{right},{(4+floor)//2}")
    flip = 'transform="translate(48 0) scale(-1 1)"' if rng.random() < .5 else ""
    return (f'<svg style="display:block" width="{size}" height="{size}" viewBox="0 0 48 48">'
            f'<g {flip} fill="currentColor"><rect x="{pole}" y="3" width="{width}" height="42"/>'
            f'{base}<polygon fill="rgb{tuple(cloth.tolist())}" points="{pole},3 {tip} {pole},{floor}"/>'
            '</g></svg>')


def board_samples(count, seed, *, keycaps=False):
    from experiments.small_board_screens import screens
    from ms.board import COVERED, FLAG
    from ms.desktop_grid import DesktopReader
    from ms.perception import Calibration

    symbols, labels = [], []
    pitches, fonts, skins = Counter(), Counter(), Counter()
    missing = 0
    for pixels, cells, total, info in screens(True, count, seed, keycaps=keycaps):
        rows, cols = cells.shape
        h, w = pixels.shape[:2]
        reader = DesktopReader(pixels, cells.shape, tuple(np.argwhere(cells == COVERED)[0]), total,
                               calibration=Calibration(rows, cols, 0, 0, w/cols, h/rows))
        for r, c in np.argwhere((cells > 0) | (cells == FLAG)):
            if keycaps:
                from ms.tile_surfaces import interior, residual_symbol
                marked = interior(reader.crop(pixels, r, c)).astype(np.int16)
                empty = interior(reader.crop(info["reference_pixels"], r, c))
                symbol = residual_symbol(np.abs(marked - empty))
            else:
                _, symbol = reader.observation(pixels, r, c)
            if symbol is None or not symbol.any():
                missing += 1
                continue
            symbols.append(symbol)
            labels.append(FLAG_CLASS if cells[r, c] == FLAG else int(cells[r, c]))
        pitches[info["pitch"]] += 1
        fonts[info["font"]] += 1
        skins[info["skin"]] += 1
    meta = dict(boards=count, seed=seed, native_symbols=len(labels), missing_ink=missing,
                classes=dict(Counter(labels)), boards_by_pitch=dict(pitches), boards_by_font=dict(fonts),
                boards_by_skin=dict(skins), chrome=info["chrome"])
    return torch.from_numpy(np.stack(symbols)[:, None]).float().div_(255), torch.tensor(labels), meta


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(6)
    model = TileNet()
    if not 0 <= args.retain_init < 1 or (args.retain_init and not args.init):
        raise ValueError("retain-init requires --init and must be in [0, 1)")
    if args.init:
        initial = torch.load(args.init, weights_only=True, map_location="cpu")
        model.load_state_dict(initial)
    if not 0 <= args.browser_samples < args.samples:
        raise ValueError("browser-samples must be smaller than the total training set")
    if args.board_screens < 0:
        raise ValueError("board-screens must be nonnegative")
    synthetic = args.samples - args.browser_samples
    train_rgb = synthetic * 3 // 4
    rgb, rgb_y, _ = samples(train_rgb, args.seed, False, colour_tiles=True)
    masks, masks_y, _ = samples(synthetic - train_rgb, args.seed + 1, False)
    x, y = torch.cat((rgb, masks)), torch.cat((rgb_y, masks_y))
    del rgb, masks
    if args.browser_samples:
        native, native_y, chrome_meta = browser_samples(args.browser_samples, args.seed + 4)
        x, y = torch.cat((x, native)), torch.cat((y, native_y))
        del native
    if args.board_screens:
        bx, by, board_meta = board_samples(args.board_screens, args.seed + 5, keycaps=args.keycaps)
        board_meta["keycaps"] = args.keycaps
        # Only mine errors on labelled training boards. Revisit the previous
        # model's uncertain or incorrect marks without duplicating test frames.
        hard = torch.empty(0, dtype=torch.long)
        if args.init:
            model.eval()
            with torch.inference_mode():
                probs = torch.cat([model(batch).softmax(1) for batch in bx.split(192)])
                hard = torch.where(probs.gather(1, by[:, None]).flatten() < MIN_CONFIDENCE)[0]
        board_meta["replayed_symbols"] = len(hard)
        x, y = torch.cat((x, bx, bx[hard])), torch.cat((y, by, by[hard]))
        del bx, by
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * .05)
    evaluations = [("masks", samples(3600, args.seed + 2, True)),
                   ("rgb_tiles", samples(7200, args.seed + 3, True, colour_tiles=True))]
    report = dict(seed=args.seed, training_examples=len(y), rgb_training_examples=train_rgb,
                  browser_training_examples=args.browser_samples,
                  epochs=args.epochs, learning_rate=args.lr, min_confidence=MIN_CONFIDENCE,
                  evaluation_seeds={"masks": args.seed + 2, "rgb_tiles": args.seed + 3})
    if args.browser_samples:
        report["training_renderer"] = chrome_meta
    if args.board_screens:
        report["board_training"] = board_meta
    if args.init:
        report["initial_weights_sha256"] = sha256(args.init.read_bytes()).hexdigest()
        report["retained_initial_fraction"] = args.retain_init
        report["before_training"] = {name: evaluate(model, data, name) for name, data in evaluations}
    for epoch in range(args.epochs):
        model.train()
        for ids in torch.randperm(len(y)).split(192):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
            loss.backward()
            opt.step()
        schedule.step()
        print(f"epoch {epoch+1} loss {loss.item():.4f}", flush=True)
    if args.retain_init:
        retain_initial(model, initial, args.retain_init)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    report["after_training"] = {name: evaluate(model, data, name) for name, data in evaluations}
    report["weights_sha256"] = sha256(args.out.read_bytes()).hexdigest()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["after_training"]["rgb_tiles"]["symbols"])


@torch.no_grad()
def retain_initial(model, initial, fraction):
    """Interpolate once after fine-tuning. Deployment still uses one network."""
    for name, value in model.named_parameters():
        value.lerp_(initial[name], fraction)


@torch.inference_mode()
def evaluate(model, data, name):
    model.eval()
    x, y, families = data
    scores, predicted = torch.cat([model(batch) for batch in x.split(192)]).softmax(1).max(1)
    accepted = (scores >= MIN_CONFIDENCE) & (predicted > 0) & (predicted < OTHER)

    def counts(group):
        return dict(examples=int(group.sum()), correct=int((group & accepted & (predicted == y)).sum()),
                    wrong=int((group & accepted & (predicted != y)).sum()),
                    rejected=int((group & ~accepted).sum()))

    symbols = (y > 0) & (y < OTHER)
    result = {"symbols": counts(symbols),
              "classes": {str(n): counts(y == n) for n in range(OTHER + 1)}}
    if name == "rgb_tiles":
        result["ink_families"] = {key: counts(symbols & (families == i)) for i, key in enumerate(INKS)}
        result["six_by_ink"] = {key: counts((y == 6) & (families == i)) for i, key in enumerate(INKS)}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=412081)
    p.add_argument("--samples", type=int, default=60000)
    p.add_argument("--browser-samples", type=int, default=0,
                   help="Include this many native-size Chrome tiles in --samples")
    p.add_argument("--board-screens", type=int, default=0,
                   help="Add labelled symbols from this many complete new Chrome board screenshots")
    p.add_argument("--keycaps", action="store_true", help="Render small glyphs on rounded, shaded board tiles")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--init", type=Path, help="Continue from an existing TileNet state dictionary")
    p.add_argument("--retain-init", type=float, default=0,
                   help="Fraction of the initial weights to retain after fine-tuning")
    p.add_argument("--lr", type=float, default=.0015)
    p.add_argument("--out", type=Path, default=WEIGHTS)
    p.add_argument("--report", type=Path, default=Path("reports/tile_vision.json"))
    train(p.parse_args())
