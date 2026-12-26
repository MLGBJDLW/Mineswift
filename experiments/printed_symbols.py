"""Train OCR for printed digits, F and flag pictograms using independent fonts and vector drawing."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from experiments.train_tile_vision import FLAG_CLASS, OTHER, draw_icon
from ms.tile_vision import WEIGHTS, TileNet, chroma_symbol, observe


def glyphs(fonts):
    bank = [[] for _ in range(11)]
    for name in fonts:
        try:
            font = ImageFont.truetype(name, 48)
        except OSError:
            continue
        for px in (8, 10, 12, 14, 18, 26, 48):
            hinted = font.font_variant(size=px)
            for char in "12345678F!?0PEBTYJLZ+×☀❀@§※●★":
                label = int(char) if char in "12345678" else 9 if char == "F" else 0
                im = Image.new("L", (80, 80))
                ImageDraw.Draw(im).text((3, 3), char, font=hinted, fill=255)
                bank[label].append(np.asarray(im))
    return bank


def waving(rng):
    im = np.zeros((56, 56), np.uint8)
    x, y = rng.integers(5, 12, 2)
    w, h = int(rng.integers(28, 41)), int(rng.integers(16, 28))
    wave = rng.uniform(-1, 1) * h * 0.3
    xx = np.linspace(x, x + w, 16)
    yy = y + h * 0.17 + wave * np.sin(np.linspace(0, 2 * np.pi, 16))
    polygon = np.concatenate(
        [np.stack([xx, yy], axis=1), np.stack([xx, yy + h], axis=1)[::-1]]
    )
    cv2.fillPoly(im, [polygon.astype(np.int32)], 255)
    pole = max(1, x - int(rng.integers(0, 5)))
    cv2.line(
        im,
        (pole, int(y)),
        (pole, int(rng.integers(43, 53))),
        255,
        int(rng.integers(2, 5)),
    )
    return im


def samples(n, seed, fonts):
    rng = np.random.default_rng(seed)
    bank = glyphs(fonts)
    xs, colours, targets = [], [], []
    for i in range(n):
        label = int(rng.integers(11))
        if label == 10:
            im = waving(rng) if i % 2 else draw_icon(FLAG_CLASS, rng, colour_tiles=True)
        elif label == 0 and i % 4 == 0:
            im = draw_icon(OTHER, rng, colour_tiles=True)
        else:
            im = bank[label][rng.integers(len(bank[label]))]
        x, y, w, h = cv2.boundingRect(np.uint8(im > 40))
        if not min(w, h):
            continue
        side = int(rng.integers(13, 38))
        scale = side * rng.uniform(0.28, 0.85) / max(w, h)
        nw, nh = (
            max(1, round(w * scale * rng.uniform(0.85, 1.12))),
            max(1, round(h * scale)),
        )
        alpha = (
            cv2.resize(
                im[y : y + h, x : x + w], (nw, nh), interpolation=cv2.INTER_AREA
            )[:, :, None]
            / 255
        )
        bg, fg = rng.integers(0, 256, (2, 3))
        tile = np.full((side, side, 3), bg, np.uint8)
        r, c = (side - nh) // 2, (side - nw) // 2
        if i % 3 == 0 and min(nh, nw) > 2:
            # Subpixel antialiasing affects the three RGB channels differently.
            alpha = np.concatenate(
                [
                    alpha * 0.7 + np.roll(alpha, shift, axis=1) * 0.3
                    for shift in (-1, 0, 1)
                ],
                axis=2,
            )
        if i % 7 == 0:
            shadow = tile[r + 1 : r + 1 + nh, c + 1 : c + 1 + nw]
            if shadow.shape[:2] == (nh, nw):
                shadow[:] = bg + alpha * 0.45 * (rng.integers(0, 256, 3) - bg)
        tile[r : r + nh, c : c + nw] = tile[r : r + nh, c : c + nw] + alpha * (
            fg - tile[r : r + nh, c : c + nw].astype(np.int16)
        )
        _, ink = observe(tile)
        if ink is not None and ink.any():
            xs.append(ink)
            colours.append(chroma_symbol(tile).astype(np.float16))
            targets.append(label)
    return (
        torch.from_numpy(np.stack(xs))[:, None],
        torch.from_numpy(np.stack(colours)),
        torch.tensor(targets),
    )


def main():
    torch.set_num_threads(3)
    torch.manual_seed(6_550_020)
    train = samples(
        39600,
        6_550_020,
        [
            "arial.ttf",
            "arialbd.ttf",
            "ariblk.ttf",
            "times.ttf",
            "timesbd.ttf",
            "courbd.ttf",
            "segoeui.ttf",
            "impact.ttf",
            "calibrib.ttf",
            "consolab.ttf",
            "lucon.ttf",
        ],
    )
    valid = samples(6600, 6_550_021, ["verdana.ttf", "georgiab.ttf", "tahomabd.ttf"])
    outputs, models = [], []
    for i, ch in enumerate((1, 4)):
        model = TileNet(ch, 11)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)

        def view(batch, channels=ch):
            return batch.float() / (255 if channels == 1 else 1)

        for _ in range(9):
            for ids in torch.randperm(len(train[2])).split(128):
                loss = torch.nn.functional.cross_entropy(
                    model(view(train[i][ids])), train[2][ids]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            outputs.append(
                torch.cat(
                    [model.eval()(view(v)).softmax(1) for v in valid[i].split(128)]
                )
            )
        models.append(model.state_dict())
    (p, a), (q, b) = [o.max(1) for o in outputs]
    accepted = (a == b) & (a > 0) & (p >= 0.9995) & (q >= 0.9995)
    # Exclude any class with a held-out false positive at the predetermined threshold.
    enabled = [
        v
        for v in range(1, 11)
        if int(((a == v) & accepted).sum()) >= 20
        and not ((a == v) & accepted & (valid[2] != a)).any()
    ]
    result = {
        "frames": len(a),
        "enabled": enabled,
        "accepted": int((accepted & torch.isin(a, torch.tensor(enabled))).sum()),
    }
    torch.save(
        {"models": models, "enabled": enabled}, WEIGHTS.with_name("tile_printed.pt")
    )
    Path("reports/stage2_printed.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )


@torch.inference_mode()
def calibrate_flag():
    path = WEIGHTS.with_name("tile_printed.pt")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    ink, rgb, target = samples(
        15000, 6_550_022, ["trebucbd.ttf", "cour.ttf", "cambria.ttc", "bahnschrift.ttf"]
    )
    results = []
    for ch, x, state in zip((1, 4), (ink, rgb), saved["models"]):
        net = TileNet(ch, 11).eval()
        net.load_state_dict(state)
        out = torch.cat(
            [
                net(batch.float() / (255 if ch == 1 else 1)).softmax(1)
                for batch in x.split(128)
            ]
        )
        results.append(out.max(1))
    (p, a), (q, b) = results
    gate = 1.01
    for t in (0.999, 0.9995, 0.9999):
        approved = (a == 9) & (b == 9) & (p >= 0.90) & (q >= t)
        if int(approved.sum()) >= 100 and not (approved & (target != 9)).any():
            gate = t
            break
    saved["repeated_f_threshold"] = gate
    torch.save(saved, path)
    report = Path("reports/stage2_printed.json")
    summary = json.loads(report.read_bytes())
    summary["repeated_f_calibration"] = {
        "frames": len(target),
        "threshold": gate,
        "accepted": int(((a == 9) & (b == 9) & (p >= 0.9) & (q >= gate)).sum()),
        "false_positives": int(
            ((a == 9) & (b == 9) & (p >= 0.9) & (q >= gate) & (target != 9)).sum()
        ),
    }
    report.write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate-only", action="store_true")
    torch.set_num_threads(3)
    if not parser.parse_args().calibrate_only:
        main()
    calibrate_flag()
