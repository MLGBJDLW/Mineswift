"""Train a signed-RGB TileNet on rendered glyphs and independent browser training boards."""

from pathlib import Path
import json
import cv2
import numpy as np
import torch
from torch import nn
from experiments.train_tile_vision import draw_icon, font_bank
from ms.tile_vision import OTHER, FLAG_CLASS, TileNet, WEIGHTS, chroma_symbol


def synthetic(count, seed, validation=False):
    rng = np.random.default_rng(seed)
    bank = font_bank(validation, colour_tiles=True)
    ys = np.arange(count) % (OTHER + 1)
    rng.shuffle(ys)
    palette = np.array(
        [
            (0, 0, 0),
            (35, 35, 210),
            (25, 110, 40),
            (210, 35, 25),
            (32, 32, 128),
            (135, 35, 25),
            (20, 127, 135),
            (40, 40, 40),
            (105, 105, 105),
            (200, 35, 35),
            (30, 30, 30),
            (80, 50, 80),
        ]
    )
    xs = []
    for label in ys:
        side = int(rng.integers(12, 30))
        bg = rng.integers(30, 246, 3)
        face = np.broadcast_to(bg, (side, side, 3)).copy().astype(np.float32)
        if label:
            if bank[label] and (label <= 8 or rng.random() < 0.25):
                glyph = bank[label][rng.integers(len(bank[label]))]
            else:
                glyph = draw_icon(label, rng, colour_tiles=True, mix_monochrome=True)
            x, y, w, h = cv2.boundingRect(np.uint8(glyph > 63))
            scale = rng.uniform(0.48, 0.91) * side / max(w, h)
            nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
            a = (
                cv2.resize(
                    glyph[y : y + h, x : x + w], (nw, nh), interpolation=cv2.INTER_AREA
                )[..., None]
                / 255
            )
            fg = (
                rng.integers(0, 256, 3)
                if rng.random() < 0.55
                else np.clip(palette[label] + rng.integers(-25, 26, 3), 0, 255)
            )
            ox, oy = (side - nw) // 2, (side - nh) // 2
            ink = bg + a * (fg - bg)
            if label == FLAG_CLASS and rng.random() < 0.5:
                ink[nh // 2 :] = bg + a[nh // 2 :] * (rng.integers(0, 80, 3) - bg)
            face[oy : oy + nh, ox : ox + nw] = ink
        xs.append(chroma_symbol(face.astype(np.uint8)))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(ys)


def browser_training(count, seed):
    from experiments.small_board_screens import screens
    from ms.board import FLAG
    from ms.tile_surfaces import interior

    xs, ys = [], []
    for image, truth, _, info in screens(True, count, seed, keycaps=True):
        h, w = truth.shape
        py, px = image.shape[0] // h, image.shape[1] // w
        for r, c in np.argwhere((truth > 0) | (truth == FLAG)):
            box = np.s_[r * py : (r + 1) * py, c * px : (c + 1) * px]
            xs.append(
                chroma_symbol(
                    interior(image[box]), interior(info["reference_pixels"][box])
                )
            )
            ys.append(FLAG_CLASS if truth[r, c] == FLAG else int(truth[r, c]))
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys)


def main():
    torch.manual_seed(5200100)
    torch.set_num_threads(3)
    x, y = synthetic(14400, 5200100)
    bx, by = browser_training(36, 5200101)
    x, y = torch.cat([x, bx]), torch.cat([y, by])
    val, truth = synthetic(3600, 5200102, True)
    net = TileNet(4)
    old = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    w = net[0].weight.detach().clone().zero_()
    w[:, :1] = old["0.weight"]
    net.load_state_dict(dict(old, **{"0.weight": w}))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00018)
    for _ in range(6):
        for ids in torch.randperm(len(y)).split(96):
            loss = nn.functional.cross_entropy(net(x[ids]), y[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        probs = torch.cat([net(v).softmax(1) for v in val.split(128)])
        conf, pred = probs.max(1)
    path = WEIGHTS.with_name("tile_chroma.pt")
    torch.save(net.state_dict(), path)
    report = dict(
        training_seed=5200100,
        browser_seed=5200101,
        validation_seed=5200102,
        epochs=6,
        train=len(y),
        browser_symbols=len(by),
        heldout=len(truth),
        top1=int((pred == truth).sum()),
        correct_at_gate=int(((conf >= 0.9995) & (pred == truth)).sum()),
        wrong_at_gate=int(((conf >= 0.9995) & (pred != truth)).sum()),
    )
    Path("reports/chroma_training.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(report)


if __name__ == "__main__":
    main()
