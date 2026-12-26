"""Train separate ink and signed-RGB question detectors with disjoint font families."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from experiments.train_tile_vision import FLAG_CLASS, MINE_CLASS, OTHER, draw_icon
from ms.tile_vision import WEIGHTS, TileNet, chroma_symbol, observe


def dataset(count, seed, fonts):
    rng = np.random.default_rng(seed)
    bank = [[], []]
    for name in fonts:
        font = ImageFont.truetype(name, 42)
        for ch in "12345678!i;j:%+×△⚑()@?":
            canvas = Image.new("L", (72, 72))
            ImageDraw.Draw(canvas).text((3, 3), ch, font=font, fill=255)
            bank[int(ch == "?")].append(np.asarray(canvas))
    inks, colours, labels = [], [], []
    for i in range(count):
        y = int(i % 3 == 0)
        if not y and i % 4 == 0:
            glyph = draw_icon(
                rng.choice([FLAG_CLASS, MINE_CLASS, OTHER]), rng, colour_tiles=True
            )
        else:
            glyph = bank[y][rng.integers(len(bank[y]))]
        x, top, w, h = cv2.boundingRect(np.uint8(glyph > 60))
        side = int(rng.integers(15, 34))
        scale = rng.uniform(0.55, 0.9) * side / max(w, h)
        a = (
            cv2.resize(
                glyph[top : top + h, x : x + w],
                (max(1, round(w * scale)), max(1, round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            / 255
        )
        bg, fg = rng.integers(0, 256, (2, 3))
        face = np.full((side, side, 3), bg, np.uint8)
        r, c = (side - a.shape[0]) // 2, (side - a.shape[1]) // 2
        face[r : r + a.shape[0], c : c + a.shape[1]] = bg + a[:, :, None] * (fg - bg)
        _, ink = observe(face)
        if ink is not None and ink.any():
            inks.append(ink)
            colours.append(chroma_symbol(face))
            labels.append(y)
    return (
        torch.from_numpy(np.stack(inks))[:, None].float() / 255,
        torch.from_numpy(np.stack(colours)),
        torch.tensor(labels),
    )


def main():
    torch.set_num_threads(2)
    torch.manual_seed(6_550_000)
    train = dataset(
        12000,
        6_550_000,
        ["arial.ttf", "consolab.ttf", "segoeui.ttf", "timesbd.ttf", "calibrib.ttf"],
    )
    valid = dataset(3000, 6_550_001, ["verdana.ttf", "georgiab.ttf", "tahomabd.ttf"])
    models, passes = [], []
    for i, ch in enumerate((1, 4)):
        model = TileNet(ch, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        for _ in range(7):
            for ids in torch.randperm(len(train[2])).split(96):
                loss = torch.nn.functional.cross_entropy(
                    model(train[i][ids]), train[2][ids]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            passes.append(
                torch.cat(
                    [model.eval()(v).softmax(1)[:, 1] for v in valid[i].split(96)]
                )
                >= 0.999
            )
        models.append(model.state_dict())
    accept = passes[0] & passes[1]
    result = {
        "frames": len(accept),
        "accepted": int(accept.sum()),
        "incorrect": int((accept & (valid[2] == 0)).sum()),
    }
    if not result["accepted"] or result["incorrect"]:
        raise ValueError(result)
    torch.save(
        {"models": models, "validation": result}, WEIGHTS.with_name("tile_question.pt")
    )
    Path("reports/stage2_question.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
