"""Transfer the glyph encoder to numerals 0..12 for triangular and hexagonal screenshots."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

from experiments.glyph_data import encode, fonts, palette
from experiments.rare_digits import corpus
from ms.tile_expert import ContrastNet, FusedGlyphNet


def digits(split):
    bank = {n: [] for n in range(9, 13)}
    for path in fonts(split):
        for size in (14, 19, 35, 64):
            font = ImageFont.truetype(str(path), size)
            for n in bank:
                try:
                    x, y, r, b = font.getbbox(str(n))
                    im = Image.new("L", (r - x, b - y))
                    ImageDraw.Draw(im).text((-x, -y), str(n), font=font, fill=255)
                except OSError:
                    continue
                if im.getbbox() is not None:
                    bank[n].append(np.asarray(im.crop(im.getbbox())))
    if split == "train":
        for k in bank:
            for face in (
                cv2.FONT_HERSHEY_SIMPLEX,
                cv2.FONT_HERSHEY_DUPLEX,
                cv2.FONT_HERSHEY_TRIPLEX,
            ):
                for weight in (1, 3, 5):
                    glyph = np.zeros((80, 110), np.uint8)
                    cv2.putText(glyph, str(k), (8, 62), face, 1.75, 255, weight, cv2.LINE_AA)
                    x, y, w, h = cv2.boundingRect(np.uint8(glyph > 30))
                    bank[k].append(glyph[y : y + h, x : x + w])
    return bank


def high_samples(out, split, seed, count):
    rng = np.random.default_rng(seed)
    bank = digits(split)
    records = []
    for label in rng.integers(9, 13, count):
        maps = bank[label]
        glyph = maps[int(rng.integers(len(maps)))]
        bg, fg = palette(int(rng.integers(1, 9)), rng)
        side = int(rng.integers(14, 46))
        patch = np.broadcast_to(bg, (side, side, 3)).copy()
        scale = side * rng.uniform(0.45, 0.83) / max(glyph.shape)
        w = min(side - 2, max(4, round(scale * glyph.shape[1] * rng.uniform(0.76, 1.18))))
        h = min(side - 2, max(5, round(scale * glyph.shape[0] * rng.uniform(0.75, 1.20))))
        alpha = (
            cv2.resize(glyph, (w, h), interpolation=int(rng.choice((1, 1, 2, 3, 3))))[..., None]
            / 255
        )
        x = int(np.clip((side - w) // 2 + rng.integers(-1, 2), 0, side - w))
        y = int(np.clip((side - h) // 2 + rng.integers(-2, 3), 0, side - h))
        patch[y : y + h, x : x + w] = bg + alpha * (fg - bg)
        if rng.random() < 0.35:
            patch = cv2.GaussianBlur(patch, (3, 3), float(rng.uniform(0.3, 0.8)))
        ink, rgb = encode(np.uint8(patch.clip(0, 255)))
        records.append((ink, rgb, label))
    ink, rgb, y = zip(*records)
    np.savez(out, ink=np.stack(ink), rgb=np.stack(rgb), labels=np.array(y, np.int64))


def build_data(folder, split, count, seed):
    high = folder / f"extra-digits-{split}.npz"
    if not high.exists():
        high_samples(high, split, seed, count)
    inputs = sorted((folder / split).glob("*.npz"))
    if split == "train":
        inputs = inputs[::2] + sorted((folder / "extra").glob("*.npz"))[::5]
    a, b = corpus(inputs)
    b[b >= 9] += 4
    c, d = corpus([high])
    return torch.cat((a, c)), torch.cat((b, d))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    x, y = build_data(args.folder, "train", 125000, args.seed)
    vx, vy = build_data(args.folder, "valid", 15000, args.seed + 1)
    saved = torch.load(args.fusion, weights_only=True, map_location="cpu")
    print("data", len(x), y.bincount().tolist(), flush=True)
    if args.dual:
        if saved.get("model") != "ContrastNet":
            raise ValueError("second reader requires the contrast model")
        u, v = corpus(sorted((args.folder / "orientations").glob("*.npz")))
        x, y = torch.cat((x, u)), torch.cat((y, v))
        print("with upright polygon marks", len(x), y.bincount().tolist(), flush=True)
    net = ContrastNet(17) if args.dual else FusedGlyphNet(17)
    state = net.state_dict()
    for name, t in saved["state"].items():
        if state[name].shape == t.shape:
            state[name] = t
        else:
            state[name][:9] = t[:9]
            state[name][13:] = t[9:]
    net.load_state_dict(state)
    device = args.device
    net.to(device)
    if device == "cuda":
        net.to(memory_format=torch.channels_last)
    x, y = x.to(device), y.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.005)
    bs = 512
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0012, epochs=args.epochs, steps_per_epoch=math.ceil(len(y) / bs), pct_start=0.12
    )
    best = float("inf")
    history = []
    for epoch in range(args.epochs):
        t = time.perf_counter()
        net.train()
        for ids in torch.randperm(len(y), device=device).split(bs):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = F.cross_entropy(net(x[ids]), y[ids])
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.inference_mode():
            z = torch.cat([net(a.to(device)).cpu() for a in vx.split(bs)])
            score = F.cross_entropy(z, vy).item()
            confidence, label = z.softmax(1).max(1)
            chosen = confidence >= 0.999
            history.append(
                dict(
                    epoch=epoch + 1,
                    nll=score,
                    accuracy=(label == vy).float().mean().item(),
                    accepted=int(chosen.sum()),
                    wrong=int(((label != vy) & chosen).sum()),
                )
            )
            if score < best:
                best = score
                weights = {k: v.cpu() for k, v in net.state_dict().items()}
                if args.dual:
                    bundle = torch.load(args.dual, weights_only=True, map_location="cpu")
                    if bundle["classes"] != 17:
                        raise ValueError("wrong polygon model")
                    bundle["contrast"] = weights
                else:
                    bundle = dict(classes=17, model=weights)
                torch.save(bundle, args.out)
        print(history[-1], round(time.perf_counter() - t, 1), "s", flush=True)
    report = dict(
        history=history,
        seed=args.seed,
        torch=str(torch.__version__),
        count=len(x),
        labels=y.bincount().tolist(),
        validation=len(vy),
        initial=hashlib.sha256(args.fusion.read_bytes()).hexdigest(),
        sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
    )
    if args.dual:
        report["first_reader"] = hashlib.sha256(args.dual.read_bytes()).hexdigest()
    args.report.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "fusion", "out", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--seed", type=int, default=7_406_200)
    p.add_argument(
        "--dual", type=Path, help="retain the first polygon encoder and train a contrast reader"
    )
    train(p.parse_args())
