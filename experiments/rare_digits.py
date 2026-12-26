"""Joint rare-digit training with independent appearance and contour stems."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ms.tile_expert import SCHEMA, ContrastNet, FusedGlyphNet, StructureNet


def corpus(paths):
    sizes = []
    for p in paths:
        with np.load(p) as data:
            sizes.append(len(data["labels"]))
    x = np.empty((sum(sizes), 24, 24, 4), np.uint8)
    y = np.empty(sum(sizes), np.int64)
    first = 0
    for path, n in zip(paths, sizes, strict=True):
        with np.load(path) as data:
            part = slice(first, first + n)
            x[part, :, :, 0] = data["ink"]
            x[part, :, :, 1:] = data["rgb"]
            y[part] = data["labels"]
        first += n
    return torch.from_numpy(x).permute(0, 3, 1, 2), torch.from_numpy(y)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    splits = ["train", "extra", "hard", "rare"]
    if args.contrast or args.structure:
        splits.append("variants")
    if args.structure:
        splits.append("slope")
    parts = []
    for split in splits:
        files = sorted((args.folder / split).glob("*.npz"))
        if not files:
            raise ValueError(f"no training inputs for {split}")
        parts.extend(files)
    x, y = corpus(parts)
    vx, vy = corpus(sorted((args.folder / "valid").glob("*.npz")))
    network = StructureNet if args.structure else ContrastNet if args.contrast else FusedGlyphNet
    report = dict(
        seed=args.seed,
        epochs=args.epochs,
        model=network.__name__,
        training=len(x),
        labels=y.bincount().tolist(),
        history=[],
        version=str(torch.__version__),
        inputs={
            p.relative_to(args.folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in parts
        },
    )
    print(report["labels"], flush=True)
    device = args.device
    net = network().to(device)
    if device == "cuda":
        net.to(memory_format=torch.channels_last)
    x, y = x.to(device), y.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.006)
    n = args.batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0025, epochs=args.epochs, steps_per_epoch=math.ceil(len(y) / n), pct_start=0.12
    )
    best = float("inf")
    for epoch in range(args.epochs):
        t = time.perf_counter()
        net.train()
        for sel in torch.randperm(len(y), device=device).split(n):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = net(x[sel])
                loss = F.cross_entropy(logits, y[sel])
            loss.backward()
            opt.step()
            scheduler.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(group.to(device)).cpu() for group in vx.split(n)])
            correct = pred.argmax(1) == vy
            nll = F.cross_entropy(pred, vy, reduction="none")
            score = float(nll.mean() + 0.4 * nll[vy == 7].mean() + 0.15 * nll[vy == 8].mean())
            info = dict(
                epoch=epoch + 1,
                score=score,
                nll=float(nll.mean()),
                correct=int(correct.sum()),
                seven=int(correct[vy == 7].sum()),
                eight=int(correct[vy == 8].sum()),
                seconds=time.perf_counter() - t,
            )
            report["history"].append(info)
            print(info, flush=True)
            if score < best:
                best = score
                report["selected"] = epoch + 1
                torch.save(
                    dict(
                        state={k: v.detach().cpu() for k, v in net.state_dict().items()},
                        schema=SCHEMA,
                        examples=len(y),
                        model=network.__name__,
                    ),
                    args.out,
                )
    report["weights"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.report.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=7_401_301)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch", type=int, default=512)
    architecture = p.add_mutually_exclusive_group()
    architecture.add_argument("--contrast", action="store_true")
    architecture.add_argument("--structure", action="store_true")
    train(p.parse_args())
