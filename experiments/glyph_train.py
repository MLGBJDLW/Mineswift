"""Train independent stroke and RGB readers, calibrate and audit by digit."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ms.tile_expert import CLASSES, SCHEMA, GlyphNet


def dataset(folder, split, extra=False, hard=False):
    paths = sorted((folder / split).glob("*.npz"))
    if extra:
        paths.extend(sorted((folder / "extra").glob("*.npz")))
    if hard:
        paths.extend(sorted((folder / "hard").glob("*.npz")))
    if not paths:
        raise ValueError(f"missing {split} dataset")
    features = []
    for path in paths:
        with np.load(path) as rows:
            features.append(
                (rows["ink"][:, None], rows["rgb"].transpose(0, 3, 1, 2), rows["labels"])
            )
    arrays = tuple(torch.from_numpy(np.concatenate(items)) for items in zip(*features))
    return arrays, {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }


@torch.inference_mode()
def predict(model, x, device):
    model.eval()
    return torch.cat([model(part.to(device)).cpu() for part in x.split(512)])


def summarize(a, b, y, thresholds):
    pa, ia = a.softmax(1).max(1)
    pb, ib = b.softmax(1).max(1)
    result = {}
    for n in range(1, 9):
        valid = (ia == n) & (ib == n) & (pa >= thresholds[n]) & (pb >= thresholds[n])
        truth = y == n
        result[str(n)] = {
            "total": int(truth.sum()),
            "correct": int((valid & truth).sum()),
            "false_accepts": int((valid & ~truth).sum()),
            "stroke_top1": int((truth & (ia == n)).sum()),
            "rgb_top1": int((truth & (ib == n)).sum()),
        }
    return result


def calibrate(a, b, y):
    pa, ia = a.softmax(1).max(1)
    pb, ib = b.softmax(1).max(1)
    thresholds = [1.1] * CLASSES
    for n in range(1, 9):
        conflict = torch.minimum(pa, pb)[(ia == n) & (ib == n) & (y != n)]
        worst = float(conflict.max()) if len(conflict) else 0.0
        # Both networks must agree. A saturated counterexample disables
        # direct use of this class, keeping the board-constraint path.
        for value in (0.985, 0.995, 0.999, 0.9995, 0.9999, 0.99999, 1.00001):
            if value > worst:
                thresholds[n] = value
                break
    return thresholds


def train_one(data, val, channel, args):
    device = args.device
    torch.manual_seed(args.seed + channel)
    x = data[channel].to(device)
    labels = data[2].to(device)
    net = GlyphNet((1, 3)[channel]).to(device)
    if args.initial:
        base = torch.load(args.initial, weights_only=True, map_location="cpu")
        if base["schema"] != SCHEMA:
            raise ValueError("unexpected initial model")
        net.load_state_dict(base["models"][channel])
    if device == "cuda":
        net.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    weights = labels.bincount(minlength=CLASSES).float()
    weights = (weights.mean() / weights.clamp_min(1)).sqrt().clamp(0.6, 1.8)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.003)
    batch = args.batch
    epoch_steps = math.ceil(len(x) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        0.00065 if args.initial else 0.003,
        epochs=args.epochs,
        steps_per_epoch=epoch_steps,
        pct_start=0.1,
    )
    best = float("inf")
    history = []
    for epoch in range(args.epochs):
        net.train()
        t = time.perf_counter()
        for ids in torch.randperm(len(x), device=device).split(batch):
            values, target = x[ids], labels[ids]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = net(values)
                loss = F.cross_entropy(logits, target, weight=weights)
            loss.backward()
            opt.step()
            sched.step()
        logits = predict(net, val[channel], device)
        nll = float(F.cross_entropy(logits, val[2]))
        accuracy = (logits.argmax(1) == val[2]).float().mean().item()
        history.append(dict(epoch=epoch + 1, nll=nll, top1=accuracy))
        print("view", channel, history[-1], round(time.perf_counter() - t, 1), "s", flush=True)
        if nll < best:
            best = nll
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state, history


def run(args):
    torch.set_num_threads(2)
    seeds = {
        "seed": args.seed,
        "device": args.device,
        "torch": str(torch.__version__),
        "epochs": args.epochs,
        "batch_size": args.batch,
    }
    if args.audit:
        data, hashes = dataset(
            args.folder, "sealed" if args.hard else "check" if args.extra else "test"
        )
        saved = torch.load(args.out, map_location="cpu", weights_only=True)
        states, thresholds = saved["models"], saved["thresholds"]
        report = {"test": hashes, "checkpoint": hashlib.sha256(args.out.read_bytes()).hexdigest()}
    else:
        train, inputs = dataset(args.folder, "train", args.extra, args.hard)
        data, validation = dataset(args.folder, "valid")
        report = dict(
            settings=seeds,
            inputs=inputs,
            validation=validation,
            examples=len(train[2]),
            label_counts=train[2].bincount(minlength=CLASSES).tolist(),
        )
        if args.initial:
            report["initial_sha256"] = hashlib.sha256(args.initial.read_bytes()).hexdigest()
        print(report["examples"], report["label_counts"], flush=True)
        states, history = [], []
        for channel in range(2):
            state, curves = train_one(train, data, channel, args)
            states.append(state)
            history.append(curves)
            torch.save(state, args.out.with_suffix(f".{channel}.tmp"))
        report["training"] = history
    logits = []
    for ch, weights in enumerate(states):
        model = GlyphNet((1, 3)[ch])
        model.load_state_dict(weights)
        # Calibrate on the CPU path used by the app.
        logits.append(predict(model, data[ch], "cpu"))
    if not args.audit:
        thresholds = calibrate(*logits, data[2])
        bundle = dict(
            schema=SCHEMA, models=states, thresholds=thresholds, examples=report["examples"]
        )
        if args.initial:
            bundle["previous_rgb"] = torch.load(
                args.initial, weights_only=True, map_location="cpu"
            )["models"][1]
        torch.save(bundle, args.out)
        report["checkpoint"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    report["thresholds"] = thresholds
    report["per_digit"] = summarize(*logits, data[2], thresholds)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report["per_digit"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=7_401_100)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--hard", action="store_true")
    p.add_argument("--initial", type=Path)
    run(p.parse_args())
