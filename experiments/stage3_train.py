"""Fit the third conditional actor, then calibrate it on independent seed splits."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ms.counterfactual import FEATURES, ConditionalActor


def fold(seed):
    return int.from_bytes(sha256(str(seed).encode()).digest()[:4], "big") % 10


def load(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    files = sorted(folder.glob("*.npz"))
    if not (
        len(files) == plan["target"]
        and len(files) >= 30000
        and 64 <= plan["draws"] <= 128
    ):
        raise ValueError(
            "complete the registered 30,000-position collection before fitting"
        )
    n = len(files)
    cells = torch.empty((n, 16, 30), dtype=torch.int8)
    planes = torch.empty((n, len(FEATURES), 16, 30))
    ids = torch.zeros((n, 8), dtype=torch.long)
    safe = torch.zeros((n, 8))
    won = torch.zeros_like(safe)
    folds = torch.empty(n, dtype=torch.int8)
    for i, path in enumerate(files):
        with np.load(path, allow_pickle=False) as d:
            seed = int(d["seed"])
            if seed != int(path.stem) or not plan["seed"] <= seed < plan["end"]:
                raise ValueError("teacher seed mismatch")
            choices = d["choices"]
            s, w = d["safe"], d["wins"]
            if (
                not 1 <= len(choices) <= 8
                or len(set(choices)) != len(choices)
                or np.any(w < 0)
                or np.any(w > s)
                or np.any(s > plan["draws"])
            ):
                raise ValueError("invalid terminal counts")
            cells[i] = torch.from_numpy(d["cells"])
            planes[i] = torch.from_numpy(d["planes"])
            ids[i, : len(choices)] = torch.from_numpy(choices)
            safe[i, : len(choices)] = torch.from_numpy(s)
            won[i, : len(choices)] = torch.from_numpy(w)
            folds[i] = fold(seed)
    return plan, folds, (cells, planes, ids, safe, won)


def calibration(logits, survival, safe, won, hidden, folds, draws):
    temp = folds == 8

    def nll(t):
        terms = F.binary_cross_entropy_with_logits(
            logits[temp] / t, won[temp] / safe[temp].clamp_min(1), reduction="none"
        )
        return float((terms * safe[temp]).sum() / safe[temp].sum())

    temperature = min(np.linspace(0.55, 2.5, 40).tolist(), key=nll)
    scores = (logits / temperature).sigmoid() * survival
    scores[safe == 0] = -1
    best = scores.argmax(1)[:, None]
    gains = (scores.gather(1, best) - scores[:, :1])[:, 0]
    observed = (won.gather(1, best) - won[:, :1])[:, 0] / draws
    band = (hidden >= 48).long() + (hidden >= 160).long()
    margins, stats = [], []
    for j in range(3):
        select = (folds == 9) & (band == j) & (best[:, 0] != 0) & (safe[:, 0] > 0)
        residual = (gains - observed)[select]
        n = len(residual)
        # Each observation is a difference of paired terminal means from one independent seed.
        bound = (
            float(residual.mean() + 1.96 * residual.std() / n**0.5) if n >= 64 else 1.0
        )
        margins.append(max(0.008, bound))
        stats.append({"positions": n, "upper_bias": bound})
    return {
        "temperature": temperature,
        "margins": margins,
        "bands": stats,
        "nll": nll(temperature),
        "uncalibrated_nll": nll(1.0),
    }


def train(a):
    torch.manual_seed(6_550_100)
    torch.set_num_threads(a.threads)
    plan, folds, data = load(a.data)
    cells, planes, ids, safe, won = data
    training = torch.where(folds < 8)[0]
    valid = torch.where(folds >= 8)[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = ConditionalActor().to(device)
    init = torch.load(a.init, map_location="cpu", weights_only=True)
    if tuple(init["features"]) != FEATURES:
        raise ValueError("feature schema mismatch")
    net.load_state_dict(init["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005)
    history = []
    for epoch in range(a.epochs):
        losses = []
        for ix in training[torch.randperm(len(training))].split(64):
            c, p, choices, s, w = [v[ix].to(device) for v in data]
            # Sample the four D2 orientations during fitting. Inference averages all four.
            axes = ((), (-2,), (-1,), (-2, -1))[int(torch.randint(4, ()))]
            tokens = F.one_hot(c.long() + 4, 13).permute(0, 3, 1, 2).float()
            x = torch.cat([tokens, p], 1).flip(axes)
            logits = (
                net.head(net.blocks(F.silu(net.encoder(x))))
                .flip(axes)
                .flatten(1)
                .gather(1, choices)
            )
            target = w / s.clamp_min(1)
            survival = 1 - p[:, 0].flatten(1).gather(1, choices)
            pred = (logits.sigmoid() * survival).masked_fill(s == 0, -100.0)
            truth = (target * survival).masked_fill(s == 0, -100.0)
            rank = F.kl_div(
                (pred / 0.12).log_softmax(1),
                (truth / 0.12).softmax(1),
                reduction="batchmean",
            )
            loss = (
                F.binary_cross_entropy_with_logits(logits, target, reduction="none") * s
            ).sum() / s.sum() + 0.25 * rank
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        print(f"epoch {epoch + 1}/{a.epochs}, loss {history[-1]:.5f}", flush=True)
    net.eval()
    with torch.inference_mode():
        logits = torch.cat(
            [
                net(cells[ix].to(device), planes[ix].to(device))
                .cpu()
                .gather(1, ids[ix])
                for ix in valid.split(32)
            ]
        )
    survival = 1 - planes[valid, 0].flatten(1).gather(1, ids[valid])
    gate = calibration(
        logits,
        survival,
        safe[valid],
        won[valid],
        (cells[valid] < 0).logical_and(cells[valid] != -2).sum((1, 2)),
        folds[valid],
        plan["draws"],
    )
    meta = {
        "features": list(FEATURES),
        "positions": len(folds),
        "train": len(training),
        "temperature_holdout": int((folds == 8).sum()),
        "margin_holdout": int((folds == 9).sum()),
        "draws": plan["draws"],
        "loss": history,
        "calibration": gate,
        "safe_branches": int(safe.sum()),
        "teacher_plan_sha256": sha256((a.data / "plan.json").read_bytes()).hexdigest(),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    torch.save(dict(**meta, model=net.cpu().state_dict()), tmp)
    tmp.replace(a.out)
    a.report.write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--init", type=Path, default=Path("models/belief_counterfactual.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--threads", type=int, default=8)
    train(p.parse_args())
