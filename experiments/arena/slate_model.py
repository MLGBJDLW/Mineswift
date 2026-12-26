"""A permutation-equivariant comparison network trained on whole action sets."""

import hashlib
import json
from argparse import ArgumentParser
from math import sqrt
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .screen import predict
from .train import evaluation, load, loss


class SlateNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 48), nn.ReLU())
        self.rank = nn.Sequential(
            nn.Linear(144, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1)
        )

    def forward(self, x, safe, active):
        h = self.encode(x)
        use = active.unsqueeze(-1)
        center = (h * use).sum(1, keepdim=True) / use.sum(1, keepdim=True).clamp_min(1.0)
        largest = (h * use).amax(1, keepdim=True)
        comparisons = torch.cat((h, center.expand_as(h), largest.expand_as(h)), dim=-1)
        return safe * self.rank(comparisons).squeeze(-1).sigmoid()


def subsample(valid):
    # A live shortlist can be smaller than the training slate. Keep its
    # first option and at least one alternative in every minibatch.
    rand = torch.rand_like(valid)
    rank = rand.masked_fill(valid == 0, -1.0).argsort(descending=True).argsort()
    size = torch.randint(2, valid.shape[1] + 2, size=(len(valid), 1), device=valid.device)
    chosen = valid * (rank < size)
    chosen[:, 0] = 1.0
    return chosen


def fit(args, i, x, safe, y, mask, split):
    torch.manual_seed(args.seed + i)
    net = SlateNet(x.shape[-1]).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.015)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00008)
    train = torch.as_tensor(np.flatnonzero(split < 8), device=args.device)
    val = torch.as_tensor(np.flatnonzero(split == 8), device=args.device)
    best, history = float("inf"), []
    for ep in range(args.epochs):
        net.train()
        for idx in train[torch.randperm(len(train), device=args.device)].split(512):
            opt.zero_grad(set_to_none=True)
            valid = subsample(mask[idx])
            scores = net(x[idx], safe[idx], valid)
            target = loss(scores, y[idx], valid)
            target.backward()
            opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            q = net(x[val], safe[val], mask[val])
            metric = float(loss(q, y[val], mask[val]))
            history.append(metric)
            if metric < best:
                best = metric
                weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(weights)
    return net.cpu().eval(), history


def run(args):
    torch.set_num_threads(2)
    cfg = SimpleNamespace(data=args.data, games=None, search=True)
    x, safe, y, mask, split, mean, std, info = load(cfg)
    val = split == 8
    test = split == 9
    prepared = [torch.from_numpy(z).to(args.device) for z in (x, safe, y, mask)]
    models = []
    logs = []
    for i in range(args.members):
        t = perf_counter()
        net, history = fit(args, i, *prepared, split)
        print(i, min(history), round(perf_counter() - t, 2), "s", flush=True)
        models.append(net)
        logs.append(history)
    output = dict(
        schema="action-slate-v1",
        mean=mean.tolist(),
        std=std.tolist(),
        nets=[
            torch.cat([v.detach().flatten() for v in net.parameters()]).tolist() for net in models
        ],
    )
    args.out.write_text(
        json.dumps(output, separators=(",", ":"), allow_nan=False), encoding="ascii"
    )
    report = dict(
        architecture=output["schema"],
        seed=args.seed,
        labels=info,
        validation=logs,
        version=str(torch.__version__),
        weights=hashlib.sha256(args.out.read_bytes()).hexdigest(),
    )
    with torch.inference_mode():
        for subset, where in [("validation_metrics", val), ("test_metrics", test)]:
            states = torch.from_numpy(x[where])
            survival = torch.from_numpy(safe[where])
            active = torch.from_numpy(mask[where])
            labels = torch.from_numpy(y[where])
            scores = torch.stack([net(states, survival, active) for net in models]).mean(0)
            report[subset] = evaluation(scores, labels, active)
            # Compare on the exact same feature normalization as the source model.
            if args.reference:
                ref = json.loads(args.reference.read_bytes())
                if not (np.allclose(ref["std"], std) and np.allclose(ref["mean"], mean)):
                    raise ValueError("different normalization")
                baseline = torch.from_numpy(predict(states.numpy() * std + mean, ref))
                report[subset]["control"] = evaluation(baseline, labels, active)

                def choose(pred):
                    a = pred.masked_fill(active == 0, -1.0).argmax(1)
                    return labels[torch.arange(len(labels)), a]

                diff = choose(scores) - choose(baseline)
                report[subset].update(
                    delta=float(diff.mean()), paired_se_slate=float(diff.std() / sqrt(len(diff)))
                )
            print(subset, report[subset])
    args.report.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("data", "out", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--members", type=int, default=3)
    p.add_argument("--epochs", type=int, default=56)
    p.add_argument("--seed", type=int, default=8_699_507)
    p.add_argument("--reference", type=Path)
    run(p.parse_args())
