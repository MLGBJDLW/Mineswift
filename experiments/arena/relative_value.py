"""Learn a conditional continuation value from unequal numbers of surviving samples.

Every candidate sees the same posterior layouts. The label stream is
independent of the observed layouts. Reflected positions share a fold.
"""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .context_sweep import comparator_from_state
from .screen import predict
from .slate_model import subsample
from .train import augment, fold


def cache_data(blocks, full, output):
    spec = json.loads((full / "config.json").read_bytes())
    if (
        spec["strength"] != 5
        or spec["first"] + spec["games"] > 20_000_000
        or spec["observed_draws"] != 256
        or spec["draws"] != 320
    ):
        raise ValueError("expected open development data with independent labels")
    paths = sorted(full.glob("*.npz"))
    if len(paths) * spec["chunk"] != spec["games"]:
        raise ValueError("incomplete shards")
    pieces = []
    digest = sha256()
    for j, p in enumerate(paths):
        digest.update(p.read_bytes())
        partial = blocks / p.name
        with np.load(p) as part, np.load(partial) as first:
            if str(part["first_block"]) != sha256(partial.read_bytes()).hexdigest():
                raise ValueError("unmatched input")
            y = part["y"]
            if not np.array_equal(y[:, 15:], first["y"][:, 15:]):
                raise ValueError("label overlap or corruption")
            a = first["y"][:, :15]
            b = y[:, :15] - a
            out = np.stack([a, b, y[:, :15]], axis=1)
            slates = part["offsets"]
            valid = np.arange(spec["arms"])[None, :] < np.diff(slates)[:, None]
            use = part["dropped"] == 0
            if not np.all(part["seed"] < 20_000_000):
                raise ValueError("evaluation data must never train this model")

            def pad(v):
                result = np.zeros((*valid.shape, *v.shape[1:]), np.float32)
                result[valid] = v
                return result[use]

            rows = np.array([fold(row) for row in part["cells"]])
            pieces.append(
                (pad(part["x"]), pad(out), pad(y[:, 15:]), valid[use], rows[use], part["seed"][use])
            )
        if not (j + 1) % 120:
            print(j + 1, len(paths), flush=True)
    x, observed, labels, valid, splits, seeds = [np.concatenate(g) for g in zip(*pieces)]
    if not (
        np.all(observed[valid][:, :, 0] == [128, 128, 256]) and (labels[valid][:, 0] == 64).all()
    ):
        raise ValueError("incomplete samples")
    np.savez(
        output,
        x=x,
        observed=observed,
        labels=labels,
        valid=valid,
        splits=splits,
        seeds=seeds,
        source=digest.hexdigest(),
    )


def controls(x, y):
    survival = 1 - x[..., 0]
    ordinary = (y[..., 2] - 0.55 * y[..., 1]) / y[..., 0].clip(1) + 0.55 * survival
    conditional = y[..., 2] / y[..., 1].clip(1) * survival
    return ordinary, np.where(y[..., 1] > 0, conditional, ordinary)


def inputs(x, z):
    # The conditional channels remove noise from immediate death. No sampled
    # frequency overrides an exact survival probability.
    denom = z[..., 1:2].clip(1)
    conditional = z[..., 2:] / denom
    q = conditional[..., 0]
    variance = conditional[..., 1] - q**2
    survive = 1.0 - x[..., 0]
    proxy = survive * q
    # These adjusted differences are typically small even when absolute
    # survival varies significantly between candidates in the same position.
    extra = np.stack(
        (
            proxy,
            variance,
            proxy - survive * (1.0 - x[..., 5]),
            z[..., 0] / 256.0,
            np.sqrt(variance.clip(0) / denom[..., 0]),
            z[..., 1] / z[..., 0].clip(1),
        ),
        axis=-1,
    )
    return np.concatenate((x, conditional, extra), axis=-1), q


class ConditionalNet(nn.Module):
    def __init__(self, dim, kind):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Sequential(nn.Linear(dim, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x, base, safe, valid):
        h = self.encoder(x)
        mask = valid.unsqueeze(-1)
        mean = (mask * h).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1.0)
        best = h.masked_fill(~mask.bool(), -1000.0).amax(1, keepdim=True)
        raw = self.head(torch.cat((h, h - mean, h - best), -1)).squeeze(-1)
        if self.kind == "anchored":
            p = base.clip(0.02, 0.98)
            raw = raw + torch.log(p / (1.0 - p))
        return safe * raw.sigmoid()


def objective(scores, truth, mask, emphasis):
    err = scores - truth
    # Emphasize the shortlist on which another few percent of information
    # changes the decision. Preserve separate calibration of absolute values.
    weights = mask * (0.2 + 0.8 * emphasis)
    weights = weights / weights.sum(1, keepdim=True).clamp_min(0.05)
    bias = (err * weights).sum(1, keepdim=True)
    return (((err - bias) ** 2 * weights).sum(1) + 0.045 * bias[:, 0] ** 2).mean()


def fit(args, seed, x, base, safe, valid, y, weights, train, val):
    torch.manual_seed(seed)
    net = ConditionalNet(x.shape[-1], args.kind).to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0027, weight_decay=0.025)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00006)
    best = float("inf")
    history = []
    t = perf_counter()
    for epoch in range(args.epochs):
        net.train()
        shuffled = train[torch.randperm(len(train), device=args.device)]
        for idx in shuffled.split(768):
            block = torch.randint(4, (len(idx),), device=args.device).clamp(max=2)
            active = subsample(valid[idx])
            q = net(x[idx, block], base[idx, block], safe[idx], active)
            loss = objective(q, y[idx], active, weights[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        net.eval()
        with torch.no_grad():
            score = 0.0
            for k in (0, 2):
                q = net(x[val, k], base[val, k], safe[val], valid[val])
                score = score + objective(q, y[val], valid[val], weights[val]) * 0.5
            score = float(score)
            history.append(score)
            if score < best:
                best = score
                selected = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if (epoch + 1) % 15 == 0:
            print(seed, epoch + 1, round(best, 9), round(perf_counter() - t, 2), "s", flush=True)
    net.load_state_dict(selected)
    return net.eval(), history


def application(x, observed, valid, marks, model):
    prior = predict(x, model["prior"])
    score = np.where(valid, prior, -2.0)
    rank = np.argsort(-score, axis=1, kind="stable").argsort(1)
    active = valid & (rank < 5) & (score >= score.max(1, keepdims=True) - 0.04)
    head = model["first_stage"] if marks == 0 else model
    context = head["context"]
    z = augment(x, observed)
    independent = predict(z, head["review"])
    common = comparator_from_state(context)(z, active)
    combined = 0.25 * independent + 0.75 * common
    if marks != 0:
        safe = (1.0 - x[..., 0]).clip(0.0001)
        mc = (observed[..., 2] - (prior / safe).clip(0, 1) * observed[..., 1]) / observed[
            ..., 0
        ].clip(1) + prior
        combined = 0.95 * combined + 0.05 * mc
    return active, combined


def audit(data, nets, idx, norm, base, safe, model):
    valid = data["valid"][idx]
    x = data["x"][idx]
    z = data["observed"][idx]
    labels = data["labels"][idx]
    target, cond = controls(x, labels)
    ids = np.arange(len(idx))
    result = {}
    with torch.no_grad():
        for k in (0, 2):
            active, old = application(x, z[:, :, k], valid, k, model)
            mask = torch.from_numpy(active.astype(np.float32)).to(norm.device)
            q = (
                torch.stack([net(norm[idx, k], base[idx, k], safe[idx], mask) for net in nets])
                .mean(0)
                .cpu()
                .numpy()
            )
            diffs = {}
            ref = np.where(active, old, -2.0).argmax(1)
            for amount in (0.0, 0.25, 0.5, 0.75, 1.0):
                v = (1.0 - amount) * old + amount * q
                moves = np.where(active, v, -2.0).argmax(1)
                change = target[ids, moves] - target[ids, ref]
                cv = cond[ids, moves] - cond[ids, ref]
                diffs[str(amount)] = dict(
                    changes=int(np.sum(ref != moves)),
                    n=len(idx),
                    delta=float(change.mean()),
                    se=float(change.std() / np.sqrt(len(idx))),
                    adjusted=float(cv.mean()),
                    adjusted_se=float(cv.std() / np.sqrt(len(idx))),
                    vs_initial=float((cond[ids, moves] - cond[:, 0]).mean()),
                )
            result[str(k)] = diffs
    return result


def run(args):
    torch.set_num_threads(1)
    model = json.loads(args.base.read_bytes())
    with np.load(args.cache) as source:
        data = dict(source)
    x, observed, labels, valid, splits = [
        data[k] for k in ("x", "observed", "labels", "valid", "splits")
    ]
    train = np.flatnonzero(splits < 8)
    val = np.flatnonzero(splits == 8)
    outs = [inputs(x, observed[:, :, i]) for i in range(3)]
    raw = np.stack([z[0] for z in outs], 1)
    base = np.stack([z[1] for z in outs], 1)
    safe = 1.0 - x[..., 0]
    normal = raw[train, 2][valid[train]].astype(np.float64)
    mean = normal.mean(0).astype(np.float32)
    std = normal.std(0).clip(0.008).astype(np.float32)
    mean[-3], std[-3] = 0.75, 0.25
    norm = ((raw - mean) / std).clip(-7.0, 7.0)
    ordinary, conditional = controls(x, labels)
    y = 0.15 * ordinary + 0.85 * conditional
    prior = predict(x, model["prior"])
    weights = np.exp(
        -20.0 * (np.where(valid, prior, -1.0).max(1, keepdims=True) - prior).clip(0.0, 1.0)
    )
    values = [
        torch.as_tensor(t, device=args.device, dtype=torch.float32)
        for t in (norm, base, safe, valid, y, weights)
    ]
    training, validation = [
        torch.as_tensor(t, device=args.device, dtype=torch.long) for t in (train, val)
    ]
    print("train", len(train), "validation", len(val), "actions", int(valid.sum()), flush=True)
    nets = []
    report = dict(
        source=str(data["source"]),
        base=sha256(args.base.read_bytes()).hexdigest(),
        kind=args.kind,
        seed=args.seed,
        members=args.members,
        epochs=args.epochs,
        examples=len(train),
        history=[],
    )
    for j in range(args.members):
        net, hist = fit(args, args.seed + j, *values, training, validation)
        nets.append(net)
        report["history"].append(hist)
        state = dict(
            schema="conditioned-values-1",
            kind=args.kind,
            mean=mean.tolist(),
            std=std.tolist(),
            nets=[
                torch.cat([p.detach().cpu().flatten() for p in n.parameters()]).tolist()
                for n in nets
            ],
        )
        args.out.write_text(
            json.dumps(state, allow_nan=False, separators=(",", ":")), encoding="ascii"
        )
        report["weights"] = sha256(args.out.read_bytes()).hexdigest()
        report["validation"] = audit(data, nets, val, *values[:3], model)
        print("validation", report["validation"]["2"]["0.5"], flush=True)
        args.report.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="ascii")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--make-cache", nargs=2, type=Path)
    p.add_argument("--base", type=Path, default=Path("models/frontier.json"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=8_927_591)
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--kind", choices=["anchored", "direct"], default="anchored")
    p.add_argument("--out", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.make_cache:
        cache_data(*args.make_cache, args.cache)
    if args.out:
        run(args)
