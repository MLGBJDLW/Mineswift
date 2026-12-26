"""Validation of staged reviews on identical independent posterior blocks."""

import json
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .ablation import read_data
from .context_sweep import comparator
from .screen import predict
from .train import augment


def study(args):
    torch.set_num_threads(1)
    folder = args.folder

    def load(filename):
        return json.loads((folder / filename).read_bytes())

    data = SimpleNamespace(
        data=folder / "refined",
        cache=folder / "roll512",
        priors=[folder / "prior2.json"],
        strength=6,
        jobs=1,
        parts=None,
        more=3,
    )
    valid, x, y, blocks = read_data(data)
    safe = 1.0 - x[:, :, 0]
    truth = (y[:, :, 2] - 0.55 * y[:, :, 1]) / y[:, :, 0].clip(1) + 0.55 * safe
    prior = predict(x, load("prior2.json"))
    s = np.where(valid, prior, -100.0)
    rank = np.argsort(-s, axis=1, kind="stable").argsort(axis=1)
    eligible = (rank < 5) & (s.max(1, keepdims=True) - s <= 0.04) & valid
    n = len(x)
    ix = np.arange(n)
    root = s.argmax(1)
    values = truth[ix, root]
    weight = 0.08 + x[:, 0, 30]
    sets = {k: comparator(folder / ("slate.json" if k == 3 else "slate4.json")) for k in [3, 4]}
    z = []
    estimates = {3: [], 4: []}
    residual = []
    complete = []
    for count in range(1, 5):
        observed = blocks[:, :, :count].sum(2)
        v = augment(x, observed)
        z.append(v)
        for version in (3, 4):
            estimates[version].append(predict(v, load(f"search{version}.json")))
        conditioned = (
            observed[:, :, 2] - np.minimum(1.0, prior / safe.clip(0.001)) * observed[:, :, 1]
        ) / observed[:, :, 0].clip(1) + prior
        residual.append((v[:, :, -2], conditioned))
        complete.append(observed[:, 0, 0] == 128 * count)
    out = {}

    def qvalue(k, mask, version, mix, mc, conditioned):
        learned = 0.25 * estimates[version][k] + 0.75 * sets[version](z[k], mask)
        q = (1.0 - mix) * prior + mix * learned
        return (1.0 - mc) * q + mc * residual[k][conditioned]

    def choose(q, mask):
        return np.where(mask, q, -2.0).argmax(1)

    reference = qvalue(3, eligible, 4, 1.0, 0.05, True)
    leader = choose(reference, eligible)
    initial = np.where(
        complete[1], choose(qvalue(1, eligible, 3, 1.0, 0.15, False), eligible), root
    )

    def assess(name, pick, cost):
        delta = truth[ix, pick] - truth[ix, initial]
        disagreement = reference[ix, leader] - reference[ix, pick]
        gain = truth[ix, pick] - values
        entry = dict(
            gain=float(gain.mean()),
            net=float(delta.mean()),
            paired_se=float(delta.std() / n**0.5),
            cost=float(cost.mean()),
            weighted_cost=float((weight * cost).mean()),
            disagreement=float((pick != leader).mean()),
            model_regret=float(disagreement.mean()),
        )
        out[name] = entry

    assess("base", initial, 256 * eligible.sum(1) * (eligible.sum(1) > 1))
    for v1, v2, mix, mc, cv in [
        (3, 3, 0.90, 0.15, False),
        (4, 4, 1.0, 0.05, True),
        (3, 4, 1.0, 0.05, True),
        (3, 4, 1.0, 0.1, False),
        (3, 3, 1.0, 0.15, False),
        (3, 4, 0.90, 0.1, True),
    ]:
        config = f"{v1}{v2}-w{mix}-d{mc}-c{int(cv)}"
        first = qvalue(0, eligible, v1, mix, 0.0, False)
        for size in (2, 3):
            for gap in (0.005, 0.01, 0.015, 0.025):
                mask = eligible.copy()
                pick = root.copy()
                cost = np.zeros(n)
                for k in range(4):
                    num = mask.sum(1)
                    cost += 128 * num * (num > 1)
                    active = complete[k] & (num > 1)
                    q = first if k == 0 else qvalue(k, mask, v2, mix, mc, cv)
                    pick = np.where(active, choose(q, mask), pick)
                    if k > 0:
                        assess(f"{config}-a{size}-g{gap}-b{k + 1}", pick, cost)
                    q = np.where(mask, q, -2.0)
                    order = np.argsort(-q, axis=1, kind="stable").argsort(axis=1)
                    mask &= (
                        active[:, None]
                        & (order < size)
                        & ((q.max(1, keepdims=True) - q) <= gap / np.sqrt(k + 1))
                    )
        print(config, flush=True)
    args.out.write_text(json.dumps(dict(n=n, metrics=out), indent=2), encoding="utf8")
    print("base", out["base"])
    for cap in (0.65, 0.9, 1.0, 1.2, 1.4):
        candidates = {
            k: v for k, v in out.items() if v["weighted_cost"] < out["base"]["weighted_cost"] * cap
        }
        if candidates:
            key = min(
                candidates,
                key=lambda k: candidates[k]["model_regret"] - 0.5 * candidates[k]["gain"],
            )
            print(cap, key, out[key])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    study(p.parse_args())
