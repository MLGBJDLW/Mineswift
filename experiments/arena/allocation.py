"""Replay adaptive Monte Carlo elimination plans on the same validation draws."""

import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .ablation import read_data
from .screen import predict
from .train import augment


def trial(args):
    torch.set_num_threads(1)
    data = SimpleNamespace(
        data=args.data,
        cache=args.cache,
        more=3,
        parts=None,
        jobs=1,
        priors=[args.prior],
        strength=6,
    )
    legal, x, labels, rollouts = read_data(data)
    prior = predict(x, json.loads(args.prior.read_bytes()))
    model = json.loads(args.review.read_bytes())
    safe = 1.0 - x[:, :, 0]
    teacher = (labels[:, :, 2] - 0.55 * labels[:, :, 1]) / labels[:, :, 0].clip(1) + 0.55 * safe
    n = len(x)
    ix = np.arange(n)
    hidden = np.rint(480 * x[:, 0, 30])
    values = []
    for draws, direct in enumerate((0.0, 0.15, 0.15, 0.15), 1):
        obs = rollouts[:, :, :draws].sum(2)
        z = augment(x, obs)
        q = predict(z, model)
        outcome = (1.0 - direct) * (0.25 * prior + 0.75 * q) + direct * z[:, :, -2]
        values.append(np.where(obs[:, 0, :1] == 128 * draws, outcome, prior))

    def shortlist(scores, active, arms, width):
        s = np.where(active, scores, -100.0)
        ranks = np.argsort(-s, axis=1, kind="stable").argsort(axis=1)
        return active & (ranks < arms) & ((s.max(1, keepdims=True) - s) <= width)

    def best(scores, active):
        return np.where(active, scores, -100.0).argmax(1)

    all_arms = shortlist(prior, legal, 5, 0.04)
    oracle = best(values[-1], all_arms)
    root = best(prior, legal)
    estimates = teacher[ix, root]
    baseline = best(values[1], all_arms)
    outcomes = {}

    def assess(key, pick, cost):
        gain = teacher[ix, pick] - estimates
        delta = teacher[ix, pick] - teacher[ix, baseline]
        # The reference here is the largest *search*, not hidden truth.
        regret = values[-1][ix, oracle] - values[-1][ix, pick]
        weighted = cost * (0.08 + hidden / 480)

        def summary(mask):
            return dict(
                gain=float(gain[mask].mean()),
                delta=float(delta[mask].mean()),
                paired_se=float(delta[mask].std() / mask.sum() ** 0.5),
                disagreement=float((pick[mask] != oracle[mask]).mean()),
                cost=float(cost[mask].mean()),
                weighted=float(weighted[mask].mean()),
                regret=float(regret[mask].mean()),
            )

        outcomes[key] = dict(
            summary(np.ones(n, bool)),
            early=summary(hidden >= 320),
            mid=summary((hidden < 320) & (hidden >= 100)),
            late=summary(hidden < 100),
        )

    for k in range(4):
        assess(
            f"fixed_{128 * (k + 1)}",
            best(values[k], all_arms),
            128 * (k + 1) * all_arms.sum(1) * (all_arms.sum(1) > 1),
        )
    for budget, arms, width, next_arms, gap, late in itertools.product(
        (2, 3, 4), (3, 4, 5), (0.018, 0.04), (2, 3), (0.003, 0.006, 0.010, 0.02), (0, 160, 480)
    ):
        active = shortlist(prior, legal, arms, width)
        cost = np.zeros(n)
        pick = root.copy()
        for k in range(budget):
            count = active.sum(1)
            proceed = (count > 1) & ((k < 2) | (hidden < late))
            cost[proceed] += 128 * count[proceed]
            pick = np.where(proceed, best(values[k], active), pick)
            active = shortlist(values[k], active, next_arms, gap / (k + 1) ** 0.5)
        assess(f"steps{budget}_a{arms}_w{width}_b{next_arms}_g{gap}_late{late}", pick, cost)
    args.out.write_text(json.dumps(dict(n=n, outcomes=outcomes), indent=2), encoding="utf8")
    for name in list(outcomes)[:4]:
        print(name, {k: v for k, v in outcomes[name].items() if isinstance(v, float)})
    for frac in (0.50, 0.65, 0.8, 1.0, 1.15, 1.4):
        valid = {
            k: v
            for k, v in outcomes.items()
            if v["weighted"] <= frac * outcomes["fixed_256"]["weighted"]
        }
        opt = min(valid, key=lambda k: valid[k]["regret"])
        print(frac, opt, {k: v for k, v in valid[opt].items() if isinstance(v, float)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cache", "prior", "review", "out"):
        p.add_argument(key, type=Path)
    trial(p.parse_args())
