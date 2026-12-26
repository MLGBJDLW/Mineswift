"""Study whether jointly comparing alternatives predicts independent returns better."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .ablation import read_data
from .screen import predict
from .slate_model import SlateNet
from .train import augment


def comparator(path):
    return comparator_from_state(json.loads(path.read_bytes()))


def comparator_from_state(cfg):
    mean = np.asarray(cfg["mean"], np.float32)
    std = np.asarray(cfg["std"], np.float32)
    if cfg["schema"] != "action-slate-v1":
        raise ValueError("invalid context encoder")
    networks = []
    for params in cfg["nets"]:
        model = SlateNet(len(mean))
        flat = torch.tensor(params)
        if sum(t.numel() for t in model.parameters()) != len(flat):
            raise ValueError("invalid parameter count")
        torch.nn.utils.vector_to_parameters(flat, model.parameters())
        networks.append(model.eval())

    @torch.inference_mode()
    def run(batch, legal):
        safe = torch.from_numpy(1.0 - batch[:, :, 0])
        x = torch.from_numpy(((batch - mean) / std).clip(-6.0, 6.0))
        use = torch.from_numpy(legal.astype(np.float32))
        return torch.stack([model(x, safe, use) for model in networks]).mean(0).numpy()

    return run


def study(args):
    torch.set_num_threads(1)
    valid, x, y, blocks = read_data(
        SimpleNamespace(
            data=args.data,
            cache=args.cache,
            priors=[args.prior],
            strength=6,
            jobs=1,
            parts=None,
            more=3,
        )
    )
    safe = 1.0 - x[:, :, 0]
    truth = (y[:, :, 2] - 0.55 * y[:, :, 1]) / y[:, :, 0].clip(1) + 0.55 * safe
    prior = predict(x, json.loads(args.prior.read_bytes()))
    review = json.loads(args.review.read_bytes())
    context = comparator(args.context)
    s = np.where(valid, prior, -100)
    order = np.argsort(-s, axis=1, kind="stable").argsort(1)
    active = (order < 5) & (s.max(1, keepdims=True) - s <= 0.04) & valid
    ix = np.arange(len(prior))
    results = {}
    reference = None
    for count in range(1, 5):
        samples = blocks[:, :, :count].sum(2)
        complete = (samples[:, 0, 0] == 128 * count)[:, None]
        z = augment(x, samples)
        independent = predict(z, review)
        joint = context(z, active)
        direct = z[:, :, -2]
        cautious = (
            samples[:, :, 2] - np.minimum(1.0, prior / safe.clip(0.001)) * samples[:, :, 1]
        ) / samples[:, :, 0].clip(1) + prior
        baseline = None
        best = None
        for ratio in (0.0, 0.25, 0.5, 0.75, 1.0):
            raw = independent * (1.0 - ratio) + joint * ratio
            for mix in (0.75, 0.50, 1.0):
                model = (1.0 - mix) * prior + mix * raw
                for mc in (0.15, 0.0, 0.05, 0.30):
                    for method, estimate in (("constant", direct), ("conditional", cautious)):
                        if mc == 0 and method == "conditional":
                            continue
                        score = (1.0 - mc) * model + mc * estimate
                        action = np.where(active, np.where(complete, score, prior), -1.0).argmax(1)
                        gain = truth[ix, action] - truth[ix, s.argmax(1)]
                        if baseline is None:
                            baseline = gain
                        if reference is None:
                            reference = gain
                        delta = gain - baseline
                        error = score - truth
                        size = active.sum(1)
                        centered = error - (error * active).sum(1)[:, None] / size[:, None]
                        loss = float(((centered**2 * active).sum(1) / size).mean())
                        key = f"n{128 * count}-context{ratio}-mix{mix}-mc{mc}-{method}"
                        summary = dict(
                            delta=float(delta.mean()),
                            delta_se=float(delta.std() / len(x) ** 0.5),
                            gain=float(gain.mean()),
                            se=float(gain.std() / len(x) ** 0.5),
                            mse=loss,
                            delta_vs_128=float((gain - reference).mean()),
                        )
                        results[key] = summary
                        if best is None or best[1]["gain"] < summary["gain"]:
                            best = (key, summary)
        print("maximum", best, flush=True)
    args.out.write_text(
        json.dumps(dict(samples=len(x), results=results), indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "prior", "review", "context", "out"):
        p.add_argument(name, type=Path)
    study(p.parse_args())
