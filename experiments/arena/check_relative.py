"""Evaluate two frozen neural alternatives on the held-out position fold."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .relative_value import ConditionalNet, application, controls, inputs


def read(path):
    checkpoint = json.loads(path.read_bytes())
    if checkpoint["schema"] != "conditioned-values-1":
        raise ValueError("wrong conditional value model")
    avg = np.array(checkpoint["mean"], np.float32)
    scale = np.array(checkpoint["std"], np.float32)
    ensemble = []
    for row in checkpoint["nets"]:
        net = ConditionalNet(len(avg), checkpoint["kind"])
        flat = torch.tensor(row)
        if len(row) != sum(v.numel() for v in net.parameters()):
            raise ValueError("bad neural weights")
        torch.nn.utils.vector_to_parameters(flat, net.parameters())
        ensemble.append(net.eval())

    def score(features, base, safe, valid):
        normalized = ((features - avg) / scale).clip(-7.0, 7.0)
        arrays = [torch.tensor(d, dtype=torch.float32) for d in (normalized, base, safe, valid)]
        return torch.stack([net(*arrays) for net in ensemble]).mean(0).numpy()

    return score


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    with np.load(args.data) as data:
        use = data["splits"] == 9
        x, z, y, valid = [data[k][use] for k in ("x", "observed", "labels", "valid")]
        result = {"source": str(data["source"])}
    target, adjusted = controls(x, y)
    base = json.loads(args.model.read_bytes())
    for name, k, path, share in (("initial", 0, args.anchor, 1.0), ("review", 2, args.direct, 0.5)):
        obs = z[:, :, k]
        active, prior = application(x, obs, valid, k, base)
        a, b = inputs(x, obs)
        new = read(path)(a, b, 1.0 - x[..., 0], active)

        def choose(q):
            return np.where(active, q, -2).argmax(1)

        i = np.arange(len(x))
        c = choose(prior)
        d = choose(prior * (1.0 - share) + new * share)
        change = target[i, d] - target[i, c]
        cv = adjusted[i, d] - adjusted[i, c]
        stats = dict(
            model=sha256(path.read_bytes()).hexdigest(),
            share=share,
            positions=len(i),
            changed=int((c != d).sum()),
            mean=float(change.mean()),
            se=float(change.std() / np.sqrt(len(i))),
            adjusted=float(cv.mean()),
            adjusted_se=float(cv.std() / np.sqrt(len(i))),
        )
        print(name, stats, flush=True)
        result[name] = stats
    args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("data", "model", "anchor", "direct", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
