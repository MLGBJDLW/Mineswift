"""Check native action comparisons against the independently evaluated training graph."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from ms.frontier import native_player

from .context_sweep import comparator
from .screen import dataset
from .train import augment


def main(args):
    torch.set_num_threads(1)
    compute = comparator(args.slate)
    engine = native_player(16, 30, weights=args.bundle)
    x, y, active = dataset(args.data, args.parts, True)
    features = augment(x, y[:, :, 0])
    worst = order_error = 0.0
    actions = sets = 0
    for size in range(2, active.shape[1] + 1):
        legal = active & (np.arange(active.shape[1])[None, :] < size)
        expected = compute(features, legal)
        for row, mask, truth in zip(features, legal, expected, strict=True):
            entries = row[mask]
            actual = engine.context_scores(entries.tolist())
            reversed_scores = engine.context_scores(entries[::-1].tolist())[::-1]
            worst = max(worst, float(np.abs(np.asarray(actual) - truth[mask]).max()))
            order_error = max(
                order_error, float(np.abs(np.subtract(actual, reversed_scores)).max())
            )
            actions += len(entries)
            sets += 1
    result = dict(
        grouped_positions=len(x),
        sets=sets,
        actions=actions,
        max_absolute_error=worst,
        max_permutation_error=order_error,
    )
    print(result)
    if max(worst, order_error) > 5.0e-6:
        raise ValueError("native comparison scores differ")
    args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("data", "slate", "bundle", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--parts", type=int, default=48)
    main(p.parse_args())
