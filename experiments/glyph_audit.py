"""Measure isolated marks, independently of board-level feasibility recovery."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.glyph_train import dataset
from ms.tile_expert import WEIGHTS, contrast, fused, load, previous_rgb, review
from ms.tile_vision import MIN_CONFIDENCE, OTHER, load_classifier


def tally(predicted, truth):
    digits = (predicted >= 1) & (predicted <= 8)
    marked = (truth >= 1) & (truth <= 8)
    wrong = digits & (predicted != truth)
    per_digit = {}
    for i in range(1, 9):
        per_digit[str(i)] = dict(
            samples=int((truth == i).sum()),
            correct=int(((predicted == i) & (truth == i)).sum()),
            called_other_digit=int((wrong & (truth == i)).sum()),
            other_as_digit=int((wrong & (predicted == i)).sum()),
            unread_as_digit=int(((truth == i) & ~digits).sum()),
        )
    return dict(
        digits=int(marked.sum()),
        correct=int(((predicted == truth) & digits).sum()),
        wrong=int(wrong.sum()),
        unread=int((marked & ~digits).sum()),
        by_digit=per_digit,
    )


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    (x, rgb, truth), files = dataset(args.data, args.split)
    nets, levels = load()

    def predict(net, batch):
        net = net.to(args.device).eval()
        return torch.cat(
            [net(group.to(args.device)).softmax(1).cpu() for group in batch.split(512)]
        ).numpy()

    gray = predict(load_classifier(), x.float() / 255)
    stroke = predict(nets[0], x)
    raw = predict(nets[1], rgb)
    aux = predict(previous_rgb(), rgb)
    primary = gray.argmax(1)
    old = np.where(
        (gray.max(1) >= MIN_CONFIDENCE) & (primary > 0) & (primary < OTHER), primary, OTHER
    )
    first = stroke.argmax(1)
    both = (first == raw.argmax(1)) & (
        np.minimum(stroke.max(1), raw.max(1)) >= np.array(levels)[first]
    )
    paired = np.where(both, first, OTHER)
    net = fused()
    joint = None if net is None else predict(net, torch.cat([x, rgb], 1))
    reader = contrast()
    edge = None if reader is None else predict(reader, torch.cat([x, rgb], 1))
    accepted, proposed = review(x[:, 0].numpy(), old, stroke, raw, gray, levels, aux, joint, edge)
    extra = np.array([v if v is not None else OTHER for v in proposed])
    corrected = np.where(extra == OTHER, accepted, extra)
    truth = truth.numpy()
    report = dict(
        samples=len(x),
        split=args.split,
        files=files,
        sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        baseline=tally(old, truth),
        two_views=tally(paired, truth),
        proposed_recoveries=tally(extra, truth),
        before_board_verification=tally(corrected, truth),
    )
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")
    for k, obj in report.items():
        if isinstance(obj, dict) and "by_digit" in obj:
            print(
                k,
                obj["correct"],
                obj["wrong"],
                obj["unread"],
                "7",
                obj["by_digit"]["7"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument(
        "--split",
        choices=("valid", "test", "check", "sealed", "readback", "challenge", "unseen"),
        default="sealed",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
