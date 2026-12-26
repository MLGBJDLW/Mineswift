"""Combine the two calibrated return models with the tested inference limits."""

import argparse
import json
from pathlib import Path


def bundle(
    prior,
    review,
    out,
    *,
    worlds=1024,
    work=250000,
    blend=0.57,
    width=0.022,
    draws=32,
    arms=3,
    strength=1,
    spatial=None,
    spatial_blend=0.5,
    pockets=False,
    direct=0.0,
    block=None,
    retain=3,
    gap=0.01,
    context=None,
    context_blend=0.75,
    conditional=False,
    first_stage=None,
):
    data = dict(
        schema="mineswift-frontier-v1",
        prior=json.loads(prior.read_bytes()),
        review=json.loads(review.read_bytes()),
        settings=dict(
            worlds=worlds,
            work=work,
            prior=dict(blend=1.0, margin=0.0),
            review=dict(
                draws=draws, arms=arms, strength=strength, width=width, edge=0.0, blend=blend
            ),
        ),
    )
    if direct:
        data["settings"]["review"]["direct"] = direct
    if conditional:
        data["settings"]["review"]["conditional"] = True
    if block is not None:
        if not 1 <= block <= draws or draws % block or not 2 <= retain <= arms:
            raise ValueError("invalid staged review limits")
        data["settings"]["review"].update(block=block, retain=retain, gap=gap)
    if first_stage:
        if block is None or block >= draws:
            raise ValueError("a first-stage model requires multiple sample blocks")
        first = json.loads(first_stage.read_bytes())
        if (
            first["review"]["features"] != data["review"]["features"]
            or first["prior"] != data["prior"]
        ):
            raise ValueError("first-stage model uses a different prior or observation")
        data["first_stage"] = dict(
            review=first["review"],
            context=first["context"],
            blend=first["settings"]["context_blend"],
        )
    if pockets:
        data["settings"]["pockets"] = True
    if context:
        data["context"] = json.loads(context.read_bytes())
        data["settings"]["context_blend"] = context_blend
    if spatial:
        import torch

        weights = torch.load(spatial, weights_only=True, map_location="cpu")
        state = weights["model"]

        def params(prefix):
            return state[prefix + ".weight"].flatten().tolist() + state[prefix + ".bias"].tolist()

        data["spatial"] = dict(
            schema="symmetric-grid-v1",
            mean=weights["mean"],
            std=weights["std"],
            layers=[params(f"layers.{i}") for i in range(3)],
            head=sum([params(f"head.layers.{i}") for i in (0, 2, 4, 6)], []),
        )
        data["settings"]["spatial_blend"] = spatial_blend
    out.write_text(
        json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "review", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--worlds", type=int, default=1024)
    p.add_argument("--work", type=int, default=250000)
    p.add_argument("--draws", type=int, default=32)
    p.add_argument("--arms", type=int, default=3)
    p.add_argument("--strength", type=int, default=1)
    p.add_argument("--blend", type=float, default=0.57)
    p.add_argument("--direct", type=float, default=0.0)
    p.add_argument("--block", type=int)
    p.add_argument("--retain", type=int, default=3)
    p.add_argument("--gap", type=float, default=0.01)
    p.add_argument("--conditional", action="store_true")
    p.add_argument("--first-stage", type=Path)
    p.add_argument("--width", type=float, default=0.022)
    p.add_argument("--spatial", type=Path)
    p.add_argument("--spatial-blend", type=float, default=0.5)
    p.add_argument("--context", type=Path)
    p.add_argument("--context-blend", type=float, default=0.75)
    p.add_argument("--pockets", action="store_true")
    bundle(**vars(p.parse_args()))
