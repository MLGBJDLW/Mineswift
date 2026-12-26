"""Build the CPU recognition bundle from the two completed training stages."""

import argparse
from pathlib import Path

import torch

from ms.tile_expert import SCHEMA


def pack(paired, fusion, out, contrast=None):
    base = torch.load(paired, weights_only=True, map_location="cpu")
    joint = torch.load(fusion, weights_only=True, map_location="cpu")
    if base["schema"] != SCHEMA or joint["schema"] != SCHEMA or "previous_rgb" not in base:
        raise ValueError("invalid geometry, color or joint checkpoint")
    base.update(fused=joint["state"], fused_examples=joint["examples"])
    if contrast:
        check = torch.load(contrast, weights_only=True, map_location="cpu")
        if check["schema"] != SCHEMA or check["model"] != "ContrastNet":
            raise ValueError("invalid contrast checkpoint")
        base.update(contrast=check["state"], contrast_examples=check["examples"])
    torch.save(base, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("paired", "fusion", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--contrast", type=Path)
    pack(**vars(p.parse_args()))
