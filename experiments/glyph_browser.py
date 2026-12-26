"""Train on Chrome text rasterization with the simulator's training fonts only."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from experiments.glyph_data import encode
from experiments.small_board_screens import screens
from ms.board import FLAG
from ms.tile_vision import FLAG_CLASS


def collect(out, seed, count, keycaps):
    out.mkdir(parents=True, exist_ok=True)
    name = "keycaps" if keycaps else "browser"
    records = []
    for idx, (pixels, truth, _, meta) in enumerate(screens(True, count, seed, keycaps=keycaps)):
        pitch = meta["pitch"]
        for r, c in np.argwhere((truth > 0) | (truth == FLAG)):
            y, x = r * pitch, c * pitch
            patch = np.s_[round(y) : round(y + pitch), round(x) : round(x + pitch)]
            ref = meta["reference_pixels"][patch] if keycaps else None
            ink, rgb = encode(pixels[patch], ref)
            label = FLAG_CLASS if truth[r, c] == FLAG else int(truth[r, c])
            records.append((ink, rgb, label))
        if (idx + 1) % 64 == 0 or idx + 1 == count:
            inks, rgbs, labels = zip(*records)
            np.savez(
                out / f"{name}-{idx + 1:05}.npz",
                ink=np.stack(inks),
                rgb=np.stack(rgbs),
                labels=np.array(labels, np.int64),
            )
            print(name, idx + 1, len(records), flush=True)
            records.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=768)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for k in (False, True):
        collect(args.folder / "train", 7_401_010 + int(k), args.count, k)
