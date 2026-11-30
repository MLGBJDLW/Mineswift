"""Colour-independent symbol recognition for captured Minesweeper cells."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "tile_vision.pt"
SIZE = 24
FLAG_CLASS, MINE_CLASS, OTHER = 9, 10, 11
MIN_CONFIDENCE = 0.995


class TileNet(nn.Sequential):
    def __init__(self,channels=1):
        super().__init__(
            nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(48 * 6 * 6, 64), nn.ReLU(),
            nn.Linear(64, OTHER + 1),
        )


def normalize_symbol(ink):
    """Scale the foreground into a common frame while preserving its aspect ratio."""
    out = np.zeros((SIZE, SIZE), np.uint8)
    points = cv2.findNonZero(np.uint8(ink >= 64))
    if points is None:
        return out
    x, y, w, h = cv2.boundingRect(points)
    scale = (SIZE - 4) / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(ink[y:y+h, x:x+w], (width, height), interpolation=cv2.INTER_AREA)
    x, y = (SIZE - width) // 2, (SIZE - height) // 2
    out[y:y+height, x:x+width] = small
    return out


def observe(interior):
    """Return surface colour and a normalised symbol, or None for a uniform face."""
    # A wide, bold number can occupy most of a small cell. Sample the outline
    # of the inset face before estimating contrast, including on dark backgrounds.
    rim = np.concatenate((interior[0], interior[-1], interior[1:-1, 0], interior[1:-1, -1]))
    background = np.median(rim, axis=0).astype(np.float32)
    distance = np.linalg.norm(interior.astype(np.float32) - background, axis=2)
    pad = max(1, round(min(distance.shape) * .06))
    core = interior[pad:-pad, pad:-pad].astype(np.float32)
    if core.size and np.ptp(core, axis=(0, 1)).max() <= 16:
        # A bevel can tint the outer rim. A shallow linear background gradient
        # can also span the entire face. A localised faint stroke must survive.
        centre = np.median(core, axis=(0, 1))
        if np.max(np.abs(centre - background)) <= 12:
            h, w = core.shape[:2]
            if np.all(core == core[0, 0]):
                return centre, None
            # Fit all rows and columns. At fractional zoom, quantisation at
            # either endpoint alone can move a faint gradient by a full level.
            x = np.arange(w, dtype=np.float32) - (w - 1) / 2
            y = np.arange(h, dtype=np.float32) - (h - 1) / 2
            dx = (x @ core.mean(axis=0)) / max(x @ x, 1e-6)
            dy = (y @ core.mean(axis=1)) / max(y @ y, 1e-6)
            plane = x[None, :, None] * dx + y[:, None, None] * dy
            residual = core - plane
            if np.ptp(residual, axis=(0, 1)).max() <= 2.5:
                return centre, None
    contrast = float(np.percentile(distance, 98))
    if contrast < 12:
        # A faint marking has insufficient evidence to declare the tile blank.
        return background, np.zeros((SIZE, SIZE), np.uint8)
    ink = np.clip((distance / contrast - 0.12) * (255 / 0.88), 0, 255).astype(np.uint8)
    return background, normalize_symbol(ink)


def chroma_symbol(face,reference=None):
    """Align signed RGB residuals to the exact same character crop as the ink."""
    rim=np.concatenate((face[0],face[-1],face[1:-1,0],face[1:-1,-1]))
    bg=np.median(rim,axis=0) if reference is None else reference
    delta=face.astype(np.float32)-bg
    magnitude=np.linalg.norm(delta,axis=2)
    scale=max(12.,float(np.percentile(magnitude,98)))
    ink=np.clip((magnitude/scale-.12)/.88,0,1).astype(np.float32)
    out=np.zeros((4,SIZE,SIZE),np.float32)
    x,y,w,h=cv2.boundingRect(np.uint8(ink>=.25))
    if w and h:
        ratio=(SIZE-4)/max(w,h)
        nw,nh=max(1,round(w*ratio)),max(1,round(h*ratio))
        channels=np.dstack((ink,np.clip(delta/scale,-1,1)*ink[...,None])).astype(np.float32)
        crop=cv2.resize(channels[y:y+h,x:x+w],(nw,nh),interpolation=cv2.INTER_AREA)
        ox,oy=(SIZE-nw)//2,(SIZE-nh)//2
        out[:,oy:oy+nh,ox:ox+nw]=crop.transpose(2,0,1)
    return out


@lru_cache(maxsize=1)
def chroma_classifier():
    model=TileNet(4)
    model.load_state_dict(torch.load(WEIGHTS.with_name("tile_chroma.pt"),weights_only=True,map_location="cpu"))
    return model.eval()


@torch.inference_mode()
def corroborate_chroma(symbols,features):
    """A new read needs the same leading label in both independently scored inputs."""
    if not symbols:
        return []
    ink=torch.from_numpy(np.stack(symbols)).unsqueeze(1).float()/255
    gray,first=load_classifier()(ink).softmax(1).max(1)
    conf,second=chroma_classifier()(torch.from_numpy(np.stack(features))).softmax(1).max(1)
    return [int(i) if i==j and g>=.90 and p>=.9995 and 1<=i<OTHER else OTHER
            for i,j,g,p in zip(first.tolist(),second.tolist(),gray.tolist(),conf.tolist())]


@lru_cache(maxsize=1)
def load_classifier():
    torch.set_num_threads(1)
    net = TileNet()
    net.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location="cpu"))
    return net.eval()


@torch.inference_mode()
def classify(symbols):
    if not len(symbols):
        return []
    inputs = torch.from_numpy(np.stack(symbols)).unsqueeze(1).float().div_(255)
    confidence, labels = load_classifier()(inputs).softmax(dim=1).max(dim=1)
    return [label if score >= MIN_CONFIDENCE and 1 <= label < OTHER else OTHER
            for label, score in zip(labels.tolist(), confidence.tolist())]
