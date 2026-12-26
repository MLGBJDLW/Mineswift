"""Locate a numerical HUD whose observed value changes with a confirmed flag."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _shape(crop):
    x, y, w, h = cv2.boundingRect(crop)
    if not w or not h:
        return None
    return (
        cv2.resize(crop[y : y + h, x : x + w], (16, 24), interpolation=cv2.INTER_AREA)
        > 120
    )


@lru_cache(1)
def _digits():
    refs = [[] for _ in range(10)]
    for font in (
        "arial.ttf",
        "arialbd.ttf",
        "consola.ttf",
        "segoeui.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            face = ImageFont.truetype(font, 32)
        except OSError:
            continue
        for size in (12, 16, 20, 23, 28, 32, 40):
            hinted = face.font_variant(size=size)
            for n in range(10):
                im = Image.new("L", (48, 50))
                ImageDraw.Draw(im).text((1, 0), str(n), font=hinted, fill=255)
                refs[n].append(_shape(np.uint8(np.asarray(im) > 107) * 255))
    segments = [
        (4, 1, 13, 3),
        (13, 3, 15, 12),
        (13, 14, 15, 23),
        (4, 23, 13, 25),
        (2, 14, 4, 23),
        (2, 3, 4, 12),
        (4, 12, 13, 14),
    ]
    for n, used in enumerate(
        (
            "abcdef",
            "bc",
            "abdeg",
            "abcdg",
            "bcfg",
            "acdfg",
            "acdefg",
            "abc",
            "abcdefg",
            "abcdfg",
        )
    ):
        im = np.zeros((27, 18), np.uint8)
        for char in used:
            x, y, r, b = segments[ord(char) - 97]
            cv2.rectangle(im, (x, y), (r, b), 255, -1)
        refs[n].append(_shape(im))
    return refs


def read_counter(rgb):
    """Read an isolated one-to-four digit text or LED counter independently of board flags."""
    if min(rgb.shape[:2]) < 5 or not rgb.size:
        return None
    bg = np.median(np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])), axis=0)
    contrast = np.abs(rgb.astype(np.int16) - bg).max(axis=2)
    if contrast.max() < 32:
        return None
    mask = np.uint8(contrast > max(24, contrast.max() * 0.42)) * 255
    cols = np.flatnonzero(mask.any(0))
    if not len(cols):
        return None
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    if not 1 <= len(runs) <= 4:
        return None
    result = 0
    for run in runs:
        char = _shape(mask[:, run[0] : run[-1] + 1])
        if char is None:
            return None
        scores = [
            max((char & ref).sum() / (char | ref).sum() for ref in refs)
            for refs in _digits()
        ]
        a, b = np.argsort(scores)[-2:]
        if scores[b] < 0.83 or scores[b] - scores[a] < 0.045:
            return None
        result = result * 10 + int(b)
    return result


def find_counter(before, after, grid, prior):
    if before.shape != after.shape or prior <= 0:
        return None
    changed = np.any(before != after, axis=2).astype(np.uint8)
    x, y, r, b = grid
    changed[max(0, y) : b, max(0, x) : r] = 0
    x, y, w, h = cv2.boundingRect(changed)
    if not (1 <= w <= 112 and 2 <= h <= 50):
        return None
    # Never infer the number from the difference itself. The unchanged leading
    # digits are part of the component and must also pass OCR in both images.
    left, top = max(0, x - 6 * h), max(0, y - 2 * h)
    right, bottom = min(after.shape[1], x + w + 5 * h), min(after.shape[0], y + 3 * h)
    crop = before[top:bottom, left:right]
    edges = cv2.Canny(crop, 35, 80) | cv2.Canny(after[top:bottom, left:right], 35, 80)
    joined = cv2.dilate(edges, np.ones((3, max(5, h // 2 | 1)), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    boxes = []
    for xx, yy, ww, hh, _ in stats[1:]:
        l, t, rr, bb = (
            max(0, xx + left),
            max(0, yy + top - 1),
            min(right, xx + left + ww),
            min(bottom, yy + top + hh + 1),
        )
        if (
            l <= x
            and t <= y
            and rr >= x + w
            and bb >= y + h
            and (rr <= grid[0] or bb <= grid[1] or l >= grid[2] or t >= grid[3])
        ) and (
            read_counter(before[t:bb, l:rr]) == prior
            and read_counter(after[t:bb, l:rr]) == prior - 1
        ):
            boxes.append((l, t, rr, bb))
    return boxes[0] if len(boxes) == 1 else None
