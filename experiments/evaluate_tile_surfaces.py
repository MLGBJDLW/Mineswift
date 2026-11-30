"""Pair two complete readers on identical RGB screenshots, including grid fitting."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


SETS = {"c": "caldera_original", "u": "caldera_unobstructed", "s": "previous_128",
        "m": "minimal", "b": "butler"}
CONTROLS = {
    "original": "",
    "no_radius": ".cell{border-radius:0!important}",
    "no_gradient": ".cell[data-state=hidden]{background:var(--cell-top)!important}",
    "no_shadow": ".cell{box-shadow:none!important}",
    "all_three": ".cell{box-shadow:none!important;border-radius:0!important}"
                 ".cell[data-state=hidden]{background:var(--cell-top)!important}",
}


def capture(args):
    from experiments.caldera_screens import cover_probe, screens as caldera
    from experiments.game_skin_screens import screens as game
    from experiments.small_board_screens import screens as small

    args.frames.mkdir(parents=True, exist_ok=True)
    sources = {"c": caldera(args.caldera, 735901),
               "u": caldera(args.caldera, 735901, diagnostic_css=".zoom-control{visibility:hidden!important}"),
               "s": small(False, 0, 735901),
               "m": game("minimal", args.minimal, 548209), "b": game("butler", args.butler, 548209)}
    for prefix, frames in sources.items():
        for i, (pixels, cells, total, meta) in enumerate(frames):
            name = f"{i:03}" if prefix == "s" else f"{i:02}"
            np.savez_compressed(args.frames / f"{prefix}{name}.npz", p=pixels, y=cells, n=total, **meta)
    probe = {key: cover_probe(caldera(args.caldera, 735901, diagnostic_css=css))
             for key, css in CONTROLS.items()}
    (args.frames / "ablation.json").write_text(json.dumps(probe), encoding="utf-8")


def tally(truth, preds, mask):
    from ms.tile_vision import OTHER
    return {"correct": int(np.sum(mask & (preds == truth))),
            "wrong": int(np.sum(mask & (preds != truth) & (preds != OTHER))),
            "rejected": int(np.sum(mask & (preds == OTHER)))}


def measure(path):
    import cv2
    from ms.board import COVERED, FLAG, Unreadable
    from ms.desktop_grid import DesktopReader
    from ms.perception import Calibration
    from ms.tile_vision import FLAG_CLASS, OTHER, classify
    from ms.web_vision import GridLayout

    with np.load(path) as data:
        pixels, truth, total = data["p"], data["y"], int(data["n"])
        meta = {k: data[k].item() for k in ("skin", "pitch", "layout_seed", "chrome")}
    h, w = pixels.shape[:2]
    rows, cols = truth.shape
    cal = Calibration(rows, cols, 0, 0, w / cols, h / rows)
    layout = GridLayout((0, 0, w, h), rows, cols)
    result = dict(meta, digest=sha256(pixels.tobytes()+truth.tobytes()).hexdigest(),
                  has_flags=bool((truth == FLAG).any()))
    for mode, calibration in (("fitted", None), ("known", cal)):
        try:
            reader = DesktopReader(pixels, truth.shape, None, total, calibration=calibration)
        except (Unreadable, cv2.error) as e:
            result[mode] = "rejected" if isinstance(e, Unreadable) else "error"
            result[mode+"_reason"] = str(e) if isinstance(e, Unreadable) else "OpenCV cell crop failed"
            if mode == "known":
                result["bound"] = 0
                # Only for the glyph diagnostic. Keep the board rejected.
                reader = DesktopReader(pixels, truth.shape, tuple(np.argwhere(truth == COVERED)[0]),
                                       total, calibration=cal)
            continue
        if mode == "known":
            result["bound"] = 1
        try:
            frame = reader.decode(pixels, layout)
            result[mode] = "exact" if frame.board is not None and np.array_equal(frame.board.cells, truth) else "wrong"
        except (Unreadable, cv2.error) as e:
            result[mode] = "rejected" if isinstance(e, Unreadable) else "error"
            result[mode+"_reason"] = str(e) if isinstance(e, Unreadable) else "OpenCV cell crop failed"
    targets = np.where(truth == FLAG, FLAG_CLASS, truth)
    predictions = np.full(truth.shape, OTHER)
    marks, positions = [], []
    clean = 0
    for cell, value in np.ndenumerate(truth):
        if value == 0:
            continue
        _, mark = reader.observation(pixels, *cell)
        if value == COVERED:
            clean += int(mark is None)
        elif mark is not None:
            marks.append(mark)
            positions.append(cell)
    for cell, label in zip(positions, classify(marks)):
        predictions[cell] = label
    result.update(digits=tally(targets, predictions, truth > 0), six=tally(targets, predictions, truth == 6),
                  flags=tally(targets, predictions, truth == FLAG), covers=int((truth == COVERED).sum()),
                  covers_without_ink=clean)
    # Compact per-cell results retain paired regressions that net counts hide.
    for key, mask in (("digit", truth > 0), ("flag", truth == FLAG)):
        result[key+"_verdicts"] = "".join("C" if p == t else "R" if p == OTHER else "W"
                                          for p, t in zip(predictions[mask], targets[mask]))
    return result


def summarize(cases):
    out = {"boards": len(cases)}
    for key in ("known", "fitted"):
        out[key] = dict(Counter(c[key] for c in cases))
    for key in ("bound", "covers", "covers_without_ink"):
        out[key] = sum(c[key] for c in cases)
    for key in ("digits", "six", "flags"):
        out[key] = dict(sum((Counter(c[key]) for c in cases), Counter()))
    return out


def evaluate(folder):
    from ms import desktop_grid, tile_vision
    result = {"hashes": {p.name: sha256(p.read_bytes()).hexdigest() for p in
                         (Path(desktop_grid.__file__), Path(tile_vision.__file__), tile_vision.WEIGHTS)}}
    surface = Path(desktop_grid.__file__).with_name("tile_surfaces.py")
    if surface.exists():
        result["hashes"][surface.name] = sha256(surface.read_bytes()).hexdigest()
    for prefix, name in SETS.items():
        paths = sorted(folder.glob(prefix + "[0-9]*.npz"))
        expected = {"c": 24, "u": 24, "s": 128, "m": 24, "b": 12}[prefix]
        if len(paths) != expected:
            raise ValueError(f"{name} needs {expected} complete frames")
        cases = [measure(p) for p in paths]
        result[name] = {**summarize(cases), "cases": cases}
        for field in ("pitch", "skin", "has_flags"):
            result[name]["by_"+field] = {str(v): summarize([c for c in cases if c[field] == v])
                                         for v in sorted({c[field] for c in cases})}
    return result


def compare(args):
    from experiments.caldera_screens import REVISION
    from experiments.game_skin_screens import GAMES

    results = {"sources": {
        "caldera": "https://github.com/platret/caldera-minesweeper/tree/" + REVISION,
        **{key: f"https://github.com/{repo}/tree/{rev}" for key, (repo, rev, _) in GAMES.items()}},
        "protocol": {
            "board": "Exact only if all visible cells match. Fitted uses a tight ROI and row/column counts.",
            "unobstructed": "Same Caldera states, only .zoom-control visibility:hidden.",
            "external": "Four layouts per game, two flagged and two unflagged, at three pitches for each theme.",
            "glyphs": "Raw glyph classifier on labelled positions, including rejected boards. A manual cover sample is used only for this diagnostic when binding fails.",
            "covers_without_ink": "True covered tiles yielding no foreground. Board status always uses automatic binding.",
            "paired": "C=correct, R=rejected, W=wrong. The first letter is the previous reader.",
        }}
    probe = args.frames / "ablation.json"
    if probe.exists():
        results["original_extractor_ablation"] = json.loads(probe.read_text(encoding="utf-8"))
    for key, root in (("before", args.baseline_root), ("after", Path.cwd())):
        raw = subprocess.check_output([sys.executable, "-m", "experiments.evaluate_tile_surfaces",
                                      "--reader-root", str(root), "--frames", str(args.frames)], encoding="utf-8")
        results[key] = json.loads(raw)
    results["paired"] = {}
    for name in SETS.values():
        old, new = (results[key][name]["cases"] for key in ("before", "after"))
        if [c["digest"] for c in old] != [c["digest"] for c in new]:
            raise ValueError("Paired RGB or labels changed")
        transitions = {}
        for field in ("fitted", "known"):
            transitions[field] = dict(Counter(f"{a[field]}->{b[field]}" for a, b in zip(old, new)))
        for key in ("digit_verdicts", "flag_verdicts"):
            transitions[key] = dict(Counter(x+y for a,b in zip(old,new) for x,y in zip(a[key],b[key],strict=True)))
        prefix = next(key for key, value in SETS.items() if value == name)
        by_digit = {}
        for a, b, path in zip(old, new, sorted(args.frames.glob(prefix+"[0-9]*.npz")), strict=True):
            with np.load(path) as data:
                truth = data["y"]
            for n, x, y in zip(truth[truth > 0], a["digit_verdicts"], b["digit_verdicts"], strict=True):
                by_digit.setdefault(str(n), Counter())[x+y] += 1
        transitions["by_digit"] = by_digit
        results["paired"][name] = transitions
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--caldera", type=Path)
    parser.add_argument("--minimal", type=Path)
    parser.add_argument("--butler", type=Path)
    parser.add_argument("--baseline-root", type=Path, help="Previous reader source tree with its original models/")
    parser.add_argument("--reader-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--report", type=Path, default=Path("reports/tile_surface_validation.json"))
    args = parser.parse_args()
    if args.capture:
        capture(args)
    if args.reader_root:
        sys.path.insert(0, str(args.reader_root.resolve()))
        print(json.dumps(evaluate(args.frames), ensure_ascii=True))
    elif args.baseline_root:
        args.report.write_text(json.dumps(compare(args), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
