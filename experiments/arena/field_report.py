"""Summarize local visual checks without exporting personal screenshots, board positions or paths."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path


def keep(data, *keys):
    return {k: data[k] for k in keys}


def accumulate(rows):
    counts = Counter()
    for row in rows:
        counts.update(row)
    return dict(counts)


def summarize(folder, training, *, base="v05", matrix="v05r", polygon="v05r", polygon_dev="v05d"):
    def get(tag):
        return json.loads((folder / (tag + ".json")).read_bytes())

    local = {}
    original = None
    for method in ("nearest", "linear", "area", "cubic"):
        run = get(f"{base}-local-{method}")
        if original is not None and run["captures"] != original:
            raise ValueError("local capture set changed between interpolation kernels")
        original = run["captures"]
        local[method] = keep(run, "known_size", "total", "scales")
    local_all = accumulate(v["total"] for v in local.values())
    runs = {k: get(f"{base}-{k}") for k in ("dev", "test", "confirm")}
    renders = {k: get(f"{matrix}-{k}") for k in ("matrix", "matrix-final")}
    desktop_digits = {}
    for key in map(str, range(-2, 9)):
        entries = []
        for row in (*runs.values(), *renders.values()):
            result = row["by_digit"][key]
            entries.append(
                dict(
                    samples=result.get("total", result.get("count")),
                    **keep(result, "correct", "wrong", "unread"),
                )
            )
        desktop_digits[key] = accumulate(entries)
    window = get(f"{base}-windows")
    sources = {key: keep(value, "counts", "labels") for key, value in window["archive"].items()}
    fits = {key: value["counts"] for key, value in window["windows"].items()}
    physical = {
        "local": dict(captures=original, scaled=local_all, by_kernel=local),
        "archived": sources,
        "window_registration": fits,
        "registered_windows_total": accumulate(fits.values()),
        "filters": {
            k: keep(
                v, "metadata", "automatic_shape", "partial", "summary", "skin", "filter", "by_digit"
            )
            for k, v in runs.items()
        },
        "filter_totals": accumulate(v["summary"] for v in runs.values()),
        "raster": {
            k: keep(v, "metadata", "chroma", "summary", "by_skin", "by_pitch", "by_digit")
            for k, v in renders.items()
        },
        "raster_totals": accumulate(v["summary"] for v in renders.values()),
        "digit_totals": desktop_digits,
    }
    scenes = {k: get(f"{base}-{k}") for k in ("motion", "motion-test")}
    motion = {k: keep(v, "totals", "by_step", "by_skin") for k, v in scenes.items()}
    polygons = {}
    for label, prefix in (("dev", polygon_dev), ("test", polygon)):
        for suffix in ("", "-flags"):
            polygons[label + suffix] = get(prefix + "-polygons" + suffix)["totals"]
    canvas = {
        k: keep(
            get(f"{base}-{k}"), "totals", "seed", "phases", "by_scale", "by_label", "projections"
        )
        for k in ("canvas", "canvas-plus")
    }
    legacy = keep(get("legacy-canvas"), "totals", "seed", "phases", "by_scale", "by_label")
    if any(legacy[k] != canvas["canvas"][k] for k in ("seed", "phases")):
        raise ValueError("unpaired canvas controls")
    web = keep(get(f"{base}-chrome"), "chrome", "summary", "scales", "seed")
    episodes = {
        k: keep(get(k), "totals", "weights", "chrome")
        for k in ("full-episodes", "full-episodes-test", "full-episodes-novel")
    }
    browser = get("expert-browser")
    trials = browser["games"]
    if not trials or any(t["status"] not in ("won", "lost") for t in trials):
        raise ValueError("missing expert browser result")
    expert = dict(
        chrome=browser["chrome"],
        first=trials[0]["seed"],
        games=len(trials),
        won=sum(t["status"] == "won" for t in trials),
        **accumulate(
            keep(t, "inputs", "guesses", "certain_errors", "waves", "skipped", "full_validations")
            for t in trials
        ),
    )
    if [r["seed"] for r in trials] != list(range(expert["first"], expert["first"] + len(trials))):
        raise ValueError("unpaired live browser trials")
    glyphs = {}
    for split in ("unseen", "challenge", "readback"):
        run = get("glyph-v05-" + split)
        glyphs[split] = keep(
            run, "samples", "split", "sha256", "baseline", "two_views", "before_board_verification"
        )
        glyphs[split]["inputs_sha256"] = sha256(
            json.dumps(run["files"], sort_keys=True).encode()
        ).hexdigest()
    training_records = {}
    for filename in ("glyph3", "fused", "contrast", "structure"):
        record = json.loads((training / (filename + ".json")).read_bytes())
        if filename == "glyph3":
            info = keep(record, "checkpoint", "settings", "examples", "label_counts", "training")
        else:
            info = keep(
                record,
                "model",
                "weights",
                "seed",
                "training",
                "labels",
                "selected",
                "epochs",
                "history",
            )
        info["deployed"] = filename != "structure"
        training_records[filename] = info
    return dict(
        desktop=physical,
        motion=motion,
        motion_total=accumulate(s["totals"] for s in motion.values()),
        polygons=polygons,
        polygon_total=accumulate(d for item in polygons.values() for d in item.values()),
        canvas=canvas,
        legacy_canvas=legacy,
        browser_capture=web,
        episodes=episodes,
        episode_total=accumulate(e["totals"] for e in episodes.values()),
        expert_browser=expert,
        glyph_stress=glyphs,
        glyph_training=training_records,
    )


def save(args):
    data = summarize(
        args.folder,
        args.training,
        base=args.base,
        matrix=args.matrix,
        polygon=args.polygon,
        polygon_dev=args.polygon_dev,
    )
    # Public evaluation summary is a strict whitelist. No arbitrary labels,
    # URLs, screenshots or source file names from a local capture session.
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "vision.json").write_text(
        json.dumps(data, indent=2, allow_nan=False), encoding="utf8"
    )
    gestures = json.loads((args.folder / "application-proof.json").read_bytes())
    sanitized = keep(gestures, "model", "total", "by_mode", "by_style")
    (args.out / "application-proof.json").write_text(
        json.dumps(sanitized, indent=2), encoding="utf8"
    )
    print(data["desktop"]["local"]["scaled"])
    print(data["desktop"]["digit_totals"]["7"], data["desktop"]["digit_totals"]["8"])
    for key in ("motion_total", "polygon_total", "episode_total", "expert_browser"):
        print(key, data[key])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("training", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", default="v05")
    p.add_argument("--matrix", default="v05r")
    p.add_argument("--polygon", default="v05r")
    p.add_argument("--polygon-dev", default="v05d")
    save(p.parse_args())
