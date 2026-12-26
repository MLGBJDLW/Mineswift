"""Verify and summarize matched rule-family outcomes, including every seed."""

import gzip
import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .compare import adjust_holm, paired
from .shape_arena import CASES, PRIMARY, digest, seed_range, validate


def run(args):
    base = args.root / "test"
    cases = (*PRIMARY, "small", "custom")
    if args.large:
        cases += ("portrait", "large")
    rows = {}
    families = {}
    inputs = {}
    main = []
    with (
        args.trace.open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as out,
    ):
        out.write(b"profile,seed,model,previous,limit,audited,fallbacks\n")
        for name in cases:
            small = name not in ("portrait", "large")
            tag = args.model if small else args.large
            seeds = seed_range(name, "test")
            data = []
            for model in (tag, "baseline"):
                path = base / model / f"{name}.csv"
                config = json.loads((path.parent / "configuration.json").read_bytes())
                if inputs.setdefault(model, config) != config:
                    raise ValueError("inconsistent replay engine")
                audit = json.loads(path.with_suffix(".json").read_bytes())
                if audit["digest"] != digest(path) or tuple(audit["board"]) != CASES[name]:
                    raise ValueError("changed board or result file")
                data.append(validate(path, seeds))
            a, b = data
            result = paired(a[:, 1], b[:, 1])
            rows[name] = dict(
                shape=CASES[name],
                first=seeds.start,
                last=seeds.stop - 1,
                model=tag,
                paired=result,
                limits=int(a[:, 2].sum()),
                audited=int(a[:, 3].sum()),
                fallbacks=int(a[:, 4].sum()),
            )
            group = CASES[name][0].split("-")[0] if small else "larger_classic"
            parts = np.stack((a[:, 1], b[:, 1]))
            families.setdefault(group, []).append(parts)
            if small:
                main.append(parts)
            for (seed, won, limit, audit, fallback), old in zip(a, b[:, 1], strict=True):
                out.write(f"{name},{seed},{won},{old},{limit},{audit},{fallback}\n".encode("ascii"))
    by_family = {key: paired(*np.concatenate(chunks, 1)) for key, chunks in families.items()}
    adjust_holm([v for k, v in by_family.items() if k != "larger_classic"])
    adjust_holm([entry["paired"] for entry in rows.values()])
    overall = paired(*np.concatenate(main, 1))
    result = dict(
        engines=inputs,
        boards=rows,
        families=by_family,
        specialist=overall,
        trace=args.trace.name,
        trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
    )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(overall)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("root", "out", "trace"):
        p.add_argument(key, type=Path)
    p.add_argument("--model", default="shape3")
    p.add_argument("--large")
    run(p.parse_args())
