"""Check the archived policy pilot and replay its actual guesses through the app.

These are development seeds, kept out of the formal comparisons. Only observed
outcomes and guess indices are archived. Reconstruct the deals independently.
"""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from ms.frontier import SHAPE_WEIGHTS, WEIGHTS, native_ready
from ms.play_web import DEFAULT_STRATEGY

from .arena.candidate import DEV, verify_chunk
from .verify_frontier import application, verify_file

COLUMNS = "mode,seed,result,guesses,proved,native_limit,fallbacks,choices"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save_pilot(folder, arena):
    frozen = json.loads((arena / "champion/freeze.json").read_bytes())
    if frozen["weights"] != sha(WEIGHTS):
        raise ValueError("not the evaluated model")
    archive = folder / "application-pilot.csv.gz"
    with (
        archive.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out,
    ):
        out.write((COLUMNS + "\n").encode("ascii"))
        for mode, seeds in DEV.items():
            name = f"{mode}-{seeds.start}-{seeds.stop}.csv"
            result = arena / "champion" / name
            inputs = arena / "candidate" / name
            meta = verify_chunk(result, seeds)
            if meta["control"] != verify_chunk(inputs, seeds)["sha256"]:
                raise ValueError("unverified control")
            for row in result.read_text(encoding="ascii").splitlines():
                out.write((mode + "," + row + "\n").encode("ascii"))
    manifest = dict(
        kind="development",
        games=sum(map(len, DEV.values())),
        sha256=sha(archive),
        ledger=archive.name,
        expert=sha(WEIGHTS),
        shapes=sha(SHAPE_WEIGHTS),
    )
    (folder / "application-pilot.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


def verify(folder, per_rule):
    data = json.loads((folder / "application-pilot.json").read_bytes())
    if DEFAULT_STRATEGY != "frontier" or not native_ready():
        raise ValueError("native default required")
    if data["expert"] != sha(WEIGHTS) or data["shapes"] != sha(SHAPE_WEIGHTS):
        raise ValueError("wrong model checkpoint")
    if not 1 <= per_rule <= min(map(len, DEV.values())):
        raise ValueError("invalid number of checks")
    archive = verify_file(folder, data["ledger"], data["sha256"])
    checks = 0
    with gzip.open(archive, "rt", encoding="ascii") as stream:
        if stream.readline().strip() != COLUMNS:
            raise ValueError("bad column order")
        for mode, seeds in DEV.items():
            rng = np.random.default_rng([seeds.start, 88345])
            sample = set(rng.choice(len(seeds), size=per_rule, replace=False))
            for i, seed in enumerate(seeds):
                label, key, result, n, proved, cap, fallbacks, choices = (
                    stream.readline().strip().split(",")
                )
                clicks = list(map(int, choices.split()))
                if (
                    label != mode
                    or int(key) != seed
                    or len(clicks) != int(n)
                    or result not in ("guess", "win")
                    or not 0 <= int(proved) <= len(clicks)
                    or int(cap) not in (0, 1)
                    or not 0 <= int(fallbacks) <= len(clicks)
                    or (int(fallbacks) and not int(cap))
                    or len(set(clicks)) != len(clicks)
                    or any(not 0 <= v < 480 for v in clicks)
                    or (result == "guess" and not clicks)
                ):
                    raise ValueError(f"invalid archived result {mode} {seed}")
                if i in sample:
                    replayed = application(seed, mode, include_guesses=True)
                    if replayed != (int(result == "win"), clicks):
                        raise AssertionError(f"different guesses or outcome on {mode} {seed}")
                checks += 1
            print("Matched", mode, per_rule, "games including each guessed cell", flush=True)
        if stream.read(1) or checks != data["games"]:
            raise ValueError("unexpected number of games")
    print("Verified", checks, "development records and replayed", per_rule * len(DEV), "games")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--folder", type=Path, default=Path(__file__).resolve().parents[1] / "reports/v05"
    )
    p.add_argument("--archive-from", type=Path)
    p.add_argument("--per-rule", type=int, default=16)
    args = p.parse_args()
    if args.archive_from:
        save_pilot(args.folder, args.archive_from)
    verify(args.folder, args.per_rule)
