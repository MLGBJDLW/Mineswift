"""Check guaranteed-logic boards produced by an independent published generator.

Use a separately obtained, pinned source archive. Compile only the external
generator with its dependency functions in a private temporary build. The
output contains counts and seeds, never a copy of the external project.
"""

import gzip
import json
import subprocess
import tarfile
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ms.engine import Config, Minefield, neighbour_ids
from ms.play_web import load_policy
from ms.topology import POLYGONS, neighbourhood

ARCHIVE = "6692bd2f089c92a7fa912c5c6de32a595d20eafe422cc130f027c0349192b7e1"
URL = "https://www.chiark.greenend.org.uk/~sgtatham/puzzles/puzzles-20261129.8291b01.tar.gz"
CASES = {
    "beginner": ("classic", 9, 9, 10),
    "intermediate": ("classic", 16, 16, 40),
    "expert": ("classic", 16, 30, 99),
    "dense": ("classic", 24, 30, 200),
    **{kind: (kind, 12, 16, 36 if spec.hexagon else 29) for kind, spec in POLYGONS.items()},
}
LIBRARIES = ("random.c", "malloc.c", "misc.c", "tree234.c", "sort.c", "dsf.c", "tdq.c", "combi.c")


def build(archive, folder):
    if sha256(archive.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("unsupported puzzle source revision")
    with tarfile.open(archive) as files:
        for member in files:
            relative = Path(member.name)
            name = relative.name
            if (
                member.isfile()
                and len(relative.parts) == 2
                and (name.endswith(".h") or name in LIBRARIES or name == "mines.c")
            ):
                (folder / name).write_bytes(files.extractfile(member).read())
    cmd = [
        "gcc",
        "-std=gnu11",
        "-O3",
        "-flto",
        "-fwhole-program",
        "-ffunction-sections",
        "-fdata-sections",
        "-I",
        str(folder),
        str(Path(__file__).with_name("logic_generator.c").resolve()),
        *LIBRARIES,
        "-Wl,--gc-sections",
        "-lm",
        "-o",
        "logic.exe",
    ]
    subprocess.run(cmd, cwd=folder, check=True)
    return folder / "logic.exe"


def cases(program, spec, start, count, timeout, *, wrapped=False):
    kind, rows, cols, n = spec
    if kind in ("classic", "orthogonal"):
        typ = 3 if wrapped else 0
    else:
        typ = 1 if POLYGONS[kind].hexagon else 2
    if wrapped:
        from ms.wrapping import board_offsets

        offsets = board_offsets(kind, rows, cols, True)
    else:
        offsets = neighbourhood(kind)
    graph = neighbour_ids(rows, cols, offsets)
    header = f"{cols} {rows} {n} {typ} {graph.shape[1]} {count} {start}"
    raw = header + "\n" + " ".join(map(str, graph.ravel().tolist())) + "\n"
    lines = subprocess.check_output(
        [program], input=raw.encode("ascii"), timeout=timeout
    ).splitlines()
    for seed, line in zip(range(start, start + count), lines, strict=True):
        code, opening, *mines = map(int, line.split(b","))
        if (
            code != seed
            or not 0 <= opening < rows * cols
            or len(mines) != n
            or len(set(mines)) != n
            or min(mines) < 0
            or max(mines) >= rows * cols
            or opening in mines
            or set(mines).intersection(graph[opening])
        ):
            raise ValueError("invalid generated layout")
        yield seed, opening, mines


def trial(spec, seed, first, indices):
    kind, r, c, n = spec
    mines = np.zeros(r * c, bool)
    mines[indices] = True
    field = Minefield(Config(r, c, n), np.random.default_rng(seed), offsets=neighbourhood(kind))
    field.load(mines)
    field.click(first)
    actor = load_policy(seed, kind)
    if actor.name != "frontier_search":
        raise AssertionError("wrong default policy")
    stats = Counter()
    while not field.won:
        action = actor.act(field.board())
        if action.kind not in ("flag", "open") or not action.cells:
            raise AssertionError(f"no certificate for {kind} seed {seed}")
        progress = False
        for y, x in action.cells:
            i = y * c + x
            if field.visible[i] >= 0:
                continue
            if action.kind == "flag":
                if not mines[i]:
                    raise AssertionError("false positive")
                field.flag(i)
            else:
                if field.click(i) not in ("ok", "win"):
                    raise AssertionError("bad safe move")
            stats[action.kind] += 1
            progress = True
            if field.won:
                break
        stats["turns"] += 1
        if not progress or stats["turns"] > r * c:
            raise AssertionError("stalled validation")
    stats["solved"] = 1
    return stats


def run(args, exe):
    if not 1 <= args.n <= 5000:
        raise ValueError("no available seeds")
    summary = {}
    stamp = sha256()
    ledger = args.out.with_suffix(".csv.gz")
    with (
        ledger.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as out,
    ):
        out.write(b"kind,seed,opening,won,turns,flag,reveal\n")
        for name in args.kinds:
            spec = CASES[name]
            before = perf_counter()
            result = Counter()
            start = 17_300_000 + list(CASES).index(name) * 10000
            for offset in range(0, args.n, 32):
                for seed, first, mines in cases(
                    exe, spec, start + offset, min(args.n - offset, 32), args.timeout
                ):
                    stamp.update(json.dumps((seed, first, mines)).encode())
                    row = trial(spec, seed, first, mines)
                    result.update(row)
                    out.write(
                        f"{name},{seed},{first},1,{row['turns']},{row['flag']},{row['open']}\n".encode(
                            "ascii"
                        )
                    )
            summary[name] = dict(profile=spec, first=start, count=args.n, **result)
            print(name, result, round(perf_counter() - before, 2), flush=True)
    facts = dict(
        source=URL,
        archive=ARCHIVE,
        generator_adapter=sha256(
            Path(__file__).with_name("logic_generator.c").read_bytes()
        ).hexdigest(),
        layout_digest=stamp.hexdigest(),
        counts=summary,
        ledger=ledger.name,
        sha256=sha256(ledger.read_bytes()).hexdigest(),
    )
    args.out.write_text(json.dumps(facts, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--kinds", nargs="+", choices=CASES, default=list(CASES))
    args = p.parse_args()
    with TemporaryDirectory(dir=args.archive.parent) as path:
        run(args, build(args.archive, Path(path)))
