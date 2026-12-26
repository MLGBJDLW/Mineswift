"""Independent deeper Java comparison within the uninspected board ranges."""

import json
import subprocess
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from .boards import generate, verify
from .confirmation import DEEP_REPLICATION
from .hill import compile_solver, digest
from .protocol import HILL_COMMIT


def run(args):
    preset = "VERY_LARGE_ANALYSIS" if args.extended else "LARGE_ANALYSIS"
    label = "extra_depth" if args.extended else "replication"
    dest = args.out / label / "large"
    compile_solver(args.checkout, dest / "bin")
    info = dict(
        head=HILL_COMMIT,
        preset=preset,
        adapter=digest(Path(__file__).with_name("HillReplay.java")),
        boards=digest(Path(__file__).with_name("boards.py")),
        jobs=args.jobs,
        program=digest(Path(__file__)),
    )
    for protocol in args.protocols:
        seeds = DEEP_REPLICATION[protocol]
        if args.extended:
            seeds = seeds[: args.limit]
        for start in range(0, len(seeds), args.batch):
            batch = seeds[start : start + args.batch]
            file = dest / f"{protocol}-{batch.start}-{batch.stop}"
            path = file.with_suffix(".json")
            output = file.with_suffix(".csv")
            if path.exists():
                record = json.loads(path.read_bytes())
                if record["signature"] != info or record["results"] != digest(output):
                    raise ValueError("incompatible existing trace")
                continue
            print(protocol, batch.start, batch.stop, preset, flush=True)
            deals = file.with_suffix(".boards")
            trace = file.with_suffix(".trace")
            with deals.open("w", encoding="ascii") as f:
                generate(batch, protocol, f)
            before = perf_counter()
            with file.with_suffix(".log").open("w") as log:
                cmd = [
                    "java",
                    f"-XX:ActiveProcessorCount={args.jobs}",
                    "-Xms512m",
                    "-Xmx6g",
                    "-cp",
                    dest / "bin",
                    "HillReplay",
                    deals,
                    trace,
                    str(args.jobs),
                    preset,
                ]
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            java_seconds = perf_counter() - before
            with trace.open(encoding="ascii") as f, output.open("w", encoding="ascii") as out:
                verified = verify(batch, protocol, f, out)
            meta = dict(
                signature=info,
                elapsed=java_seconds,
                verified=verified,
                deals=digest(deals),
                trace=digest(trace),
                results=digest(output),
            )
            path.with_suffix(".part").write_text(json.dumps(meta, indent=2), encoding="ascii")
            path.with_suffix(".part").replace(path)
            print(
                "verified", verified, "games in", round(perf_counter() - before, 1), "s", flush=True
            )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--batch", type=int, default=5000)
    p.add_argument("--extended", action="store_true")
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument(
        "--protocols", nargs="+", choices=DEEP_REPLICATION, default=list(DEEP_REPLICATION)
    )
    run(p.parse_args())
