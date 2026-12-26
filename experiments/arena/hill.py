"""Reproducible cross-engine comparison against an external Java checkout."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from .boards import generate, verify
from .protocol import HILL_COMMIT, HOLDOUT, deep_reference_range, extension_range, test_range


def compile_solver(repo, dest):
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    if git("rev-parse", "HEAD") != HILL_COMMIT or git("status", "--porcelain"):
        raise ValueError(f"need a clean external checkout at {HILL_COMMIT}")
    dest.mkdir(parents=True, exist_ok=True)
    source = [p for sub in ("Asynchronous", "MinesweeperGameState", "MineSweeperSolver")
              for p in sorted((repo / sub / "src").rglob("*.java"))]
    subprocess.run(["javac", "-proc:none", "-encoding", "UTF-8", "-d", dest,
                    *source, Path(__file__).with_name("HillReplay.java")], check=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    preset = "LARGE_ANALYSIS" if args.large else "SMALL_ANALYSIS"
    player = "large" if args.large else "hill"
    dest = args.out / player
    compile_solver(args.checkout, dest / "bin")
    signature = dict(head=HILL_COMMIT, preset=preset, adapter=digest(Path(__file__).with_name("HillReplay.java")),
                     boards=digest(Path(__file__).with_name("boards.py")), jobs=args.jobs)
    for protocol in args.protocols:
        if args.large and args.extension:
            seeds=deep_reference_range(protocol)
        else:
            seeds = (extension_range if args.extension else test_range)(protocol, player)
        for start in range(0, len(seeds), args.batch):
            batch = seeds[start:start + args.batch]
            path = dest / f"{protocol}-{batch.start}-{batch.stop}"
            summary = path.with_suffix(".json")
            results = path.with_suffix(".csv")
            if summary.exists():
                meta = json.loads(summary.read_text())
                if meta["signature"] != signature or meta["results"] != digest(results):
                    raise ValueError(f"stale comparison at {path}")
                continue
            print(preset, protocol, batch.start, batch.stop, flush=True)
            deals = path.with_suffix(".boards")
            trace = path.with_suffix(".trace")
            with deals.open("w", encoding="ascii") as f:
                generate(batch, protocol, f)
            t0 = time.perf_counter()
            with path.with_suffix(".log").open("w") as log:
                subprocess.run(["java", f"-XX:ActiveProcessorCount={args.jobs}", "-Xms512m", "-Xmx6g",
                                "-cp", dest / "bin", "HillReplay", deals, trace, str(args.jobs), preset],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            elapsed = time.perf_counter() - t0
            with trace.open(encoding="ascii") as f, results.open("w", encoding="ascii") as out:
                verified = verify(batch, protocol, f, out)
            summary.write_text(json.dumps(dict(signature=signature, elapsed=elapsed, verified=verified,
                                               deals=digest(deals), trace=digest(trace),
                                               results=digest(results)), indent=2), encoding="ascii")
            print("Verified", verified, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--protocols", nargs="+", choices=HOLDOUT, default=list(HOLDOUT))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--batch", type=int, default=25000)
    p.add_argument("--large", action="store_true")
    p.add_argument("--extension", action="store_true")
    run(p.parse_args())
