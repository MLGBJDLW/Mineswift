"""Continue an external C++ match after a slow DFS without skipping the board.

Reuses the original line protocol and original compiled binary. Record
unfinished games separately. Keep a completed trace only after replay.
"""

import argparse
import json
import os
import subprocess
import threading
from collections import Counter
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from time import monotonic

from .boards import PROTOCOLS, verify
from .public_peers import FIRST, digest, game, validate_sources


@contextmanager
def worker(exe, limit):
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    stop = threading.Event()
    expired = threading.Event()
    with subprocess.Popen(
        [exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=flags
    ) as program:
        deadline = None

        def observe():
            while not stop.wait(0.5):
                end = deadline
                if end is not None and monotonic() > end:
                    expired.set()
                    program.kill()
                    return

        timer = threading.Thread(target=observe, daemon=True)
        timer.start()

        def request(visible):
            nonlocal deadline
            deadline = monotonic() + limit
            program.stdin.write(visible + b"\n")
            program.stdin.flush()
            row = program.stdout.readline(8192)
            deadline = None
            if expired.is_set():
                raise TimeoutError("upstream calculation timed out")
            if not row or not row.endswith(b"\n"):
                raise RuntimeError("bad external response")
            state, *moves = map(int, row.split())
            if state not in (0, 1) or not moves or not all(0 <= i < 480 for i in moves):
                raise ValueError("invalid move")
            return state, moves

        try:
            yield request
        finally:
            stop.set()
            timer.join()
            if program.poll() is None:
                program.stdin.close()
                if program.wait(timeout=8):
                    raise RuntimeError("upstream solver returned an error")


def checked_line(seed, mode, line):
    if line == f"{seed},timeout,0,\n":
        return f"{seed},timeout,0\n"
    output = StringIO()
    if verify([seed], mode, [line], output) != 1:
        raise ValueError("invalid input trace")
    return output.getvalue()


def advance(path, mode, seeds, sig, exe, args):
    score = path.with_suffix(".csv")
    trace = path.with_suffix(".trace")
    meta = path.with_suffix(".json")
    done = {}
    if meta.exists():
        old = json.loads(meta.read_bytes())
        if (
            old["signature"] != sig
            or old["results"] != digest(score)
            or old["trace"] != digest(trace)
            or old["verified"] + old.get("timeouts", 0) != len(seeds)
        ):
            raise ValueError("inconsistent completed trial")
        if not args.retry or not old.get("timeouts"):
            return
        for seed, row in zip(
            seeds, trace.read_text(encoding="ascii").splitlines(True), strict=True
        ):
            if ",timeout," not in row:
                done[seed] = row
    t0 = monotonic()
    totals = Counter()
    idx = 0
    with trace.with_suffix(".pending").open("w", encoding="ascii") as f:
        while idx < len(seeds):
            with worker(exe, args.timeout) as select:
                while idx < len(seeds):
                    seed = seeds[idx]
                    try:
                        if seed in done:
                            row = done[seed]
                        else:
                            row, limited = game("mine", seed, mode, select)
                            if limited:
                                raise ValueError("unexpected solver settings")
                    except TimeoutError:
                        print("timeout", mode, seed, flush=True)
                        f.write(f"{seed},timeout,0,\n")
                        idx += 1
                        break
                    f.write(row)
                    idx += 1
    with (
        trace.with_suffix(".pending").open(encoding="ascii") as f,
        score.with_suffix(".checked").open("w", encoding="ascii") as out,
    ):
        for seed, row in zip(seeds, f, strict=True):
            status = checked_line(seed, mode, row)
            totals[status.split(",")[1]] += 1
            out.write(status)
    if args.retry and meta.exists():
        prior = path.parent / "pre_retry"
        prior.mkdir(exist_ok=True)
        for f in (score, trace, meta):
            if not (prior / f.name).exists():
                (prior / f.name).write_bytes(f.read_bytes())
    trace.with_suffix(".pending").replace(trace)
    score.with_suffix(".checked").replace(score)
    seconds = monotonic() - t0
    finished = len(seeds) - totals["timeout"]
    data = dict(
        signature=sig,
        verified=finished,
        seconds=seconds,
        partial=0,
        trace=digest(trace),
        results=digest(score),
        timeouts=totals["timeout"],
        dispatcher=digest(Path(__file__)),
        seconds_per_step=args.timeout,
        retry=args.retry,
    )
    meta.write_text(json.dumps(data, indent=2), encoding="utf8")
    print(mode, seeds.stop, finished, "verified", round(seconds, 2), "seconds", flush=True)


def run(args):
    folder = (args.out / "mine").resolve()
    exe = folder / "external-numeric.exe"
    sig = json.loads((folder / "modern-20600000-20601024.json").read_bytes())["signature"]
    if (
        validate_sources(args.checkout, "mine")
        != {k: v for k, v in sig.items() if k not in ("binary", "preset")}
        or digest(exe) != sig["binary"]
    ):
        raise ValueError("reuse the verified original driver and binary")
    for mode in PROTOCOLS:
        start = FIRST[mode]
        for i in range(0, 32768, 1024):
            seeds = range(start + i, start + i + 1024)
            advance(folder / f"{mode}-{seeds.start}-{seeds.stop}", mode, seeds, sig, exe, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--retry", action="store_true")
    run(p.parse_args())
