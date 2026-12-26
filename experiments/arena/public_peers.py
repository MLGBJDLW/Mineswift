"""Additional head-to-head comparisons, with an isolated visible-only protocol.

Do not give the external child process a deal, first-click seed or layout.
It receives 480 characters per observation. The TypeScript solver also
gets an independent tie-break stream, reset on the first observation.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .boards import PROTOCOLS, deal, verify

PROJECTS = {
    "mine": ("ztxz16/Mine", "ae11d8f29c32c967e321f5585bd9923450dc8f99", "numeric_mine.cpp"),
    "websweeper": (
        "mrybok/SlopSweeper",
        "0bb1536ec23844621b268d4e513bce7e9d02615831a5dfb5a1e8a6c267a72ac0",
        "public_trade.mjs",
    ),
}
FIRST = dict(modern=20_600_000, classic=21_600_000, random=22_600_000)
ALPHABET = bytes([*range(48, 57)] + [255] * 246 + [57])
ORDER = np.arange(480).reshape(16, 30)
ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_sources(checkout, name):
    # Only solver sources are needed. The project may contain unrelated
    # binaries and game graphics, which are never loaded by this comparison.
    repo, revision, adapter = PROJECTS[name]

    def git(*args):
        return subprocess.check_output(["git", "-C", checkout, *args], text=True).strip()

    if git("rev-parse", "HEAD") != revision:
        raise ValueError("different upstream revision")
    fmt = git("rev-parse", "--show-object-format")
    selected = {}
    for entry in git("ls-tree", "-r", revision).splitlines():
        props, key = entry.split("\t", 1)
        used = (
            key == "MineSolver.h"
            if name == "mine"
            else bool(
                re.fullmatch(r"src/core/(?:(?:solver|policy)/)?[a-zA-Z]+\.ts|package\.json", key)
            )
        )
        if not used:
            continue
        blob = (checkout / key).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.new(fmt, b"blob %d\0" % len(blob) + blob).hexdigest() != props.split()[-1]:
            raise ValueError(f"modified upstream source {key}")
        selected[key] = hashlib.sha256(blob).hexdigest()
    if len(selected) != (1 if name == "mine" else 21):
        raise ValueError("incomplete public solver source")
    return dict(
        repo=repo,
        commit=revision,
        sources=selected,
        adapter=digest(ROOT / adapter),
        runner=digest(Path(__file__)),
        boards=digest(ROOT / "boards.py"),
    )


def compile_player(name, checkout, folder):
    metadata = validate_sources(checkout, name)
    src = ROOT / PROJECTS[name][2]
    if name == "mine":
        exe = folder / "external-numeric.exe"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-I",
                checkout,
                src,
                "-Wl,--no-insert-timestamp",
                "-Wl,--stack,33554432",
                "-o",
                exe,
            ],
            check=True,
        )
        metadata.update(
            binary=digest(exe),
            preset="GetCLKPoints defaults, opening quadrant mirrored to upper left",
        )
        return [exe], metadata
    metadata.update(
        preset="trade-corner after prescribed opening, default node budget",
        version=subprocess.check_output(["node", "--version"], text=True).strip(),
    )
    return ["node", src, checkout / "src/core"], metadata


@contextmanager
def persistent_process(command):
    # One solver instance per trial set. A 2 minute stall is an error and
    # the incomplete shard must be rerun, never dropped from the analysis.
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=flags
    ) as p:
        stop = threading.Event()
        deadline = time.monotonic() + 120

        def watch():
            while not stop.wait(1):
                if time.monotonic() > deadline:
                    p.kill()
                    return

        monitor = threading.Thread(target=watch, daemon=True)
        monitor.start()

        def select(data):
            nonlocal deadline
            deadline = time.monotonic() + 120
            p.stdin.write(data + b"\n")
            p.stdin.flush()
            line = p.stdout.readline(8192)
            if not line or not line.endswith(b"\n"):
                raise RuntimeError("incomplete external response")
            flags, *moves = map(int, line.split())
            if flags not in range(4) or not moves or not all(0 <= i < 480 for i in moves):
                raise ValueError("invalid public move")
            return flags, moves

        try:
            yield select
            p.stdin.close()
            if p.wait(timeout=8):
                raise RuntimeError("external solver terminated abnormally")
        finally:
            stop.set()
            monitor.join()
            if p.poll() is None:
                p.kill()


def mirror(first):
    # The C++ solver assumes the chosen corner has index 0. Reflection is
    # determined by the opening alone, and inverted for every recorded click.
    r, c = divmod(first, 30)
    return ORDER[:: (-1 if r >= 8 else 1), :: (-1 if c >= 15 else 1)].reshape(-1)


def game(player, seed, mode, select):
    field, first = deal(seed, mode)
    order = mirror(first) if player == "mine" else ORDER.reshape(-1)
    trace = [first]
    guesses = partial = 0
    salt = b""
    if player == "websweeper":
        mix = np.random.SeedSequence([seed, 0x736C6F70]).generate_state(1)[0]
        salt = b" " + str(int(mix)).encode("ascii")
    while not (field.won or field.exploded):
        encoded = field.visible[order].tobytes().translate(ALPHABET)
        if b"\xff" in encoded:
            raise AssertionError("invalid public observation")
        flags, moves = select(encoded + salt)
        salt = b""
        guesses += flags & 1
        partial += flags >> 1
        n = len(trace)
        for selected in moves:
            i = int(order[selected])
            if field.visible[i] >= 0:
                continue  # duplicate or auto-expanded in this batch
            trace.append(i)
            if field.click(i) in ("win", "boom"):
                break
        if n == len(trace):
            raise ValueError("no progress")
    # The C++ return flag indicates internal confidence and treats a
    # corner shortcut as certain. It is not comparable to a guess count.
    status = (
        "win" if field.won else ("logic" if not flags & 1 and player == "websweeper" else "guess")
    )
    return f"{seed},{status},{guesses},{' '.join(map(str, trace))}\n", partial


def trial(args):
    folder = (args.out / args.name).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    cmd, sig = compile_player(args.name, args.checkout.resolve(), folder)
    if args.build_only:
        print(sig, flush=True)
        return
    n = args.pilot or args.games
    if not 1 <= n <= 100000 or args.pilot > 10000 or not 1 <= args.batch <= 10000:
        raise ValueError("invalid trial length")
    with persistent_process(cmd) as select:
        for slot, mode in enumerate(PROTOCOLS):
            start = 17_800_000 + 10000 * slot if args.pilot else FIRST[mode]
            seeds = range(start, start + n)
            for offset in range(0, n, args.batch):
                block = seeds[offset : offset + args.batch]
                prefix = folder / f"{mode}-{block.start}-{block.stop}"
                meta = prefix.with_suffix(".json")
                trace = prefix.with_suffix(".trace")
                scores = prefix.with_suffix(".csv")
                if meta.exists():
                    data = json.loads(meta.read_bytes())
                    if (
                        data["signature"] != sig
                        or data["trace"] != digest(trace)
                        or data["results"] != digest(scores)
                        or data["verified"] != len(block)
                    ):
                        raise ValueError(f"changed inputs at {prefix}")
                    continue
                begin = time.perf_counter()
                incomplete = 0
                with trace.open("w", encoding="ascii") as out:
                    for seed in block:
                        try:
                            line, count = game(args.name, seed, mode, select)
                        except Exception as exc:
                            raise RuntimeError(f"{args.name} {mode} seed {seed}") from exc
                        out.write(line)
                        incomplete += count
                with (
                    trace.open(encoding="ascii") as feed,
                    scores.open("w", encoding="ascii") as out,
                ):
                    verified = verify(block, mode, feed, out)
                elapsed = time.perf_counter() - begin
                report = dict(
                    signature=sig,
                    trace=digest(trace),
                    results=digest(scores),
                    verified=verified,
                    seconds=elapsed,
                    partial=incomplete,
                )
                meta.write_text(json.dumps(report, indent=2), encoding="utf8")
                print(
                    args.name,
                    mode,
                    block.stop,
                    verified,
                    round(elapsed, 1),
                    "seconds",
                    incomplete,
                    "partial",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=PROJECTS)
    p.add_argument("checkout", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--games", type=int, default=32768)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--build-only", action="store_true")
    trial(p.parse_args())
