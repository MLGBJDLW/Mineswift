"""Frozen candidate, paired deals, independent Python trace checks, resumable shards."""

import argparse
import hashlib
import inspect
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ms.frontier import WEIGHTS, FrontierPolicy, native_player
from ms.native import core
from ms.play_web import load_policy

from .boards import PROTOCOLS, deal
from .protocol import extension_range, test_range

ROOT = Path(__file__).resolve().parents[2]
DEV = {
    "modern": range(7_600_000, 7_602_048),
    "classic": range(7_610_000, 7_612_048),
    "random": range(7_620_000, 7_622_048),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(folder, args):
    files = [
        *[
            ROOT / "ms" / f"{m}.py"
            for m in (
                "frontier",
                "engine",
                "opening",
                "native",
                "board",
                "solver",
                "topology",
                "decomposition",
                "belief_rl",
                "belief_search",
                "counterfactual",
                "verified_search",
                "endgame",
                "world_partitions",
                "partition_policy",
                "coupled_search",
                "posterior",
                "rollout",
            )
        ],
        *[ROOT / "models" / f"{m}.pt" for m in ("belief_rl", "belief_counterfactual")],
        *[ROOT / "experiments/arena" / f"{m}.py" for m in ("boards", "protocol", "candidate")],
        *sorted((ROOT / "native/src").rglob("*.rs")),
        ROOT / "native/Cargo.toml",
        ROOT / "native/Cargo.lock",
    ]
    version = dict(
        weights=digest(args.weights),
        numpy=np.__version__,
        fallback_loader=hashlib.sha256(inspect.getsource(load_policy).encode("utf8")).hexdigest(),
        binary=digest(Path(getattr(core, "_mineswift_core", core).__file__)),
        sources={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
        deep=not args.fast,
        audit_every=args.audit_every,
        batch=args.batch,
    )
    path = folder / "freeze.json"
    if not path.exists():
        if args.phase != "dev":
            raise ValueError("freeze this candidate on the pilot set first")
        with path.open("x", encoding="utf8") as out:
            json.dump(version, out, indent=2)
    elif json.loads(path.read_bytes()) != version:
        raise ValueError("frozen candidate or protocol changed")
    return version


def replay(seed, mode, deep, weights, *, expected=None):
    field, _ = deal(seed, mode)
    policy = FrontierPolicy(seed, deep=deep, weights=weights)
    guessed = []
    while not (field.won or field.exploded):
        action = policy.act(field.board())
        if not action.cells or action.kind not in ("flag", "guess", "open"):
            raise AssertionError(f"stopped on {mode} {seed}")
        for r, c in action.cells:
            index = r * field.cfg.cols + c
            if action.kind == "guess":
                guessed.append(index)
                if field.click(index) == "noop":
                    raise AssertionError(f"no-op guess {seed}")
            elif action.kind == "open":
                if field.click(index) == "boom":
                    raise AssertionError(f"false proof {seed}")
            else:
                if not field.mines[index]:
                    raise AssertionError(f"false flag {seed}")
                field.flag(index)
    result = (int(field.won), guessed, policy.proved)
    if expected is not None and (result != expected or policy.fallbacks):
        raise AssertionError(f"native/Python disagreement {mode} {seed}: {result} vs {expected}")
    return result, policy.fallbacks


def simulate(player, seeds, mode):
    items = []
    for seed in seeds:
        field, first = deal(seed, mode)
        items.append((first, np.flatnonzero(field.mines).tolist()))
    try:
        return player.play(items)
    except ValueError:
        for seed, item in zip(seeds, items, strict=True):
            try:
                player.play([item])
            except ValueError as exc:
                raise AssertionError(f"native proof error at {mode} {seed}") from exc
        raise


def checked_batch(player, seeds, first, mode, args):
    rows = []
    for seed, expected in zip(seeds, simulate(player, seeds, mode), strict=True):
        (won, choices, proved), backups = expected, 0
        limited = won == -1
        audit = not limited and (seed - first) % args.audit_every == 0
        if limited:
            # A budget stop is not an excluded board. Replay from the same
            # initial deal using the application policy including its fallback.
            (won, choices, proved), backups = replay(seed, mode, not args.fast, args.weights)
        elif audit:
            replay(seed, mode, not args.fast, args.weights, expected=expected)
        if won not in (0, 1):
            raise AssertionError(f"unresolved outcome on {seed}")
        rows.append((seed, won, choices, proved, limited, backups, audit))
    return rows


def write_chunk(workers, player, block, path, mode, args):
    sub = [block[i : i + 8] for i in range(0, len(block), 8)]
    audited = limits = fallback = 0
    # Run independent replays alongside simulations, emitting in seed order.
    results = workers.map(lambda seeds: checked_batch(player, seeds, block.start, mode, args), sub)
    with path.with_suffix(".tmp").open("w", encoding="ascii") as f:
        for rows in results:
            for seed, won, choices, proved, limited, backups, audit in rows:
                audited += int(audit)
                limits += int(limited)
                fallback += backups
                print(
                    seed,
                    "win" if won else "guess",
                    len(choices),
                    proved,
                    int(limited),
                    backups,
                    " ".join(map(str, choices)),
                    sep=",",
                    file=f,
                )
    path.with_suffix(".tmp").replace(path)
    return dict(audited=audited, native_limits=limits, policy_fallbacks=fallback)


def verify_chunk(path, block):
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if meta["sha256"] != digest(path):
        raise ValueError(f"changed results {path}")
    rows = path.read_text(encoding="ascii").splitlines()
    if meta["games"] != len(block):
        raise ValueError("invalid chunk length")
    limits = fallbacks = 0
    for seed, line in zip(block, rows, strict=True):
        sid, label, count, proved, limited, backups, choices = line.split(",")
        cells = list(map(int, choices.split()))
        if (
            int(sid) != seed
            or label not in ("win", "guess")
            or int(count) != len(cells)
            or len(set(cells)) != len(cells)
            or any(not 0 <= cell < 480 for cell in cells)
            or not 0 <= int(proved) <= int(count)
            or int(limited) not in (0, 1)
            or not 0 <= int(backups) <= int(count)
            or int(backups)
            and not int(limited)
        ):
            raise ValueError(f"invalid result {line}")
        limits += int(limited)
        fallbacks += int(backups)
    if limits != meta["native_limits"] or fallbacks != meta["policy_fallbacks"]:
        raise ValueError("inconsistent fallback records")
    return meta


def chunks(seeds, step):
    for i in range(0, len(seeds), step):
        yield seeds[i : i + step]


def run(args):
    if not hasattr(core, "Frontier"):
        raise ValueError("build the matching native library")
    folder = args.out / "candidate"
    folder.mkdir(parents=True, exist_ok=True)
    signature = freeze(folder, args)
    if args.phase != "dev":
        for mode, seeds in DEV.items():
            for block in chunks(seeds, args.batch):
                verify_chunk(folder / f"{mode}-{block.start}-{block.stop}.csv", block)
    player = native_player(16, 30, deep=not args.fast, weights=args.weights)
    with ThreadPoolExecutor(args.jobs) as pool:
        for mode in args.protocols:
            seeds = (
                DEV[mode]
                if args.phase == "dev"
                else (extension_range if args.phase == "extension" else test_range)(
                    mode, "candidate"
                )
            )
            for block in chunks(seeds, args.batch):
                path = folder / f"{mode}-{block.start}-{block.stop}.csv"
                report = path.with_suffix(".json")
                if report.exists():
                    verify_chunk(path, block)
                    continue
                start = time.perf_counter()
                meta = write_chunk(pool, player, block, path, mode, args)
                meta.update(
                    sha256=digest(path), seconds=time.perf_counter() - start, games=len(block)
                )
                if signature["weights"] != digest(args.weights):
                    raise ValueError("model changed while running")
                report.write_text(json.dumps(meta, indent=2), encoding="utf8")
                verify_chunk(path, block)
                print(
                    mode,
                    block.stop,
                    round(meta["seconds"], 2),
                    "s",
                    meta["native_limits"],
                    "replays",
                    flush=True,
                )
    freeze(folder, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("dev", "test", "extension"))
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--audit-every", type=int, default=256)
    p.add_argument("--fast", action="store_true")
    run(p.parse_args())
