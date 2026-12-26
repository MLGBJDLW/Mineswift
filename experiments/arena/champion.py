"""Frozen second-stage evaluation on the same deals as the earlier paired run.

Only an identical prefix may reuse a verified earlier prediction. Run every
changed trajectory again with the full policy from the first click. Check one
whole game in 256 against the independent Python simulator and run every native
budget exception through the actual application, without removing any seed.
"""

import hashlib
import inspect
import json
import time
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ms.frontier import WEIGHTS, native_player
from ms.native import core
from ms.play_web import load_policy

from .boards import PROTOCOLS, deal
from .candidate import DEV, chunks, digest, replay, verify_chunk
from .protocol import extension_range, test_range

ROOT = WEIGHTS.parents[1]
AUDIT = 256
STEP = 2048


def signature(folder):
    base = json.loads((folder / "candidate/freeze.json").read_bytes())
    if not base["deep"] or base["audit_every"] != AUDIT or base["batch"] != STEP:
        raise ValueError("different first-stage protocol")
    # Check the complete pretrained model, without the additional review
    # settings. JSON spacing & the terminal line ending stay reproducible.
    loaded = json.loads(WEIGHTS.read_bytes())
    settings = loaded["settings"].pop("refinement")
    encoded = json.dumps(loaded, separators=(",", ":"), allow_nan=False).encode("utf8")
    if not any(
        hashlib.sha256(encoded + ending).hexdigest() == base["weights"]
        for ending in (b"", b"\n", b"\r\n")
    ):
        raise ValueError("the baseline checksum does not describe this neural model")
    source = {}
    for key, stamp in base["sources"].items():
        path = (
            Path(__file__).resolve().parents[2] if key.startswith("experiments/") else ROOT
        ) / key
        actual = digest(path)
        if key != "ms/frontier.py" and not key.startswith("native/") and actual != stamp:
            raise ValueError("other policy input changed: " + key)
        source[key] = actual
    for path in (ROOT / "native/src").rglob("*.rs"):
        source[path.relative_to(ROOT).as_posix()] = digest(path)
    source["experiments/arena/champion.py"] = digest(Path(__file__))
    source["experiments/arena/confirmation.py"] = digest(Path(__file__).with_name("confirmation.py"))
    loader = hashlib.sha256(inspect.getsource(load_policy).encode("utf8")).hexdigest()
    if loader != base["fallback_loader"] or np.__version__ != base["numpy"]:
        raise ValueError("different fallback or numerical dependencies")
    return dict(
        weights=digest(WEIGHTS),
        sources=source,
        numpy=np.__version__,
        fallback_loader=loader,
        settings=settings,
        batch=STEP,
        audit_every=AUDIT,
        deep=True,
        control=base["weights"],
        control_freeze=digest(folder / "candidate/freeze.json"),
        binary=digest(Path(getattr(core, "_mineswift_core", core).__file__)),
    )


def register(folder, phase):
    current = signature(folder)
    path = folder / "champion/freeze.json"
    if not path.exists():
        if phase != "dev":
            raise ValueError("freeze the successor on the development sample first")
        with path.open("x", encoding="utf8") as stream:
            json.dump(current, stream, indent=2)
    if json.loads(path.read_bytes()) != current:
        raise ValueError("frozen successor changed")
    return current


def records(player, lines, mode, start):
    batch = []
    old = []
    for line in lines:
        code, verdict, count, proved, limited, backups, acts = line.split(",")
        seed = int(code)
        choices = list(map(int, acts.split()))
        if verdict not in ("win", "guess") or int(count) != len(choices):
            raise ValueError("malformed old choice list")
        field, first = deal(seed, mode)
        item = (first, np.flatnonzero(field.mines).tolist())
        info = (seed, int(verdict == "win"), choices, int(proved), bool(int(limited)), int(backups))
        old.append(info)
        if not info[4]:
            batch.append((*item, choices, info[1]))
    fast = iter(player.replay_changes(batch, False))
    replay_inputs = iter(batch)
    outputs = []
    recount = []
    for seed, prior, choices, proved, limited, _ in old:
        audit = (seed - start) % AUDIT == 0
        if limited:
            # A prefix computed by the fallback is outside the native
            # identity argument, so no cached choices are used.
            (won, guesses, optimal), backups = replay(seed, mode, True, WEIGHTS)
            outputs.append(
                [seed, won, guesses, optimal, True, backups, False, [], guesses != choices]
            )
            continue
        won, new, changes = next(fast)
        item = next(replay_inputs)
        if won < 0:
            (won, guesses, optimal), backups = replay(seed, mode, True, WEIGHTS)
            outputs.append(
                [seed, won, guesses, optimal, True, backups, False, [], guesses != choices]
            )
            continue
        if not changes and (prior != won or choices != new):
            raise AssertionError(f"unexplained difference on {seed}")
        if changes and choices == new:
            raise AssertionError(f"recorded intervention has no effect on {seed}")
        if changes:
            # Independent of correctness of the supplied old trace, a new
            # action must reproduce the full sequence and outcome in play().
            recount.append((len(outputs), item[:2]))
        outputs.append([seed, won, new, proved, False, 0, audit, changes, bool(changes)])
    if recount:
        check = player.play([entry for _, entry in recount])
        for (j, _), (won, choices, optimal) in zip(recount, check, strict=True):
            row = outputs[j]
            if row[1] != won or row[2] != choices:
                raise AssertionError(f"full policy differs from corrected sequence on {row[0]}")
            row[3] = optimal
    for row in outputs:
        if row[6]:
            replay(row[0], mode, True, WEIGHTS, expected=(row[1], row[2], row[3]))
    return outputs


def write(workers, player, block, src, dest, mode):
    start = time.perf_counter()
    base = verify_chunk(src, block)
    text = src.read_text(encoding="ascii").splitlines()
    tasks = [text[i : i + 8] for i in range(0, len(text), 8)]
    changed = audited = limited = fallbacks = recomputed = 0
    decisions = Counter()
    first = Counter()
    times = Counter()
    with dest.with_suffix(".tmp").open("w", encoding="ascii") as stream:
        iterator = workers.map(lambda q: records(player, q, mode, block.start), tasks)
        rows = (row for group in iterator for row in group)
        for seed, record in zip(block, rows, strict=True):
            s, won, guesses, optimal, cap, backups, audit, changes, different = record
            if s != seed or won not in (0, 1):
                raise ValueError("invalid outcome")
            audited += int(audit)
            changed += int(different)
            limited += int(cap)
            fallbacks += backups
            if changes:
                recomputed += 1
                first[changes[0][1]] += 1
                decisions.update(c[1] for c in changes)
                times[str(len(changes))] += 1
            print(
                seed,
                "win" if won else "guess",
                len(guesses),
                optimal,
                int(cap),
                backups,
                " ".join(map(str, guesses)),
                sep=",",
                file=stream,
            )
    dest.with_suffix(".tmp").replace(dest)
    meta = dict(
        audited=audited,
        native_limits=limited,
        policy_fallbacks=fallbacks,
        control=base["sha256"],
        seconds=time.perf_counter() - start,
        changed=changed,
        full_recalculations=recomputed,
        decisions=decisions,
        first=first,
        interventions_per_game=times,
        games=len(block),
        sha256=digest(dest),
    )
    report = dest.with_suffix(".json")
    report.with_suffix(".part").write_text(json.dumps(meta, indent=2), encoding="utf8")
    report.with_suffix(".part").replace(report)
    verify_chunk(dest, block)
    return meta


def run(args):
    output = args.folder / "champion"
    output.mkdir(exist_ok=True)
    locked = register(args.folder, args.phase)
    player = native_player(16, 30, weights=WEIGHTS)
    if args.phase != "dev":
        for mode, pilot in DEV.items():
            verify_chunk(output / f"{mode}-{pilot.start}-{pilot.stop}.csv", pilot)
    with ThreadPoolExecutor(args.jobs) as pool:
        for mode in args.protocols:
            if args.phase == "dev":
                seeds = DEV[mode]
            elif args.phase == "test":
                seeds = test_range(mode, "candidate")
            else:
                seeds = extension_range(mode, "candidate")
            for block in chunks(seeds, STEP):
                name = f"{mode}-{block.start}-{block.stop}.csv"
                src = args.folder / "candidate" / name
                dest = output / name
                if not src.with_suffix(".json").exists():
                    if args.ready_only:
                        break
                    raise ValueError("first-stage shard not ready: " + name)
                if dest.with_suffix(".json").exists():
                    if verify_chunk(dest, block)["control"] != digest(src):
                        raise ValueError("earlier trace changed: " + name)
                    continue
                meta = write(pool, player, block, src, dest, mode)
                print(
                    mode,
                    block.stop,
                    round(meta["seconds"], 2),
                    "seconds",
                    meta["changed"],
                    "changed",
                    meta["audited"],
                    "replays",
                    meta["native_limits"],
                    "limits",
                    flush=True,
                )
    if locked != register(args.folder, args.phase):
        raise ValueError("unregistered change during match")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["dev", "test", "extension"])
    p.add_argument("folder", type=Path)
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--ready-only", action="store_true")
    run(p.parse_args())
