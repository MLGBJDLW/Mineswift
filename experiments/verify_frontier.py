"""Verify the published match ledger and replay a deterministic sample in the application."""

import gzip
import json
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np

from ms.frontier import SHAPE_WEIGHTS, WEIGHTS, native_ready
from ms.play_web import DEFAULT_STRATEGY, load_policy

from .arena.boards import deal
from .arena.compare import PLAYERS, adjust_holm, paired
from .arena.confirmation import DEEP_REPLICATION
from .arena.final_report import (
    COLUMNS,
    SKIP,
    UNKNOWN,
    analyze,
    comparison,
    guess_table,
    peer_range,
    summary,
)
from .arena.protocol import HOLDOUT, test_range
from .arena.public_peers import PROJECTS


def verify_file(folder, path, checksum):
    full = folder / path
    if (
        full.resolve().parent != folder.resolve()
        or sha256(full.read_bytes()).hexdigest() != checksum
    ):
        raise ValueError(f"ledger digest mismatch: {path}")
    return full


def check_values(name, values, extra):
    start = HOLDOUT[name][0]
    total = 1_000_000
    for key, b in values.items():
        if key in ("hill", "candidate", "champion"):
            active = range(start, start + total)
        elif key == "large":
            active = range(start, start + 100_000)
        elif key in ("extra_depth", "deep_replication"):
            active = DEEP_REPLICATION[name]
            if key == "extra_depth":
                active = active[:extra]
        elif key == "pseq_retry":
            active = test_range(name, "pseq")
        elif key in PROJECTS:
            active = peer_range(name)
        else:
            active = test_range(name, key)
        i = active.start - start
        j = active.stop - start
        if not ((b[:i] == SKIP).all() and (b[j:] == SKIP).all()):
            raise ValueError(f"unexpected {key} result on {name}")
        ok = (b[i:j] == 0) | (b[i:j] == 1)
        if key in ("pseq", "pseq_retry"):
            ok |= b[i:j] == UNKNOWN
        if not ok.all():
            raise ValueError(f"missing or invalid {key} result on {name}")
    original = values["pseq"]
    done = original != UNKNOWN
    if not np.array_equal(original[done], values["pseq_retry"][done]):
        raise ValueError("retry changed a previously finished game")


def read_ledger(path, extra):
    data = {}
    guesses = {}
    with gzip.open(path, "rt", encoding="ascii") as stream:
        if stream.readline().strip().split(",") != ["protocol", "seed", *COLUMNS, "guesses"]:
            raise ValueError("unexpected ledger columns")
        for name, (start, _) in HOLDOUT.items():
            a = np.empty((1_000_000, len(COLUMNS)), np.int8)
            guesses[name] = np.empty(1_000_000, np.int16)
            for i in range(0, len(a), 10000):
                lines = list(islice(stream, 10000))
                if len(lines) != 10000 or any(
                    not row.startswith(name + ",") or row.count(",") != len(COLUMNS) + 2
                    for row in lines
                ):
                    raise ValueError("wrong protocol or truncated ledger")
                block = np.loadtxt(
                    [row[len(name) + 1 :] for row in lines], delimiter=",", dtype=np.int64
                )
                if not np.array_equal(block[:, 0], np.arange(start + i, start + i + 10000)):
                    raise ValueError("missing or repeated seed")
                if np.any((block[:, 1:-1] < SKIP) | (block[:, 1:-1] > 1)) or np.any(
                    (block[:, -1] < 0) | (block[:, -1] > 480)
                ):
                    raise ValueError("illegal status or click count")
                a[i : i + 10000] = block[:, 1:-1]
                guesses[name][i : i + 10000] = block[:, -1]
            data[name] = dict(zip(COLUMNS, a.T, strict=True))
            check_values(name, data[name], extra)
        if stream.read(1):
            raise ValueError("unregistered rows")
    return data, guesses


def compare_result(stored, recomputed):
    if isinstance(recomputed, dict):
        for k, v in recomputed.items():
            compare_result(stored[k], v)
    elif isinstance(recomputed, (float, list)):
        if not np.allclose(stored, recomputed, rtol=1.0e-10, atol=1.0e-12):
            raise ValueError("statistical result mismatch")
    elif stored != recomputed:
        raise ValueError("inconsistent outcome counts or decision")


def check_registered(folder, report, data):
    """Compare every original seed, including unused fields, to the final archive."""
    description = verify_file(folder, report["registered"], report["registered_sha256"])
    first = json.loads(description.read_bytes())
    if first["manifest"]["freeze"]["weights"] != report["freeze"]["control"]:
        raise ValueError("wrong registered control checkpoint")
    ledger = verify_file(folder, first["trace"], first["trace_sha256"])
    rows = []
    with gzip.open(ledger, "rt", encoding="ascii") as stream:
        if stream.readline().strip().split(",") != ["protocol", "seed", *PLAYERS, "guesses"]:
            raise ValueError("unexpected original comparison columns")
        for name, (start, n) in HOLDOUT.items():
            group = data[name]
            counts = {k: len(test_range(name, k)) for k in PLAYERS}
            for i in range(0, n, 10000):
                block = list(islice(stream, min(10000, n - i)))
                if len(block) != min(10000, n - i):
                    raise ValueError("incomplete original comparison")
                values = [group[k][i : i + len(block)].tolist() for k in PLAYERS]
                for j, row in enumerate(block):
                    fields = row.rstrip("\n").split(",")
                    if (
                        len(fields) != len(PLAYERS) + 3
                        or fields[0] != name
                        or int(fields[1]) != start + i + j
                        or not 0 <= int(fields[-1]) <= 480
                    ):
                        raise ValueError("original seed or guess count mismatch")
                    for idx, k in enumerate(PLAYERS):
                        v = fields[idx + 2]
                        if (i + j < counts[k] and (not v or int(v) != values[idx][j])) or (
                            i + j >= counts[k] and v
                        ):
                            raise ValueError(
                                f"original outcome differs for {k} {name} {start + i + j}"
                            )
            for key, n_cases in counts.items():
                other = group[key][:n_cases]
                compare_result(first["groups"][name]["players"][key], summary(other))
                if key != "candidate":
                    q = comparison(group["candidate"][:n_cases], other)
                    if "observed_only" in q:
                        q["completed_only"] = q.pop("observed_only")
                    rows.append((first["groups"][name]["paired"][key], q))
        if stream.read(1):
            raise ValueError("unexpected extra rows in registered comparison")
    adjust_holm([q for _, q in rows])
    for uploaded, q in rows:
        compare_result(uploaded, q)


def check_profiles(folder, shapes):
    """Recreate paired differences, including all nonstandard board sizes."""
    special = []
    extra = json.loads((folder / "extra-sizes.json").read_bytes())
    for description, profiles, large in (
        (shapes, shapes["boards"], False),
        (extra, extra["profiles"], True),
    ):
        path = verify_file(folder, description["trace"], description["trace_sha256"])
        with gzip.open(path, "rt", encoding="ascii") as raw:
            header = (
                "profile,seed,final,previous,limit,replayed,fallbacks"
                if large
                else "profile,seed,model,previous,limit,audited,fallbacks"
            )
            if raw.readline().strip() != header:
                raise ValueError("wrong shape ledger")
            for key, info in profiles.items():
                values = []
                for seed in range(info["first"], info["last"] + 1):
                    label, index, *row = raw.readline().strip().split(",")
                    if (
                        label != key
                        or int(index) != seed
                        or len(row) != 5
                        or any(x not in ("0", "1") for x in row[:4])
                    ):
                        raise ValueError("invalid shape ledger")
                    values.append([int(v) for v in row])
                arr = np.array(values)
                compare_result(
                    info["comparison" if large else "paired"], paired(arr[:, 0], arr[:, 1])
                )
                for idx, column in enumerate(
                    ("limits", "replays" if large else "audited", "fallbacks"), 2
                ):
                    if int(arr[:, idx].sum()) != info[column]:
                        raise ValueError("shape audit count mismatch")
                if large:
                    single = np.arange(info["first"], info["last"] + 1) % 4 == 0
                    for label, mask in (("single", single), ("zero", ~single)):
                        compare_result(info[label], paired(arr[mask, 0], arr[mask, 1]))
                elif info["model"] == "final_shapes":
                    special.append(arr)
            if raw.read(1):
                raise ValueError("extra shape records")
    all_shapes = np.concatenate(special)
    compare_result(shapes["specialist"], paired(all_shapes[:, 0], all_shapes[:, 1]))


def application(seed, mode, *, include_guesses=False):
    field, _ = deal(seed, mode)
    agent = load_policy(seed)
    if agent.name != "frontier_search":
        raise AssertionError("application did not load the evaluated policy")
    guesses = []
    while not (field.won or field.exploded):
        board = field.board()
        move = agent.act(board)
        if not move.cells or move.kind not in ("guess", "open", "flag"):
            raise AssertionError("stalled replay")
        for r, c in move.cells:
            index = r * 30 + c
            if move.kind == "guess":
                guesses.append(index)
                if field.click(index) == "noop":
                    raise AssertionError("invalid model click")
            elif move.kind == "flag":
                if not field.mines[index]:
                    raise AssertionError("incorrect mine proof")
                field.flag(index)
            elif field.click(index) == "boom":
                raise AssertionError("incorrect safety proof")
    return int(field.won), guesses if include_guesses else len(guesses)


def run(args):
    report = json.loads((args.folder / "final.json").read_bytes())
    if not native_ready() or DEFAULT_STRATEGY != "frontier":
        raise ValueError("the corresponding native engine and application default are required")
    if sha256(WEIGHTS.read_bytes()).hexdigest() != report["freeze"]["weights"]:
        raise ValueError("wrong expert checkpoint")
    shapes = json.loads((args.folder / "shapes.json").read_bytes())
    if sha256(SHAPE_WEIGHTS.read_bytes()).hexdigest() not in {
        s["weights"] for s in shapes["engines"].values()
    }:
        raise ValueError("wrong specialist checkpoint")
    check_profiles(args.folder, shapes)
    ledger = verify_file(args.folder, report["trace"], report["trace_sha256"])
    extra = report["details"]["modern"].get("extra_depth", {}).get("n", 0)
    data, guesses = read_ledger(ledger, extra)
    compare_result(report, analyze(data))
    check_registered(args.folder, report, data)
    checks = Counter()
    for name, (start, _) in HOLDOUT.items():
        counts = guesses[name]
        if np.any((counts == 0) & (data[name]["champion"] != 1)):
            raise ValueError("a logical game was lost")
        detail = report["details"][name]["champion"]
        compare_result(detail["guess_table"], guess_table(data[name]["champion"], counts))
        if detail["won_without_guess"] != int(np.sum(counts == 0)) or detail["guesses"] != int(
            counts.sum()
        ):
            raise ValueError("wrong guess totals")
        rng = np.random.default_rng([871995, start])
        for offset in sorted(rng.choice(1_000_000, size=args.per_rule, replace=False)):
            seed = start + int(offset)
            if application(seed, name) != (data[name]["champion"][offset], guesses[name][offset]):
                raise AssertionError(f"replay mismatch at {name} seed {seed}")
            checks[name] += 1
    print(
        f"verified {report['combined']['n']} board outcomes, all paired tables and {sum(checks.values())} independent replays"
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--folder", type=Path, default=Path(__file__).resolve().parents[1] / "reports" / "v05"
    )
    p.add_argument("--per-rule", type=int, default=16)
    run(p.parse_args())
