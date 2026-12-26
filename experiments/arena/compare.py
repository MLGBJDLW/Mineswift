"""Paired public comparisons. Every registered seed must be present, in order."""

import argparse
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .protocol import HOLDOUT, deep_reference_range, extension_range, test_range

PLAYERS = ("candidate", "distilled", "hill", "large", "pseq", "logg", "groups", "cnn", "ddqn")


def exact_p(a, b):
    """Two-sided exact McNemar test. Sum the smaller tail by a PMF recurrence."""
    n, k = a + b, min(a, b)
    if n == 0 or 2 * k >= n - 1:
        return 1.0, 0.0
    log_peak = math.lgamma(n + 1) - math.lgamma(n - k + 1) - math.lgamma(k + 1) - n * math.log(2.0)
    mass = value = 1.0
    while k:
        mass *= k / (n - k + 1)
        value += mass
        k -= 1
        if mass * (k + 1) < value * 1e-16:
            break
    log_p = min(0.0, log_peak + math.log(2 * value))
    return math.exp(log_p), log_p / math.log(10.0)


def wilson(wins, n):
    p = wins / n
    z = 1.95996398454
    div = 1 + z * z / n
    center = (p + z * z / (2 * n)) / div
    error = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / div
    return [max(0.0, center - error), min(1.0, center + error)]


def paired(candidate, opponent):
    a, b = np.asarray(candidate, dtype=bool), np.asarray(opponent, dtype=bool)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("unpaired arrays")
    n = len(a)
    only_a = int(np.count_nonzero(a & ~b))
    only_b = int(np.count_nonzero(b & ~a))
    p, log10 = exact_p(only_a, only_b)
    # Resampling the actual {-1,0,1} pairs only requires three cell counts.
    counts = np.random.default_rng(98173).multinomial(
        n, [only_a / n, only_b / n, 1.0 - (only_a + only_b) / n], size=50_000
    )
    ci = np.quantile((counts[:, 0] - counts[:, 1]) / n, [0.025, 0.975])
    return dict(
        pairs=n,
        candidate_wins=int(a.sum()),
        opponent_wins=int(b.sum()),
        candidate_only=only_a,
        opponent_only=only_b,
        delta=(only_a - only_b) / n,
        ci95_paired_bootstrap=ci.tolist(),
        p=p,
        log10_p=log10,
    )


def records(folder, mode, player, *, seeds=None):
    if seeds is None:
        seeds = test_range(mode, "candidate" if player == "champion" else player)
    local = player in ("candidate", "champion")
    results = np.empty(len(seeds), np.int8)
    guesses = np.empty(len(seeds), np.int32)
    extra = Counter()
    outcomes = Counter()
    next_seed = seeds.start
    pieces = []
    for path in (folder / player).glob(f"{mode}-*.csv"):
        m = re.fullmatch(rf"{mode}-(\d+)-(\d+)\.csv", path.name)
        if not m:
            continue
        start, end = map(int, m.groups())
        if end <= seeds.start or start >= seeds.stop:
            continue
        pieces.append((start, end, path))
    for start, end, path in sorted(pieces):
        if next_seed != start or end > seeds.stop or end <= start:
            raise ValueError(f"missing or overlapping shard at {path}")
        if local or player in ("hill", "large", "logg", "groups", "cnn", "ddqn"):
            metadata = json.loads(path.with_suffix(".json").read_bytes())
            required = "sha256" if local else "results"
            if metadata[required] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"shard digest mismatch at {path}")
            if local:
                extra.update(
                    {k: metadata[k] for k in ("audited", "native_limits", "policy_fallbacks")}
                )
                if player == "champion":
                    if (
                        metadata["control"]
                        != hashlib.sha256(
                            (folder / "candidate" / path.name).read_bytes()
                        ).hexdigest()
                    ):
                        raise ValueError("stale first-stage prediction trace")
                    if (
                        metadata["changed"]
                        > metadata["full_recalculations"] + metadata["native_limits"]
                    ):
                        raise ValueError("changed game not checked in full")
                    extra.update({k: metadata[k] for k in ("changed", "full_recalculations")})
            elif metadata["verified"] != end - start:
                raise ValueError("unverified external trace")
        with path.open(encoding="ascii") as f:
            for line in f:
                s, status, actions, *_ = line.strip().split(",")
                if int(s) != next_seed or next_seed >= end:
                    raise ValueError(f"invalid seed: {line}")
                if status not in ("win", "guess", "logic", "timeout", "memory", "stuck"):
                    raise ValueError(f"unknown status: {status}")
                if status not in ("win", "guess") and local:
                    raise ValueError("candidate failed a proof check")
                k = next_seed - seeds.start
                results[k] = (
                    -1 if status in {"timeout", "memory", "stuck"} else int(status == "win")
                )
                guesses[k] = int(actions)
                outcomes[status] += 1
                next_seed += 1
        if end != next_seed:
            raise ValueError(f"incomplete shard {path}")
    if next_seed != seeds.stop:
        raise ValueError(f"{player} on {mode} is incomplete, next seed {next_seed}")
    wins = outcomes["win"]
    unresolved = int(np.sum(results < 0))
    stats = dict(n=len(seeds), wins=wins, outcomes=outcomes, unresolved=unresolved, **extra)
    if not unresolved:
        stats.update(rate=wins / len(seeds), ci95=wilson(wins, len(seeds)))
    else:
        stats["rate_bounds"] = [wins / len(seeds), (wins + unresolved) / len(seeds)]
    return results, guesses, stats


def adjust_holm(comparisons):
    """Return the ordered, monotone Holm adjustments in the input records."""
    rows = sorted(comparisons, key=lambda r: r["p"])
    maximum = 0.0
    for j, row in enumerate(rows):
        maximum = min(1.0, max(maximum, row["p"] * (len(rows) - j)))
        row["holm_p"] = maximum
        row["positive_at_family_1pct"] = maximum <= 0.01 and row["delta"] > 0


def extension(folder, out, trace):
    """A separate balanced comparison. Keep every primary result intact."""
    groups = {}
    all_candidate = []
    all_reference = []
    with (
        trace.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as archive,
    ):
        archive.write(b"protocol,seed,candidate,hill,guesses\n")
        for name in HOLDOUT:
            initial = test_range(name, "candidate")
            extra = extension_range(name, "candidate")
            if initial.stop != extra.start or len(initial) + len(extra) != 1_000_000:
                raise ValueError("overlap or missing supplementary range")
            seeds = range(initial.start, extra.stop)
            a, n, stats = records(folder, name, "candidate", seeds=seeds)
            b, _, opponent = records(folder, name, "hill", seeds=seeds)
            if min(a.min(), b.min()) < 0:
                raise ValueError("unresolved outcome in balanced sample")
            row = dict(
                start=seeds.start,
                stop=seeds.stop,
                primary=len(initial),
                additional=len(extra),
                candidate=stats,
                hill=opponent,
                paired=paired(a == 1, b == 1),
            )
            if extra:
                size = len(initial)
                row["additional_only"] = paired(a[size:] == 1, b[size:] == 1)
                for i, seed in enumerate(extra, start=size):
                    archive.write(f"{name},{seed},{a[i]},{b[i]},{n[i]}\n".encode("ascii"))
            groups[name] = row
            all_candidate.append(a)
            all_reference.append(b)
    adjust_holm([group["paired"] for group in groups.values()])
    report = dict(
        groups=groups,
        combined=paired(np.concatenate(all_candidate) == 1, np.concatenate(all_reference) == 1),
        freeze=json.loads((folder / "candidate/freeze.json").read_bytes()),
        additional_trace=trace.name,
        sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
    )
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    for key, group in groups.items():
        print(key, group["paired"])
    print("balanced", report["combined"])


def supplemental(folder, out, trace):
    """Report the larger deep-preset sample and retried C++ games separately."""
    checked = folder / "recheck"
    retry = json.loads((checked / "config.json").read_bytes())
    if retry["source"] != json.loads((folder / "pseq" / "signature.json").read_bytes()):
        raise ValueError("different source on retried boards")
    deep = {}
    pseq = {}
    retries = 0
    candidates = []
    large = []
    with (
        trace.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as archive,
    ):
        archive.write(b"protocol,seed,candidate,hill_large,pseq,pseq_rechecked\n")
        for mode in HOLDOUT:
            first = test_range(mode, "large")
            rest = deep_reference_range(mode)
            if first.stop != rest.start or first.start != test_range(mode, "pseq").start:
                raise ValueError("inconsistent preset partitions")
            seeds = range(first.start, rest.stop)
            result = records(folder, mode, "candidate")[0][: len(seeds)] == 1
            other, _, stats = records(folder, mode, "large", seeds=seeds)
            if stats["unresolved"]:
                raise ValueError("unresolved large-preset board")
            candidates.append(result)
            large.append(other == 1)
            deep[mode] = dict(
                stats=stats,
                paired=paired(result, other == 1),
                new_only=paired(result[len(first) :], other[len(first) :] == 1),
            )
            original = records(folder, mode, "pseq")[0]
            retried = original.copy()
            for i in np.flatnonzero(original < 0):
                seed = first.start + int(i)
                record = json.loads((checked / f"{mode}-{seed}.json").read_bytes())["record"]
                if record[0] != seed:
                    raise ValueError("retry of the wrong board")
                if record[1] in ("win", "guess", "logic"):
                    retried[i] = int(record[1] == "win")
                elif record[1] not in ("timeout", "stuck", "memory"):
                    raise ValueError("invalid retry state")
                retries += 1
            pseq[mode] = dict(
                original_unresolved=int((original < 0).sum()),
                unresolved=int((retried < 0).sum()),
                confirmed_wins=int((retried == 1).sum()),
                paired=paired(result[: len(retried)], retried != 0),
            )
            for i, seed in enumerate(seeds):
                tail = f"{original[i]},{retried[i]}" if i < len(retried) else ","
                archive.write(f"{mode},{seed},{int(result[i])},{other[i]},{tail}\n".encode("ascii"))
    if retries != retry["cases"]:
        raise ValueError("not all unresolved boards went through the retry")
    adjust_holm([entry["paired"] for preset in (deep, pseq) for entry in preset.values()])
    report = dict(
        large=deep,
        large_combined=paired(np.concatenate(candidates), np.concatenate(large)),
        pseq=pseq,
        retries=retry,
        trace=trace.name,
        sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
    )
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print("large", report["large_combined"])


def compare(folder, out, trace):
    manifest = {
        "freeze": json.loads((folder / "candidate/freeze.json").read_bytes()),
        "reference": json.loads((folder / "distilled/sources.json").read_bytes()),
        "pseq": json.loads((folder / "pseq/signature.json").read_bytes()),
    }
    limits = folder / "pseq/limits.json"
    if limits.exists():
        manifest["pseq_limits"] = json.loads(limits.read_bytes())
    for name in ("hill", "large", "logg", "groups", "cnn", "ddqn"):
        files = sorted((folder / name).glob("*.json"))
        settings = [json.loads(path.read_bytes())["signature"] for path in files]
        if not settings or any(setting != settings[0] for setting in settings):
            raise ValueError("inconsistent reference configuration")
        manifest[name] = settings[0]
    groups = {}
    with (
        trace.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed,
    ):
        compressed.write(("protocol,seed," + ",".join(PLAYERS) + ",guesses\n").encode("ascii"))
        for mode in HOLDOUT:
            runs = {p: records(folder, mode, p) for p in PLAYERS}
            candidate = runs["candidate"][0] == 1
            table = {}
            for player in PLAYERS[1:]:
                values = runs[player][0]
                a = candidate[: len(values)]
                observed = values >= 0
                row = paired(a, values != 0)
                row["opponent_unresolved_as_win"] = int((~observed).sum())
                if not observed.all():
                    row["completed_only"] = paired(a[observed], values[observed] == 1)
                table[player] = row
            groups[mode] = dict(players={p: runs[p][2] for p in PLAYERS}, paired=table)
            for i, seed in enumerate(test_range(mode, "candidate")):
                vals = [str(runs[k][0][i]) if i < len(runs[k][0]) else "" for k in PLAYERS]
                compressed.write(
                    (
                        ",".join([mode, str(seed), *vals, str(runs["candidate"][1][i])]) + "\n"
                    ).encode("ascii")
                )
    adjust_holm([pair for mode in groups.values() for pair in mode["paired"].values()])
    report = dict(
        manifest=manifest,
        groups=groups,
        trace=trace.name,
        trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
    )
    # The release manifest records the digest of this JSON file across platforms.
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8", newline="\n")
    for key, stats in groups.items():
        print(key, stats["players"]["candidate"])
        for name, row in stats["paired"].items():
            print(name, row["delta"], row["p"], row["holm_p"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("trace", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--extension", action="store_true")
    mode.add_argument("--supplemental", action="store_true")
    args = p.parse_args()
    run = extension if args.extension else supplemental if args.supplemental else compare
    run(args.folder, args.out, args.trace)
