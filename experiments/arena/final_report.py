"""Aggregate the final paired outcomes, preserving the held-back confirmation set."""

import gzip
import hashlib
import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from .compare import PLAYERS, adjust_holm, paired, records, wilson
from .confirmation import ALPHA, CONFIRMATION, DEEP_REPLICATION, PRIMARY
from .protocol import HILL_COMMIT, HOLDOUT, test_range
from .public_peers import FIRST as PEER_STARTS
from .public_peers import PROJECTS, digest

SKIP = -2
UNKNOWN = -1
COLUMNS = ("champion", *PLAYERS, "deep_replication", "extra_depth", "pseq_retry", *PROJECTS)
PEER_SIZE = 32_768


def peer_range(name):
    first = PEER_STARTS[name]
    return range(first, first + PEER_SIZE)


def read_peer(folder, name, player):
    """Keep a checksum of the exact source version, method and real click sequence."""
    src = folder / "additional" / player
    seeds = peer_range(name)
    reference = None
    partial = 0
    next_seed = seeds.start
    for info in sorted(src.glob(name + "-2*.json")):
        first, last = map(int, info.stem.split("-")[1:])
        if first != next_seed or last <= first or last > seeds.stop:
            raise ValueError("missing or overlapping supplemental shard")
        record = json.loads(info.read_bytes())
        signature = record["signature"]
        if reference is not None and signature != reference:
            raise ValueError("supplemental player changed")
        repository, revision, wrapper = PROJECTS[player]
        if (
            signature["commit"] != revision
            or signature["repo"] != repository
            or signature["adapter"] != digest(Path(__file__).with_name(wrapper))
            or signature["runner"] != digest(Path(__file__).with_name("public_peers.py"))
            or signature["boards"] != digest(Path(__file__).with_name("boards.py"))
            or record["verified"] != last - first
            or record["results"] != digest(info.with_suffix(".csv"))
            or record["trace"] != digest(info.with_suffix(".trace"))
        ):
            raise ValueError(f"supplemental checksum or method mismatch at {info}")
        reference = signature
        partial += record["partial"]
        next_seed = last
    if next_seed != seeds.stop:
        raise ValueError("incomplete supplemental traces")
    result, _, description = records(folder / "additional", name, player, seeds=seeds)
    if np.any(result < 0):
        raise ValueError("unresolved supplemental game")
    description["partial_solves"] = partial
    return result, description, reference


def sig(folder, expected, mode):
    result = None
    for path in sorted(folder.glob(mode + "-2*.json")):
        item = json.loads(path.read_bytes())["signature"]
        if result is None:
            result = item
        if item != result or item["head"] != HILL_COMMIT or item["preset"] != expected:
            raise ValueError("inconsistent deep reference")
    if result is None:
        raise ValueError("deep reference is missing")
    return result


def summary(values):
    n = len(values)
    wins = int((values == 1).sum())
    unknown = int((values == UNKNOWN).sum())
    if n == 0 or not np.all((values == 1) | (values == 0) | (values == UNKNOWN)):
        raise ValueError("invalid outcome")
    result = dict(n=n, wins=wins, unresolved=unknown)
    if not unknown:
        result.update(rate=wins / n, ci95=wilson(wins, n))
    else:
        result["rate_bounds"] = [wins / n, (wins + unknown) / n]
    return result


def guess_table(won, guesses):
    """Count confirmed terminals, never treating a later guess as an independent game."""
    if len(won) != len(guesses) or np.any(guesses < 0) or not np.isin(won, [0, 1]).all():
        raise ValueError("invalid game or guess count")
    if np.any((guesses == 0) & (won == 0)):
        raise ValueError("loss before a registered guess")
    freq = {}
    for label, select in (
        ("0", guesses == 0),
        ("1", guesses == 1),
        ("2", guesses == 2),
        ("3", guesses == 3),
        ("4-5", (guesses >= 4) & (guesses <= 5)),
        ("6-9", (guesses >= 6) & (guesses <= 9)),
        ("10+", guesses >= 10),
    ):
        freq[label] = dict(games=int(select.sum()), wins=int(won[select].sum()))
    # Of all boards reaching guess k, exactly the losses at k hit a mine there.
    reached = {}
    for k in range(1, 11):
        n = int((guesses >= k).sum())
        losses = int(np.count_nonzero((won == 0) & (guesses == k)))
        reached[str(k)] = dict(reached=n, hit=losses, survived=n - losses)
    return dict(terminal_groups=freq, first_ten_guesses=reached)


def audit_retries(folder, protocol, original):
    checked = folder / "recheck"
    start = HOLDOUT[protocol][0]
    updated = original.copy()
    for idx in np.flatnonzero(original == UNKNOWN):
        seed = start + int(idx)
        row = json.loads((checked / f"{protocol}-{seed}.json").read_bytes())["record"]
        if row[0] != seed:
            raise ValueError("wrong PSEQ retry")
        if row[1] in ("win", "guess", "logic"):
            updated[idx] = int(row[1] == "win")
        elif row[1] not in ("timeout", "memory", "stuck"):
            raise ValueError("unknown PSEQ outcome")
    return updated


def read_stratum(folder, name, extended):
    start = HOLDOUT[name][0]
    all_seeds = range(start, start + 1_000_000)
    values = {key: np.full(len(all_seeds), SKIP, np.int8) for key in COLUMNS}
    runs = {}
    stats = {}
    for player in ("champion", *PLAYERS):
        seeds = (
            all_seeds if player in ("champion", "candidate", "hill") else test_range(name, player)
        )
        if player == "large":
            seeds = range(start, start + 100_000)
        result, counts, description = records(folder, name, player, seeds=seeds)
        if int((result == UNKNOWN).sum()) and player != "pseq":
            raise ValueError("unexpected unscored game")
        values[player][: len(seeds)] = result
        stats[player] = description
        if player == "champion":
            guesses = counts
            if np.any((counts == 0) & (result != 1)):
                raise AssertionError("a candidate loss was not attributed to a guess")
            description["won_without_guess"] = int(np.count_nonzero(counts == 0))
            description["guesses"] = int(counts.sum())
            description["guess_table"] = guess_table(result, counts)
        elif player == "hill":
            logical = (result == 1) & (counts == 0)
            stats["reference_no_guess_subset"] = dict(
                games=int(logical.sum()),
                final_wins=int(values["champion"][logical].sum()),
                final_guesses=int(guesses[logical].sum()),
            )
    values["pseq_retry"] = audit_retries(folder, name, values["pseq"])
    peers = peer_range(name)
    for peer in PROJECTS:
        measured, stats[peer], runs[peer] = read_peer(folder, name, peer)
        values[peer][peers.start - start : peers.stop - start] = measured
    for title, size, directory, preset in (
        ("deep_replication", 100000, "replication", "LARGE_ANALYSIS"),
        ("extra_depth", extended, "extra_depth", "VERY_LARGE_ANALYSIS"),
    ):
        if not size:
            continue
        root = folder / directory
        seeds = DEEP_REPLICATION[name][:size]
        if len(seeds) != size:
            raise ValueError("invalid deep comparison length")
        runs[title] = sig(root / "large", preset, name)
        measured, _, description = records(root, name, "large", seeds=seeds)
        if np.any(measured < 0):
            raise ValueError("unresolved reference")
        values[title][seeds.start - start : seeds.stop - start] = measured
        stats[title] = description
    changes = Counter()
    for source in (folder / "champion").glob(name + "-2*.json"):
        meta = json.loads(source.read_bytes())
        if sum(meta["first"].values()) != meta["full_recalculations"]:
            raise ValueError("inconsistent count of verified changes")
        changes.update(meta["first"])
    stats["champion"]["first_changes"] = changes
    return values, guesses, stats, runs


def comparison(a, b):
    if len(a) != len(b) or np.any(a < 0):
        raise ValueError("unpaired candidate")
    mask = b != SKIP
    if not mask.any():
        raise ValueError("empty control")
    opponent = b[mask]
    observed = opponent != UNKNOWN
    q = paired(a[mask] == 1, opponent != 0)
    q["opponent_unresolved_as_win"] = int((~observed).sum())
    if not observed.all():
        q["observed_only"] = paired(a[mask][observed] == 1, opponent[observed] == 1)
    return q


def analyze(tables):
    groups = {}
    all_values = {key: np.concatenate([tables[k][key] for k in HOLDOUT]) for key in COLUMNS}
    primary = {}
    champion = all_values["champion"]
    for name in HOLDOUT:
        a = tables[name]
        start = HOLDOUT[name][0]
        held = slice(CONFIRMATION[name].start - start, CONFIRMATION[name].stop - start)
        groups[name] = dict(
            champion=summary(a["champion"]),
            paired={
                key: comparison(a["champion"], b)
                for key, b in a.items()
                if key != "champion" and np.any(b != SKIP)
            },
            confirmation={k: comparison(a["champion"][held], a[k][held]) for k in PRIMARY},
        )
    for opponent in PRIMARY:
        final = []
        other = []
        for name in HOLDOUT:
            start = HOLDOUT[name][0]
            selected = (
                DEEP_REPLICATION[name] if opponent == "deep_replication" else CONFIRMATION[name]
            )
            cut = slice(selected.start - start, selected.stop - start)
            final.append(tables[name]["champion"][cut])
            other.append(tables[name][opponent][cut])
        q = comparison(np.concatenate(final), np.concatenate(other))
        if q["pairs"] != sum(
            len(g)
            for g in (DEEP_REPLICATION if opponent == "deep_replication" else CONFIRMATION).values()
        ):
            raise ValueError("incomplete registered comparison")
        primary[opponent] = q
    adjust_holm(list(primary.values()))
    adjust_holm([group["paired"][k] for group in groups.values() for k in PLAYERS[1:]])
    full = {
        key: comparison(champion, b)
        for key, b in all_values.items()
        if key != "champion" and np.any(b != SKIP)
    }
    if np.any((all_values["large"] != SKIP) & (all_values["deep_replication"] != SKIP)):
        raise ValueError("overlapping large-preset samples")
    merged = np.maximum(all_values["large"], all_values["deep_replication"])
    full["large_all"] = comparison(champion, merged)
    adjust_holm([full[key] for key in PROJECTS])
    return dict(
        groups=groups, combined=summary(champion), paired=full, confirmation=primary, alpha=ALPHA
    )


def archive(tables, guesses, path):
    with (
        path.open("wb") as target,
        gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0, compresslevel=6) as g,
    ):
        g.write(("protocol,seed," + ",".join(COLUMNS) + ",guesses\n").encode("ascii"))
        for name, (start, _) in HOLDOUT.items():
            table = tables[name]
            for i in range(0, len(guesses[name]), 10000):
                block = zip(
                    *[table[k][i : i + 10000].tolist() for k in COLUMNS],
                    guesses[name][i : i + 10000].tolist(),
                    strict=True,
                )
                lines = (
                    f"{name},{start + i + j}," + ",".join(map(str, row)) + "\n"
                    for j, row in enumerate(block)
                )
                g.write("".join(lines).encode("ascii"))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    tables, guesses, stats, manifest = {}, {}, {}, {}
    for name in HOLDOUT:
        tables[name], guesses[name], stats[name], runs = read_stratum(
            args.folder, name, args.extended
        )
        if manifest and manifest != runs:
            raise ValueError("reference configuration changed between rules")
        manifest = runs
        print(name, stats[name]["champion"], flush=True)
    result = analyze(tables)
    registered = json.loads(args.registered.read_bytes())
    origin = registered["manifest"]["freeze"]
    frozen = json.loads((args.folder / "champion/freeze.json").read_bytes())
    if origin["weights"] != frozen["control"]:
        raise ValueError("wrong control version")
    for name in HOLDOUT:
        for key in PLAYERS:
            n = len(test_range(name, key))
            prior = registered["groups"][name]["players"][key]
            repeat = summary(tables[name][key][:n])
            if any(repeat[k] != prior[k] for k in ("n", "wins", "unresolved")):
                raise ValueError("original outcome counts changed")
    trace = args.out.with_suffix(".csv.gz")
    result.update(
        freeze=frozen,
        extra_references=manifest,
        registered=args.registered.name,
        registered_sha256=hashlib.sha256(args.registered.read_bytes()).hexdigest(),
        details=stats,
        trace=trace.name,
        trace_sha256=archive(tables, guesses, trace),
        encoding={"not_evaluated": SKIP, "unresolved": UNKNOWN, "loss": 0, "win": 1},
    )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8", newline="\n")
    for key, value in result["confirmation"].items():
        print(key, value, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("registered", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--extended", type=int, default=0)
    run(p.parse_args())
