"""Replay a solver revision and compare it with a saved same-board reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import importlib.util
import inspect
import json
from pathlib import Path
import sys

from ms.engine import EXPERT
from ms.eval import GameResult, mcnemar, play_game, summarize
from ms.opening import first_cell


def load_revision(root, policy):
    global make_policy
    if policy == "partition":
        from experiments.partition_guesses import PartitionActor
        from experiments.midgame_returns import frozen_actor
        import torch
        torch.set_num_threads(1)
        make_policy = partial(PartitionActor, frozen_actor())
        return
    # Give the reference its own package so both runs use the same evaluator.
    # Its relative imports and weights still resolve inside the selected revision.
    spec = importlib.util.spec_from_file_location("replay_ms", root / "ms/__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    from replay_ms.play_web import load_policy

    # Older snapshots exposed their verified baseline only as the implicit default.
    if "strategy" in inspect.signature(load_policy).parameters:
        make_policy = partial(load_policy, strategy="verified")
    else:
        make_policy = load_policy


def replay(seed):
    policy = make_policy(seed)
    result = play_game(seed, policy, EXPERT, opening="random")
    row = dict(seed=seed, first_cell=first_cell(EXPERT, seed, "random"),
               outcome=result.outcome, moves=result.moves, degraded=result.degraded)
    if hasattr(policy, "pockets"):
        row.update(pockets=policy.pockets, reused=policy.reused, cached_choices=policy.cached_choices,
                   reviews=policy.rechecked, switches=policy.review_switches)
    return row


def totals(name, rows):
    games = [GameResult(r["seed"], r["outcome"] == "win", r["moves"], r["outcome"],
                        degraded=r["degraded"]) for r in rows]
    return summarize(name, EXPERT, games, 0)


def source_digest(root, paths):
    digest = sha256()
    for path in paths:
        digest.update(path.encode() + b"\0")
        digest.update((root / path).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    current = Path(__file__).resolve().parents[1]
    parser.add_argument("--root", type=Path, default=current, help="source and weights for verified")
    parser.add_argument("--policy", choices=("verified", "partition"), default="verified")
    parser.add_argument("--seed-base", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if min(args.games, args.jobs) < 1 or args.seed_base < 0:
        parser.error("positive counts and nonnegative seeds required")
    if args.policy == "partition" and root != current:
        parser.error("partition uses the current experiment sources")
    import torch
    weights = root / "models/belief_rl.pt"
    training = torch.load(weights, weights_only=True, map_location="cpu")["training"]
    train = training["seed_base"]
    if max(train, args.seed_base) < min(train + training["layouts"], args.seed_base + args.games):
        parser.error("evaluation seeds overlap checkpoint training")
    plan = dict(seed_base=args.seed_base, games=args.games, cfg=asdict(EXPERT), opening="random",
                weights_sha256=sha256(weights.read_bytes()).hexdigest(),
                evaluator_sha256=source_digest(current, ("ms/eval.py", "ms/engine.py", "ms/opening.py")))
    reference = None
    if args.reference:
        reference = json.loads(args.reference.read_bytes())
        if any(reference.get(k) != v for k, v in plan.items()):
            parser.error("reference protocol, seeds or checkpoint differ")
    with ProcessPoolExecutor(args.jobs, initializer=load_revision, initargs=(root, args.policy)) as pool:
        rows = []
        for row in pool.map(replay, range(args.seed_base, args.seed_base + args.games), chunksize=4):
            rows.append(row)
            if len(rows) % 512 == 0:
                print(f"{len(rows)}/{args.games}", flush=True)
    stats = totals("candidate", rows)
    sources = ["ms/" + name + ".py" for name in ("board", "solver", "endgame", "posterior",
               "belief_rl", "belief_search", "rollout", "play_web", "verified_search")]
    if args.policy == "partition":
        sources += ["ms/world_partitions.py", "experiments/partition_guesses.py", "experiments/midgame_returns.py"]
    report = dict(**plan, policy=args.policy, sources_sha256=source_digest(root, sources),
                  wins=stats.wins, losses_logic=stats.losses_logic,
                  stuck=stats.stuck, degraded=stats.degraded)
    if args.policy == "partition":
        report["search"] = {k: sum(r[k] for r in rows)
                            for k in ("pockets", "reused", "cached_choices", "reviews", "switches")}
    if reference is not None:
        old = reference["boards"]
        if [(r["seed"], r["first_cell"]) for r in old] != [(r["seed"], r["first_cell"]) for r in rows]:
            raise ValueError("per-board seeds or opening cells differ")
        report["paired"] = mcnemar(totals("baseline", old), stats)
        report["reference"] = {k: reference[k] for k in ("policy", "sources_sha256", "wins",
                                                         "losses_logic", "stuck", "degraded")}
        for row, before in zip(rows, old):
            row["baseline_outcome"] = before["outcome"]
    print(json.dumps(report), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(**report, boards=rows), separators=(",", ":")) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
