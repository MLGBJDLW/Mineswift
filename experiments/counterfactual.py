"""Generate paired public-belief continuations, distill and evaluate a conditional win model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from experiments.midgame_returns import frozen_actor
from experiments.p0_validation import totals
from ms.belief_rl import Observation, batch_inputs
from ms.counterfactual import (
    ConditionalActor,
    DistilledPolicy,
    FEATURES,
    public_features,
    slate,
)
from ms.engine import EXPERT, Minefield
from ms.eval import mcnemar, play_game
from ms.opening import first_cell
from ms.posterior import sample_layouts
from ms.rollout import _finish, _seed
from ms.verified_search import VerifiedActor


@lru_cache(2)
def checkpoint(path):
    net = ConditionalActor()
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if tuple(saved["features"]) != FEATURES:
        raise ValueError("incompatible conditional feature schema")
    net.load_state_dict(saved["model"])
    return net.eval()


def policy_for(path, seed):
    return (
        DistilledPolicy(frozen_actor(), checkpoint(path), seed)
        if path
        else VerifiedActor(frozen_actor(), seed)
    )


def worker():
    torch.set_num_threads(1)


@torch.inference_mode()
def training_state(seed, teacher, draws, *, native_continuations=False):
    policy = policy_for(teacher, seed)
    field = Minefield(EXPERT, np.random.default_rng(seed * 1_000_003 + 7))
    field.click(first_cell(EXPERT, seed, "random"))
    skip = seed % 3
    while not field.won:
        board = field.board()
        move = policy.act(board)
        if move.kind == "guess":
            worlds = policy.solver.last_stats["solutions"]
            hidden = np.flatnonzero(board.covered())
            if worlds > 2 and len(hidden) >= 4 and (len(hidden) > 40 or worlds > 512):
                if not skip:
                    break
                skip -= 1
        for r, c in move.cells:
            i = r * board.cols + c
            if move.kind == "flag":
                if not field.mines[i]:
                    raise AssertionError("invalid flag during collection")
                field.flag(i)
            elif field.click(i) == "boom":
                if move.kind != "guess":
                    raise AssertionError("invalid open during collection")
                return None
    else:
        return None
    layouts = sample_layouts(board, draws, Random(_seed(board) ^ seed))
    if layouts is None:
        return None
    belief = {
        divmod(int(i), board.cols): float(policy.current.planes[0].flat[i])
        for i in hidden
    }
    obs = public_features(board, belief, worlds)
    scores = frozen_actor()(*batch_inputs([policy.current]))[0].numpy()
    first = int(np.ravel_multi_index(move.cells[0], board.cells.shape))
    choices = slate(obs, scores, first)
    if native_continuations:
        from ms.native import core
        good, safe = core.terminal_labels(board.rows, board.cols, EXPERT.mines, board.cells.tobytes(),
                                          np.asarray(layouts, dtype=np.uint8).tobytes(), choices)
        return dict(seed=seed, cells=board.cells, planes=obs.planes, choices=choices, wins=good, safe=safe)
    good, safe = np.zeros(len(choices), np.int32), np.zeros(len(choices), np.int32)
    moves = {}

    def follow(visible):
        key = visible.cells.tobytes()
        if key not in moves:
            moves[key] = policy.act(visible)
        return moves[key]

    for layout in layouts:
        field.load(layout)
        for j, i in enumerate(choices):
            if not layout[i]:
                field.visible[:] = board.cells.ravel()
                field.won = field.exploded = False
                result = _finish(field, i, follow)
                if result is None:
                    raise RuntimeError(f"incomplete continuation on {seed}")
                good[j] += result
                safe[j] += 1
    return dict(
        seed=seed,
        cells=board.cells,
        planes=obs.planes,
        choices=choices,
        wins=good.tolist(),
        safe=safe.tolist(),
    )


def collect(args):
    if not 5_000_000 <= args.seed <= args.seed + args.games <= 5_500_000:
        raise ValueError("collection seeds must belong to the training pool")
    args.out.mkdir(parents=True, exist_ok=True)
    signature = dict(
        schema=list(FEATURES),
        seed=args.seed,
        games=args.games,
        draws=args.draws,
        teacher=sha256(args.teacher.read_bytes()).hexdigest()
        if args.teacher
        else "verified",
    )
    manifest = args.out / "plan.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != signature:
        raise ValueError("this directory belongs to another experiment")
    manifest.write_text(json.dumps(signature), encoding="utf8")
    seeds = [
        s
        for s in range(args.seed, args.seed + args.games)
        if not (args.out / f"{s}.npz").is_file()
    ]
    with ProcessPoolExecutor(args.jobs, initializer=worker) as pool:
        tasks = pool.map(
            partial(training_state, teacher=args.teacher, draws=args.draws),
            seeds,
            chunksize=1,
        )
        for j, (s, row) in enumerate(zip(seeds, tasks), 1):
            dest = args.out / f"{s}.npz"
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as out:
                np.savez_compressed(out, **(row if row else {"seed": s}))
            tmp.replace(dest)
            if j % 32 == 0:
                print(f"{j}/{len(seeds)}", flush=True)


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    examples, plans = [], []
    seen = set()
    for folder in args.data:
        plan = json.loads((folder / "plan.json").read_bytes())
        plans.append(plan)
        seeds = set(range(plan["seed"], plan["seed"] + plan["games"]))
        if seen & seeds:
            raise ValueError("overlapping training batches")
        seen.update(seeds)
        for s in sorted(seeds):
            with np.load(folder / f"{s}.npz", allow_pickle=False) as d:
                if "cells" in d:
                    examples.append(
                        tuple(
                            d[k] for k in ("cells", "planes", "choices", "wins", "safe")
                        )
                    )
    if not examples:
        raise ValueError("no accepted training positions")
    net = ConditionalActor() if not args.init else checkpoint(args.init)
    net.train()
    shallow = ConditionalActor(blocks=0)
    history = {}
    # Both architectures see identical minibatches, targets and optimizer steps.
    batches = [rng.permutation(len(examples)) for _ in range(args.epochs)]
    for name, model in (("residual", net), ("pointwise", shallow)):
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        losses = []
        for order in batches:
            epoch = []
            for part in np.array_split(order, max(1, (len(order) + 15) // 16)):
                rows = [examples[i] for i in part]
                cells, planes = batch_inputs([Observation(r[0], r[1]) for r in rows])
                logits = model(cells, planes)
                terms = []
                for j, (_, _, choices, wins, safe) in enumerate(rows):
                    valid = safe > 0
                    idx = torch.from_numpy(choices[valid])
                    if not idx.numel():
                        continue
                    v = torch.from_numpy((wins[valid] / safe[valid]).astype(np.float32))
                    survival = 1 - planes[j, 0].flatten()[idx]
                    cond = logits[j, idx]
                    pred = survival * cond.sigmoid()
                    rank = F.kl_div(
                        (pred / 0.12).log_softmax(0),
                        ((v * survival) / 0.12).softmax(0),
                        reduction="sum",
                    )
                    terms.append(
                        F.binary_cross_entropy_with_logits(cond, v) + 0.25 * rank
                    )
                if terms:
                    loss = torch.stack(terms).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    epoch.append(float(loss.detach()))
            losses.append(float(np.mean(epoch)))
        history[name] = dict(
            parameters=sum(p.numel() for p in model.parameters()), loss=losses
        )
    summary = dict(
        features=list(FEATURES),
        plans=plans,
        positions=len(examples),
        safe_branches=sum(int(r[4].sum()) for r in examples),
        seed=args.seed,
        history=history,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), **summary), args.out)
    args.out.with_suffix(".json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    print(json.dumps(summary), flush=True)


def play_pair(seed, challenger):
    from experiments import p0_validation

    advanced = policy_for(challenger, seed)
    a = play_game(seed, advanced, EXPERT, opening="random")
    b = play_game(seed, p0_validation.make_policy(seed), EXPERT, opening="random")
    return dict(
        seed=seed,
        first_cell=first_cell(EXPERT, seed, "random"),
        candidate=a.outcome,
        baseline=b.outcome,
        candidate_moves=a.moves,
        baseline_moves=b.moves,
        reviews=advanced.reviews,
        switches=advanced.switches_conditional,
        candidate_degraded=a.degraded,
        baseline_degraded=b.degraded,
    )


def evaluation_worker(baseline):
    from experiments.p0_validation import load_revision

    worker()
    load_revision(baseline, "verified")


def evaluate(args):
    if args.seed < 5_800_000:
        raise ValueError("reserve disjoint evaluation seeds")
    if (
        sha256((args.baseline / "models/belief_rl.pt").read_bytes()).hexdigest()
        != "505985d5d667df43bc9cd0a6de5475d9fe6108f600167ee30b1a3560a80adcca"
    ):
        raise ValueError("historical baseline checkpoint mismatch")
    from experiments.p0_validation import source_digest

    root = Path(__file__).resolve().parents[1]
    paths = [
        "ms/" + p + ".py"
        for p in (
            "solver",
            "decomposition",
            "partition_policy",
            "verified_search",
            "world_partitions",
            "coupled_search",
            "endgame",
            "belief_rl",
            "posterior",
            "belief_search",
            "counterfactual",
            "native",
            "engine",
            "eval",
            "opening",
        )
    ]
    signature = source_digest(root, paths)
    with ProcessPoolExecutor(
        args.jobs, initializer=evaluation_worker, initargs=(args.baseline.resolve(),)
    ) as pool:
        rows = []
        for row in pool.map(
            partial(play_pair, challenger=args.model),
            range(args.seed, args.seed + args.games),
            chunksize=4,
        ):
            rows.append(row)
            if len(rows) % 256 == 0:
                print(len(rows), flush=True)
    stats = {}
    for name in ("baseline", "candidate"):
        stats[name] = totals(
            name,
            [
                dict(
                    seed=r["seed"],
                    outcome=r[name],
                    moves=r[name + "_moves"],
                    degraded=r[name + "_degraded"],
                )
                for r in rows
            ],
        )
    report = dict(
        seed=args.seed,
        games=args.games,
        opening="random",
        model_sha256=sha256(args.model.read_bytes()).hexdigest(),
        sources_sha256=signature,
        baseline_revision="62652b2950563ffc431e1106284bc8fa044530e1",
        policies={
            k: dict(
                wins=v.wins,
                losses_logic=v.losses_logic,
                stuck=v.stuck,
                degraded=v.degraded,
            )
            for k, v in stats.items()
        },
        paired=mcnemar(stats["baseline"], stats["candidate"]),
        reviews=sum(r["reviews"] for r in rows),
        switches=sum(r["switches"] for r in rows),
    )
    report["batches"] = []
    for i in range(0, len(rows), 4096):
        block = rows[i : i + 4096]
        batch_stats = [
            totals(
                k,
                [
                    dict(
                        seed=r["seed"],
                        outcome=r[k],
                        moves=r[k + "_moves"],
                        degraded=r[k + "_degraded"],
                    )
                    for r in block
                ],
            )
            for k in ("baseline", "candidate")
        ]
        report["batches"].append(
            dict(
                seed=block[0]["seed"],
                games=len(block),
                baseline=batch_stats[0].wins,
                candidate=batch_stats[1].wins,
                paired=mcnemar(*batch_stats),
            )
        )
    print(json.dumps(report), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(dict(**report, boards=rows), separators=(",", ":")), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("collect", "train", "eval"):
        p = modes.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--seed", type=int, required=True)
        if name != "train":
            p.add_argument("--games", type=int, required=True)
            p.add_argument("--jobs", type=int, default=12)
        if name == "collect":
            p.add_argument("--draws", type=int, default=64)
            p.add_argument("--teacher", type=Path)
        elif name == "train":
            p.add_argument("--data", type=Path, nargs="+", required=True)
            p.add_argument("--epochs", type=int, default=12)
            p.add_argument("--init", type=Path)
        else:
            p.add_argument("--model", type=Path, required=True)
            p.add_argument(
                "--baseline", type=Path, default=Path(".nexa/p0-baseline-62652b2")
            )
    args = parser.parse_args()
    {"collect": collect, "train": train, "eval": evaluate}[args.mode](args)
