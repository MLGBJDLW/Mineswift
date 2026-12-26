"""Freeze and replay the development or single confirmatory expert-board comparison."""

import argparse
import hashlib
import importlib.util
import json
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path

RANGES = {"dev": (6_800_000, 4096), "final": (6_900_000, 16384)}


def load_package(name, folder):
    spec = importlib.util.spec_from_file_location(
        name, folder / "__init__.py", submodule_search_locations=[str(folder)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def init(root, old_core, model):
    import torch

    torch.set_num_threads(1)
    load_package("stage3_baseline", root / "ms")
    # An extension may have a package-qualified name while preserving its PyInit symbol.
    spec = importlib.util.spec_from_file_location(
        "stage3_reference._mineswift_core", str(old_core)
    )
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    import stage3_baseline.native

    stage3_baseline.native.core = legacy
    from stage3_baseline.belief_rl import BeliefActor as OldActor
    from stage3_baseline.counterfactual import (
        ConditionalActor as OldNet,
    )
    from stage3_baseline.counterfactual import (
        DistilledPolicy as OldPolicy,
    )

    from ms.belief_rl import BeliefActor
    from ms.counterfactual import ConditionalActor, third_generation

    def network(cls, path):
        net = cls()
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["model"])
        return net.eval(), saved

    global baseline, candidate
    base, _ = network(OldActor, root / "models/belief_rl.pt")
    teacher, _ = network(OldNet, root / "models/belief_counterfactual.pt")
    baseline = partial(OldPolicy, base, teacher)
    current = Path(__file__).resolve().parents[1]
    actor, _ = network(BeliefActor, current / "models/belief_rl.pt")
    residual, saved = network(ConditionalActor, model)
    prior, _ = network(ConditionalActor, current / "models/belief_counterfactual.pt")
    candidate = partial(third_generation, actor, residual, prior, saved)


def pair(seed):
    from ms.engine import EXPERT
    from ms.eval import play_game

    a, b = baseline(seed), candidate(seed)
    ra, rb = [play_game(seed, p, EXPERT, opening="random") for p in (a, b)]
    return (
        seed,
        ra.outcome,
        rb.outcome,
        ra.moves,
        rb.moves,
        ra.degraded,
        rb.degraded,
        b.switches_conditional,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(a):
    from experiments.p0_validation import source_digest, totals
    from ms.eval import mcnemar
    from ms.native import core

    if not hasattr(core, "fixed_worlds"):
        raise ValueError("select the stage 3 native extension before freezing")
    root = Path(__file__).resolve().parents[1]

    def sources(folder):
        # Only freeze playing/evaluation modules, not live desktop capture or training scripts.
        names = (
            "board",
            "engine",
            "solver",
            "decomposition",
            "endgame",
            "world_partitions",
            "partition_policy",
            "counterfactual",
            "verified_search",
            "coupled_search",
            "eval",
            "belief_rl",
            "opening",
            "native",
            "belief_search",
            "policy",
            "rollout",
            "posterior",
        )
        if (folder / "ms/topology.py").exists():
            names += ("topology",)
        return source_digest(folder, ["ms/" + name + ".py" for name in names])

    signature = {
        "baseline": sources(a.baseline),
        "candidate": sources(root),
        "reference_conditional": digest(root / "models/belief_counterfactual.pt"),
        "model": digest(a.model),
        "baseline_actor": digest(a.baseline / "models/belief_rl.pt"),
        "actor": digest(root / "models/belief_rl.pt"),
        "baseline_conditional": digest(a.baseline / "models/belief_counterfactual.pt"),
        "native": digest(Path(getattr(core, "_mineswift_core", core).__file__)),
        "baseline_native": digest(a.baseline_core),
        "protocol": digest(Path(__file__)),
        "partition_worlds": 15000,
        "scan_pockets": True,
        "seed_ranges": {
            phase: [start, start + count] for phase, (start, count) in RANGES.items()
        },
        "first_click_rule": "zero",
        "opening": "random",
    }
    a.store.mkdir(parents=True, exist_ok=True)
    freeze = a.store / "candidate.json"
    if freeze.exists():
        if json.loads(freeze.read_bytes()) != signature:
            raise ValueError("candidate differs from frozen protocol")
    else:
        if a.phase != "dev":
            raise ValueError(
                "freeze candidate on the independent development pool first"
            )
        with freeze.open("x", encoding="utf8") as f:
            json.dump(signature, f, indent=2)
    if a.phase == "final":
        dev = json.loads((a.store / "dev.json").read_bytes())
        if dev["signature"] != signature or dev["paired"]["pairs"] != RANGES["dev"][1]:
            raise ValueError(
                "development evaluation is incomplete or belongs to another candidate"
            )
    base, n = RANGES[a.phase]
    with sqlite3.connect(a.store / (a.phase + ".sqlite")) as db:
        db.execute(
            "create table if not exists games(seed integer primary key,a text,b text,ma integer,mb integer,"
            "da integer,db integer,switches integer)"
        )
        done = {s for (s,) in db.execute("select seed from games")}
        todo = (s for s in range(base, base + n) if s not in done)
        with ProcessPoolExecutor(
            a.jobs,
            initializer=init,
            initargs=(
                a.baseline.resolve(),
                a.baseline_core.resolve(),
                a.model.resolve(),
            ),
        ) as pool:
            while chunk := list(islice(todo, a.jobs * 16)):
                for row in pool.map(pair, chunk, chunksize=1):
                    db.execute("insert into games values (?,?,?,?,?,?,?,?)", row)
                db.commit()
                print(row[0] - base + 1, n, flush=True)
        rows = db.execute("select * from games order by seed").fetchall()
    if [r[0] for r in rows] != list(range(base, base + n)):
        raise ValueError("incomplete registered seed list")
    old, new = [
        totals(
            label,
            [
                {"seed": r[0], "outcome": r[j], "moves": r[j + 2], "degraded": r[j + 4]}
                for r in rows
            ],
        )
        for j, label in ((1, "baseline"), (2, "candidate"))
    ]
    report = {
        "signature": signature,
        "seed": base,
        "opening": "random",
        "games": n,
        "baseline": old.summary(),
        "candidate": new.summary(),
        "switches": sum(r[7] for r in rows),
        "paired": mcnemar(old, new),
    }
    result = json.dumps(report, indent=2)
    (a.store / (a.phase + ".json")).write_text(result, encoding="utf8")
    a.out.write_text(result, encoding="utf8")
    print(report["paired"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=RANGES)
    for k in ("baseline", "baseline-core", "model", "store", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--jobs", type=int, default=10)
    main(p.parse_args())
