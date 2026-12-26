"""Collect independent midgame positions with shared exact-posterior terminal rollouts."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path


def init(root, native):
    # Import the pinned state generator and native teacher before experiments.counterfactual.
    sys.path[:0] = [str(native), str(root)]
    from experiments.counterfactual import worker
    from ms.native import core

    if not hasattr(core, "terminal_labels"):
        raise RuntimeError("stage 3 terminal teacher extension required")
    worker()


def example(job):
    from experiments.counterfactual import training_state
    from ms.play_web import DISTILLED_WEIGHTS

    seed, draws = job
    return seed, training_state(
        seed, DISTILLED_WEIGHTS, draws, native_continuations=True
    )


def collect(args):
    import numpy as np

    root, native = args.baseline.resolve(), args.native.resolve()
    if not (64 <= args.draws <= 128 and 1 <= args.target <= 50_000 and args.jobs >= 1):
        raise ValueError("invalid collection size or CRN draws")
    args.out.mkdir(parents=True, exist_ok=True)
    files = [
        root / "models" / (name + ".pt")
        for name in ("belief_rl", "belief_counterfactual")
    ]
    files += sorted((root / "ms").glob("*.py")) + sorted(
        native.glob("*mineswift_core*.pyd")
    )
    files += [Path(__file__).with_name("counterfactual.py")]
    signature = {f.name: sha256(f.read_bytes()).hexdigest() for f in files}
    plan = {
        "schema": 1,
        "seed": 6_200_000,
        "end": 6_500_000,
        "target": args.target,
        "draws": args.draws,
        "teacher": "public integer propagation and local-risk terminal continuation",
        "hashes": signature,
    }
    manifest = args.out / "plan.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != plan:
        raise ValueError("different collection protocol in this directory")
    manifest.write_text(json.dumps(plan, indent=2), encoding="utf8")
    # An empty archive means this independent seed had no eligible guess.
    done = {
        int(f.stem): f.suffix == ".npz"
        for ext in ("*.npz", "*.skip")
        for f in args.out.glob(ext)
    }
    accepted = sum(done.values())
    if accepted >= args.target:
        return
    todo = (s for s in range(plan["seed"], plan["end"]) if s not in done)
    from itertools import islice

    with ProcessPoolExecutor(
        args.jobs, initializer=init, initargs=(root, native)
    ) as pool:
        while accepted < args.target:
            chunk = list(islice(todo, args.jobs * 8))
            if not chunk:
                raise RuntimeError("teacher seed pool exhausted")
            for seed, row in pool.map(
                example, ((s, args.draws) for s in chunk), chunksize=1
            ):
                dest = args.out / (f"{seed}.npz" if row is not None else f"{seed}.skip")
                tmp = dest.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    if row is not None:
                        np.savez_compressed(f, **row)
                tmp.replace(dest)
                accepted += row is not None
                if accepted == args.target:
                    break
            print(f"{accepted}/{args.target} accepted, through seed {seed}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--native", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--target", default=30_000, type=int)
    p.add_argument("--draws", default=64, type=int)
    p.add_argument("--jobs", default=12, type=int)
    collect(p.parse_args())
