"""Replay the pre-upgrade default on identical deals. No changes to its guess path."""
import argparse
import hashlib
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from .boards import PROTOCOLS
from .protocol import test_range


def initialize(root):
    import torch
    from experiments.stage3_pairs import load_package

    torch.set_num_threads(1)
    load_package("reference", root / "ms")
    spec = importlib.util.spec_from_file_location(
        "reference._mineswift_core", str(next(root.glob("_mineswift_core*.pyd")))
    )
    library = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(library)
    import reference.native

    reference.native.core = library
    from reference.belief_rl import BeliefActor
    from reference.counterfactual import ConditionalActor

    def net(cls, name):
        model = cls()
        model.load_state_dict(torch.load(root / "models" / name, map_location="cpu", weights_only=True)["model"])
        return model.eval()

    global actor, residual
    actor = net(BeliefActor, "belief_rl.pt")
    residual = net(ConditionalActor, "belief_counterfactual.pt")


def play(item):
    from reference.counterfactual import DistilledPolicy
    from reference.engine import EXPERT
    from reference.eval import play_game
    seed, protocol = item
    opening, rule = PROTOCOLS[protocol]
    policy = DistilledPolicy(actor, residual, seed)
    run = play_game(seed, policy, EXPERT, opening=opening, first_click_rule=rule)
    if run.degraded or run.outcome not in {"win", "guess"}:
        raise ValueError(f"check reference on {item}: {run}")
    return seed, run.outcome, policy.guesses


def signature(root):
    paths = [*root.glob("ms/*.py"), *root.glob("_mineswift_core*.pyd"), *root.glob("models/belief*.pt")]
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def main(args):
    out = args.out / "distilled"
    out.mkdir(parents=True, exist_ok=True)
    old = signature(args.root)
    if sys.platform != "win32":
        raise ValueError("reference replay requires the archived Windows extension")
    stamp = out / "sources.json"
    if stamp.exists() and old != json.loads(stamp.read_bytes()):
        raise ValueError("different reference sources")
    stamp.write_text(json.dumps(old, indent=2), encoding="ascii")
    with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(args.root.resolve(),)) as pool:
        for mode in args.protocols:
            seeds = test_range(mode, "distilled") if not args.pilot else range(7_022_000, 7_023_000)
            for k in range(0, len(seeds), args.batch):
                batch = seeds[k:k+args.batch]
                path = out / f"{mode}-{batch.start}-{batch.stop}.csv"
                if path.exists():
                    continue
                t = perf_counter()
                with path.with_suffix(".tmp").open("w", encoding="ascii") as f:
                    for row in pool.map(play, ((s, mode) for s in batch), chunksize=4):
                        print(*row, sep=",", file=f)
                path.with_suffix(".tmp").replace(path)
                print(mode, batch.stop, round(perf_counter()-t, 2), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    p.add_argument("--pilot", action="store_true")
    main(p.parse_args())
