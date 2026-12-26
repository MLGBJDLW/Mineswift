"""Compare model choices inside and outside the six-arm shortlist on validation only."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from ms.native import core

from .train import fold


def trial(player, item, draws):
    seed, raw, left = item
    baseline, risk, worlds, _ = player.guess(raw, left)
    if worlds <= 4096:
        return None
    ranked = player.ranking(raw, left)
    values = {c: player.predict(x) for c, x in ranked}
    weighted = {c: x for c, x in ranked}
    chosen = max(values, key=values.get)
    if values[chosen] <= values[baseline] + 1.0e-6:
        return [seed, baseline, baseline, 0, 0, 0, 0, 0]
    cells = [baseline, chosen]
    _, sums, lost = player.compare_arms(raw, left, cells, seed ^ 0x12566B8C64, draws, 3)
    if lost:
        return [seed, baseline, chosen, 0, 0, 0, 0, lost]
    gain = (sums[1][1] - sums[0][1] - 0.55 * (sums[1][0] - sums[0][0])) / draws
    delta_risk = weighted[chosen][0] - risk
    gain -= 0.55 * delta_risk
    return [
        seed,
        baseline,
        chosen,
        values[chosen] - values[baseline],
        delta_risk,
        gain,
        list(values).index(chosen),
        0,
    ]


def run(args):
    model = json.loads(args.prior.read_bytes())
    engine = core.Frontier(16, 30, worlds=0, work=0)
    engine.set_model(model["mean"], model["std"], model["nets"])
    tasks = []
    for src in sorted(args.data.glob("*.npz")):
        with np.load(src) as data:
            if (data["seed"] >= 20_000_000).any():
                raise ValueError("use training observations only")
            for seed, board, left in zip(data["seed"], data["cells"], data["left"], strict=True):
                if fold(board) == 8:
                    tasks.append((int(seed), board.tobytes(), int(left)))
    rows = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, result in enumerate(pool.map(lambda item: trial(engine, item, args.draws), tasks)):
            if result:
                rows.append(result)
            if (i + 1) % 500 == 0:
                print(i + 1, "positions", len(rows), "eligible", flush=True)
    data = np.asarray(rows)
    out = dict(
        prior=sha256(args.prior.read_bytes()).hexdigest(),
        validation=len(tasks),
        eligible=len(rows),
        changed=int((data[:, 1] != data[:, 2]).sum()),
        incomplete=int((data[:, -1] > 0).sum()),
        draws=args.draws,
        by_margin={},
    )
    for margin in (0.0, 0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02):
        mask = (data[:, 3] > margin) & (data[:, -1] == 0)
        gain = np.where(mask, data[:, 5], 0.0)
        out["by_margin"][margin] = dict(
            n=int(mask.sum()),
            delta=float(gain.mean()),
            se=float(gain.std() / len(gain) ** 0.5),
            changed_mean=float(gain[mask].mean()) if mask.any() else None,
        )
    print(out, flush=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="ascii")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--jobs", type=int, default=4)
    run(p.parse_args())
