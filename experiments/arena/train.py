"""Fit paired terminal returns, keeping reflected copies of a state together."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROLLOUT = [
    "sample_safe", "sample_win", "sample_second_moment", "logic_win", "more_safe",
    "opened_8", "opened_40", "log_opened", "fraction_opened", "sample_next_risk",
    "log_reduction", "next_small", "next_even", "continuation_guesses",
    "calibrated_sample_win", "empirical_variance",
]


def augment(x, outcomes):
    """Summaries known from one independent half. The other half supplies the targets."""
    per_action = outcomes[:, :, 1:] / outcomes[:, :, :1].clip(1)
    adjusted = per_action[:, :, 1] + .55 * (1. - x[:, :, 0] - per_action[:, :, 0])
    variance = per_action[:, :, 2] - per_action[:, :, 1] ** 2
    return np.concatenate((x, per_action, adjusted[...,None], variance[...,None]), axis=-1)


class ReturnNet(nn.Module):
    """A shared per-click head. Global features already condition on the board."""

    def __init__(self, dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dim,64), nn.ReLU(), nn.Linear(64,48), nn.ReLU(),
                                    nn.Linear(48,24), nn.ReLU(), nn.Linear(24,1))

    def forward(self, x, survival):
        return survival * self.layers(x).squeeze(-1).sigmoid()


def fold(board, shape=(16,30)):
    grid = board.reshape(shape)
    canonical = min(grid[::a,::b].tobytes() for a in (1,-1) for b in (1,-1))
    return int.from_bytes(hashlib.blake2b(canonical, digest_size=8, person=b"Frontier-split").digest(), "little") % 10


def load(args):
    config = json.loads((args.data/"config.json").read_bytes())
    per_state = config["arms"]
    count = args.games or config["games"]
    if count > config["games"] or count % config["chunk"]:
        raise ValueError("request a whole number of shards")
    groups = []
    incomplete = missing = 0
    signature = hashlib.sha256()
    for start in range(config["first"], config["first"] + count, config["chunk"]):
        stop = start+config["chunk"]
        path = args.data/f"{start:08d}-{stop:08d}.npz"
        signature.update(path.read_bytes())
        with np.load(path) as part:
            n, arms = len(part["seed"]), np.diff(part["offsets"])
            if not np.all((arms >= 2) & (arms <= per_state)):
                raise ValueError(f"bad slate in {path}")
            if n == 0:
                missing += stop-start
                continue
            profiles = config.get("profiles")
            if profiles:
                k = (start-config["first"])//config["chunk"]
                shape = tuple(profiles[k%len(profiles)][1:3])
            else:
                shape = (16,30)
            splits = np.array([fold(b,shape) for b in part["cells"]])
            x, y = part["x"], part["y"]
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError("non-finite example")
            active = np.arange(per_state)[None,:] < arms[:,None]
            def pack(z):
                values = np.zeros((n,per_state,z.shape[1]), np.float32)
                values[active] = z
                return values
            features = pack(x)
            # Two disjoint halves share the same posterior, not the same draws.
            # Any online rollout features must predict the other half's labels.
            trials = pack(y).reshape(n,per_state,2,-1)
            complete = part["dropped"] == 0
            incomplete += (~complete).sum().item()
            missing += stop-start-n
            groups.append((features[complete],trials[complete],active[complete],splits[complete]))
    x,y,valid,splits = [np.concatenate(group) for group in zip(*groups)]
    safe = 1. - x[:,:,0]
    n = y[:,:,:,0].sum(2)
    # Control variate for the exact immediate risk. The coefficient is fixed,
    # so the target remains unbiased even when all draws for a click hit mines.
    truth = (y[:,:,:,2].sum(2) - .55*y[:,:,:,1].sum(2)) / n.clip(1) + .55*safe
    if not (n[valid] == config["draws"]).all():
        raise ValueError("incomplete counterfactual labels")
    meta = dict(inputs=signature.hexdigest(), first=config["first"], games=count,
                teacher=config, skipped_no_comparison=missing, skipped_incomplete=int(incomplete),
                train=int((splits<8).sum()), validation=int((splits==8).sum()), test=int((splits==9).sum()),
                actions=int(valid.sum()), draws=int(n.sum()))
    if config["strength"] == 5:
        # Observations in the first third are available at decision time.
        # Only the remaining independent, stronger continuations are labels.
        target = y[:,:,1]
        truth = (target[:,:,2]-.55*target[:,:,1])/target[:,:,0].clip(1) + .55*safe
        if args.search:
            x = augment(x, y[:,:,0])
    elif args.search:
        # Cross-fit both directions for training. Evaluate one direction per
        # independent position to avoid overstating the statistical precision.
        train = splits < 8
        targets = (y[:,:,:,2]-.55*y[:,:,:,1])/y[:,:,:,0].clip(1) + .55*safe[:,:,None]
        x = np.concatenate((augment(x,y[:,:,0]), augment(x[train],y[train,:,1])))
        truth = np.concatenate((targets[:,:,1],targets[train,:,0]))
        safe,valid,splits = [np.concatenate((a,a[train])) for a in (safe,valid,splits)]
    mask = valid.astype(np.float32)
    training = splits < 8
    norm = x[training][valid[training]].astype(np.float64)
    mean = norm.mean(0).astype(np.float32)
    std = norm.std(0).clip(.02).astype(np.float32)
    return (x-mean).clip(-6*std,6*std)/std, safe, truth, mask, splits, mean, std, meta


def loss(scores, target, valid):
    # CRN differences remove the shared difficulty of a position. A small
    # absolute term keeps values comparable across stages of a game.
    n = valid.sum(1).clamp_min(1)
    err = scores - target
    bias = (err * valid).sum(1)/n
    paired = ((err-bias[:,None]).square()*valid).sum(1)/n
    return (paired + .08*bias.square()).mean()


def evaluation(scores, truth, valid):
    choose = scores.masked_fill(~valid.bool(), -1).argmax(1)
    delta = truth[torch.arange(len(truth)),choose] - truth[:,0]
    return dict(paired_mse=float(loss(scores,truth,valid)), changes=int((choose != 0).sum()),
                positions=len(truth), mean_change=float(delta.mean()),
                paired_se=float(delta.std()/len(delta)**.5))


def fit(args, i, x, safe, y, mask, splits):
    torch.manual_seed(args.seed+i)
    net = ReturnNet(x.size(-1)).to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.012)
    train = torch.from_numpy(np.flatnonzero(splits < 8)).to(args.device)
    valid = torch.from_numpy(np.flatnonzero(splits == 8)).to(args.device)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.0001)
    history, best = [], float("inf")
    for epoch in range(args.epochs):
        net.train()
        for ids in train[torch.randperm(len(train), device=args.device)].split(384):
            optimizer.zero_grad(set_to_none=True)
            value = loss(net(x[ids],safe[ids]),y[ids],mask[ids])
            value.backward()
            optimizer.step()
        scheduler.step()
        net.eval()
        with torch.no_grad():
            val = float(loss(net(x[valid],safe[valid]),y[valid],mask[valid]))
            history.append(val)
            if val < best:
                best = val
                weights = {k:v.cpu().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(weights)
    return net.cpu().eval(), history


def run(args):
    torch.set_num_threads(2)
    x, safe, y, active, splits, mean, std, meta = load(args)
    inputs = [torch.from_numpy(a).to(args.device) for a in (x,safe,y,active)]
    test = torch.from_numpy(np.flatnonzero(splits==9))
    metadata = dict(schema="frontier-return-v1", features=meta["teacher"]["features"],
                    mean=mean.tolist(), std=std.tolist(), nets=[])
    if args.search:
        mixed = meta["teacher"]["strength"] == 5
        teacher = meta["teacher"]
        metadata.update(schema="frontier-search-v1", features=metadata["features"]+ROLLOUT,
                        draws=teacher.get("observed_draws",teacher["draws"]//(3 if mixed else 2)),
                        strength=teacher.get("observed_strength",1 if mixed else teacher["strength"]))
    results = []
    scores = []
    for i in range(args.members):
        t = time.perf_counter()
        model, curve = fit(args, i, *inputs,splits)
        results.append(curve)
        params = [tensor.detach().flatten().tolist() for tensor in model.parameters()]
        metadata["nets"].append([value for part in params for value in part])
        print(i, "validation", min(curve), "seconds", round(time.perf_counter()-t, 2), flush=True)
        with torch.inference_mode():
            scores.append(model(torch.from_numpy(x)[test], torch.from_numpy(safe)[test]))
    expected = torch.stack(scores).mean(0)
    report = dict(data=meta, validation_curves=results, seed=args.seed, device=args.device, search=args.search,
                  version=str(torch.__version__), members=args.members,
                  held_out=evaluation(expected, torch.from_numpy(y)[test], torch.from_numpy(active)[test]))
    args.model.write_text(json.dumps(metadata, separators=(",",":"), allow_nan=False), encoding="ascii")
    report["weights_sha256"] = hashlib.sha256(args.model.read_bytes()).hexdigest()
    args.report.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["held_out"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=8_250_001)
    p.add_argument("--members", type=int, default=3)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--games", type=int)
    p.add_argument("--search", action="store_true")
    run(p.parse_args())
