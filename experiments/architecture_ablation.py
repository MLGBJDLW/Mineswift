"""Compare D2 convolutions and six rounds of cell/clue messages at equal training budget."""

from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ms.belief_rl import Observation, batch_inputs
from ms.counterfactual import ConditionalActor, FEATURES


def neighbours(x):
    h, w = x.shape[-2:]
    padded = F.pad(x, (1, 1, 1, 1))

    def at(r, c):
        return padded[:, :, 1 + r : 1 + r + h, 1 + c : 1 + c + w]

    return at(-1, 0) + at(1, 0) + at(0, -1) + at(0, 1), at(-1, -1) + at(-1, 1) + at(
        1, -1
    ) + at(1, 1)


class ClueGraphActor(nn.Module):
    def __init__(self, width=34):
        super().__init__()
        self.embed = nn.Conv2d(13 + len(FEATURES), width, 1)
        self.cell = nn.ModuleList(nn.Conv2d(3 * width, width, 1) for _ in range(6))
        self.clue = nn.ModuleList(nn.Conv2d(3 * width, width, 1) for _ in range(6))
        self.score = nn.Conv2d(width, 1, 1)

    def forward(self, cells, planes):
        opened = (cells >= 0).unsqueeze(1)
        unknown = ((cells == -1) | (cells == -3)).unsqueeze(1)
        tok = F.one_hot(cells.long() + 4, 13).permute(0, 3, 1, 2).float()
        h = F.silu(self.embed(torch.cat((tok, planes), 1)))
        n0, n1 = neighbours(opened.float())
        m0, m1 = neighbours(unknown.float())
        for cell, clue in zip(self.cell, self.clue):
            co, cd = neighbours(h * opened)
            uo, ud = neighbours(h * unknown)
            to_cell = (
                cell(torch.cat((h, co / n0.clamp_min(1), cd / n1.clamp_min(1)), 1))
                * unknown
            )
            to_clue = (
                clue(torch.cat((h, uo / m0.clamp_min(1), ud / m1.clamp_min(1)), 1))
                * opened
            )
            h = h + F.silu(to_cell + to_clue)
        return self.score(h).flatten(1)


def loss(model, rows):
    cells, planes = batch_inputs([Observation(r[0], r[1]) for r in rows])
    logits = model(cells, planes)
    terms, maes = [], []
    for j, (_, _, slate, wins, safe) in enumerate(rows):
        valid = safe > 0
        ids = torch.from_numpy(slate[valid])
        v = torch.from_numpy((wins[valid] / safe[valid]).astype(np.float32))
        survival = 1 - planes[j, 0].flatten()[ids]
        cond = logits[j, ids]
        pred = survival * cond.sigmoid()
        rank = F.kl_div(
            (pred / 0.12).log_softmax(0),
            ((v * survival) / 0.12).softmax(0),
            reduction="sum",
        )
        terms.append(F.binary_cross_entropy_with_logits(cond, v) + 0.25 * rank)
        maes.append((pred - v * survival).abs().mean())
    return torch.stack(terms).mean(), torch.stack(maes).mean()


def main():
    rng = np.random.default_rng(5100100)
    torch.manual_seed(5100100)
    torch.set_num_threads(3)
    fit, test = [], []
    for folder in (Path(".nexa/cf-round1"), Path(".nexa/cf-round2")):
        for p in sorted(folder.glob("*.npz")):
            with np.load(p, allow_pickle=False) as f:
                if "cells" in f:
                    (test if int(f["seed"]) % 5 == 0 else fit).append(
                        tuple(
                            f[k] for k in ("cells", "planes", "choices", "wins", "safe")
                        )
                    )
    order = [rng.permutation(len(fit)) for _ in range(12)]
    report = dict(
        seed=5100100,
        train_states=len(fit),
        holdout_states=len(test),
        epochs=12,
        results={},
    )
    for name, net in (
        ("D2", ConditionalActor()),
        ("cell_clue", ClueGraphActor()),
        ("pointwise", ConditionalActor(blocks=0)),
    ):
        optim = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
        for epoch in order:
            for start in range(0, len(epoch), 16):
                value, _ = loss(net, [fit[i] for i in epoch[start : start + 16]])
                optim.zero_grad()
                value.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optim.step()
        with torch.inference_mode():
            held = np.mean(
                [[a.item(), b.item()] for a, b in (loss(net, [r]) for r in test)],
                axis=0,
            )
        report["results"][name] = dict(
            parameters=sum(p.numel() for p in net.parameters()),
            holdout_loss=held[0],
            conditional_weighted_win_mae=held[1],
        )
    Path("reports/deep_architecture_ablation.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(report)


if __name__ == "__main__":
    main()
