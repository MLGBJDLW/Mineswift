"""Exact public click distributions and a reflection-equivariant conditional win model."""
from collections import Counter, defaultdict
from functools import lru_cache
from math import comb, log2

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .belief_rl import Observation, batch_inputs
from .board import FLAG
from .engine import neighbour_ids
from .solver import (NEIGHBOURS, BudgetExceeded, Constraint, Inconsistent, Move,
                     _count_component, components, convolve, enumerate_group, raw_constraints, simplify)
from .partition_policy import PartitionActor


FEATURES = ("mine", "density", "zero", "progress_safe", "digit_entropy_safe",
            "row_edge", "column_edge", "orthogonal_hidden", "diagonal_hidden",
            "component_size", "component_mine_variance")


class _Factor:
    def __init__(self, clues, cols):
        self.clues, self.cols = clues, cols
        masks = []
        try:
            self.cells, _, self.hist, _, _ = enumerate_group(clues, 3000, on_solution=masks.append)
            self.masks = masks
        except BudgetExceeded:
            self.cells, _, self.hist, _, _ = _count_component(clues, cols, None)
            self.masks = None
        self.queries = {}

    def digits(self, center, neighbors):
        key = center, neighbors
        if key in self.queries:
            return self.queries[key]
        if self.masks is not None:
            mass = Counter((m.bit_count(), (m & neighbors).bit_count()) for m in self.masks if not m & center)
        else:
            cells = tuple(c for j, c in enumerate(self.cells) if neighbors >> j & 1)
            base = list(self.clues)
            if center:
                base.append(Constraint((self.cells[center.bit_length() - 1],), 0))
            mass = {}
            for digit in range(len(cells) + 1):
                try:
                    _, _, hist, _, _ = _count_component([*base, Constraint(cells, digit)], self.cols, None)
                except Inconsistent:
                    continue
                mass.update({(k, digit): v for k, v in hist.items()})
        self.queries[key] = mass
        return mass


def public_features(board, belief, worlds, *, offsets=NEIGHBOURS):
    """P(safe and digit=d) sums over all shared-budget completions, including free cells."""
    raw, _, free = raw_constraints(board, strict=True, offsets=offsets)
    factors = [_Factor(g, board.cols) for g in components(simplify(raw))]
    owner = {cell: (i, 1 << j) for i, f in enumerate(factors) for j, cell in enumerate(f.cells)}
    budget, nfree = board.mines_left, len(free)

    @lru_cache(None)
    def rest(excluded):
        dist = {0: 1}
        for i, f in enumerate(factors):
            if i not in excluded:
                dist = convolve(dist, f.hist, budget)
        return dist

    @lru_cache(None)
    def outside(excluded, free_count, used):
        return sum(n * comb(free_count, budget - used - k) for k, n in rest(excluded).items()
                   if 0 <= budget - used - k <= free_count)

    if outside((), nfree, 0) != worlds:
        raise Inconsistent("feature count disagrees with the public posterior")
    variances = []
    for i, f in enumerate(factors):
        weights = [(k, n * outside((i,), nfree, k) / worlds) for k, n in f.hist.items()]
        mean = sum(k * p for k, p in weights)
        variances.append(sum(p * (k - mean)**2 for k, p in weights))

    @lru_cache(None)
    def safe_digits(query, free_center, free_neighbors):
        marks = tuple(i for i, _, _ in query)
        dist = {(0, 0): 1}
        for i, center, neighbors in query:
            combined = defaultdict(int)
            for (used, d), mass in dist.items():
                for (used2, d2), ways in factors[i].digits(center, neighbors).items():
                    if used + used2 <= budget:
                        combined[used + used2, d + d2] += ways * mass
            dist = combined
        hist = [0] * (len(offsets) + 1)
        other_free = nfree - free_center - free_neighbors
        for (used, d), mass in dist.items():
            for k in range(free_neighbors + 1):
                hist[d+k] += mass * comb(free_neighbors, k) * outside(marks, other_free, used+k)
        return hist

    nb = neighbour_ids(board.rows, board.cols, offsets)
    legal = board.covered().ravel()
    flat = board.cells.ravel()
    data = np.zeros((len(FEATURES), board.rows, board.cols), np.float32)
    data[0][board.flags()] = 1
    data[1].fill(budget / max(1, int(legal.sum())))
    for (r, c), p in belief.items():
        cell = r * board.cols + c
        ns = [int(j) for j in nb[cell] if j >= 0]
        hidden = [j for j in ns if legal[j]]
        flags = sum(flat[j] == FLAG for j in ns)
        query = defaultdict(lambda: [0, 0])
        if cell in owner:
            i, bit = owner[cell]
            query[i][0] = bit
            data[9, r, c] = len(factors[i].cells) / flat.size
            data[10, r, c] = variances[i] / max(1, len(factors[i].cells))
        free_neighbors = 0
        for j in hidden:
            if j in owner:
                i, bit = owner[j]
                query[i][1] |= bit
            else:
                free_neighbors += 1
        signature = tuple(sorted((i, a, b) for i, (a, b) in query.items()))
        hist = safe_digits(signature, int(cell in free), free_neighbors)
        safe = sum(hist)
        data[0, r, c] = p
        if safe:
            data[2, r, c] = 0 if flags else hist[0] / worlds
            if hidden:
                data[3, r, c] = (hist[0] + hist[len(hidden)]) / safe
            data[4, r, c] = -sum((n/safe) * log2(n/safe) for n in hist if n) / log2(len(offsets)+1)
        data[5, r, c] = min(r, board.rows-1-r) / max(1, (board.rows-1)/2)
        data[6, r, c] = min(c, board.cols-1-c) / max(1, (board.cols-1)/2)
        orth = sum(j // board.cols == r or j % board.cols == c for j in hidden)
        data[7, r, c], data[8, r, c] = orth/4, (len(hidden)-orth)/4
    return Observation(board.cells, data)


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
                                    nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width//4, 1),
                                  nn.SiLU(), nn.Conv2d(width//4, width, 1), nn.Sigmoid())

    def forward(self, x):
        y = self.layers(x)
        return F.silu(x + y * self.gate(y))


class ConditionalActor(nn.Module):
    def __init__(self, width=24, blocks=4):
        super().__init__()
        self.encoder = nn.Conv2d(len(FEATURES)+13, width, 1)
        self.blocks = nn.Sequential(*(ResidualBlock(width, 1 + i%2) for i in range(blocks)))
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, cells, planes):
        tokens = F.one_hot(cells.long()+4, 13).permute(0, 3, 1, 2).float()
        x = torch.cat((tokens, planes), dim=1)
        axes = ((), (-2,), (-1,), (-2, -1))
        batch = torch.cat([x.flip(d) for d in axes])
        values = self.head(self.blocks(F.silu(self.encoder(batch)))).chunk(4)
        return torch.stack([v.flip(d) for v, d in zip(values, axes)]).mean(0).flatten(1)

    def log_win(self, cells, planes):
        return (1-planes[:, 0].flatten(1)).clamp_min(1e-12).log() + F.logsigmoid(self(cells, planes))


def slate(obs, scores, incumbent):
    legal = np.flatnonzero((obs.cells == -1) | (obs.cells == -3))
    planes = obs.planes.reshape(len(FEATURES), -1)
    near = legal[planes[0, legal] <= planes[0, legal].min() + .08]
    ranked = legal[np.argsort(-scores[legal], kind="stable")]
    choices = [incumbent, *map(int, ranked[:3]), int(near[np.argmin(planes[0, near])])]
    for ch in (2, 4, 3):
        choices.append(int(near[np.argmax(planes[ch, near])]))
    return list(dict.fromkeys([*choices, *map(int, ranked[:4])]))[:8]


class DistilledPolicy(PartitionActor):
    name = "belief_counterfactual"

    def __init__(
        self,
        actor,
        net,
        seed,
        *,
        offsets=NEIGHBOURS,
        edge=0.025,
        calibration=None,
        scan_pockets=False,
        partition_worlds=2048,
        reference_net=None,
    ):
        super().__init__(
            actor,
            seed,
            offsets=offsets,
            scan_pockets=scan_pockets,
            partition_worlds=partition_worlds,
        )
        self.net, self.edge = net, edge
        self.calibration = calibration
        self.reference_net = reference_net
        self.reviews = self.switches_conditional = 0

    @torch.inference_mode()
    def act(self, board):
        complete = self.complete
        incumbent = super().act(board)
        if (
            incumbent.kind != "guess"
            or self.complete > complete
            or "optimal_wins" in self.last_guess
            or "pocket_wins" in self.last_guess
            or "reviewed_wins" in self.last_guess
        ):
            return incumbent
        legal = np.flatnonzero(board.covered())
        if len(legal) < 4 or self.solver.last_stats["solutions"] <= 2:
            return incumbent
        belief = {
            divmod(int(c), board.cols): float(self.current.planes[0].flat[c])
            for c in legal
        }
        features = public_features(
            board,
            belief,
            self.solver.last_stats["solutions"],
            offsets=self.solver.offsets,
        )
        base = int(np.ravel_multi_index(incumbent.cells[0], board.cells.shape))
        scores = self.actor(*batch_inputs([self.current]))[0].numpy()
        choices = slate(features, scores, base)
        inputs = batch_inputs([features])
        if self.reference_net is not None:
            # The teacher's first CRN arm is the released conditional actor's
            # actual move. Use that same incumbent for the calibrated difference.
            reference = self.reference_net.log_win(*inputs)[0, choices].exp().numpy()
            chosen = int(reference.argmax())
            if chosen and reference[chosen] >= reference[0] + 0.025:
                base = choices[chosen]
                risk = float(features.planes[0].flat[base])
                incumbent = Move(
                    "guess",
                    (divmod(base, board.cols),),
                    risk,
                    "reference conditional win estimate",
                )
                self.last_guess = dict(
                    mine_risk=risk,
                    estimated_win=float(reference[chosen]),
                    rollout_worlds=0,
                )
                choices = slate(features, scores, base)
        if self.calibration is None:
            win = self.net.log_win(*inputs)[0, choices].exp().numpy()
            margin = self.edge
        else:
            logits = self.net(*inputs)[0, choices] / self.calibration["temperature"]
            win = (1 - features.planes[0].ravel()[choices]) * logits.sigmoid().numpy()
            margin = self.calibration["margins"][
                int(len(legal) >= 48) + int(len(legal) >= 160)
            ]
        best = int(win.argmax())
        self.reviews += 1
        if best == 0 or win[best] < win[0] + margin:
            return incumbent
        chosen = choices[best]
        risk = float(features.planes[0].flat[chosen])
        self.switches_conditional += 1
        self.last_guess = dict(
            mine_risk=risk,
            estimated_win=float(win[best]),
            incumbent_win=float(win[0]),
            rollout_worlds=0,
        )
        return Move(
            "guess",
            (divmod(chosen, board.cols),),
            risk,
            "conditional terminal win estimate",
        )


def third_generation(
    actor, residual, reference_net, checkpoint, seed, *, offsets=NEIGHBOURS
):
    if (
        tuple(checkpoint["features"]) != FEATURES
        or checkpoint.get("positions", 0) < 30000
    ):
        raise ValueError("incompatible third-generation checkpoint")
    gate = checkpoint["calibration"]
    if not (
        gate["temperature"] > 0
        and len(gate["margins"]) == 3
        and all(v >= 0 for v in gate["margins"])
    ):
        raise ValueError("invalid held-out calibration")
    return DistilledPolicy(
        actor,
        residual,
        seed,
        offsets=offsets,
        calibration=gate,
        scan_pockets=True,
        partition_worlds=15000,
        reference_net=reference_net,
    )
