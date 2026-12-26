"""Persistent endgame review with isolated and mine-budget-coupled pockets."""
import numpy as np
import torch
from .belief_rl import batch_inputs
from .coupled_search import coupled_choice
from .endgame import _worlds, sealed_component, sealed_components
from .solver import BudgetExceeded, Inconsistent, Move, NEIGHBOURS
from .verified_search import VerifiedActor
from .world_partitions import WorldPartitions


class PartitionActor(VerifiedActor):
    name = "belief_partitions"

    def __init__(self, actor, seed, *, offsets=NEIGHBOURS, partition_worlds=2048, scan_pockets=False):
        super().__init__(actor, seed, offsets=offsets)
        self.expanded = self.rechecked = self.review_switches = 0
        self.reused = self.cached_choices = self.pockets = 0
        self.tree = None
        self.coupled_reviews = 0
        if not 2 <= partition_worlds <= 50_000:
            raise ValueError("partition_worlds must be between 2 and 50000")
        self.partition_worlds=partition_worlds
        self.scan_pockets = scan_pockets

    def _unavoidable(self, board, incumbent):
        first = int(np.ravel_multi_index(incumbent.cells[0],board.cells.shape))
        for hidden,worlds in sealed_components(board,max_cells=40,max_worlds=512,max_nodes=24000,
                                                offsets=self.solver.offsets):
            pref = hidden.index(first) if first in hidden else 0
            tree = WorldPartitions(board,hidden,worlds,150000,offsets=self.solver.offsets)
            result = tree.compare(pref,range(len(hidden)))
            if result is None:
                continue
            best,_,wins,complete = result
            if complete and 0 < wins < len(worlds):
                self.pockets += 1
                chosen = hidden[best]
                risk = float(self.current.planes[0].flat[chosen])
                self.last_guess.update(pocket_worlds=len(worlds),pocket_wins=wins,mine_risk=risk)
                return Move("guess",(divmod(chosen,board.cols),),risk,"unavoidable fixed-mine sealed pocket")
        return None

    def _tree_for(self, board, cell, count):
        if self.tree is not None:
            feasible = self.tree.compatible(board)
            if feasible.bit_count() == count:
                self.reused += 1
                self.tree.work = 250_000
                return self.tree, feasible, True
            self.tree = None
        hidden = tuple(map(int, np.flatnonzero(board.covered())))
        if count <= self.partition_worlds and len(hidden) <= 52:
            worlds = _worlds(board, hidden, count, max(65_536,count*16), offsets=self.solver.offsets)
            tree = WorldPartitions(board, hidden, worlds, 250_000, offsets=self.solver.offsets)
            return tree, tree.all, True
        pocket = sealed_component(board, cell, max_cells=40, max_worlds=512, max_nodes=24_000, offsets=self.solver.offsets)
        if pocket is None:
            return None
        hidden, worlds = pocket
        self.pockets += 1
        tree = WorldPartitions(board, hidden, worlds, 150_000, offsets=self.solver.offsets)
        return tree, tree.all, False

    @torch.no_grad()
    def act(self, board):
        complete = self.complete
        incumbent = super().act(board)
        if incumbent.kind != "guess" or self.complete > complete:
            return incumbent
        count = self.solver.last_stats["solutions"]
        if count <= 2:
            return incumbent
        try:
            if self.scan_pockets and (count > self.partition_worlds or board.covered().sum() > 52):
                forced = self._unavoidable(board,incumbent)
                if forced is not None:
                    return forced
            position = self._tree_for(board, incumbent.cells[0], count)
            if position is None:
                first = int(np.ravel_multi_index(incumbent.cells[0],board.cells.shape))
                result = coupled_choice(board,first,self.solver.offsets)
                if result is None:
                    return incumbent
                candidate, original, wins, n = result
                if n != count:
                    raise Inconsistent("coupled search disagrees with global count")
                self.coupled_reviews += 1
                self.last_guess.update(verified_worlds=n, optimal_wins=wins)
                if wins <= original:
                    return incumbent
                self.review_switches += 1
                risk = float(self.current.planes[0].flat[candidate])
                self.last_guess.update(mine_risk=risk,rollout_worlds=0)
                return Move("guess",(divmod(candidate,board.cols),),risk,"public mine-budget coupled endgame")
            self.expanded += 1
            tree, feasible, whole = position
            hidden = tree.hidden
            first = hidden.index(int(np.ravel_multi_index(incumbent.cells[0], board.cells.shape)))
            covered = board.covered().ravel()
            plan = tree.plan(feasible)
            if plan is not None and covered[hidden[plan[0]]]:
                self.cached_choices += 1
                candidate, wins = plan
                if candidate != first:
                    try:
                        if tree.click(first, feasible, wins) == wins:
                            candidate = first
                    except BudgetExceeded:
                        pass  # the stored continuation already attains the optimum
                finished = True
            else:
                scores = self.actor(*batch_inputs([self.current]))[0].numpy()
                order = sorted((i for i, c in enumerate(hidden) if covered[c]),
                               key=lambda i: scores[hidden[i]], reverse=True)
                result = tree.compare(first, order, feasible)
                if result is None:
                    return incumbent
                candidate, _, wins, finished = result
            self.rechecked += 1
            if whole and finished:
                tree.memo[feasible] = candidate, wins
                self.tree = tree
            if whole:
                self.last_guess.update(verified_worlds=count, reviewed_wins=wins)
                if finished:
                    self.last_guess["optimal_wins"] = wins
            else:
                self.last_guess.update(pocket_worlds=feasible.bit_count(), pocket_wins=wins)
            if candidate == first:
                return incumbent
            self.review_switches += 1
            cell = hidden[candidate]
            risk = float(self.current.planes[0].flat[cell])
            self.last_guess.update(mine_risk=risk, rollout_worlds=0, rollout_wins=None)
            return Move("guess", (divmod(cell, board.cols),), risk,
                        "exact terminal review" if whole else "exact terminal review of a sealed pocket")
        except BudgetExceeded:
            return incumbent
