"""Periodic board edges. Physical coordinates remain in the original rectangle."""

from dataclasses import dataclass
from functools import lru_cache

from .board import Stuck, Unreadable
from .engine import neighbour_ids
from .frontier import (
    SHAPE_WEIGHTS,
    STRATEGIES,
    FrontierPolicy,
    _checkpoint,
    native_ready,
)
from .native import core
from .policy import ExactSolverPolicy
from .solver import Solver
from .topology import neighbourhood


@dataclass(frozen=True)
class Periodic:
    rules: str
    rows: int
    cols: int

    def __len__(self):
        return len(neighbourhood(self.rules))

    def at(self, r, c):
        return self._pattern(r, c)

    @lru_cache(maxsize=32768)
    def _pattern(self, r, c):
        offsets = neighbourhood(self.rules)
        moves = offsets.at(r, c) if hasattr(offsets, "at") else offsets
        return tuple(((r + dr) % self.rows - r, (c + dc) % self.cols - c) for dr, dc in moves)


@lru_cache(maxsize=32)
def board_offsets(rules, rows, cols, wrapped=False):
    """Reject duplicate or nonreciprocal seam neighbors before any input."""
    if not wrapped:
        return neighbourhood(rules)
    if rows < 3 or cols < 3:
        raise Unreadable("环绕盘至少需要 3 行和 3 列。")
    result = Periodic(rules, int(rows), int(cols))
    for row in range(rows):
        for column in range(cols):
            links = result.at(row, column)
            if (0, 0) in links or len(set(links)) != len(links):
                raise Unreadable("环绕后邻格重复，请核对行列数与方向。")
            if not all((-r, -c) in result.at(row + r, column + c) for r, c in links):
                raise Unreadable("环绕边界无法拼合，请核对交错方向和行列的奇偶性。")
    return result


def shape_engine(offsets, deep):
    """Reuse the graph checkpoint with the explicit seam edges."""
    data = _checkpoint(SHAPE_WEIGHTS, SHAPE_WEIGHTS.stat().st_mtime_ns)
    config = data["settings"]
    rows, cols = offsets.rows, offsets.cols
    graph = neighbour_ids(rows, cols, offsets)
    if (graph < 0).any():
        raise ValueError("环绕盘存在缺失的邻格")
    engine = core.Frontier(
        rows,
        cols,
        config["worlds"],
        config["work"],
        adjacency=graph.tolist(),
        pockets=bool(config.get("pockets")),
    )
    prior = data["prior"]
    if prior["schema"] != "frontier-return-v1" or prior["features"] != engine.features():
        raise ValueError("不兼容的多盘型模型")
    engine.set_model(prior["mean"], prior["std"], prior["nets"], **config["prior"])
    if deep:
        review, context = data["review"], data["context"]
        if (
            review["schema"] != "frontier-search-v1"
            or context["schema"] != "action-slate-v1"
            or review["features"]
            != prior["features"]
            + [
                "sample_safe",
                "sample_win",
                "sample_second_moment",
                "logic_win",
                "more_safe",
                "opened_8",
                "opened_40",
                "log_opened",
                "fraction_opened",
                "sample_next_risk",
                "log_reduction",
                "next_small",
                "next_even",
                "continuation_guesses",
                "calibrated_sample_win",
                "empirical_variance",
            ]
            or "first_stage" in data
            or "spatial" in data
        ):
            raise ValueError("多盘型推演特征不兼容")
        engine.set_review(review["mean"], review["std"], review["nets"], **config["review"])
        engine.set_context(
            context["mean"], context["std"], context["nets"], config["context_blend"]
        )
    return engine


class PeriodicPolicy(FrontierPolicy):
    """Keep the independent count and the neural inference on the same torus."""

    def __init__(self, seed, offsets, deep):
        super().__init__(seed, deep=deep, weights=SHAPE_WEIGHTS, rules=offsets.rules)
        self.solver = Solver(seed=seed, max_nodes=None, offsets=offsets)
        self._shape = (offsets.rows, offsets.cols)
        self._engine = shape_engine(offsets, deep)

    def act(self, board):
        if board.cells.shape != self._shape:
            raise Stuck("环绕盘尺寸已改变，请重新绑定。")
        return super().act(board)

    def _previous(self, board, cause):
        # The old rectangular model has no seam edges. Keep the validated
        # graph and let its probability solver choose a lowest-risk option.
        self.fallbacks += 1
        move = self.solver.decide(board)
        self.last_guess = dict(fallback=cause, minimum_risk_fallback=True, mine_risk=move.p_mine)
        return move


def periodic_policy(seed, kind, shape, strategy):
    if strategy not in STRATEGIES:
        raise ValueError("环绕盘请选择深度推演或快速推演。")
    offsets = board_offsets(kind, *shape, True)
    if native_ready(SHAPE_WEIGHTS) and offsets.rows * offsets.cols <= core.Frontier.maximum_cells():
        return PeriodicPolicy(seed, offsets, deep=strategy == "frontier")
    player = ExactSolverPolicy(seed)
    player.solver = Solver(seed=seed, max_nodes=None, offsets=offsets)
    return player
