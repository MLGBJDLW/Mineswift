"""Model-guided play on a verified neighborhood. The public solver certifies moves."""

import json
from functools import lru_cache
from math import isclose
from pathlib import Path

from .native import core
from .solver import Inconsistent, Move, Solver
from .topology import neighbourhood

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "frontier.json"
SHAPE_WEIGHTS = WEIGHTS.with_name("frontier_shapes.json")
STRATEGIES = ("frontier", "frontier-fast")


def native_ready(weights=None):
    """The default requires the full API. Older experiments can pin a compatible checkpoint."""
    cls = getattr(core, "Frontier", None)
    if hasattr(cls, "set_first_review"):
        if hasattr(cls, "set_refinement"):
            return True
        target = WEIGHTS if weights is None else weights
        return (
            target.is_file()
            and "refinement" not in _checkpoint(target, target.stat().st_mtime_ns)["settings"]
        )
    if weights is None or not hasattr(cls, "set_context"):
        return False
    cfg = _checkpoint(weights, weights.stat().st_mtime_ns)
    return "first_stage" not in cfg and "conditional" not in cfg["settings"]["review"]


def adjacency(rows, cols, rules):
    """Physical neighbor indices, shared by the simulator and variant inference."""
    if rules == "classic":
        return {}
    from .engine import neighbour_ids

    links = neighbour_ids(rows, cols, neighbourhood(rules))
    return {"adjacency": [row[row >= 0].tolist() for row in links]}


@lru_cache(2)
def _checkpoint(path, stamp):
    data = json.loads(path.read_bytes())
    if data["schema"] != "mineswift-frontier-v1":
        raise ValueError("incompatible frontier checkpoint")
    return data


def native_player(rows, cols, *, deep=True, weights=WEIGHTS, rules="classic"):
    data = _checkpoint(weights, weights.stat().st_mtime_ns)
    params = data["settings"]
    options = adjacency(rows, cols, rules)
    if params.get("pockets"):
        options["pockets"] = True
    player = core.Frontier(rows, cols, params["worlds"], params["work"], **options)
    prior = data["prior"]
    if prior["schema"] != "frontier-return-v1" or prior["features"] != player.features():
        raise ValueError("incompatible public features")
    player.set_model(prior["mean"], prior["std"], prior["nets"], **params["prior"])
    if "spatial" in data:
        if rules != "classic":
            raise ValueError("square grid encoders require the classic neighborhood")
        spatial = data["spatial"]
        if spatial["schema"] != "symmetric-grid-v1":
            raise ValueError("incompatible grid encoder")
        player.set_spatial(
            spatial["mean"],
            spatial["std"],
            spatial["layers"],
            spatial["head"],
            params["spatial_blend"],
        )
    if deep:
        review = data["review"]
        features = player.features() + [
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
        if review["schema"] != "frontier-search-v1" or review["features"] != features:
            raise ValueError("incompatible rollout features")
        player.set_review(review["mean"], review["std"], review["nets"], **params["review"])
        if "context" in data:
            context = data["context"]
            if context["schema"] != "action-slate-v1":
                raise ValueError("incompatible action comparison model")
            player.set_context(
                context["mean"], context["std"], context["nets"], params["context_blend"]
            )
        if "first_stage" in data:
            step = data["first_stage"]
            branch, context = step["review"], step["context"]
            if (
                branch["schema"] != "frontier-search-v1"
                or branch["features"] != features
                or context["schema"] != "action-slate-v1"
            ):
                raise ValueError("incompatible first-stage encoder")
            player.set_first_review(
                branch["mean"],
                branch["std"],
                branch["nets"],
                context["mean"],
                context["std"],
                context["nets"],
                step["blend"],
            )
        if "refinement" in params:
            player.set_refinement(**params["refinement"])
    return player


class FrontierPolicy:
    """All inputs to a guess are public. A model can never produce a safe move."""

    def __init__(self, seed, *, deep=True, weights=None, rules="classic"):
        self.seed = seed
        self.rules = rules
        self.solver = Solver(seed=seed, max_nodes=None, offsets=neighbourhood(rules))
        self.deep = deep
        self._explicit = weights
        self.weights = weights or (WEIGHTS if rules == "classic" else SHAPE_WEIGHTS)
        self.name = "frontier_search" if deep else "frontier_fast"
        self.last_guess = {}
        self.guesses = self.proved = self.reviews = self.fallbacks = 0
        self._shape = self._engine = self._fallback = None

    def checkpoint(self, board):
        if self._explicit is not None:
            return self._explicit
        if self.rules != "classic" or board.cells.size <= 256:
            return SHAPE_WEIGHTS
        return WEIGHTS

    def _previous(self, board, cause):
        from .play_web import load_policy

        if self._fallback is None:
            self._fallback = load_policy(self.seed, self.rules, strategy="distilled")
        move = self._fallback.act(board)
        self.fallbacks += 1
        self.last_guess = dict(getattr(self._fallback, "last_guess", {}), fallback=cause)
        return move

    def act(self, board):
        belief = {}
        proven = self.solver.deduce(board, belief=belief)
        if proven is not None:
            return proven
        self.guesses += 1
        if not native_ready(self._explicit):
            return self._previous(board, "missing_native_frontier")
        if board.cells.size > core.Frontier.maximum_cells():
            return self._previous(board, "large_board")
        shape = (board.rows, board.cols)
        if shape != self._shape:
            self.weights = self.checkpoint(board)
            self._engine = native_player(
                *shape, deep=self.deep, weights=self.weights, rules=self.rules
            )
            self._shape = shape
        try:
            detail = None
            public = board.cells.tobytes()
            if hasattr(self._engine, "analyze_detailed"):
                analysis, detail = self._engine.analyze_detailed(public, board.mines_left)
            else:
                analysis = self._engine.analyze(public, board.mines_left)
            cell, risk, worlds, wins, q, draws, *optional = analysis
        except RuntimeError as exc:
            if "enumeration budget" not in str(exc):
                raise
            return self._previous(board, "enumeration_budget")
        pos = divmod(cell, board.cols)
        total = self.solver.last_stats["solutions"]
        if (
            pos not in belief
            or not isclose(worlds, total, rel_tol=1e-11)
            or not isclose(risk, belief[pos], abs_tol=1e-12, rel_tol=1e-11)
        ):
            raise Inconsistent("两套全盘计数不一致，已取消猜格")
        p = float(belief[pos])
        info = dict(
            mine_risk=p,
            min_risk=float(min(belief.values())),
            rollout_worlds=draws,
            model_checkpoint=self.weights.name,
        )
        if detail is not None:
            initial, kind, size, advantage, original, updated = detail
            old = divmod(initial, board.cols)
            info.update(refinement=kind, prior_cell=[old[0] + 1, old[1] + 1])
            if kind in ("endgame_optimal", "endgame_pair"):
                info.update(compared_worlds=size, prior_wins=original, reviewed_wins=updated)
            elif kind.startswith("exchange"):
                info.update(exchange_cells=size)
                if kind == "exchange_review":
                    info.update(orientation_difference=advantage)
            elif kind == "matched_layouts":
                info.update(review_difference=advantage)
        if wins is not None:
            self.proved += 1
            info.update(verified_worlds=total, optimal_wins=wins, estimated_win=wins / total)
            reason = f"精确残局，最优续局可赢 {wins}/{total} 种布局。"
        elif detail is not None and kind == "endgame_pair":
            self.reviews += 1
            reason = f"完整比较两个选择，最优续局可赢的布局从 {original} 种增加到 {updated} 种，共 {size} 种。"
        elif detail is not None and kind.startswith("exchange"):
            self.reviews += 1
            reason = f"这 {size} 格的两种排雷方式在外围无法区分，必须猜一次，当前踩雷率为 {p:.1%}。"
            if draws:
                reason += f"已在 {draws} 组相同的外围布局上比较两种选择。"
        elif optional and optional[0] is not None:
            w, n = optional[0]
            info.update(pocket_wins=w, pocket_worlds=n)
            reason = f"封闭区域有 {n} 种布局，最优走法可解其中 {w} 种。"
        elif draws:
            self.reviews += 1
            info.update(estimated_win=q)
            reason = f"用 {draws} 个相容布局比较后续走法，估计整盘胜率 {q:.1%}。"
        else:
            info.update(estimated_win=q)
            reason = f"比较可能翻出的数字和后续确定步，估计整盘胜率 {q:.1%}。"
        self.last_guess = info
        return Move("guess", (pos,), p, reason)
