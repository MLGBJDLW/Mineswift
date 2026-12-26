"""Optional higher-budget, whole-game comparison after the trained policy has moved.

The guess remains a guess. Exhausting a budget never means that a branch
lost. Even a partial improvement must have exact scores on both sides.
"""

from math import isclose

from .frontier import FrontierPolicy
from .solver import Inconsistent, Move

MAX_WORLDS = 65_536
WORK = 192_000_000
LABEL = "深度＋残局"


def review(policy, board, move):
    if move.kind != "guess" or not isinstance(policy, FrontierPolicy) or not policy.deep:
        return move
    details = policy.last_guess
    engine = policy._engine
    if (
        "fallback" in details
        or "verified_worlds" in details
        or not hasattr(engine, "end_review")
        or policy._shape != board.cells.shape
    ):
        return move
    worlds = policy.solver.last_stats.get("solutions", 0)
    if not 2 < worlds <= MAX_WORLDS or int(board.covered().sum()) > 64:
        return move

    source = move.cells[0]
    chosen = source[0] * board.cols + source[1]
    data = board.cells.tobytes()
    result = engine.end_review(data, board.mines_left, chosen, WORK)
    if result is None:
        policy.last_guess = dict(details, extra_search="incomplete", extra_worlds=worlds)
        return move

    selected, prior, wins, used, optimal = result
    if (
        not (0 <= selected < board.cells.size and board.covered().flat[selected])
        or not (1 <= prior <= wins < worlds)
        or (wins == prior) != (selected == chosen)
        or (not optimal and wins == prior)
    ):
        raise Inconsistent("残局复核返回了无效的比较，已取消输入。")

    current = divmod(selected, board.cols)
    # Independently re-count a revised action. The public engine has
    # already checked the old one, so keep its risk if it stays selected.
    risk = move.p_mine
    if selected != chosen:
        stats = {}
        probabilities, _ = policy.solver.measure(board, stats, exact_only=True)
        count, risks, opens, flags = engine.measure(data, board.mines_left)
        if (
            stats["solutions"] != worlds
            or count != worlds
            or opens
            or flags
            or current not in probabilities
            or not 0 < probabilities[current] < 1
            or not isclose(probabilities[current], risks[selected], rel_tol=1e-12, abs_tol=1e-14)
        ):
            raise Inconsistent("两套残局计数不符，已取消输入。")
        risk = probabilities[current]
        details = dict(
            mine_risk=risk,
            min_risk=min(probabilities.values()),
            model_checkpoint=policy.weights.name,
            prior_cell=[source[0] + 1, source[1] + 1],
            prior_wins=prior,
            reviewed_wins=wins,
            compared_worlds=worlds,
            refinement="endgame_optimal" if optimal else "endgame_pair",
            rollout_worlds=0,
            extra_gain=wins - prior,
        )
    details.update(
        extra_search="optimal" if optimal else "pair", extra_work=used, extra_worlds=worlds
    )
    if optimal:
        policy.proved += 1
        details.update(verified_worlds=worlds, optimal_wins=wins, estimated_win=wins / worlds)
        reason = f"完整残局，选这格后最优续局可赢 {wins}/{worlds} 种布局。"
    else:
        policy.reviews += 1
        reason = f"完整比较两格的续局，最优续局可赢的布局从 {prior} 种增加到 {wins} 种。"
    policy.last_guess = details
    return Move("guess", (current,), risk, reason)
