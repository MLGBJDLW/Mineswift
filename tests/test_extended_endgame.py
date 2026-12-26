"""An extra proof may improve an actual guess, never upgrade it to a safe move."""

import numpy as np
import pytest

from ms import extended_endgame
from ms.board import COVERED, FLAG, Board
from ms.frontier import native_ready
from ms.play_web import explain, load_policy
from ms.solver import Inconsistent, Move, Solver

# Visible cells from the fourth indexed decision in development seed 7,224,126.
POSITION = """13F4F210001FF3F310112FF3222210
2FFF4F21212234FF112F223FF2FF10
##43F23F4F202F4211F21012344321
##22113F5F202F20011100001FF22F
#4F2013F4210111000001121223F21
##F201F4F101110111112F3F112210
#322122F2112F213F32F33F211F100
##11F232201F22F4F3F34F43221211
##123F2F2121113F3212FF3FF112F1
#211F2223F22123F31012222333F32
##111101F3F2F3F5F31100002FF33F
##332101132313F4F3F100002F33F4
#2FFF32101F21112121111101112FF
####4FF2012F100000001F10000122
######F31011223210001110000000
######3F10001FFF10000000000000"""


def situation():
    cells = np.array(
        [
            [COVERED if c == "#" else FLAG if c == "F" else int(c) for c in row]
            for row in POSITION.splitlines()
        ],
        np.int8,
    )
    assert cells.shape == (16, 30)
    return Board(16, 30, cells, 10)


@pytest.mark.skipif(not native_ready(), reason="requires release analysis module")
def test_extended_comparison_at_a_real_endgame():
    board = situation()
    actor = load_policy(7_224_126)
    move = actor.act(board)
    assert move.kind == "guess" and actor.solver.last_stats["solutions"] == 4686
    result = extended_endgame.review(actor, board, move)
    info = actor.last_guess
    assert result.kind == "guess" and result.cells == ((11, 0),)
    assert 0 < result.p_mine < 1
    assert info["verified_worlds"] == 4686 and info["optimal_wins"] == 2443
    if move.cells == ((3, 1),):
        assert info["prior_wins"] == 2350 and info["extra_gain"] == 93
        assert "2350" in explain(board, result.cells[0], result.kind, (), info)
    probabilities, _ = Solver(max_nodes=None).measure(board, exact_only=True)
    assert result.p_mine == probabilities[result.cells[0]]
    # A completed certificate is stable and never counted twice.
    assert extended_endgame.review(actor, board, result) is result
    assert np.array_equal(board.cells, situation().cells)


@pytest.mark.skipif(not native_ready(), reason="requires release analysis module")
def test_exhausted_extra_search_preserves_the_original_guess(monkeypatch):
    board = situation()
    actor = load_policy(15)
    move = actor.act(board)
    if "verified_worlds" in actor.last_guess:
        pytest.skip("first-stage solver completed this position")
    saved = dict(actor.last_guess)
    monkeypatch.setattr(extended_endgame, "WORK", 1)
    assert extended_endgame.review(actor, board, move) is move
    assert actor.last_guess["extra_search"] == "incomplete"
    assert all(actor.last_guess[k] == v for k, v in saved.items())
    assert "optimal_wins" not in actor.last_guess


def test_extended_never_touches_a_logical_action():
    for kind in ("flag", "open"):
        action = Move(kind, ((2, 2),), float(kind == "flag"), "pre-existing proof")
        assert extended_endgame.review(None, None, action) is action


@pytest.mark.skipif(not native_ready(), reason="requires release analysis module")
def test_mismatched_extra_search_cannot_produce_any_input():
    board = situation()
    agent = load_policy(7)
    agent.solver.last_stats = {"solutions": 4686}
    agent._shape = board.cells.shape
    agent.last_guess = {}
    agent._engine = type(
        "WrongResult", (), {"end_review": lambda *a: (13, 2000, 2001, 8000, True)}
    )()
    original = Move("guess", ((3, 1),), 0.3, "candidate")
    with pytest.raises(Inconsistent):
        extended_endgame.review(agent, board, original)
