"""Public evidence and audit invariants for the extra guess review."""

import json

import numpy as np
import pytest

from ms.board import Board
from ms.frontier import WEIGHTS, FrontierPolicy, native_player
from ms.native import core
from ms.play_web import explain

pytestmark = pytest.mark.skipif(
    not hasattr(getattr(core, "Frontier", None), "set_refinement"),
    reason="requires the native refinement engine",
)


def linked_position():
    # Public position from development game 7,101,535. Its six hidden
    # cells on column 8 are correlated. No hidden board is a model input.
    rows = [
        "F11FF22F11",
        "11124F3111",
        "111.3F41223",
        "1F1.3F5F2F",
        "12212FF233",
        ".1F113332F",
        ".111.2F5F4",
        "11..13FFF",
        "F1..1F4",
        "11..113",
        "22211.2F",
        "FF2F1.2",
        "23432.2",
        ".1FF1.2F",
        ".1221.2",
        "......1",
    ]
    labels = {"F": -2, "#": -1, ".": 0, **{str(i): i for i in range(1, 9)}}
    raw = np.array([[labels[c] for c in row.ljust(30, "#")] for row in rows], np.int8)
    return Board(16, 30, raw, 71)


def test_exchange_is_always_a_guess_independent_of_hidden_seed():
    board = linked_position()
    position = board.cells.tobytes()
    player = native_player(16, 30)
    groups = player.links(position, board.mines_left)
    assert len(groups) == 1
    a, b, kind = groups[0]
    assert kind == 3 and {frozenset(a), frozenset(b)} == {
        frozenset((277, 367, 457)),
        frozenset((247, 337, 427)),
    }
    assert dict(player.unavoidable(position, 71)) == dict.fromkeys(a + b, 0.5)
    p = FrontierPolicy(1)
    move = p.act(board)
    assert move.kind == "guess" and move.p_mine == 0.5
    assert move.cells[0][0] * 30 + move.cells[0][1] in a + b
    assert p.last_guess["refinement"] == "exchange_review"
    assert p.last_guess["exchange_cells"] == 6
    assert "50%" in explain(board, move.cells[0], move.kind, (), p.last_guess)
    assert "optimal_wins" not in p.last_guess
    assert move == FrontierPolicy(901).act(board)
    assert position == board.cells.tobytes()


def test_locked_upper_bound_against_literal_winning_strategies():
    from experiments.arena.check_bounds import check

    counts = check(82731, 90)
    assert counts["checked"] == 90 and counts["bounds"]
    simple = core.Frontier(2, 2)
    a, b, kind = simple.links(bytes([1, 1, 255, 255]), 1)[0]
    assert sorted(a + b) == [2, 3] and kind == 1


def test_residual_search_cannot_use_a_partial_subtree_as_an_optimum():
    import random

    from experiments.arena.check_residual import check

    assert check(random.Random(965122), 200) == 200


def test_locked_hypotheses_reject_malformed_model_settings():
    player = core.Frontier(16, 30)
    with pytest.raises(ValueError):
        player.set_refinement(16384, 32000000, 256, 128)
    configured = native_player(16, 30)
    for settings in (
        (0, 1, 8, 16),
        (1 << 20, 1, 8, 16),
        (16384, 0, 256, 128),
        (4096, 1000000, 0, 256),
    ):
        with pytest.raises(ValueError):
            configured.set_refinement(*settings)


def test_full_and_accelerated_corrected_play_are_identical(tmp_path):
    from experiments.arena.boards import deal

    data = json.loads(WEIGHTS.read_bytes())
    data["settings"].pop("refinement")
    prev = tmp_path / "before.json"
    prev.write_text(json.dumps(data), encoding="ascii")
    old = native_player(16, 30, weights=prev)
    new = native_player(16, 30)
    field, first = deal(7101535, "modern")
    deal_info = first, np.flatnonzero(field.mines).tolist()
    prior, guesses, _ = old.play([deal_info])[0]
    replay = [(*deal_info, guesses, prior)]
    direct = new.play([deal_info])[0]
    record = new.replay_changes(replay, True)
    assert new.replay_changes(replay, False) == record
    assert record[0][:2] == direct[:2]
    assert record[0][2][0][1] == "exchange_review"
    with pytest.raises(ValueError):
        new.replay_changes([(*deal_info, [first], prior)], False)
