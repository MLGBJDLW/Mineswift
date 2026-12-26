import json

import numpy as np
import pytest

from experiments.review_losses import attempts, audit, position
from ms.frontier import native_ready


def game(terminal=True):
    events = [
        dict(event="capture", rules="classic"),
        dict(event="attached", status="playing"),
        dict(event="decision", action="guess", board=["#1#"], mines_left=1, row=1, col=1),
        dict(event="input_sent", button="left", row=1, col=1),
    ]
    if terminal:
        events.extend([dict(event="finished", status="lost"), dict(event="waiting", status="lost")])
    return [json.dumps(x) for x in events]


def test_interrupted_duplicate_and_unmatched_inputs_cannot_make_a_loss():
    assert not list(attempts(game(False)))
    assert not list(attempts(game(False) + ['{"event":"resynced"}', game()[-2]]))
    wrong = game()
    wrong[3] = json.dumps(dict(event="input_sent", button="left", row=1, col=3))
    assert not list(attempts(wrong))
    assert not list(attempts(game(False) + ["not a log", game()[-2]]))
    assert len(list(attempts(game()))) == 1


def test_rebuild_treats_player_flags_as_unverified():
    board, cell = position("classic", False, dict(board=["F1#"], mines_left=0, row=1, col=3))
    assert cell == (0, 2) and board.mines_left == 1
    np.testing.assert_array_equal(board.cells, [[-1, 1, -1]])
    with pytest.raises(ValueError):
        position("classic", False, dict(board=["F1#"], mines_left=0, row=-1, col=3))


@pytest.mark.skipif(not native_ready(), reason="requires native endgame search")
def test_a_forced_loss_from_two_unknowns_is_an_optimal_tie(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(game() + game()), encoding="utf8")
    result = audit(tmp_path, extended=True)
    assert result["counts"] == dict(tie=1, duplicates=1)
    (case,) = result["observations"]
    assert case["worlds"] == 2
    assert case["original_wins"] == case["replayed_wins"] == case["optimal_wins"] == 1
    assert "board" not in case and "test.jsonl" not in str(result)
