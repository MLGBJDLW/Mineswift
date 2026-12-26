"""Protocol boundaries and reproducible verification of the published controls."""

import json

import numpy as np
import pytest

from experiments.arena.build_frontier import SETTINGS, baseline, serialize
from experiments.arena.confirmation import CONFIRMATION, DEEP_REPLICATION
from experiments.arena.final_report import SKIP, UNKNOWN, comparison
from experiments.arena.protocol import HOLDOUT
from experiments.arena.protocol import test_range as original_range
from experiments.verify_frontier import compare_result, verify_file


def test_public_peers_use_disjoint_future_ranges_and_lossless_mirrors():
    from experiments.arena.final_report import peer_range
    from experiments.arena.public_peers import ALPHABET, mirror

    for name, (start, _) in HOLDOUT.items():
        extra = peer_range(name)
        assert extra.start == start + 600_000
        assert len(extra) == 32768
        assert DEEP_REPLICATION[name].stop <= extra.start < extra.stop <= CONFIRMATION[name].stop
    assert bytes(range(9)).translate(ALPHABET) == b"012345678"
    assert bytes([255]).translate(ALPHABET) == b"9"
    assert bytes([254]).translate(ALPHABET) == b"\xff"
    for tile in range(16 * 30):
        perm = mirror(tile)
        y, x = divmod(tile, 30)
        assert perm[tile] == min(y, 15 - y) * 30 + min(x, 29 - x)
        assert np.array_equal(perm[perm], np.arange(480))


def test_confirmatory_games_are_nested_without_overlapping_original_large_preset():
    assert sum(map(len, CONFIRMATION.values())) == 2_700_000
    assert sum(map(len, DEEP_REPLICATION.values())) == 300_000
    for name, (start, _) in HOLDOUT.items():
        deep = DEEP_REPLICATION[name]
        main = CONFIRMATION[name]
        assert start <= main.start <= deep.start < deep.stop <= main.stop == start + 1_000_000
        assert original_range(name, "large").stop <= start + 100_000 <= deep.start
    assert CONFIRMATION["modern"].start == 20_300_000


def test_unfinished_reference_is_counted_as_win_but_unmatched_boards_are_omitted():
    candidate = np.array([1, 1, 0, 0, 0, 1])
    opponent = np.array([0, 1, 1, UNKNOWN, SKIP, SKIP])
    result = comparison(candidate, opponent)
    assert result["pairs"] == 4
    assert result["candidate_wins"] == 2 and result["opponent_wins"] == 3
    assert result["opponent_unresolved_as_win"] == 1
    assert result["observed_only"]["pairs"] == 3
    assert result["observed_only"]["delta"] == 0
    with pytest.raises(ValueError):
        comparison(opponent, candidate)
    with pytest.raises(ValueError):
        comparison(candidate, np.full_like(opponent, SKIP))


def test_conditional_guess_counts_exclude_boards_that_finished_earlier():
    from experiments.arena.final_report import guess_table

    table = guess_table(np.array([1, 0, 0, 1, 1, 0]), np.array([0, 1, 2, 2, 4, 10]))
    assert table["terminal_groups"]["2"] == {"wins": 1, "games": 2}
    assert table["first_ten_guesses"]["1"] == {"reached": 5, "hit": 1, "survived": 4}
    assert table["first_ten_guesses"]["3"] == {"reached": 2, "hit": 0, "survived": 2}
    assert table["first_ten_guesses"]["10"]["hit"] == 1
    with pytest.raises(ValueError):
        guess_table(np.array([0]), np.array([0]))


def test_removing_refinement_recovers_the_same_neural_coefficients(tmp_path):
    original = {
        "schema": "mineswift-frontier-v1",
        "settings": {"worlds": 4096},
        "prior": {"nets": [[0.123, -0.456]]},
    }
    current = json.loads(json.dumps(original))
    current["settings"]["refinement"] = SETTINGS
    checkpoint = tmp_path / "full.json"
    checkpoint.write_bytes(serialize(current))
    prior = tmp_path / "prior.json"
    baseline(checkpoint, prior)
    assert prior.read_bytes() == serialize(original)
    assert json.loads(checkpoint.read_bytes()) == current


def test_replay_rejects_a_tampered_file_or_a_changed_outcome_count(tmp_path):
    from hashlib import sha256

    file = tmp_path / "games.csv.gz"
    file.write_bytes(b"aggregate")
    checksum = sha256(file.read_bytes()).hexdigest()
    assert verify_file(tmp_path, file.name, checksum) == file
    file.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_file(tmp_path, file.name, checksum)
    with pytest.raises(ValueError):
        compare_result(dict(wins=24), dict(wins=25))


def test_original_shard_is_checked_by_seed_even_when_win_totals_match(tmp_path, monkeypatch):
    import gzip
    from hashlib import sha256

    from experiments import verify_frontier as reader
    from experiments.arena.compare import adjust_holm
    from experiments.arena.final_report import summary

    monkeypatch.setattr(reader, "HOLDOUT", {"modern": (100, 4)})
    monkeypatch.setattr(reader, "PLAYERS", ("candidate", "hill", "pseq"))
    monkeypatch.setattr(
        reader, "test_range", lambda mode, name: range(100, 102 if name == "pseq" else 104)
    )
    data = {
        "candidate": np.array([1, 0, 0, 1]),
        "hill": np.array([1, 0, 1, 0]),
        "pseq": np.array([UNKNOWN, 1, SKIP, SKIP]),
    }
    pairs = {k: comparison(data["candidate"], data[k]) for k in ("hill", "pseq")}
    pairs["pseq"]["completed_only"] = pairs["pseq"].pop("observed_only")
    adjust_holm(list(pairs.values()))
    path = tmp_path / "archive.csv.gz"
    path.write_bytes(
        gzip.compress(
            b"protocol,seed,candidate,hill,pseq,guesses\n"
            b"modern,100,1,1,-1,3\nmodern,101,0,0,1,1\nmodern,102,0,1,,1\nmodern,103,1,0,,2\n"
        )
    )
    players = {k: summary(x[x != SKIP]) for k, x in data.items()}
    first = {
        "manifest": {"freeze": {"weights": "mock-checkpoint"}},
        "trace": path.name,
        "trace_sha256": sha256(path.read_bytes()).hexdigest(),
        "groups": {"modern": {"players": players, "paired": pairs}},
    }
    saved = tmp_path / "original.json"
    saved.write_text(json.dumps(first), encoding="utf8")
    report = dict(
        registered=saved.name,
        registered_sha256=sha256(saved.read_bytes()).hexdigest(),
        freeze={"control": "mock-checkpoint"},
    )
    reader.check_registered(tmp_path, report, {"modern": data})
    data["hill"][[0, 1]] = data["hill"][[1, 0]]
    with pytest.raises(ValueError, match="original outcome"):
        reader.check_registered(tmp_path, report, {"modern": data})
