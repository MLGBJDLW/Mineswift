"""Protocol integrity and benchmark math without reading any reserved result."""

from math import comb, isclose

import numpy as np
import pytest

from experiments.arena.compare import PLAYERS, adjust_holm, exact_p, paired, wilson
from experiments.arena.protocol import HOLDOUT, deep_reference_range, extension_range
from experiments.arena.protocol import test_range as primary_range


def test_fixed_pools_are_disjoint_and_all_players_share_the_same_prefix():
    intervals = []
    for mode, (start, count) in HOLDOUT.items():
        primary = primary_range(mode, "candidate")
        assert primary == range(start, start + count) and start >= 20_000_000
        extra = extension_range(mode, "candidate")
        assert primary.stop == extra.start and len(primary) + len(extra) == 1_000_000
        assert primary == primary_range(mode, "hill") and extra == extension_range(mode, "hill")
        more = deep_reference_range(mode)
        assert more.start == primary_range(mode, "large").stop and more.stop <= primary.stop
        for player in PLAYERS:
            group = primary_range(mode, player)
            assert group.start == start and group.stop <= primary.stop
        intervals.append((start, extra.stop))
    intervals.sort()
    assert all(b <= c for (_, b), (c, _) in zip(intervals, intervals[1:]))


def test_exact_discordant_pair_test_agrees_with_enumerated_coin_tosses():
    for n in range(46):
        for i in range(n + 1):
            exact = min(1.0, sum(comb(n, j) for j in range(min(i, n - i) + 1)) * 2 / 2**n)
            p, log = exact_p(i, n - i)
            assert isclose(p, exact, abs_tol=1.0e-13)
            assert isclose(10**log, exact, abs_tol=1.0e-13)
    p, log = exact_p(0, 20000)
    assert p == 0.0 and np.isfinite(log) and log < -6000.0


def test_both_won_and_both_lost_are_not_counted_as_disagreements():
    stats = paired([1, 0, 0, 1, 1], [1, 0, 1, 0, 0])
    assert stats["candidate_only"] == 2 and stats["opponent_only"] == 1
    assert stats["delta"] == 0.2
    with pytest.raises(ValueError):
        paired([True], [True, False])
    assert 0 <= wilson(0, 20)[0] < 1.0e-12 and wilson(20, 20)[1] > 1.0 - 1.0e-12


def test_holm_uses_monotone_sorted_order_and_direction():
    rows = [dict(p=p, delta=d) for p, d in ((0.8, 0.1), (0.002, 0.1), (0.003, -0.1), (0.0019, 0.1))]
    adjust_holm(rows)
    assert [row["holm_p"] for row in rows] == pytest.approx([0.8, 0.0076, 0.0076, 0.0076])
    assert [row["positive_at_family_1pct"] for row in rows] == [False, True, False, True]
