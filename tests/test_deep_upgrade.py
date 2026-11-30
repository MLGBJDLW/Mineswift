from itertools import combinations
from math import comb, log2
import numpy as np
import pytest
from ms.board import Board, COVERED, FLAG, UNREADABLE
from ms.solver import (
    Constraint,
    NEIGHBOURS,
    ORTHOGONAL,
    Solver,
    enumerate_group,
    simplify,
)
from ms.endgame import _observations, _worlds
from ms.world_partitions import WorldPartitions
from ms.decomposition import compile_factor
from ms.rule_prior import generator_move, masked_move, practical_opening


def row(values, mines):
    return Board(1, len(values), np.array([values], dtype=np.int8), mines)


def test_linear_pins_and_separator_unranking_preserve_every_layout():
    # The sum/difference of the three rows forces variable zero, without a subset.
    g = [Constraint((0, 1), 1), Constraint((1, 2, 3), 1), Constraint((0, 2, 3), 2)]
    assert Constraint((0,), 1) in simplify(g)
    g = [Constraint((2 * j, 2 * j + 1, 2 * j + 2), 1) for j in range(8)]
    expected = []
    ref = enumerate_group(g, None, on_solution=expected.append)
    cells, hits, hist, unrank = compile_factor(g, 17, [50000])
    assert (cells, hits, hist) == ref[:3]
    assert sorted(unrank(k, t) for k, n in hist.items() for t in range(n)) == sorted(
        expected
    )


@pytest.mark.parametrize("offsets", [NEIGHBOURS, ORTHOGONAL])
def test_public_coupling_matches_cartesian_tree_without_revealing_pocket_counts(
    offsets,
):
    from ms.coupled_search import coupled_choice

    b = row([COVERED, COVERED, FLAG, COVERED, COVERED, COVERED], 2)
    hidden = tuple(map(int, np.flatnonzero(b.covered())))
    worlds = _worlds(b, hidden, comb(len(hidden), 2), 10000, offsets=offsets)
    tree = WorldPartitions(b, hidden, worlds, 1000000, offsets=offsets)
    values = [tree.click(i, tree.all) for i in range(len(hidden))]
    for i, c in enumerate(hidden):
        pick, original, wins, n = coupled_choice(b, c, offsets, work=1000000)
        assert (original, wins, n) == (values[i], max(values), len(worlds))
        assert values[hidden.index(pick)] == wins


def test_masked_oracle_intersects_budgets_and_never_targets_unknown_or_a_human_flag():
    b = row([0, COVERED, UNREADABLE, COVERED, COVERED], 1)
    move = masked_move(b, budgets=[1, 2])
    assert move.kind == "open" and move.cells == ((0, 1),)
    assert masked_move(row([COVERED, UNREADABLE, COVERED], 1), budgets=[0, 1]) is None
    # Unknown physical flags can add to the set of outstanding mine budgets.
    assert masked_move(row([COVERED, UNREADABLE], 0), budgets=range(2)) is None


def test_practical_openings_and_no_guess_abstention():
    b = Board(16, 30, np.full((16, 30), COVERED, np.int8), 99)
    for rule, d in (("zero", 3), ("single", 0)):
        r, c = practical_opening(b, rule, np.random.default_rng(15))
        assert (min(r, 15 - r), min(c, 29 - c)) == (d, d)
    assert generator_move(row([COVERED, 1, COVERED], 1), 1) is None
    assert generator_move(row([COVERED, 1, COVERED], 1), None) is None


def test_conditional_features_match_exhaustive_digits_and_network_reflections():
    torch = pytest.importorskip("torch")
    from ms.counterfactual import ConditionalActor, public_features
    from ms.belief_rl import batch_inputs

    b = Board(
        2,
        4,
        np.array(
            [[COVERED, 1, COVERED, COVERED], [COVERED, COVERED, COVERED, COVERED]],
            np.int8,
        ),
        2,
    )
    for offsets in (NEIGHBOURS, ORTHOGONAL):
        stats = {}
        belief, _ = Solver(max_nodes=None, offsets=offsets).measure(b, stats)
        obs = public_features(b, belief, stats["solutions"], offsets=offsets)
        hidden = tuple(map(int, np.flatnonzero(b.covered())))
        worlds = _worlds(b, hidden, stats["solutions"], 10000, offsets=offsets)
        observations = _observations(b, hidden, worlds, offsets=offsets)
        for j, c in enumerate(hidden):
            ds = [
                sum(((p >> j) & 1) << i for i, p in enumerate(o[j][1]))
                for w, o in zip(worlds, observations)
                if not w & (1 << j)
            ]
            pzero = ds.count(0) / len(worlds)
            entropy = -sum(
                (ds.count(d) / len(ds)) * log2(ds.count(d) / len(ds)) for d in set(ds)
            ) / log2(len(offsets) + 1)
            assert obs.planes[2].flat[c] == pytest.approx(pzero)
            assert obs.planes[4].flat[c] == pytest.approx(entropy, abs=1e-6)
        net = ConditionalActor().eval()
        tokens, features = batch_inputs([obs])
        with torch.no_grad():
            a = net.log_win(tokens, features).reshape(1, *b.cells.shape)
            bflip = (
                net.log_win(tokens.flip((-1,)), features.flip((-1,)))
                .reshape_as(a)
                .flip((-1,))
            )
            torch.testing.assert_close(a, bflip)


def test_native_matches_reference_beyond_64_worlds_and_arbitrary_precision(monkeypatch):
    core = pytest.importorskip("_mineswift_core")
    import ms.endgame as eg
    import ms.world_partitions as wp
    from ms.solver import count_group_dp

    group = [Constraint(tuple(range(70)), 35)]
    cells, hits, hist, _, _, pick = count_group_dp(
        group, 10, max_states=6000, sampler=True
    )
    assert hist == {35: comb(70, 35)} and hits[-1][35] == comb(69, 34)
    assert pick(35, comb(70, 35) - 1).bit_count() == 35
    b = row([COVERED] * 9, 3)
    hidden = tuple(range(9))
    worlds = [sum(1 << i for i in g) for g in combinations(hidden, 3)]
    native = wp.WorldPartitions(b, hidden, worlds, 5000000)
    rows = eg._observations(b, hidden, worlds)
    monkeypatch.setattr(eg, "core", None)
    monkeypatch.setattr(wp, "core", None)
    ref = wp.WorldPartitions(b, hidden, worlds, 5000000)
    assert rows == eg._observations(b, hidden, worlds)
    assert native.safe == ref.safe and [tuple(g) for g in native.groups] == ref.groups
    assert native.compare(3, hidden) == ref.compare(3, hidden)
    alternate = core.Partitions(native.safe, native.groups, True)
    conventional = core.Partitions(native.safe, native.groups)
    for feasible in (native.all, native.safe[2], native.safe[3] & native.safe[7]):
        assert alternate.compare(3, hidden, feasible, 5000000) == conventional.compare(
            3, hidden, feasible, 5000000
        )
        assert alternate.plans() == conventional.plans()


def test_a_shared_proven_flag_can_pay_for_two_otherwise_break_even_chords():
    from ms.chording import joint_chord, cursor_route
    from math import dist

    logical = np.array([[0, 1, 1, 1, 0], [0, 1, FLAG, 1, 0], [0, 1, 1, 1, 0]], np.int8)
    safe = ((0, 0), (2, 0), (0, 4), (2, 4))
    for p in safe:
        logical[p] = COVERED
    physical = logical.copy()
    physical[1, 2] = COVERED
    assert joint_chord(
        Board(3, 5, logical, 0), Board(3, 5, physical, 1), safe, 1, 1
    ) == ("flag", (1, 2), ())
    route = cursor_route(safe, (2, 4))

    def length(points):
        return sum(dist(a, b) for a, b in zip([(2, 4), *points], points))

    assert set(route) == set(safe) and length(route) < length(sorted(safe))


def test_counter_requires_a_unique_flag_allocation():
    from ms.desktop_grid import forced_flag_clusters

    a, b, c, d = (0, 0), (0, 1), (1, 0), (1, 1)
    signatures = {a: b"same", b: b"same", c: b"other"}
    assert forced_flag_clusters([a, b, c, d], signatures, 3) == {a, b}
    assert not forced_flag_clusters([a, b, c, d], signatures, 2)


def test_spectral_fallback_rejects_subharmonics_without_grid_boundaries():
    from ms.desktop_grid import spectral_shape
    from pathlib import Path
    from PIL import Image
    import cv2

    with Image.open(
        Path(__file__).with_name("fixtures") / "caldera-clean-16.png"
    ) as im:
        img = np.array(im.convert("RGB"))
    # A low-frequency lighting pattern should not be mistaken for 4 x 5 cells.
    h, w = img.shape[:2]
    yy, xx = np.indices((h, w))
    light = (18 * np.sin(2 * np.pi * xx * 5 / w) + 18 * np.sin(2 * np.pi * yy * 4 / h))[
        ..., None
    ]
    warped = cv2.resize(
        np.clip(img.astype(float) + light, 0, 255).astype(np.uint8), (246, 205)
    )
    assert spectral_shape(warped, (4, 5)) is None
