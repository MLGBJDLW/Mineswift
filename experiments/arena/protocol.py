"""Reserved once, before model development. Half-open ranges, no skipped boards."""

# Training / development, including third party interoperability tests, stay below 20M.
# Use the prefix for nested comparisons so all opponents receive exactly the same deals.
HOLDOUT = {
    "modern": (20_000_000, 1_000_000),
    "classic": (21_000_000, 500_000),
    "random": (22_000_000, 100_000),
}
HILL_COMMIT = "b8454bff02857c9a97541479bd4660f16d295920"
GAMES = {"hill": 1_000_000, "large": 32_768, "distilled": 100_000, "candidate": 1_000_000}
# Additional C++ comparison. Same prefix, official automatic setting.
GAMES["pseq"] = 32_768
GAMES["logg"] = 100_000
# Independent Python solver with its complete next-move calculation enabled.
GAMES["groups"] = 16_384
# Pretrained convolutional and double-Q expert models. Same dealt first cell.
GAMES["cnn"] = 16_384
GAMES["ddqn"] = 16_384


def test_range(protocol, player):
    start, n = HOLDOUT[protocol]
    return range(start, start + min(n, GAMES[player]))


def extension_range(protocol, player):
    """Supplementary, disjoint games for the equal-size comparison with Hill.

    The original 1.6M protocol and its family of tests stay fixed. This
    extension fills the shorter two strata to 1M each, without changing
    any original deal or training on the outcomes.
    """
    if player not in ("hill", "candidate"):
        raise ValueError("extension is for the primary public solver only")
    seeds = test_range(protocol, player)
    return range(seeds.stop, seeds.start + 1_000_000)


def deep_reference_range(protocol):
    """Additional games for the computationally intensive large preset."""
    first = test_range(protocol, "large")
    return range(first.stop, first.start + 100_000)
