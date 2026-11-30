"""Check released actions and all public guesses against the frozen evaluation snapshot."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from experiments import p0_validation
from ms.engine import EXPERT
from ms.eval import play_game
from ms.play_web import load_policy


def tracks(policy, seed):
    digest = sha256()
    original = policy.act

    def act(board):
        move = original(board)
        digest.update(board.cells.tobytes())
        digest.update(repr((move.kind, move.cells, move.p_mine)).encode())
        return move

    policy.act = act
    result = play_game(seed, policy, EXPERT)
    return (result.outcome, result.moves, digest.hexdigest())


def example(seed):
    os.environ.pop("MINESWIFT_ZOBRIST", None)
    before = tracks(p0_validation.make_policy(seed, strategy="distilled"), seed)
    after = tracks(load_policy(seed, strategy="distilled"), seed)
    os.environ["MINESWIFT_ZOBRIST"] = "1"
    optional = tracks(load_policy(seed, strategy="distilled"), seed)
    if not before == after == optional:
        raise AssertionError((seed, before, after, optional))
    return before


if __name__ == "__main__":
    base = 5850000
    with ProcessPoolExecutor(
        8,
        initializer=p0_validation.load_revision,
        initargs=(Path(".nexa/deep-frozen").resolve(), "verified"),
    ) as pool:
        rows = list(pool.map(example, range(base, base + 256), chunksize=2))
    report = dict(
        seed=base,
        games=len(rows),
        matching_games=len(rows),
        matched_moves=sum(r[1] for r in rows),
        digest=sha256("".join(r[2] for r in rows).encode()).hexdigest(),
    )
    Path("reports/deep_frozen_equivalence.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(report)
