"""Generate independent paired boards and verify third-party click traces."""

import argparse
from pathlib import Path

import numpy as np

from ms.engine import EXPERT, Minefield
from ms.opening import first_cell

PROTOCOLS = {
    "modern": ("near-corner-3", "zero"),
    "classic": ("corner", "single"),
    "random": ("random", "zero"),
}


def deal(seed, protocol, cfg=EXPERT):
    opening, rule = PROTOCOLS[protocol]
    field = Minefield(cfg, np.random.default_rng(seed * 1_000_003 + 7), first_click_rule=rule)
    first = first_cell(cfg, seed, opening)
    field.click(first)
    return field, first


def generate(seeds, protocol, stream):
    for seed in seeds:
        field, first = deal(seed, protocol)
        print(seed, field.cfg.cols, field.cfg.rows, first, *np.flatnonzero(field.mines),
              sep=",", file=stream)


def verify(seeds, protocol, stream, output):
    """Only accept full ordered traces matching the reference simulator."""
    n = 0
    for seed, line in zip(seeds, stream, strict=True):
        key, label, count, trace = line.strip().split(",")
        moves = list(map(int, trace.split()))
        field, first = deal(seed, protocol)
        if int(key) != seed or moves[0] != first or not 0 <= int(count) < len(moves):
            raise ValueError(f"unexpected record on {seed}")
        for move in moves[1:]:
            if not 0 <= move < field.n or field.click(move) == "noop":
                raise ValueError(f"invalid move on {seed}")
        if not (field.won and label == "win" or field.exploded and label in {"guess", "logic"}):
            raise ValueError(f"invalid result on {seed}")
        print(seed, label, count, sep=",", file=output)
        n += 1
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=PROTOCOLS)
    parser.add_argument("first", type=int)
    parser.add_argument("games", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    seeds = range(args.first, args.first + args.games)
    with args.out.open("w", encoding="ascii") as f:
        if args.verify:
            with args.verify.open(encoding="ascii") as trace:
                print("Verified games", verify(seeds, args.protocol, trace, f))
        else:
            generate(seeds, args.protocol, f)
