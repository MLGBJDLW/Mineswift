"""Physical row/column coordinates for staggered hexagons and alternating triangles."""

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class PolygonAxes:
    hexagon: bool
    columns: bool = False
    phase: int = 0

    def axes(self, a, b):
        return (b, a) if self.columns else (a, b)

    def location(self, r, c):
        """Physical center in units of each axis' grid spacing."""
        r, c = self.axes(r, c)
        if self.hexagon:
            return self.axes(c + 0.5 + 0.5 * ((r + self.phase) % 2), r + 2 / 3)
        return self.axes(c + 1, r + (1 / 3 if (r + c + self.phase) % 2 else 2 / 3))


POLYGONS = {
    "hexagonal": PolygonAxes(True),
    "triangular": PolygonAxes(False),
    "hexagonal-even-r": PolygonAxes(True, phase=1),
    "hexagonal-odd-q": PolygonAxes(True, columns=True),
    "hexagonal-even-q": PolygonAxes(True, columns=True, phase=1),
    "triangular-down": PolygonAxes(False, phase=1),
    "triangular-left": PolygonAxes(False, columns=True),
    "triangular-right": PolygonAxes(False, columns=True, phase=1),
}
RULES = ("classic", "orthogonal", *POLYGONS)


class Alternating:
    def __init__(self, kind):
        self.kind = kind

    def __len__(self):
        return 6 if POLYGONS[self.kind].hexagon else 12

    def at(self, r, c):
        return _offsets(self.kind, r % 2, c % 2)


def vertices(r, c):
    if (r + c) % 2 == 0:
        return {(r, c + 1), (r + 1, c), (r + 1, c + 2)}
    return {(r, c), (r, c + 2), (r + 1, c + 1)}


@lru_cache(32)
def _offsets(kind, r, c):
    spec = POLYGONS[kind]
    r, c = spec.axes(r, c)
    if spec.hexagon:
        a = (r + spec.phase) % 2 - 1
        return tuple(
            spec.axes(dr, dc)
            for dr, dc in ((0, -1), (0, 1), (-1, a), (-1, a + 1), (1, a), (1, a + 1))
        )
    c += spec.phase
    face = vertices(r, c)
    return tuple(
        spec.axes(dr, dc)
        for dr in (-1, 0, 1)
        for dc in range(-2, 3)
        if (dr or dc) and face & vertices(r + dr, c + dc)
    )


@lru_cache(maxsize=len(RULES))
def neighbourhood(kind):
    from .solver import NEIGHBOURS, ORTHOGONAL

    if kind in POLYGONS:
        return Alternating(kind)
    return {"classic": NEIGHBOURS, "orthogonal": ORTHOGONAL}[kind]
