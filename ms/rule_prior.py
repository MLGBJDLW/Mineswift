"""Public rules for practical openings, masked observations, and no-guess generation."""
import numpy as np

from .board import Board, COVERED, FLAG, UNREADABLE
from .engine import Config, Minefield
from .endgame import _worlds
from .solver import BudgetExceeded, Inconsistent, Move, NEIGHBOURS, Solver


def declared_opening(port):
    """Use a public first-click declaration when a game exposes one."""
    labels={"zero":"zero","neighborhood":"zero","neighbourhood":"zero","3x3":"zero",
            "single":"single","cell":"single","random":"random"}
    value=getattr(port,"opening_rule",None)
    if value not in labels and getattr(port,"page",None) is not None:
        node=port.page.locator("[data-first-click-rule]")
        if node.count()==1:
            value=node.get_attribute("data-first-click-rule")
    if value in labels:
        return labels[value]
    if "arbiter" in getattr(port,"title","").casefold():
        return "single"
    return "random"


def practical_opening(board, rule, rng):
    legal = np.flatnonzero(board.covered())
    if rule == "random":
        return divmod(int(rng.choice(legal)),board.cols)
    if rule not in ("zero","single"):
        raise ValueError("unknown first-click rule")
    d = 3 if rule == "zero" else 0
    def distance(i):
        r,c = divmod(int(i),board.cols)
        return abs(min(r,board.rows-1-r)-min(d,(board.rows-1)//2)) + abs(min(c,board.cols-1-c)-min(d,(board.cols-1)//2))
    distances = np.array([distance(i) for i in legal])
    return divmod(int(rng.choice(legal[distances==distances.min()])),board.cols)


def masked_move(board, *, offsets=NEIGHBOURS, budgets=None, targets=None):
    """Intersect integer certificates on every feasible budget of a supermodel.

    An unreadable face contributes a latent mine bit. A missing digit contributes
    no equation. Visible neighboring digits still constrain this bit.
    """
    cells = board.cells.copy()
    allowed = cells == COVERED if targets is None else (cells == COVERED) & targets
    cells[cells == UNREADABLE] = COVERED
    solver = Solver(max_nodes=40_000,offsets=offsets)
    safe, mines = set(map(tuple,np.argwhere(allowed))),set(map(tuple,np.argwhere(allowed)))
    possible = False
    cache = {}
    for budget in ([board.mines_left] if budgets is None else budgets):
        nums, stats = {},{}
        try:
            solver.measure(Board(board.rows,board.cols,cells,int(budget)),stats,mine_counts=nums,
                           exact_only=True,component_cache=cache)
        except Inconsistent:
            continue
        except BudgetExceeded:
            return None
        possible=True
        safe.intersection_update(c for c,n in nums.items() if n==0)
        mines.intersection_update(c for c,n in nums.items() if n==stats["solutions"])
    if not possible:
        raise Inconsistent("no layout agrees with visible clues and possible mine totals")
    if safe:
        return Move("open",tuple(sorted(safe)),0.,"safe under every completion of the masked board")
    if mines:
        return Move("flag",tuple(sorted(mines)),1.,"mine under every completion of the masked board")
    return None


def generator_move(board, first, offsets=NEIGHBOURS, *, max_worlds=160):
    """Only a declared from-first-click logical-solvability guarantee warrants this filter."""
    if first is None or not 0 <= int(board.cells.flat[first]) <= len(offsets):
        return None
    hidden = tuple(map(int,np.flatnonzero(board.covered())))
    if not hidden or len(hidden)>48:
        return None
    solver = Solver(max_nodes=12000,offsets=offsets)
    stats = {}
    try:
        solver.measure(board,stats,exact_only=True)
        if stats["solutions"]>max_worlds:
            return None
        worlds=_worlds(board,hidden,stats["solutions"],24000,offsets=offsets)
    except BudgetExceeded:
        return None
    keep = []
    cfg = Config(board.rows,board.cols,board.mines_left+int(board.flags().sum()))
    field = Minefield(cfg,np.random.default_rng(0),offsets=offsets)
    for mask in worlds:
        layout = board.flags().ravel().copy()
        for j,c in enumerate(hidden):
            layout[c] = bool(mask & (1<<j))
        field.load(layout)
        field.visible.fill(COVERED)
        field.won = field.exploded = False
        field.click(first)
        ruled_out = False
        while not field.won:
            try:
                move = solver.deduce(field.board())
            except BudgetExceeded:
                # A search timeout supplies no evidence against this layout.
                break
            if move is None:
                ruled_out = True
                break
            if not move.cells:
                break
            for r,c in move.cells:
                i = r*board.cols+c
                if move.kind=="flag":
                    field.flag(i)
                else:
                    field.click(i)
        if not ruled_out:
            keep.append(mask)
    if not keep:
        return None
    for bit,kind in ((0,"open"),(1,"flag")):
        cells = tuple(divmod(c,board.cols) for j,c in enumerate(hidden) if all((w>>j)&1==bit for w in keep))
        if cells:
            return Move(kind,cells,float(bit),"all layouts solvable from the original opening agree")
    return None
