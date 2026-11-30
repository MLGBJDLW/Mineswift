"""A public observation tree over geometrically separated pockets sharing a mine budget."""
from collections import Counter
from functools import lru_cache
from .solver import BudgetExceeded, Constraint, Inconsistent, _nbrs, components, convolve, enumerate_group, raw_constraints
from .endgame import _observations


def coupled_choice(board, incumbent, offsets, *, max_cells=72, max_local=96, work=12000):
    covered = {int(i) for i in board.covered().ravel().nonzero()[0]}
    if len(covered) > max_cells:
        return None
    clues, _, _ = raw_constraints(board, strict=True, offsets=offsets)
    # Unopened neighbors can interact on a future reveal. Existing digits may
    # link otherwise separate pockets. Include both in the dependency graph.
    links = [Constraint(tuple(sorted({i} | {r*board.cols+c for r,c in _nbrs(
        board.rows,board.cols,*divmod(i,board.cols),offsets) if r*board.cols+c in covered})),0) for i in covered]
    pockets = components(links + clues)
    if not 2 <= len(pockets) <= 12:
        return None
    spaces, counts, actions = [], [], []
    for j,pocket in enumerate(pockets):
        cells = sorted({c for q in pocket for c in q.cells})
        if len(cells)>24:
            return None
        local = [q for q in clues if q.cells[0] in cells]
        outside = sorted(set(cells) - {c for q in local for c in q.cells})
        worlds = []
        def save(mask):
            if len(worlds) >= max_local:
                raise BudgetExceeded
            worlds.append(mask)
        # Free cells contribute all combinations, including the empty one.
        if local:
            known,_,_,_,_ = enumerate_group(local,4000,on_solution=save)
        else:
            known,worlds = [],[0]
        if len(worlds)*(1<<len(outside)) > max_local:
            return None
        idx = {c:i for i,c in enumerate(cells)}
        base = [sum(1<<idx[c] for i,c in enumerate(known) if m & (1<<i)) for m in worlds]
        worlds = [b | sum(1<<idx[c] for i,c in enumerate(outside) if m & (1<<i)) for b in base for m in range(1<<len(outside))]
        observations = _observations(board,tuple(cells),worlds,offsets=offsets)
        counts.append([m.bit_count() for m in worlds])
        spaces.append((1<<len(worlds))-1)
        for i,c in enumerate(cells):
            groups = {}
            for w,mask in enumerate(worlds):
                if not mask & (1<<i):
                    key = observations[w][i]
                    groups[key] = groups.get(key,0) | (1<<w)
            actions.append((c,j,tuple(groups.values())))
    if all(len(set(k)) == 1 for k in counts):
        return None
    @lru_cache(None)
    def histogram(j,mask):
        return Counter(k for w,k in enumerate(counts[j]) if mask & (1<<w))
    @lru_cache(None)
    def mass(state):
        dist = {0:1}
        for j,mask in enumerate(state):
            dist = convolve(dist,histogram(j,mask),board.mines_left)
        return dist.get(board.mines_left,0)
    def children(state,action):
        nonlocal work
        _,j,groups = action
        work -= 1+len(groups)
        if work<0:
            raise BudgetExceeded
        out = []
        for group in groups:
            mask = state[j] & group
            if mask:
                child = (*state[:j],mask,*state[j+1:])
                n = mass(child)
                if n:
                    out.append((n,child))
        return out
    @lru_cache(None)
    def value(state):
        n = mass(state)
        if n<=1:
            return n
        choice = 1
        for a in actions:
            parts = children(state,a)
            if len(parts)<2:
                continue
            upper = sum(size for size,_ in parts)
            if upper>choice:
                choice=max(choice,sum(value(child) for _,child in parts))
            if upper==n:
                break
        return choice
    root = tuple(spaces)
    original = next(a for a in actions if a[0]==incumbent)
    n = mass(root)
    if not n:
        raise Inconsistent("empty coupled posterior")
    best = incumbent
    initial = wins = sum(value(s) for _,s in children(root,original))
    for a in actions:
        if a==original:
            continue
        parts = children(root,a)
        if sum(size for size,_ in parts)>wins:
            score=sum(value(s) for _,s in parts)
            if score>wins:
                best,wins=a[0],score
    return best, initial, wins, n
