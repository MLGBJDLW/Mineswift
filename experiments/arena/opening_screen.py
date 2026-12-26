"""Prespecified opening alternatives before a website's protection is known."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json

import numpy as np

from ms.engine import EXPERT, Minefield
from ms.frontier import FrontierPolicy, native_player
from ms.opening import first_cell
from .compare import paired


def deal(seed, rule, opening):
    f = Minefield(EXPERT,np.random.default_rng(seed*1_000_003+7),first_click_rule=rule)
    first = first_cell(EXPERT,seed,opening)
    f.click(first)
    return f,first


def repeat(seed,rule,opening,weights):
    player=FrontierPolicy(seed,deep=False,weights=weights)
    f,_=deal(seed,rule,opening)
    while not (f.won or f.exploded):
        move=player.act(f.board())
        if not move.cells:
            raise ValueError("no progress")
        for r,c in move.cells:
            i=r*30+c
            if move.kind=="flag":
                if not f.mines[i]: raise ValueError("wrong flag")
                f.flag(i)
            elif f.click(i)=="boom" and move.kind!="guess":
                raise ValueError("wrong proof")
    return int(f.won)


def batch(player, seeds, rule, opening, weights):
    layouts=[]
    for seed in seeds:
        f,first=deal(seed,rule,opening)
        layouts.append((first,np.flatnonzero(f.mines).tolist()))
    return [value if value>=0 else repeat(seed,rule,opening,weights)
            for seed,(value,_,_) in zip(seeds,player.play(layouts),strict=True)]


def study(args):
    engine=native_player(16,30,deep=False,weights=args.model)
    result=dict(weights=hashlib.sha256(args.model.read_bytes()).hexdigest(),step="frontier-fast",outcomes={})
    with ThreadPoolExecutor(args.jobs) as pool:
        for j,rule in enumerate(("zero","single")):
            base=8_800_000+100_000*j
            trials={}
            results={}
            for name in ("random","corner","near-corner-3"):
                jobs=[range(base+i,base+min(i+32,args.games)) for i in range(0,args.games,32)]
                answers=pool.map(lambda s: batch(engine,s,rule,name,args.model),jobs)
                trials[name]=np.array([bool(v) for group in answers for v in group])
                results[name]=paired(trials[name],trials["random"])
                print(rule,name,results[name]["candidate_wins"],args.games,flush=True)
            result["outcomes"][rule]=dict(start=base,compared_with_random=results,
                                          near_vs_corner=paired(trials["near-corner-3"],trials["corner"]))
            args.out.write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--games",type=int,default=50000)
    p.add_argument("--jobs",type=int,default=3)
    study(p.parse_args())
