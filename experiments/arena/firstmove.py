"""Train and validate fixed opening choices under different public protection rules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.engine import Config,Minefield,neighbour_ids
from ms.frontier import FrontierPolicy,native_player
from ms.topology import neighbourhood
from .compare import paired
from .shape_arena import CASES


PROFILES = {**CASES,"expert":("classic",16,30,99)}
BASE = 13_000_000
OPENINGS = {
    "random": None, "corner": (0,0), "center": (1000,1000),
    "1x1":(1,1),"2x2":(2,2),"3x3":(3,3),"4x4":(4,4),
    "1x2":(1,2),"2x3":(2,3),"3x4":(3,4),"4x3":(4,3),"3x5":(3,5),
}


def deals(spec,seed):
    # Coupling via a random priority permutation preserves the exact uniform
    # distribution for every protected set, even when the set sizes differ.
    _,rows,cols,_=spec
    n=rows*cols
    rng=np.random.default_rng([BASE,seed])
    loc=int(rng.integers(n))
    mirrors=int(rng.integers(4))
    first={}
    for name,offsets in OPENINGS.items():
        if offsets is None:
            first[name]=loc
        else:
            r,c=offsets
            r,c=min(r,(rows-1)//2),min(c,(cols-1)//2)
            if mirrors&1:r=rows-r-1
            if mirrors&2:c=cols-c-1
            first[name]=r*cols+c
    return first, rng.permutation(n)


def replay(spec,seed,layout,model):
    kind,rows,cols,mines=spec
    first,indices=layout
    position=Minefield(Config(rows,cols,mines),np.random.default_rng(0),offsets=neighbourhood(kind))
    mask=np.zeros(rows*cols,bool)
    mask[indices]=True
    position.load(mask)
    position.click(first)
    policy=FrontierPolicy(seed,rules=kind,deep=False,weights=model)
    while not (position.won or position.exploded):
        move=policy.act(position.board())
        if not move.cells: raise ValueError("inactive policy")
        for r,c in move.cells:
            i=r*cols+c
            if move.kind=="flag":
                if not mask[i]: raise ValueError("invalid flag")
                position.flag(i)
            elif position.click(i)=="boom" and move.kind!="guess":
                raise ValueError("invalid safe click")
    return int(position.won)


def batch(engine,spec,seeds,rule,actions,model):
    kind,rows,cols,total=spec
    adj=neighbour_ids(rows,cols,neighbourhood(kind))
    layouts=[]
    for seed in seeds:
        locations,priority=deals(spec,seed)
        for name in actions:
            start=locations[name]
            allowed=np.ones(rows*cols,bool)
            allowed[start]=False
            if rule=="zero":
                nb=adj[start]
                allowed[nb[nb>=0]]=False
            mines=priority[allowed[priority]][:total]
            layouts.append((start,mines.tolist()))
    records=engine.audit(layouts)
    output=[]
    for i,((status,_,_),adjusted,_) in enumerate(records):
        capped=int(status<0)
        if capped:
            status=adjusted=replay(spec,seeds[i//len(actions)],layouts[i],model)
        output.append((status,adjusted,capped))
    return np.asarray(output).reshape(len(seeds),len(actions),3)


def run(args):
    if not 1<=args.games<=24_000:
        raise ValueError("opening range exceeded")
    results={}
    stamp=dict(phase=args.phase,games=args.games,
               weights=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.main,args.shapes)])
    if args.out.exists():
        last=json.loads(args.out.read_bytes())
        if last["run"]!=stamp:
            raise ValueError("different settings")
        results=last["results"]
    with ThreadPoolExecutor(args.jobs) as pool:
        for profile in args.cases:
            spec=PROFILES[profile]
            kind,rows,cols,_=spec
            model=args.main if profile=="expert" else args.shapes
            engine=native_player(rows,cols,rules=kind,deep=False,weights=model)
            for index,rule in enumerate(("zero","single")):
                key=f"{profile}-{rule}"
                if key in results:
                    continue
                base=BASE+list(PROFILES).index(profile)*100_000+index*25_000
                if args.phase=="test":
                    base+=50_000
                task=range(base,base+args.games)
                actions=list(OPENINGS) if rule=="zero" else ["random","corner","1x1","3x3","center"]
                if args.phase=="test":
                    candidate=json.loads(args.plan.read_bytes())[key]
                    actions=list(dict.fromkeys(["random","corner","3x3",candidate]))
                t=perf_counter()
                jobs=[task[i:i+24] for i in range(0,len(task),24)]
                vectors=np.concatenate(list(pool.map(
                    lambda s:batch(engine,spec,s,rule,actions,model),jobs)))
                anchor=actions.index("3x3" if rule=="zero" else "corner")
                score={}
                for j,action in enumerate(actions):
                    wins,control,caps=vectors[:,j].T
                    diff=control-vectors[:,anchor,1]
                    score[action]=dict(wins=int(wins.sum()),mean=float(wins.mean()),
                        control=float(control.mean()),control_delta=float(diff.mean()),
                        paired_se=float(diff.std()/len(task)**.5),replays=int(caps.sum()),
                        vs_random=paired(wins==1,vectors[:,0,0]==1),
                        vs_anchor=paired(wins==1,vectors[:,anchor,0]==1))
                results[key]=dict(profile=spec,start=task.start,stop=task.stop,anchor=actions[anchor],scores=score)
                args.out.write_text(json.dumps(dict(run=stamp,results=results),indent=2),encoding="utf8")
                print(key,round(perf_counter()-t,1),"s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","test"))
    for name in ("main","shapes","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--plan",type=Path)
    p.add_argument("--cases",nargs="+",choices=PROFILES,default=[
        "small","beginner","intermediate","custom","orthogonal","hexagonal","triangular","expert"])
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--games",type=int,default=8192)
    run(p.parse_args())
