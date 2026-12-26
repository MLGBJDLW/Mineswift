"""Training on different game sizes and on orthogonal and polygon neighborhoods."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ms.engine import Config, Minefield
from ms.frontier import adjacency
from ms.native import core
from ms.topology import POLYGONS, neighbourhood
from .collect import save


def profiles():
    # Rotate both the offsets and the size within a rule family. Every
    # profile uses its own graph in the simulator and for public reasoning.
    families = [
        (["classic"],[(9,9,10),(16,16,40),(8,8,10),(12,20,45),(16,16,52)]),
        (["orthogonal"],[(9,9,10),(12,16,25),(10,14,21),(16,16,40),(9,12,20)]),
        ([k for k,v in POLYGONS.items() if v.hexagon],
         [(9,9,10),(9,14,25),(12,16,32),(16,16,40),(11,18,40)]),
        ([k for k,v in POLYGONS.items() if not v.hexagon],
         [(8,10,10),(9,14,23),(10,16,23),(10,14,28),(9,14,18)]),
    ]
    return [(rules[i%len(rules)],*sizes[i%len(sizes)]) for i in range(20)
            for rules,sizes in families]


def position(spec,seed):
    kind,rows,cols,mines = spec
    rng=np.random.default_rng(seed)
    mode="single" if seed%4==0 else "zero"
    field=Minefield(Config(rows,cols,mines),rng,offsets=neighbourhood(kind),first_click_rule=mode)
    first = int(rng.integers(rows*cols))
    if seed%3==1:
        r,c = (0,0) if mode=="single" else (2,2)
        first = (r if rng.integers(2) else rows-r-1)*cols+(c if rng.integers(2) else cols-c-1)
    field.click(first)
    return field,first


def batch(seeds,spec,engine,args):
    deals=[]
    for seed in seeds:
        field,start=position(spec,seed)
        deals.append((start,np.flatnonzero(field.mines).tolist(),seed^0x57902D3C78B4F521))
    samples=engine.collect(deals,args.draws,args.arms,5 if args.prior else 1)
    return [(s,item) for s,item in zip(seeds,samples,strict=True) if item is not None]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    if not (9_000_000<=args.first<args.first+args.games<=10_000_000 and args.games%args.chunk==0):
        raise ValueError("reserve whole training shards below 10M")
    args.out.mkdir(parents=True,exist_ok=True)
    binary=Path(getattr(core,"_mineswift_core",core).__file__)
    code=Path(__file__)
    suite=profiles()
    spec = dict(first=args.first,games=args.games,draws=args.draws,arms=args.arms,
                strength=1,profiles=suite,chunk=args.chunk,features=core.Frontier.features(),
                metrics=core.Frontier.metrics(),native=digest(binary),code=digest(code),
                topology=digest(code.parents[2]/"ms/topology.py"))
    prior=None
    if args.prior:
        prior=json.loads(args.prior.read_bytes())
        if prior["features"]!=spec["features"] or args.draws%6:
            raise ValueError("paired teacher requires compatible features and draws divisible by six")
        spec.update(strength=5,prior=digest(args.prior))
    signature=args.out/"config.json"
    stamp=json.dumps(spec,indent=2)
    if signature.exists() and signature.read_text(encoding="utf8")!=stamp:
        raise ValueError("different teacher or settings")
    signature.write_text(stamp,encoding="utf8")
    with ThreadPoolExecutor(args.jobs) as pool:
        for i,start in enumerate(range(args.first,args.first+args.games,args.chunk)):
            stop=start+args.chunk
            path=args.out/f"{start:08d}-{stop:08d}.npz"
            if path.exists() or (args.parts and i>=args.parts):
                continue
            rules,rows,cols,_=profile=suite[i%len(suite)]
            engine=core.Frontier(rows,cols,**adjacency(rows,cols,rules))
            if prior is not None:
                engine.set_model(prior["mean"],prior["std"],prior["nets"])
            groups=[range(s,min(s+4,stop)) for s in range(start,stop,4)]
            t=time.perf_counter()
            examples=[e for result in pool.map(lambda group:batch(group,profile,engine,args),groups)
                      for e in result]
            actions,limits=save(path,examples)
            print(stop,rules,len(examples),actions,"dropped",limits,
                  round(time.perf_counter()-t,2),"s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--first",type=int,default=9_000_000)
    p.add_argument("--games",type=int,default=120_000)
    p.add_argument("--draws",type=int,default=64)
    p.add_argument("--arms",type=int,default=5)
    p.add_argument("--chunk",type=int,default=250)
    p.add_argument("--parts",type=int)
    p.add_argument("--prior",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    run(p.parse_args())
