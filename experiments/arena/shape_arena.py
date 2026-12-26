"""Matched tests for board sizes and neighbor rules beyond standard expert."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.frontier import FrontierPolicy, native_player
from ms.native import core
from ms.play_web import load_policy
from ms.topology import POLYGONS
from .compare import paired
from .variants import position

CASES = {
    "beginner": ("classic",9,9,10),
    "intermediate": ("classic",16,16,40),
    "orthogonal": ("orthogonal",12,16,28),
    **{key:(key,9,14,25 if spec.hexagon else 19) for key,spec in POLYGONS.items()},
    "small":("classic",8,8,10),
    "custom":("classic",12,20,42),
    "portrait":("classic",30,16,99),
    "large":("classic",24,32,132),
}
PRIMARY=tuple(CASES)[:11]


def seed_range(name,phase):
    n = list(CASES).index(name)
    start = {"dev":11_000_000, "test":12_000_000, "pilot":10_000_000}[phase]+n*50_000
    size = (8192 if name in ("beginner","intermediate") else 4096)
    if name in ("large","portrait"):
        size = 1024
    if phase=="dev":
        size//=4
    if phase=="pilot":
        size=32
    return range(start,start+size)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(name,seed,weights=None,fast=False,expected=None):
    spec=CASES[name]
    field,_=position(spec,seed)
    policy = (load_policy(seed,spec[0],strategy="distilled") if weights is None
              else FrontierPolicy(seed,deep=not fast,weights=weights,rules=spec[0]))
    guesses=[]
    while not (field.won or field.exploded):
        move=policy.act(field.board())
        if move.kind not in ("open","flag","guess") or not move.cells:
            raise AssertionError(f"no move on {name} {seed}")
        for r,c in move.cells:
            j=int(r*field.cfg.cols+c)
            if move.kind=="guess":
                guesses.append(j)
                if field.click(j)=="noop":
                    raise AssertionError("invalid guess")
            elif move.kind=="flag":
                if not field.mines[j]:
                    raise AssertionError(f"untrue mine certificate {seed}")
                field.flag(j)
            elif field.click(j)=="boom":
                raise AssertionError(f"incorrect safe certificate {seed}")
    state=(int(field.won),guesses,policy.proved if weights else 0)
    if expected is not None and (state!=expected or policy.fallbacks):
        raise AssertionError(f"application replay of {name} {seed} differs: {state}, {expected}")
    return state,getattr(policy,"fallbacks",0)


@lru_cache(4)
def engine(name,weights,fast):
    rules,rows,cols,_=CASES[name]
    return native_player(rows,cols,rules=rules,deep=not fast,weights=weights)


def batch(task):
    name,seeds,weights,fast=task
    if not weights:
        return [(s,reference(name,s)[0][0],0,0,0) for s in seeds]
    cases=[]
    for seed in seeds:
        field,first=position(CASES[name],seed)
        cases.append((first,np.flatnonzero(field.mines).tolist()))
    results=engine(name,weights,fast).play(cases)
    rows=[]
    for seed,result in zip(seeds,results,strict=True):
        limited=result[0]<0
        audit=seed%64==0
        fallbacks=0
        if limited or audit:
            result,fallbacks=reference(name,seed,weights,fast,None if limited else result)
        rows.append((seed,result[0],int(limited),int(audit or limited),fallbacks))
    return rows


def validate(path,seeds):
    data=np.loadtxt(path,delimiter=",",dtype=np.int64,ndmin=2)
    if (data.shape!=(len(seeds),5) or not np.array_equal(data[:,0],np.asarray(seeds))
            or np.any((data[:,1]<0)|(data[:,1]>1))):
        raise ValueError("incomplete, overlapping or invalid game results")
    return data


def run(args):
    root=args.folder/args.phase
    target=root/args.tag
    target.mkdir(parents=True,exist_ok=True)
    if not args.weights and args.tag!="baseline":
        raise ValueError("only baseline runs may omit the model")
    native=Path(getattr(core,"_mineswift_core",core).__file__)
    signature=dict(weights=digest(args.weights) if args.weights else None,fast=args.fast,
                   binary=digest(native),program=digest(Path(__file__)),
                   positions=digest(Path(__file__).with_name("variants.py")),numpy=np.__version__)
    saved=target/"configuration.json"
    if saved.exists() and json.loads(saved.read_bytes())!=signature:
        raise ValueError("run would mix different settings")
    saved.write_text(json.dumps(signature,indent=2),encoding="utf8")
    with ProcessPoolExecutor(args.jobs) as pool:
        for name in args.cases:
            start=perf_counter()
            seeds=seed_range(name,args.phase)
            path=target/f"{name}.csv"
            if not path.exists():
                with path.with_suffix(".tmp").open("w",encoding="ascii") as out:
                    tasks=[(name,seeds[i:i+8],args.weights,args.fast) for i in range(0,len(seeds),8)]
                    for group in pool.map(batch,tasks):
                        for row in group:
                            print(*row,sep=",",file=out)
                path.with_suffix(".tmp").replace(path)
            data=validate(path,seeds)
            report=dict(board=CASES[name],first=seeds.start,count=len(seeds),wins=int(data[:,1].sum()),
                        replayed=int(data[:,3].sum()),limits=int(data[:,2].sum()),fallbacks=int(data[:,4].sum()),
                        digest=digest(path))
            for ref in args.compare:
                other=validate(root/ref/path.name,seeds)
                report[ref]=paired(data[:,1].astype(bool),other[:,1].astype(bool))
            path.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf8")
            print(args.tag,name,len(seeds),"verified",report["replayed"],"limits",report["limits"],
                  round(perf_counter()-start,2),"s",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("phase",choices=("pilot","dev","test"))
    p.add_argument("tag")
    p.add_argument("--weights",type=Path)
    p.add_argument("--fast",action="store_true")
    p.add_argument("--compare",nargs="+",default=[])
    p.add_argument("--cases",choices=CASES,nargs="+",default=PRIMARY)
    p.add_argument("--jobs",type=int,default=3)
    run(p.parse_args())
