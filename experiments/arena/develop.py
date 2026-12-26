"""Open development pools only. Compare choices with optional survival controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.native import core
from .boards import deal
from .candidate import replay
from .compare import paired

POOLS = {"modern": (7_100_000,100000), "classic": (7_200_000,100000), "random": (7_300_000,50000)}


def player(model,fast,dominance):
    data=json.loads(model.read_bytes())
    settings=data["settings"]
    engine=core.Frontier(16,30,settings["worlds"],settings["work"],dominance=dominance,
                         pockets=settings.get("pockets",False))
    prior=data["prior"]
    if prior["features"] != engine.features():
        raise ValueError("wrong prior")
    engine.set_model(prior["mean"],prior["std"],prior["nets"],**settings["prior"])
    if "spatial" in data:
        grid=data["spatial"]
        engine.set_spatial(grid["mean"],grid["std"],grid["layers"],grid["head"],settings["spatial_blend"])
    if not fast:
        review=data["review"]
        engine.set_review(review["mean"],review["std"],review["nets"],**settings["review"])
        if "context" in data:
            ctx=data["context"]
            engine.set_context(ctx["mean"],ctx["std"],ctx["nets"],settings["context_blend"])
        if "first_stage" in data:
            step=data["first_stage"]
            single,ctx=step["review"],step["context"]
            engine.set_first_review(single["mean"],single["std"],single["nets"],
                                    ctx["mean"],ctx["std"],ctx["nets"],step["blend"])
    return engine


def game_batch(region):
    engine,mode,seeds=region
    boards=[]
    for seed in seeds:
        field,first=deal(seed,mode)
        boards.append((first,np.flatnonzero(field.mines).tolist()))
    return engine.audit(boards)


def summarize(result, controls):
    n=len(result)
    return dict(games=n,wins=int(result.sum()),win_rate=float(result.mean()),
                survival_control=float(controls.mean()),control_se=float(controls.std()/np.sqrt(n)))


def run(args):
    engine=player(args.model, args.fast, not args.keep_dominated)
    args.out.mkdir(parents=True,exist_ok=True)
    import hashlib
    signature = dict(model=hashlib.sha256(args.model.read_bytes()).hexdigest(), fast=args.fast,
                     dominance=not args.keep_dominated,
                     binary=hashlib.sha256(Path(getattr(core,"_mineswift_core",core).__file__).read_bytes()).hexdigest())
    stamp = args.out/"stamp.json"
    if stamp.exists() and json.loads(stamp.read_bytes()) != signature:
        raise ValueError("different development engine")
    stamp.write_text(json.dumps(signature,indent=2),encoding="ascii")
    with ThreadPoolExecutor(args.jobs) as workers:
        for mode in args.protocols:
            start, max_games=POOLS[mode]
            count=min(max_games,args.games)
            seeds=range(start,start+count)
            path=args.out/f"{mode}.csv"
            existing=[]
            if path.is_file():
                existing=[int(line.split(",")[0]) for line in path.read_text().splitlines()]
            if existing!=list(seeds[:len(existing)]):
                raise ValueError("different or unordered seed list")
            with path.open("a",encoding="ascii") as output:
                for i in range(len(existing),count,1024):
                    t = perf_counter()
                    block=seeds[i:i+1024]
                    tasks=[(engine,mode,block[j:j+8]) for j in range(0,len(block),8)]
                    rows=[row for chunk in workers.map(game_batch,tasks) for row in chunk]
                    for seed,(record,value,samples) in zip(block,rows,strict=True):
                        if record[0]<0:
                            record,_ = replay(seed,mode,not args.fast,args.model)
                            value=record[0]
                            samples=-1
                        print(seed,record[0],value,len(record[1]),record[2],samples,
                              " ".join(map(str,record[1])),sep=",",file=output)
                    output.flush()
                    print(mode,block.stop,"seconds",round(perf_counter()-t,1),flush=True)
            values=np.loadtxt(path,delimiter=",",usecols=range(6))
            stats=summarize(values[:,1],values[:,2])
            stats["native_replays"]=int((values[:,5]<0).sum())
            if args.reference:
                previous=np.loadtxt(args.reference/f"{mode}.csv",delimiter=",",usecols=range(6))[:count]
                if not np.array_equal(previous[:,0],values[:,0]):
                    raise ValueError("different seeds")
                stats["paired"]=paired(values[:,1]==1,previous[:,1]==1)
                delta=values[:,2]-previous[:,2]
                stats["delta_control"]=float(delta.mean())
                stats["paired_se_control"]=float(delta.std()/np.sqrt(count))
            if args.hill:
                lines=(args.hill/f"{mode}.verified").read_text().splitlines()[:count]
                if [int(s.split(",")[0]) for s in lines]!=list(seeds):
                    raise ValueError("different Java seeds")
                stats["hill"]=paired(values[:,1]==1,[s.split(",")[1]=="win" for s in lines])
            print(mode,stats,flush=True)
            (args.out/f"{mode}.json").write_text(json.dumps(stats,indent=2),encoding="ascii")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--reference",type=Path)
    p.add_argument("--hill",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--protocols",nargs="+",choices=POOLS,default=list(POOLS))
    p.add_argument("--games",type=int,default=16384)
    p.add_argument("--fast",action="store_true")
    p.add_argument("--keep-dominated",action="store_true")
    run(p.parse_args())
