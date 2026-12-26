"""Conditional opening study on visible single-protected expert corner clues."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.native import core

NAMES = ["far_corner", "near_corner", "opposite_corner", "step_right", "step_down",
         "knight_right", "knight_down", "diagonal", "edge_three", "interior", "adjacent"]
ARMS = [29,450,479,2,60,32,61,62,3,93,31]


def compute(player, clue, idx, n):
    cells = np.full(480,-1,np.int8)
    cells[0] = clue
    seed = 8_700_000 + clue*10_000 + idx
    risk, sums, incomplete = player.compare_arms(cells.tobytes(),99,ARMS,seed,n,3)
    x = np.array(sums)
    if incomplete*2 >= n:
        raise RuntimeError("insufficient posterior draws")
    p = 1. - np.array(risk)
    # Continue only from independently sampled public states. The known
    # survival term removes noise from the first click of each branch.
    return p, x[:,1]/(n-incomplete)+.43*(p-x[:,0]/(n-incomplete)), incomplete


def run(args):
    model = json.loads(args.model.read_bytes())
    player=core.Frontier(16,30)
    player.set_model(model["mean"],model["std"],model["nets"])
    args.store.mkdir(parents=True, exist_ok=True)
    signature = dict(model=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                     binary=hashlib.sha256(Path(getattr(core,"_mineswift_core",core).__file__).read_bytes()).hexdigest(),
                     code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),blocks=args.blocks,draws=args.draws)
    frozen=args.store/"protocol.json"
    if frozen.exists() and json.loads(frozen.read_bytes()) != signature:
        raise ValueError("different opening study")
    frozen.write_text(json.dumps(signature,indent=2),encoding="ascii")
    result={"signature":signature,"arms":dict(zip(NAMES,ARMS))}
    with ThreadPoolExecutor(args.jobs) as pool:
        for clue in (1,2):
            data = []
            for k in range(0,args.blocks,16):
                path=args.store/f"corner-{clue}-{k}.npz"
                if not path.exists():
                    start=perf_counter()
                    rows=list(pool.map(lambda i:compute(player,clue,i,args.draws), range(k,min(k+16,args.blocks))))
                    p,values,skips=zip(*rows)
                    np.savez(path,survival=p,values=values,skips=skips)
                    print(clue,k,round(perf_counter()-start,2),flush=True)
                with np.load(path) as part:
                    data.append((part["survival"],part["values"],part["skips"]))
            safe,v,dropped=[np.concatenate(g) for g in zip(*data)]
            changes=v-v[:,0,None]
            scores={}
            for i,name in enumerate(NAMES):
                scores[name]=dict(survival=float(safe[0,i]),estimated_win=float(v[:,i].mean()),
                                  delta_vs_far=float(changes[:,i].mean()),
                                  paired_se=float(changes[:,i].std(ddof=1)/np.sqrt(len(v))))
            result[str(clue)]=dict(samples=int(len(v)*args.draws), incomplete=int(dropped.sum()),scores=scores)
            args.out.write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","store","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--blocks",type=int,default=512)
    p.add_argument("--draws",type=int,default=128)
    p.add_argument("--jobs",type=int,default=3)
    run(p.parse_args())
