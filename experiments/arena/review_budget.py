"""Select an online review budget on validation only, using independent strong labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from ms.native import core
from .screen import predict
from .train import augment, fold


def labels(path):
    with np.load(path) as f:
        seeds, offsets, boards, left, x, y, actions = [f[k] for k in (
            "seed", "offsets", "cells", "left", "x", "y", "choices")]
        for i in np.flatnonzero(f["dropped"]==0):
            if fold(boards[i])!=8:
                continue
            a,b=offsets[i:i+2]
            yield (int(seeds[i]),boards[i].tobytes(),int(left[i]),actions[a:b].tolist(),
                   x[a:b],y[a:b].reshape(-1,2,15))


def sample(engine, item, repeats, mode):
    seed,cells,left,arms,*_=item
    blocks = []
    for i in range(repeats):
        # A fresh, deterministic simulation stream for every block. All
        # alternatives in the same comparison receive the same layouts.
        _, sums, dropped = engine.compare_arms(cells,left,arms,0x19C4A680 + seed*131 + i,32,mode)
        block = np.column_stack((np.full(len(arms),32-dropped),sums))
        blocks.append(block)
    return np.stack(blocks,axis=1)


def arrays(args):
    data=[]
    engine=core.Frontier(16,30)
    if args.simulation in (3,4):
        cfg=json.loads(args.models[0].read_bytes())["prior"]
        engine.set_model(cfg["mean"],cfg["std"],cfg["nets"])
    args.store.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        for j,path in enumerate(sorted(args.data.glob("*.npz"))[:args.parts]):
            subset=list(labels(path))
            dest=args.store/f"{path.stem}-{args.simulation}-{args.repeats}.npz"
            if not subset: continue
            if not dest.exists():
                values=list(pool.map(lambda item:sample(engine,item,args.repeats,args.simulation),subset))
                scores=np.concatenate(values,axis=0).astype(np.float32)
                with dest.with_suffix(".tmp").open("wb") as out:
                    np.savez(out,scores=scores,seeds=[item[0] for item in subset])
                dest.with_suffix(".tmp").replace(dest)
            with np.load(dest) as f:
                if list(f["seeds"]) != [item[0] for item in subset]:
                    raise ValueError("mismatched validation samples")
                scores=f["scores"]
            ptr=0
            for seed,_,_,arms,x,y in subset:
                v=scores[ptr:ptr+len(arms)]
                ptr+=len(arms)
                data.append((x,y,v))
            if (j+1)%10==0:
                print(j+1,len(data),flush=True)
    active=np.arange(5)[None,:]<np.array([len(d[0]) for d in data])[:,None]
    def pack(group):
        array=np.concatenate(group,axis=0)
        dest=np.zeros((*active.shape,*array.shape[1:]),np.float32)
        dest[active]=array
        return dest
    x,y,obs=[pack(g) for g in zip(*data)]
    return active,x,y,obs


def run(args):
    torch.set_num_threads(1)
    legal,x,y,obs=arrays(args)
    target=y[:,:,1]
    truth=(target[:,:,2]-.55*target[:,:,1])/target[:,:,0].clip(1)+.55*(1.-x[:,:,0])
    reports={}
    reference=None
    def test(name,scores):
        nonlocal reference
        chosen=np.where(legal,scores,-10.).argmax(1)
        gain=truth[np.arange(len(chosen)),chosen]-truth[:,0]
        if reference is None: reference=gain
        delta=gain-reference
        out=dict(picks=int((chosen!=0).sum()),gain=float(gain.mean()),gain_se=float(gain.std()/len(gain)**.5),
                 vs_prior=float(delta.mean()),vs_prior_se=float(delta.std()/len(delta)**.5))
        reports[name]=out
        return out
    for path in args.models:
        cfg=json.loads(path.read_bytes())
        prior=predict(x,cfg["prior"])
        test(path.stem+"_prior",prior)
        for count in range(args.repeats+1):
            batch=obs[:,:,:count,:].sum(2) if count else y[:,:,0]
            z=augment(x,batch)
            review=predict(z,cfg["review"])
            est=z[:,:,-2]
            valid=(batch[:,0,0]==32*(count or 1))
            best=(-1.,None)
            for ratio in (.25,.5,.75,1.):
                for direct in (0.,.025,.05,.10,.20,.35,.5):
                    value=(1.-direct)*((1.-ratio)*prior+ratio*review)+direct*est
                    key=f"{path.stem}_{32*count}_blend{ratio}_direct{direct}"
                    r=test(key,np.where(valid[:,None],value,prior))
                    if r["gain"]>best[0]:
                        best=(r["gain"],(key,r))
            print("best",best[1],flush=True)
    args.out.write_text(json.dumps(dict(positions=len(x),mode=args.simulation,
                          repeats=args.repeats,scores=reports),indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("store",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("models",nargs="+",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--parts",type=int,default=200)
    p.add_argument("--repeats",type=int,default=4)
    p.add_argument("--simulation",type=int,default=6)
    run(p.parse_args())
