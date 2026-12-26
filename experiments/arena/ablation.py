"""Choose a review policy on validation positions with disjoint continuation labels.

The targets come from a different stream and a stronger continuation policy.
Paired deltas against the same decisions remove most of the sampling variance.
This file never consumes the final game pool.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ms.native import core
from .screen import predict
from .train import augment,fold


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(engine,item,count,strength):
    seed,cells,left,arms=item
    stream=0x7F38FCD53254B2C1 ^ seed
    results=[]
    for i in range(count):
        _,sums,lost=engine.compare_arms(cells,left,arms,stream+193*i,128,strength)
        results.append(np.column_stack([np.full(len(arms),128-lost),sums]))
    return np.stack(results,axis=1).astype(np.float32)


def read_data(args):
    spec=json.loads((args.data/"config.json").read_bytes())
    if spec["strength"]!=5 or spec["first"]+spec["games"]>=20_000_000:
        raise ValueError("unavailable outside the paired training experiment")
    arms=spec["arms"]
    limit=args.parts or spec["games"]//spec["chunk"]
    paths=sorted(args.data.glob("*.npz"))[:limit]
    if len(paths)!=limit:
        raise ValueError("incomplete training data")
    if args.more:
        args.cache.mkdir(parents=True,exist_ok=True)
        engine=core.Frontier(16,30)
        if args.strength==3:
            cfg=json.loads(args.priors[0].read_bytes())
            engine.set_model(cfg["mean"],cfg["std"],cfg["nets"])
        stamp=dict(core=digest(Path(getattr(core,"_mineswift_core",core).__file__)),
                   base=digest(args.data/"config.json"),strength=args.strength,more=args.more,
                   prior=digest(args.priors[0]) if args.strength==3 else None)
        meta=args.cache/"stamp.json"
        if meta.exists() and json.loads(meta.read_bytes())!=stamp:
            raise ValueError("different simulation settings")
        meta.write_text(json.dumps(stamp),encoding="ascii")
    data=[]
    start=perf_counter()
    with ThreadPoolExecutor(args.jobs) as pool:
        for j,path in enumerate(paths):
            with np.load(path) as f:
                part=dict(f)
            active=[i for i,b in enumerate(part["cells"]) if part["dropped"][i]==0 and fold(b)==8]
            if not active:continue
            jobs=[]
            for i in active:
                a,b=part["offsets"][i:i+2]
                jobs.append((int(part["seed"][i]),part["cells"][i].tobytes(),
                             int(part["left"][i]),part["choices"][a:b].tolist()))
            if args.more:
                cache=args.cache/path.name
                if not cache.exists():
                    blocks=list(pool.map(lambda job:evaluate(engine,job,args.more,args.strength),jobs))
                    with cache.with_suffix(".tmp").open("wb") as dest:
                        np.savez(dest,sha=digest(path),scores=np.concatenate(blocks))
                    cache.with_suffix(".tmp").replace(cache)
                with np.load(cache) as f:
                    if str(f["sha"])!=digest(path):
                        raise ValueError("validation inputs changed")
                    extra=f["scores"]
            k=0
            for i in active:
                a,b=part["offsets"][i:i+2]
                y=part["y"][a:b].reshape(b-a,2,15)
                obs=y[:,:1]
                if args.more:
                    obs=np.concatenate([obs,extra[k:k+b-a]],axis=1)
                    k+=b-a
                data.append((part["x"][a:b],y[:,1,:],obs))
            if (j+1)%25==0:
                print(j+1,"positions",len(data),"s",round(perf_counter()-start,2),flush=True)
    valid=np.arange(arms)[None,:]<np.array([len(v[0]) for v in data])[:,None]
    def pack(samples):
        flat=np.concatenate(samples)
        out=np.zeros((*valid.shape,*flat.shape[1:]),np.float32)
        out[valid]=flat
        return out
    return valid,*[pack(z) for z in zip(*data)]


def run(args):
    torch.set_num_threads(1)
    legal,x,labels,batches=read_data(args)
    if not args.priors or not args.reviews:
        return
    safe=1.-x[:,:,0]
    truth=(labels[:,:,2]-.55*labels[:,:,1])/labels[:,:,0].clip(1)+.55*safe
    active=legal.astype(np.float32)
    indices=np.arange(len(x))
    hidden=np.rint(x[:,0,30]*480)
    detailed={"all":np.ones(len(hidden),bool),"early":hidden>=320,
              "middle":(hidden<320)&(hidden>=100),"late":hidden<100,
              "above_exact_cap":x[:,0,34] > (12./480.+1e-7)}
    results={}
    reference=None
    def measure(key,scores,work=0.,details=False,shortlist=None):
        nonlocal reference
        decision=np.where(legal if shortlist is None else shortlist,scores,-100).argmax(1)
        gain=truth[indices,decision]-truth[:,0]
        if reference is None:reference=gain
        delta=gain-reference
        err=(scores-truth)*active
        bias=err.sum(1)/active.sum(1)
        mse=(((err-bias[:,None])**2)*active).sum(1)/active.sum(1)
        stats=dict(gain=float(gain.mean()),se=float(gain.std()/len(gain)**.5),
                   net=float(delta.mean()),net_se=float(delta.std()/len(gain)**.5),work=work,
                   paired_mse=float(mse.mean()),bias_mse=float((bias**2).mean()))
        if details:
            stats["stages"]={name:[int(mask.sum()),float(gain[mask].mean()),
                                    float(delta[mask].mean()),float(delta[mask].std()/mask.sum()**.5)]
                             for name,mask in detailed.items() if mask.any()}
        results[key]=stats
        return stats
    priors={p.stem:predict(x,json.loads(p.read_bytes())) for p in args.priors}
    for name,p in priors.items():measure(name,p,details=True)
    if len(priors)>1:
        priors["pooled"]=np.mean(list(priors.values()),axis=0)
        measure("pooled",priors["pooled"],details=True)
    for count in sorted(set([1,2,3,4,args.more+1])):
        if count>args.more+1:continue
        observed=batches[:,:,:count].sum(2)
        values=augment(x,observed)
        valid=(observed[:,0,0]==128*count)[:,None]
        review={p.stem:predict(values,json.loads(p.read_bytes())) for p in args.reviews}
        if len(review)>1:
            review["mixed"]=np.mean(list(review.values()),axis=0)
        for key,q in review.items():
            measure(f"raw.{count}.{key}",q,details=True)
        for pkey,p in priors.items():
            gap=np.where(legal,p,-100).max(1,keepdims=True)-p
            rank=np.argsort(np.where(legal,-p,100),axis=1,kind="stable").argsort(axis=1)
            for key,q in review.items():
                for blend in (.25,.5,.75,1.):
                    for direct in (0.,.05,.15,.30):
                        estimated=p+(q-p)*blend
                        score=(1.-direct)*estimated+direct*values[:,:,-2]
                        for arms,width in [(3,.022),(5,.04),(2,.015)]:
                            mask=(rank<arms)&(gap<=width)&legal
                            num=mask.sum(1)
                            work=float((num*(num>=2)).mean())*count
                            trial=np.where(valid&mask&(num[:,None]>=2),score,p)
                            name=f"{count}.{pkey}.{key}.b{blend}.d{direct}.a{arms}"
                            measure(name,trial,work,details=arms==3,shortlist=mask)
        ranked=sorted(((k,v) for k,v in results.items() if k.startswith(str(count)+".")),
                      key=lambda t:-t[1]["gain"])
        print("draws",count*128,"top",[(k,round(v["gain"],6)) for k,v in ranked[:4]])
    args.out.write_text(json.dumps(dict(positions=len(indices),reference=args.priors[0].stem,
        weights={p.stem:digest(p) for p in args.priors+args.reviews},results=results),indent=2),
        encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--priors",type=Path,nargs="+")
    p.add_argument("--reviews",type=Path,nargs="+")
    p.add_argument("--cache",type=Path)
    p.add_argument("--parts",type=int)
    p.add_argument("--more",type=int,default=0)
    p.add_argument("--strength",type=int,choices=(3,6),default=6)
    p.add_argument("--jobs",type=int,default=6)
    run(p.parse_args())
