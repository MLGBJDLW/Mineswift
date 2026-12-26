"""Measure alternative first disagreements on independent paired posterior draws.

Neither the original mine layout nor the actual win/loss is an input to scoring.
Only matching visible decision points from the development pools are accepted.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from ms.frontier import native_player
from ms.native import core
from .disagreements import META,NUM
from .develop import POOLS


def select(data,mode):
    m={k:x for k,x in zip(META,data["meta"].T,strict=True)}
    n={k:x for k,x in zip(NUM,data["values"].T,strict=True)}
    first,size=POOLS[mode]
    if not np.all((m["seed"]>=first)&(m["seed"]<first+size)):
        raise ValueError("not a development decision")
    return np.flatnonzero((m["same_observation"]==1)&(n["worlds"]>4096)&(m["hidden"]<=470))


def evaluate(engine,data,index,draws):
    meta=data["meta"][index]
    state=data["cells"][index].tobytes()
    left=int(meta[5])
    choices=meta[6:8].tolist()
    key=int.from_bytes(sha256(b"paired-analysis-2"+state+left.to_bytes(2,'little')).digest()[:8],'little')
    risk,counts,incomplete=engine.compare_arms(state,left,choices,key,draws,3)
    if not np.allclose(risk,data["values"][index,1:3],rtol=0,atol=1.e-11):
        raise AssertionError("public risks disagree")
    return np.array(counts,dtype=np.float64),incomplete


def run(args):
    engine=native_player(16,30,weights=args.model)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    settings=dict(draws=args.draws,model=digest(args.model),
                  native=digest(Path(getattr(core,'_mineswift_core',core).__file__)),
                  source=digest(Path(__file__)))
    config=out/'signature.json'
    if config.exists() and settings!=json.loads(config.read_bytes()):
        raise ValueError("changed model or code")
    config.write_text(json.dumps(settings,indent=2),encoding='utf8')
    with ThreadPoolExecutor(args.jobs) as workers:
        for mode in args.protocols:
            path=args.inp/(mode+'.npz')
            checksum=digest(path)
            with np.load(path) as f:
                data=dict(f)
            use=select(data,mode)
            for first in range(0,len(use),256):
                subset=use[first:first+256]
                file=out/f'{mode}-{first:05}.npz'
                if file.exists():
                    with np.load(file) as p:
                        if not (np.array_equal(subset,p['idx']) and str(p['source'])==checksum):
                            raise ValueError("incompatible dataset")
                    continue
                before=perf_counter()
                scores,missing=zip(*workers.map(lambda i:evaluate(engine,data,i,args.draws),subset))
                with file.with_suffix('.tmp').open('wb') as stream:
                    np.savez(stream,idx=subset,source=checksum,score=scores,missing=missing)
                file.with_suffix('.tmp').replace(file)
                print(mode,first+len(subset),'/',len(use),round(perf_counter()-before,2),'s',sum(missing),'dropped',flush=True)
            report=describe(data,mode,out,args.draws)
            (out/(mode+'.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
            print(mode,report['total'],flush=True)


def describe(data,mode,folder,draws):
    parts=[]
    for f in sorted(folder.glob(mode+'-*.npz')):
        with np.load(f) as entry:
            parts.append([entry[k] for k in ('idx','score','missing')])
    ids,outcomes,missing=[np.concatenate(a) for a in zip(*parts)]
    if not np.array_equal(ids,select(data,mode)):
        raise ValueError("incomplete development diagnostics")
    result=dict(dropped=int(np.count_nonzero(missing)),total=len(ids))
    sel=missing==0
    ids=ids[sel]
    a=outcomes[sel]/draws
    x=data['x'][ids]
    values=data['values'][ids]
    meta=data['meta'][ids]
    valid=(meta[:,12]>0)&(meta[:,14]>0)
    risk=values[:,1:3]
    safe=1.-risk
    prior=values[:,4:6]
    coef=np.where(prior>0,(prior/safe.clip(1.e-8)).clip(0,1),.55)
    q=a[:,:,1]+coef*(safe-a[:,:,0])
    delta=q[:,0]-q[:,1]
    dr=risk[:,1]-risk[:,0]
    regions=dict(all=np.ones(len(ids),bool),exact_tie=np.abs(dr)<1.e-10,
                 safer=dr>1.e-8,riskier=dr< -1.e-8,
                 large_risk_penalty=dr<-.05,high_survival=values[:,3]<.05,
                 early=meta[:,9]>320,mid=(meta[:,9]>80)&(meta[:,9]<=320),late=meta[:,9]<=80,
                 same_slate=(meta[:,13]>0)&(meta[:,15]>0),excluded=(meta[:,15]==0)&valid,
                 absent=(meta[:,14]==0),prior_preferred=valid&(prior[:,0]>prior[:,1]+.001),
                 prior_reversed=valid&(prior[:,1]>prior[:,0]+.001),
                 free_a=valid&(x[:,0,26]==1),free_b=valid&(x[:,1,26]==1),
                 high_ambiguity=valid&(np.max(x[:,:,2:4],axis=(1,2))>.01),
                 more_progress=valid&(x[:,0,4]>x[:,1,4]+.10),
                 less_progress=valid&(x[:,1,4]>x[:,0,4]+.10))
    for key,sub in regions.items():
        change=delta[sub]
        if len(change):
            result[key]=dict(positions=len(change),total_advantage=float(change.sum()),
                             mean=float(change.mean()),se_sum=float(change.std()*np.sqrt(len(change))))
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("inp",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--protocols",nargs="+",choices=POOLS,default=list(POOLS))
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--draws",type=int,default=128)
    run(p.parse_args())
