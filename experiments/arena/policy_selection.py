"""Compare prespecified review controllers on new public decisions, before the game match.

One position per exploratory game. The rollout stream that selects actions is
separate from the stronger counterfactual stream that compares their returns.
This diagnostic does not estimate raw match win rates.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ms.native import core
from .context_sweep import comparator
from .screen import predict
from .train import augment


# name, initial version, later version, sample blocks, staged, share of joint
# scorer, share of rollout heads, raw return weight, control with predicted Q
PLANS=[
    ("independent128",3,3,1,False,0.,.70,0.,False),
    ("independent256",3,3,2,False,0.,.75,.15,False),
    ("joint128",3,3,1,False,1.,.75,0.,False),
    ("joint256",3,3,2,False,.75,1.,.15,False),
    ("joint256b",4,4,2,False,.75,1.,.05,True),
    ("joint384b",4,4,3,False,.75,1.,.05,True),
    ("joint512b",4,4,4,False,.75,1.,.05,True),
    ("staged384",3,3,3,True,.75,.90,.15,False),
    ("staged384b",4,4,3,True,.75,1.,.05,True),
    ("staged512b",4,4,4,True,.75,1.,.05,True),
    ("combined384",3,4,3,True,.75,1.,.05,True),
    ("combined512",3,4,4,True,.75,1.,.05,True),
]


def hash_path(p):
    return sha256(p.read_bytes()).hexdigest()


def load_positions(path,prior):
    with np.load(path) as src:
        part=dict(src)
    if not np.all((part["seed"]>=15_000_000)&(part["seed"]<16_000_000)):
        raise ValueError("outside the separate development set")
    rows=[]
    scores=predict(part["x"][:,None,:],prior).ravel()
    for i,seed in enumerate(part["seed"]):
        a,b=part["offsets"][i:i+2]
        if part["x"][a,34]*480<=12.0001:
            continue
        order=np.argsort(-scores[a:b],kind="stable")[:5]+a
        keep=order[scores[order]>=scores[order[0]]-.04]
        if len(keep)<2:
            continue
        rows.append((int(seed),part["cells"][i].tobytes(),int(part["left"][i]),
                     part["choices"][keep].tolist(),part["x"][keep]))
    return rows


def observation(engine,job):
    seed,cells,left,choices,_=job
    blocks=[]
    for i in range(4):
        _,sums,lost=engine.compare_arms(cells,left,choices,0xC8F3D21A ^ (seed*37+i),128,6)
        blocks.append(np.column_stack([np.full(len(choices),128-lost),sums]))
    return np.stack(blocks,1).astype(np.float32)


def judge(engine,job,arms,count):
    seed,cells,left,choices,x=job
    if len(arms)==1:
        return np.zeros(1),0
    risk,sums,lost=engine.compare_arms(cells,left,[choices[k] for k in arms],
                                      0xC6CF13237998AF38 ^ seed,count,3)
    if not np.allclose(risk,x[arms,0],atol=1.e-7,rtol=0):
        raise AssertionError("teacher evaluated a different state")
    # Fixed control on immediate survival. Later decisions are controlled
    # by their conditional model in the stronger simulation.
    a=np.asarray(sums)
    values=(a[:,1]-.55*a[:,0])/max(1,count-lost)+.55*(1.-np.asarray(risk))
    return values-values[0],lost


def decisions(rows,blocks,prior,models,sets):
    lengths=[len(r[3]) for r in rows]
    valid=np.arange(5)[None,:]<np.asarray(lengths)[:,None]
    x=np.zeros((*valid.shape,56),np.float32)
    x[valid]=np.concatenate([r[4] for r in rows])
    data=np.zeros((*valid.shape,4,15),np.float32)
    data[valid]=np.concatenate(blocks)
    p=predict(x,prior)
    safe=1.-x[:,:,0]
    choice=[np.zeros(len(x),np.int64)]
    costs=[np.zeros(len(x),np.int64)]
    inputs=[]
    independent={3:[],4:[]}
    joint={3:[],4:[]}
    ok=[]
    raw=[]
    for step in range(4):
        z=data[:,:,:step+1].sum(2)
        ok.append(z[:,0,0]==128*(step+1))
        value=augment(x,z)
        inputs.append(value)
        conditional=(z[:,:,2]-np.minimum(1.,p/safe.clip(.001))*z[:,:,1])/z[:,:,0].clip(1)+p
        raw.append((value[:,:,-2],conditional))
        for rev in (3,4):
            independent[rev].append(predict(value,models[rev]))
            joint[rev].append(sets[rev](value,valid))
    for _,early,late,budget,staged,jmix,mix,mc,cv in PLANS:
        active=valid.copy()
        selected=choice[0].copy()
        total=np.zeros(len(x),np.int64)
        for k in range(0 if staged else budget-1,budget):
            width=active.sum(1)
            total+=128*width*(1 if staged else budget)
            running=(width>=2)&ok[k]
            version=early if k==0 else late
            context=joint[version][k] if k==0 or not staged else sets[version](inputs[k],active)
            network=(1.-jmix)*independent[version][k]+jmix*context
            weight=0. if staged and k==0 else mc
            q=(1.-weight)*((1.-mix)*p+mix*network)+weight*raw[k][cv]
            q=np.where(active,q,-2.)
            selected=np.where(running,q.argmax(1),selected)
            best=q.max(1,keepdims=True)
            rank=np.argsort(-q,axis=1,kind="stable").argsort(axis=1)
            active &= running[:,None] & (rank<3) & (q>=best-.01/np.sqrt(k+1))
            active &= (active.sum(1)>=2)[:,None]
        choice.append(selected)
        costs.append(total)
    return np.stack(choice,1),np.stack(costs,1)


def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    files={k:args.models/f"{k}.json" for k in ("prior2","search3","search4","slate","slate4")}
    signature=dict(sha={k:hash_path(v) for k,v in files.items()},protocol=hash_path(Path(__file__)),
        native=hash_path(Path(getattr(core,"_mineswift_core",core).__file__)),draws=args.draws,
        data=hash_path(args.data/"config.json"))
    stamp=args.out/"configuration.json"
    if stamp.exists() and json.loads(stamp.read_bytes())!=signature:
        raise ValueError("do not mix models, engines or labels")
    stamp.write_text(json.dumps(signature,indent=2),encoding="utf8")
    prior=json.loads(files["prior2"].read_bytes())
    models={v:json.loads(files[f"search{v}"].read_bytes()) for v in (3,4)}
    sets={3:comparator(files["slate"]),4:comparator(files["slate4"])}
    engine=core.Frontier(16,30)
    engine.set_model(prior["mean"],prior["std"],prior["nets"])
    paths=sorted(args.data.glob("*.npz"))
    spec=json.loads((args.data/"config.json").read_bytes())
    if len(paths)*spec["chunk"]!=spec["games"]:raise ValueError("incomplete decision set")
    tables=[]
    with ThreadPoolExecutor(args.jobs) as pool:
        for j,path in enumerate(paths):
            start=perf_counter()
            dest=args.out/path.name
            if not dest.exists():
                rows=load_positions(path,prior)
                obs=list(pool.map(lambda item:observation(engine,item),rows))
                chosen,cost=decisions(rows,obs,prior,models,sets)
                groups=[np.unique(v).tolist() for v in chosen]
                trials=pool.map(lambda x:judge(engine,*x,args.draws),zip(rows,groups))
                scores=[]
                for i,(est,dropped) in enumerate(trials):
                    value=est[np.searchsorted(groups[i],chosen[i])]
                    scores.append([rows[i][0],dropped,len(groups[i]),*value,*cost[i]])
                with dest.with_suffix(".tmp").open("wb") as f:
                    np.savez(f,results=np.asarray(scores),choices=chosen,sha=hash_path(path))
                dest.with_suffix(".tmp").replace(dest)
                print(j+1,len(rows),round(perf_counter()-start,2),"s",flush=True)
            with np.load(dest) as f:
                if str(f["sha"])!=hash_path(path):raise ValueError("different decision set")
                tables.append(f["results"])
    table=np.concatenate(tables)
    good=table[:,1]==0
    labels=["prior",*[plan[0] for plan in PLANS]]
    q=table[good,3:3+len(labels)]
    cost=table[good,3+len(labels):]
    out=dict(training_deals=spec["games"],eligible=len(table),incomplete=int((~good).sum()),
             observations=int(good.sum()),compared=int((table[good,2]>1).sum()),policies={})
    for i,name in enumerate(labels):
        row=dict(gain=float(q[:,i].mean()),cost=float(cost[:,i].mean()),se=float(q[:,i].std()/len(q)**.5))
        for j in (1,2,4,5,7,8):
            delta=q[:,i]-q[:,j]
            row[labels[j]]=dict(change=float(delta.mean()),se=float(delta.std()/len(q)**.5))
        out["policies"][name]=row
        print(name,row["cost"],row["gain"],row["joint256b"])
    (args.out/"summary.json").write_text(json.dumps(out,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","models","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--draws",type=int,default=384)
    p.add_argument("--jobs",type=int,default=7)
    run(p.parse_args())
