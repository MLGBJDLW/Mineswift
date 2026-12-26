"""Evaluate a reflection- and rotation-equivariant value model on public boards.

This ablation uses the same action slates, posterior labels, and splits as
the compact return estimator. The added inputs are spatial fields of exact
risk, exposed numbers, and known/unknown status.
"""
import argparse
from pathlib import Path
import json
import hashlib
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ms.engine import neighbour_ids
from ms.native import core
from .train import ReturnNet, load, loss, evaluation


def inputs(folder, parts):
    engine=core.Frontier(16,30)
    nb=neighbour_ids(16,30)
    boards=[]
    indices=[]
    for path in sorted(folder.glob("*.npz"))[:parts]:
        with np.load(path) as rows:
            valid=rows["dropped"]==0
            count=int(valid.sum())
            pos=rows["cells"][valid]
            budgets=rows["left"][valid]
            odds=np.array([engine.measure(box.tobytes(),int(k))[1] for box,k in zip(pos,budgets)],np.float32)
            revealed=pos>=0
            unknown=pos==-1
            rim=np.pad(revealed,((0,0),(0,1)))[:,nb].any(2)
            planes=np.stack((np.ones_like(odds),unknown,pos==-2,np.maximum(pos,0)/8.,odds,
                             4*odds*(1-odds),unknown & rim,unknown & ~rim),axis=2)
            boards.append(np.rint(255*planes).clip(0,255).astype(np.uint8).reshape(count,16,30,8))
            offsets,arms=rows["offsets"],rows["choices"]
            k=np.zeros((len(valid),6),np.int32)
            k[np.arange(6)[None,:] < np.diff(offsets)[:,None]]=arms
            indices.append(k[valid])
    return np.concatenate(boards),np.concatenate(indices)


class SpatialNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.layers=nn.ModuleList([nn.Linear(3*k,16) for k in (8,16,16)])
        self.head=ReturnNet(n+32)

    def forward(self, x, safe, planes, ids):
        grid=planes.float()/255.
        for layer in self.layers:
            z=F.pad(grid,(0,0,1,1,1,1))
            plus=(z[:,1:-1,:-2]+z[:,1:-1,2:]+z[:,:-2,1:-1]+z[:,2:,1:-1])*.25
            diagonal=(z[:,:-2,:-2]+z[:,:-2,2:]+z[:,2:,:-2]+z[:,2:,2:])*.25
            grid=F.relu(layer(torch.cat([grid,plus,diagonal],dim=3)))
        local=grid.flatten(1,2).gather(1,ids.long().unsqueeze(-1).expand(-1,-1,16))
        glob=grid.mean((1,2))[:,None,:].expand_as(local)
        return self.head(torch.cat([x,local,glob],2),safe)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    x,safe,y,valid,split,mean,std,meta=load(args)
    parts=(args.games or meta["games"])//meta["teacher"]["chunk"]
    print("Loading",len(x),"positions",flush=True)
    if args.cache.exists():
        with np.load(args.cache) as cache:
            if str(cache["digest"])!=meta["inputs"]:
                raise ValueError("different posterior data for the spatial model")
            images,ids=cache["images"],cache["indices"]
    else:
        images,ids=inputs(args.data,parts)
        np.savez(args.cache,images=images,indices=ids,digest=meta["inputs"])
    ids=ids[:,:safe.shape[1]]
    if len(x)!=len(images):
        raise ValueError("nonaligned action slates")
    device=args.device
    x,safe,y,valid,images,ids=[torch.from_numpy(a).to(device) for a in (x,safe,y,valid,images,ids)]
    model=SpatialNet(x.shape[-1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.0001)
    tr,va,te=[torch.from_numpy(np.flatnonzero(g)).to(device) for g in (split<8,split==8,split==9)]
    def predict(batch):
        return model(x[batch],safe[batch],images[batch],ids[batch])
    best=float("inf")
    history=[]
    for epoch in range(args.epochs):
        t=time.perf_counter()
        model.train()
        for batch in tr[torch.randperm(len(tr),device=device)].split(256):
            opt.zero_grad(set_to_none=True)
            value=loss(predict(batch),y[batch],valid[batch])
            value.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.inference_mode():
            scores=torch.cat([predict(batch) for batch in va.split(256)])
            err=float(loss(scores,y[va],valid[va]))
            history.append(err)
            if err<best:
                state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                best=err
        print(epoch+1,round(err,8),round(time.perf_counter()-t,1),flush=True)
    model.load_state_dict(state)
    with torch.inference_mode():
        q=torch.cat([predict(batch) for batch in te.split(256)])
    report=dict(history=history, data=meta,seed=args.seed,
                held_out=evaluation(q.cpu(),y[te].cpu(),valid[te].cpu()))
    torch.save(dict(model=state,mean=mean.tolist(),std=std.tolist()),args.model)
    report["sha256"]=hashlib.sha256(args.model.read_bytes()).hexdigest()
    args.report.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report["held_out"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","cache","model","report"):
        p.add_argument(name,type=Path)
    p.add_argument("--games",type=int)
    p.add_argument("--seed",type=int,default=8_270_000)
    p.add_argument("--epochs",type=int,default=35)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.set_defaults(search=False)
    train(p.parse_args())
