"""Score candidate rankers on untouched posterior draw blocks, before full games."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .train import augment, fold


def predict(values, model):
    x = torch.from_numpy(values)
    z = ((x - x.new_tensor(model["mean"])) / x.new_tensor(model["std"])).clamp(-6,6)
    estimates = []
    for params in model["nets"]:
        weights = x.new_tensor(params)
        ptr = 0
        v = z
        for inputs,outputs in [(x.shape[-1],64),(64,48),(48,24),(24,1)]:
            count = inputs*outputs
            mat = weights[ptr:ptr+count].reshape(outputs,inputs)
            ptr += count
            v = F.linear(v,mat,weights[ptr:ptr+outputs])
            ptr += outputs
            if outputs != 1:
                v = v.relu()
        if ptr != len(weights):
            raise ValueError("unexpected number of weights")
        estimates.append(v.squeeze(-1).sigmoid())
    return ((1-x[:,:,0])*torch.stack(estimates).mean(0)).numpy()


def dataset(folder, n, validation_only):
    files = sorted(folder.glob("*.npz"))[:n]
    groups = []
    params = json.loads((folder/"config.json").read_bytes())
    if params["strength"] != 5:
        raise ValueError("requires independent strong targets")
    for file in files:
        with np.load(file) as part:
            active = part["dropped"] == 0
            if validation_only:
                active &= np.array([fold(b)==8 for b in part["cells"]])
            arms = np.diff(part["offsets"])
            legal = np.arange(params["arms"])[None,:] < arms[:,None]
            def pack(z):
                packed = np.zeros((*legal.shape,z.shape[-1]),np.float32)
                packed[legal] = z
                return packed[active]
            x = pack(part["x"])
            y = pack(part["y"]).reshape(len(x),params["arms"],2,15)
            groups.append((x,y,legal[active]))
    return [np.concatenate(items) for items in zip(*groups)]


def report(args):
    torch.set_num_threads(1)
    x,y,valid = dataset(args.data,args.parts,not args.all)
    obs, target = y[:,:,0], y[:,:,1]
    truth = (target[:,:,2]-.55*target[:,:,1])/target[:,:,0].clip(1)+.55*(1.-x[:,:,0])
    progress = (x[:,0,30]*480).round()
    results = {}

    def evaluate(scores, label):
        picked = np.where(valid,scores,-np.inf).argmax(1)
        diff = truth[np.arange(len(picked)),picked]-truth[:,0]
        def stat(v):
            return dict(n=len(v),delta=float(v.mean()),se=float(v.std()/len(v)**.5)) if len(v) else None
        result = dict(changed=int((picked!=0).sum()),total=stat(diff),
                      late=stat(diff[progress<80]),middle=stat(diff[(progress>=80)&(progress<280)]),
                      early=stat(diff[(progress>=280)&(progress<450)]),opening=stat(diff[progress>=450]))
        results[label]=result
        return diff

    estimated = augment(x,obs)
    base = None
    for path in args.models:
        config = json.loads(path.read_bytes())
        prior = predict(x,config["prior"])
        review = predict(estimated,config["review"])
        values = np.where(valid,prior,-100.)
        order = np.argsort(-values,axis=1,kind="stable").argsort(axis=1)
        gap = values.max(1)[:,None] - values
        if base is None:
            base=evaluate(prior,f"{path.stem}_prior")
        else:
            evaluate(prior,f"{path.stem}_prior")
        for k in (2,3,5):
            for edge in (.01,.025,.05):
                mask=(order<k)&(gap<=edge)
                for weight in (.25,.5,.75,1.):
                    label=f"{path.stem}_k{k}_w{edge}_b{weight}"
                    scores=prior+weight*(review-prior)
                    diff=evaluate(np.where(mask,scores,-100.),label)
                    adjusted=diff-base
                    results[label].update(arms=float(np.mean(mask.sum(1)*(mask.sum(1)>1))),
                                          delta_vs_first=float(adjusted.mean()),
                                          se_vs_first=float(adjusted.std()/len(adjusted)**.5))
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False),encoding="ascii")
    for label,result in sorted(results.items(),key=lambda item:-item[1]["total"]["delta"])[:5]:
        print(label,result["total"],round(result.get("arms",0),2))
    for label,result in results.items():
        if label.endswith(("_prior","k3_w0.025_b0.5","k3_w0.025_b1.0")):
            print(label, result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("models",nargs="+",type=Path)
    p.add_argument("--parts",type=int)
    p.add_argument("--all",action="store_true",help="Only for models entirely independent of this corpus")
    report(p.parse_args())
