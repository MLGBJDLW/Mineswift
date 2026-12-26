"""Cross-check exported native scores against PyTorch on unseen public positions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ms.frontier import native_player
from .geometry import SpatialNet, inputs


def verify(folder, weights, model, n):
    torch.set_num_threads(1)
    snapshot=torch.load(model,weights_only=True,map_location="cpu")
    net=SpatialNet(len(snapshot["mean"]))
    net.load_state_dict(snapshot["model"])
    net.eval()
    engine=native_player(16,30,weights=weights,deep=False)
    planes, ids=inputs(folder,n)
    values, outputs, indices = [], [], []
    offset=0
    for path in sorted(folder.glob("*.npz"))[:n]:
        with np.load(path) as part:
            starts=part["offsets"]
            active=np.flatnonzero(part["dropped"]==0)
            x=np.zeros((len(active),6,len(snapshot["mean"])),np.float32)
            samples, budgets, vectors, choices=part["cells"],part["left"],part["x"],part["choices"]
            for j,i in enumerate(active):
                a,b=starts[i:i+2]
                x[j,:b-a]=vectors[a:b]
                predicted=dict(engine.spatial_scores(samples[i].tobytes(),int(budgets[i])))
                for k,c in enumerate(choices[a:b]):
                    if c not in predicted:
                        raise ValueError("native feature extraction changed the slate")
                    outputs.append(predicted[c])
                    indices.append((offset+j,k))
            offset+=len(active)
            values.append(x)
    x=torch.from_numpy(np.concatenate(values))
    normalized = ((x-x.new_tensor(snapshot["mean"]))/x.new_tensor(snapshot["std"])).clamp(-6,6)
    with torch.inference_mode():
        expected = net(normalized,1.-x[:,:,0],torch.from_numpy(planes),torch.from_numpy(ids)).numpy()
    delta=np.abs(expected[tuple(zip(*indices))]-np.array(outputs))
    print(len(delta),"scores",float(delta.max()),float(delta.mean()),flush=True)
    if not np.isfinite(delta).all() or delta.max()>2e-5:
        raise AssertionError("native discrepancy")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("folder","weights","model"):
        p.add_argument(k,type=Path)
    p.add_argument("--n",type=int,default=2)
    verify(**vars(p.parse_args()))
