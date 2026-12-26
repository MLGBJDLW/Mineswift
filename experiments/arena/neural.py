"""Paired expert inference with two independent public neural checkpoints.

Read parameter tensors directly from pinned Git objects. Neither upstream
project is imported, and no external model enters the Mineswift application.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .boards import deal,verify
from .protocol import HOLDOUT,test_range

SOURCES={
    "cnn":("esuldin/minesweeper-ai-solver","76d4a494278334b332d5e5f4c0b044b41b9d106b",
           "trained_models/expert_minesweeper_model.pt"),
    "ddqn":("AlexMGitHub/Minesweeper-DDQN","df9c2f892e32727c63b026cd195ccb2efaae1ff1",
            "model/Minesweeper_Online_893658_episodes_19-Jul-2020(11:59:18).h5")
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensors(name,source):
    repo,commit,file=SOURCES[name]
    # Git blob access also works on Windows, where the DDQN filename contains colons.
    data=subprocess.check_output(["git","-C",source,"show",f"{commit}:{file}"])
    if name=="cnn":
        saved=torch.load(io.BytesIO(data),weights_only=True,map_location="cpu")
        weights=[(saved[f"{2*i}.weight"],saved[f"{2*i}.bias"]) for i in range(6)]
    else:
        import h5py
        weights=[]
        # Only plain HDF5 arrays and a JSON description are needed.
        with h5py.File(io.BytesIO(data),"r") as f:
            layers=json.loads(f.attrs["model_config"])["config"]["layers"]
            if len(layers)!=9 or layers[-1]["class_name"]!="Flatten":
                raise ValueError("incompatible DDQN head")
            for i,layer in enumerate(layers[:-1]):
                config=layer["config"]
                if (layer["class_name"]!="Conv2D" or config["strides"]!=[1,1]
                    or config["padding"]!="same" or config["data_format"]!="channels_last"
                    or config["dilation_rate"]!=[1,1]
                    or config["activation"]!=("linear" if i==7 else "relu")):
                    raise ValueError("incompatible DDQN encoder")
                key=config["name"]
                arrays=f["model_weights"][key][key]
                kernel=arrays["kernel:0"][...].transpose(3,2,0,1).copy()
                weights.append((torch.from_numpy(kernel),torch.from_numpy(arrays["bias:0"][...])))
    return weights,dict(repository=repo,commit=commit,file=file,weights_sha256=sha(data))


def predictor(name,weights,device):
    layers=[]
    inputs=11 if name=="cnn" else 9
    for i,(matrix,bias) in enumerate(weights):
        last=i==len(weights)-1
        size=1 if last else 3
        outputs=1 if last else 64
        if matrix.shape!=(outputs,inputs,size,size) or bias.shape!=(outputs,):
            raise ValueError("invalid learned parameters")
        block=nn.Conv2d(inputs,outputs,size,padding=size//2)
        block.load_state_dict(dict(weight=matrix,bias=bias))
        layers.append(block)
        if not last:
            layers.append(nn.ReLU())
        inputs=outputs
    if name=="cnn":
        layers.append(nn.Sigmoid())
    network=nn.Sequential(*layers).to(device,memory_format=torch.channels_last).eval()
    ids=torch.arange(9,device=device)
    def values(boards):
        cells=torch.as_tensor(boards,device=device)
        x=(cells[:,:,:,None]==ids).float()
        if name=="cnn":
            visible=(cells>=0).unsqueeze(-1)
            x=torch.cat([torch.ones_like(visible),visible,x],-1)
        return network(x.permute(0,3,1,2))[:,0]
    return values


def validate(name,weights,forward):
    # An independent NumPy implementation checks orientation, one-hot encoding,
    # borders, all nine digits, channel order and the final activation.
    rng=np.random.default_rng(7_675_998)
    states=rng.integers(-1,9,size=(8,16,30),dtype=np.int8)
    states[rng.random(states.shape)<.53]=-1
    x=np.stack([states==i for i in range(9)],-1).astype(np.float64)
    if name=="cnn":
        x=np.concatenate([np.ones_like(x[:,:,:,:1]),(states!=-1)[...,None],x],axis=-1)
    for i,(w,b) in enumerate(weights):
        k=w.shape[2]
        pad=k//2
        padded=np.pad(x,((0,0),(pad,pad),(pad,pad),(0,0)))
        crops=np.lib.stride_tricks.sliding_window_view(padded,(k,k),axis=(1,2))
        x=crops.reshape(-1,w[0].numel())@w.numpy().reshape(len(w),-1).T+b.numpy()
        x=x.reshape(len(states),16,30,-1)
        if i<len(weights)-1:
            x=x.clip(min=0.)
    if name=="cnn":
        x=1./(1.+np.exp(-x))
    actual=forward(states).cpu().numpy()
    np.testing.assert_allclose(actual,x[:,:,:,0],rtol=6.e-4,atol=1.e-4)
    return float(abs(actual-x[:,:,:,0]).max())


def simulate(name,seeds,mode,forward,batch):
    next_game=iter(seeds)
    traces={}
    live=[]
    while True:
        for _ in range(batch-len(live)):
            seed=next(next_game,None)
            if seed is None:
                break
            field,first=deal(seed,mode)
            if field.won:
                traces[seed]=("win",[first])
                continue
            live.append((seed,field,[first]))
        if not live:
            if len(traces)!=len(seeds):
                continue
            return traces
        states=np.stack([f.visible for _,f,_ in live]).reshape(-1,16,30)
        scores=forward(states).flatten(1)
        if name=="cnn":
            scores=-scores
        valid=torch.as_tensor(states.reshape(-1,480)==-1,device=scores.device)
        # Both upstream policies break ties by the first row-major cell.
        picked=scores.masked_fill(~valid,-torch.inf).argmax(1).tolist()
        remaining=[]
        for (seed,field,moves),cell in zip(live,picked,strict=True):
            if field.click(cell)=="noop":
                raise AssertionError("network selected an open cell")
            moves.append(cell)
            if field.won or field.exploded:
                traces[seed]=("win" if field.won else "guess",moves)
            else:
                remaining.append((seed,field,moves))
        live=remaining


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    for name in args.players:
        folder=args.out/name
        folder.mkdir(exist_ok=True,parents=True)
        weights,source=tensors(name,args.sources/(name+"-src"))
        predict=predictor(name,weights,args.device)
        error=validate(name,weights,predict)
        print(name,"validation max error",error,flush=True)
        stamp=dict(**source,adapter=sha(Path(__file__).read_bytes()),batch=args.batch,device=args.device,
                   torch=str(torch.__version__),numpy=np.__version__)
        for j,mode in enumerate(HOLDOUT):
            start=7_680_000+j*1_000
            seeds=range(start,start+256) if args.pilot else test_range(mode,name)
            for offset in range(0,len(seeds),1024):
                block=seeds[offset:offset+1024]
                path=folder/f"{mode}-{block.start}-{block.stop}.csv"
                meta=path.with_suffix(".json")
                if meta.exists():
                    data=json.loads(meta.read_bytes())
                    if data["signature"]!=stamp or sha(path.read_bytes())!=data["results"]:
                        raise ValueError("benchmark inputs changed")
                    continue
                t=perf_counter()
                traces=simulate(name,block,mode,predict,args.batch)
                log=path.with_suffix(".trace")
                with log.open("w",encoding="ascii") as f:
                    for seed in block:
                        result,cells=traces[seed]
                        print(seed,result,len(cells)-1," ".join(map(str,cells)),sep=",",file=f)
                with log.open(encoding="ascii") as f,path.open("w",encoding="ascii") as out:
                    verified=verify(block,mode,f,out)
                seconds=perf_counter()-t
                meta.write_text(json.dumps(dict(signature=stamp,results=sha(path.read_bytes()),
                    trace=sha(log.read_bytes()),verified=verified,seconds=seconds,
                    max_inference_error=error),indent=2),encoding="utf8")
                print(name,mode,block.stop,verified,"verified",round(seconds,2),"s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--players",nargs="+",choices=SOURCES,default=list(SOURCES))
    p.add_argument("--batch",type=int,default=192)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--pilot",action="store_true")
    run(p.parse_args())
