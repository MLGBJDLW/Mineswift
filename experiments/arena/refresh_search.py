"""Re-simulate the observable rollout features while preserving independent labels.

The first block uses a new stream. The target block is copied verbatim from
the stronger teacher. Partial pairs remain in the shard with a nonzero drop
count and are never used by train.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ms.native import core


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh(engine, data, args, index):
    a, b = data["offsets"][index:index+2]
    cells = data["cells"][index].tobytes()
    remaining = int(data["left"][index])
    actions = data["choices"][a:b].tolist()
    seed = 0xB91F3052D67CA0F1 ^ int(data["seed"][index])
    risks,sums,dropped = engine.compare_arms(cells,remaining,actions,seed,args.draws,6)
    if not np.allclose(risks,data["x"][a:b,0],atol=1e-7,rtol=0):
        raise ValueError("observation and label posteriors differ")
    values = data["y"][a:b].copy()
    values[:,0] = args.draws - dropped
    values[:,1:15] = sums
    return a,b,values,dropped


def run(args):
    engine = core.Frontier(16,30)
    spec = json.loads((args.data/"config.json").read_bytes())
    if not (spec["strength"] == 5 and spec["draws"] == 96 and
            spec["features"] == engine.features() and spec["metrics"] == engine.metrics()):
        raise ValueError("requires the original, paired 32/64 teacher")
    if not (1 <= args.draws <= 1024 and 0 <= args.offset < args.stride):
        raise ValueError("invalid simulation size or partition")
    binary = Path(getattr(core,"_mineswift_core",core).__file__)
    spec.update(observed_draws=args.draws,observed_strength=6,draws=args.draws+64,
                observation_native=digest(binary),observation_code=digest(Path(__file__)),
                original=digest(args.data/"config.json"))
    args.out.mkdir(exist_ok=True,parents=True)
    config = args.out/"config.json"
    if not config.exists():
        with config.open("x",encoding="utf8") as output:
            json.dump(spec,output,indent=2)
    if json.loads(config.read_bytes()) != spec:
        raise ValueError("different inference settings in destination")
    chunk = spec["chunk"]
    with ThreadPoolExecutor(args.jobs) as pool:
        for i,start in enumerate(range(spec["first"],spec["first"]+spec["games"],chunk)):
            if i%args.stride != args.offset:
                continue
            source = args.data/f"{start:08d}-{start+chunk:08d}.npz"
            dest = args.out/source.name
            if not source.exists():
                print("input not yet available",source.name,flush=True)
                break
            if dest.is_file():
                with np.load(dest) as stored:
                    if str(stored["original_sha256"]) != digest(source):
                        raise ValueError("source changed during refresh")
                continue
            t=time.perf_counter()
            with np.load(source) as f:
                data = dict(f)
            changed = data["y"].copy()
            selected = np.flatnonzero(data["dropped"] == 0)
            for a,b,values,dropped in pool.map(lambda j:refresh(engine,data,args,j),selected):
                changed[a:b] = values
                if dropped:
                    state = int(np.searchsorted(data["offsets"],a))
                    data["dropped"][state] += dropped
            if not np.array_equal(changed[:,15:],data["y"][:,15:]):
                raise AssertionError("target leakage")
            data["y"] = changed
            with dest.with_suffix(".tmp").open("wb") as out:
                np.savez_compressed(out,**data,original_sha256=digest(source))
            dest.with_suffix(".tmp").replace(dest)
            print(i+1,source.name,len(selected),np.count_nonzero(data["dropped"]==0),
                  round(time.perf_counter()-t,2),"s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--draws",type=int,default=128)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--offset",type=int,default=0)
    run(p.parse_args())
