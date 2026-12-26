"""Double the review data using an independent stream, keeping targets unchanged."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ms.native import core
from .ablation import evaluate


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def run(args):
    base=args.data/"config.json"
    spec=json.loads(base.read_bytes())
    if (spec["strength"]!=5 or spec["observed_draws"]!=128 or spec["observed_strength"]!=6
            or spec["first"]+spec["games"]>=20_000_000):
        raise ValueError("requires original 128-observation training labels")
    spec.update(draws=320,observed_draws=256,extension_base=hash_file(base),
                extension_code=hash_file(Path(__file__)),generator=hash_file(Path(__file__).with_name("ablation.py")),
                extension_core=hash_file(Path(getattr(core,"_mineswift_core",core).__file__)))
    args.out.mkdir(parents=True,exist_ok=True)
    stamp=args.out/"config.json"
    if stamp.exists() and json.loads(stamp.read_bytes())!=spec:
        raise ValueError("incompatible output")
    stamp.write_text(json.dumps(spec,indent=2),encoding="utf8")
    paths=sorted(args.data.glob("*.npz"))
    if len(paths)*spec["chunk"]!=spec["games"]:
        raise ValueError("incomplete base")
    engine=core.Frontier(16,30)
    with ThreadPoolExecutor(args.jobs) as pool:
        for index,src in enumerate(paths):
            dest=args.out/src.name
            if dest.exists():
                with np.load(dest) as f:
                    if str(f["first_block"])!=hash_file(src):
                        raise ValueError("source labels changed")
                continue
            start=perf_counter()
            with np.load(src) as f:
                part=dict(f)
            part["first_block"]=hash_file(src)
            selected=np.flatnonzero(part["dropped"]==0)
            jobs=[]
            for i in selected:
                a,b=part["offsets"][i:i+2]
                jobs.append((int(part["seed"][i]),part["cells"][i].tobytes(),
                             int(part["left"][i]),part["choices"][a:b].tolist()))
            y=part["y"].copy()
            for i,obs in zip(selected,pool.map(lambda t:evaluate(engine,t,1,6),jobs),strict=True):
                a,b=part["offsets"][i:i+2]
                if np.any(obs[:,0,0]!=obs[0,0,0]):
                    raise ValueError("unpaired actions")
                part["dropped"][i]+=int(128-obs[0,0,0])
                y[a:b,:15]+=obs[:,0]
            if not np.array_equal(y[:,15:],part["y"][:,15:]):
                raise AssertionError("labels must stay independent")
            part["y"]=y
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f,**part)
            dest.with_suffix(".tmp").replace(dest)
            print(index+1,len(selected),int((part["dropped"]==0).sum()),
                  round(perf_counter()-start,2),"s",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    run(p.parse_args())
