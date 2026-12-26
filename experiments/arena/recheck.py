"""Retry only unresolved PSEQ boards, preserving the conservative primary result."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from .bounded_pseq import Slot
from .protocol import HOLDOUT,test_range


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def unresolved(folder):
    result=[]
    for mode in HOLDOUT:
        seeds=test_range(mode,"pseq")
        seen=0
        for path in sorted((folder/"pseq").glob(f"{mode}-*.csv")):
            for line in path.read_text(encoding="ascii").splitlines():
                seed,status,*_=line.split(",")
                if int(seed)!=seeds[seen]:
                    raise ValueError("unexpected PSEQ seed")
                seen+=1
                if status in ("timeout","memory","stuck"):
                    result.append((mode,int(seed)))
        if seen!=len(seeds):
            raise ValueError("missing PSEQ outcomes")
    return result


def run_one(args,task):
    mode,seed=task
    path=args.folder/"recheck"/f"{mode}-{seed}.json"
    if path.exists():
        return
    worker=Slot(args)
    try:
        if not worker.pipe.poll(180) or worker.pipe.recv()!="ready":
            raise RuntimeError("PSEQ worker failed to initialize")
        worker.pending=(seed,mode)
        start=perf_counter()
        worker.pipe.send(worker.pending)
        result=worker.pipe.recv() if worker.pipe.poll(args.timeout) else "timeout"
        elapsed=perf_counter()-start
        if isinstance(result,str):
            record=[seed,result,0,0]
        else:
            record=list(result)
            worker.pending=None
        if record[0]!=seed or record[1] not in ("win","logic","guess","timeout","memory","stuck"):
            raise AssertionError("inconsistent PSEQ retry")
        path.with_suffix(".tmp").write_text(json.dumps(dict(record=record,seconds=elapsed)),encoding="utf8")
        path.with_suffix(".tmp").replace(path)
    finally:
        worker.close()


def run(args):
    folder=args.folder/"recheck"
    folder.mkdir(parents=True,exist_ok=True)
    signature=json.loads((args.folder/"pseq"/"signature.json").read_bytes())
    if signature["library"]!=hash_file(args.library):
        raise ValueError("requires the same PSEQ binary")
    tasks=unresolved(args.folder)
    meta=dict(memory=args.memory,seconds=args.timeout,source=signature,
              driver=hash_file(Path(__file__)),cases=len(tasks))
    stamp=folder/"config.json"
    if stamp.exists() and json.loads(stamp.read_bytes())!=meta:
        raise ValueError("incompatible settings")
    stamp.write_text(json.dumps(meta,indent=2),encoding="utf8")
    with ThreadPoolExecutor(args.jobs) as pool:
        for i,_ in enumerate(pool.map(lambda task:run_one(args,task),tasks)):
            print("retried",i+1,"of",len(tasks),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("library",type=Path)
    p.add_argument("--timeout",type=int,default=180)
    p.add_argument("--memory",type=int,default=4096)
    p.add_argument("--jobs",type=int,default=2)
    run(p.parse_args())
