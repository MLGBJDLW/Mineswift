"""Run an external C++ solver in isolated, resource-bounded Windows workers.

Every deal stays in the comparison. If a worker runs out of memory or time,
the report records an unresolved result and also scores a win for the opponent
in the conservative comparison. Never use this wrapper for interactive play.
"""
import argparse
import ctypes as ct
import hashlib
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import time

from . import pseq
from .protocol import test_range


def memory_limit(mib):
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, Windows x64 ABI.
    class Basic(ct.Structure):
        _fields_ = [
            ("process_time", ct.c_int64), ("job_time", ct.c_int64),
            ("flags", ct.c_uint32), ("minimum", ct.c_size_t), ("maximum", ct.c_size_t),
            ("active", ct.c_uint32), ("affinity", ct.c_size_t),
            ("priority", ct.c_uint32), ("scheduling", ct.c_uint32),
        ]

    class Extended(ct.Structure):
        _fields_ = [
            ("basic", Basic), ("io", ct.c_uint64 * 6), ("process", ct.c_size_t),
            ("job", ct.c_size_t), ("peak_process", ct.c_size_t), ("peak_job", ct.c_size_t),
        ]

    api = ct.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.restype = ct.c_void_p
    api.GetCurrentProcess.restype = ct.c_void_p
    api.SetInformationJobObject.argtypes = [ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_uint32]
    api.AssignProcessToJobObject.argtypes = [ct.c_void_p,ct.c_void_p]
    job = api.CreateJobObjectW(None,None)
    limits = Extended()
    limits.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limits.process = mib * 1024**2
    if (not job or not api.SetInformationJobObject(job,9,ct.byref(limits),ct.sizeof(limits))
            or not api.AssignProcessToJobObject(job,api.GetCurrentProcess())):
        raise ct.WinError(ct.get_last_error())
    return job


def worker(pipe, library, mib):
    memory_limit(mib)
    pseq.initialize(library)
    pipe.send("ready")
    while (request := pipe.recv()) is not None:
        try:
            answer = pseq.play(request)
        except MemoryError:
            pipe.send("memory")
            break
        pipe.send(answer)


class Slot:
    def __init__(self,args):
        self.args = args
        self.pending = None
        self.start()

    def start(self):
        self.pipe, child = mp.Pipe()
        self.process = mp.Process(target=worker, args=(child,self.args.library,self.args.memory),daemon=True)
        self.process.start()
        child.close()
        self.deadline = time.monotonic()+180

    def close(self):
        if self.process.is_alive():
            if self.pending is None:
                self.pipe.send(None)
                self.process.join(3)
            if self.process.is_alive():
                self.process.terminate()
        self.process.join()
        self.process.close()
        self.pipe.close()


def run(args):
    folder = args.out / "pseq"
    folder.mkdir(parents=True, exist_ok=True)
    config = {"source":pseq.COMMIT, "library":hashlib.sha256(args.library.read_bytes()).hexdigest(),
              "protocol":hashlib.sha256(Path(pseq.__file__).read_bytes()).hexdigest(),"preset":256}
    stamp = folder / "signature.json"
    if stamp.exists() and json.loads(stamp.read_bytes()) != config:
        raise ValueError("different C++ adapter or binary")
    stamp.write_text(json.dumps(config,indent=2),encoding="utf8")
    limits = folder/"limits.json"
    identity = dict(mib=args.memory, seconds=args.timeout, driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if limits.exists():
        saved = json.loads(limits.read_bytes())
        if saved["identity"] != identity:
            raise ValueError("different resource settings")
    else:
        limits.write_text(json.dumps(dict(identity=identity, prior_shards=sorted(p.name for p in folder.glob("*.csv"))),
                                     indent=2),encoding="utf8")
    todo, shards = [], {}
    for mode in args.protocols:
        seeds = test_range(mode,"pseq") if not args.pilot else range(7_026_000,7_026_000+args.pilot)
        for i in range(0,len(seeds),512):
            block = seeds[i:i+512]
            path = folder / f"{mode}-{block.start}-{block.stop}.csv"
            if path.exists():
                continue
            shards[path] = (block,{})
            todo.extend((seed,mode,path) for seed in block)
    if not todo:
        return
    queue = iter(todo)
    slots = [Slot(args) for _ in range(args.jobs)]
    try:
        while slots:
            ready = wait([s.pipe for s in slots],timeout=1)
            for slot in slots.copy():
                if slot.pipe in ready:
                    try:
                        result = slot.pipe.recv()
                    except EOFError as exc:
                        raise RuntimeError(f"C++ worker exited during {slot.pending}") from exc
                elif time.monotonic() >= slot.deadline:
                    result = "timeout"
                else:
                    continue
                if result != "ready":
                    if slot.pending is None:
                        raise RuntimeError("C++ worker initialization failed")
                    seed,mode,path = slot.pending
                    restart = result in ("timeout","memory")
                    if restart:
                        print(result,mode,seed,flush=True)
                        result = (seed,result,0,0)
                    block,rows = shards[path]
                    if result[0] != seed:
                        raise RuntimeError("C++ worker returned the wrong deal")
                    rows[seed] = result
                    if len(rows) == len(block):
                        with path.with_suffix(".tmp").open("w",encoding="ascii") as f:
                            for s in block:
                                print(*rows[s],sep=",",file=f)
                        path.with_suffix(".tmp").replace(path)
                        del shards[path]
                        print(mode,block.stop,"remaining shards",len(shards),flush=True)
                    if restart:
                        slot.close()
                        slot.pending = None
                        slot.start()
                        continue
                slot.pending = next(queue,None)
                if slot.pending is None:
                    slot.close()
                    slots.remove(slot)
                else:
                    slot.pipe.send(slot.pending[:2])
                    slot.deadline = time.monotonic()+args.timeout
    finally:
        for slot in slots:
            slot.close()
    if shards:
        raise RuntimeError("incomplete comparison")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("library",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--memory",type=int,default=2048)
    p.add_argument("--timeout",type=int,default=60)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--pilot",type=int,default=0)
    p.add_argument("--protocols",nargs="+",choices=pseq.PROTOCOLS,default=["classic","modern","random"])
    run(p.parse_args())
