"""Compile and verify a headless Ed Logg v1.2g comparison on Windows."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from .boards import generate, verify
from .protocol import HOLDOUT, test_range

COMMIT = "2e8868d737bf4e5de79ea9b711a30a51d9debe64"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(lib, work):
    def git(*args):
        return subprocess.check_output(["git","-C",lib,*args],text=True).strip()
    if git("rev-parse","HEAD") != COMMIT or git("status","--porcelain"):
        raise ValueError("a clean v1.2g checkout is required")
    work.mkdir(exist_ok=True,parents=True)
    # GCC rejects a goto past a declaration accepted by MSVC. End the
    # lifetime of the skipped locals before the target. No expression changes.
    tank = (lib/"tank.cpp").read_bytes().splitlines(keepends=True)
    # The public KnownProb follows a neighbor's perimeter index even
    # for an off-perimeter tile. Such a tile has no linked pair to inspect.
    # Restrict the four lookups to registered perimeter cells in this build.
    fixed = 0
    for i in range(1890,1983):
        if b"else if (exposed[" in tank[i]:
            tank[i],n = re.subn(rb"exposed(\[.+?\]\[.+?\]) < 0\)",
                                rb"exposed\1 < 0 && listUsed\1 >= 0)",tank[i])
            fixed += n
    if fixed != 4:
        raise ValueError("unexpected linked-pair implementation")
    for i in (2679,2672,2031,2018):
        tank.insert(i-1, b"}\n" if i in (2679,2031) else b"{\n")
    (work/"tank.cpp").write_bytes(b"".join(tank))
    game = (lib/"game.cpp").read_bytes().splitlines(keepends=True)
    if b"puzzle[y][x]" not in game[204]:
        raise ValueError("mismatched upstream reveal code")
    # Record real openings just after the no-op check, before the result.
    game.insert(204,b"    record_open(x,y);\n")
    game.insert(1,b"void record_open(int,int);\n")
    (work/"game.cpp").write_bytes(b"".join(game))
    adapter = Path(__file__).with_suffix(".cpp")
    exe = work/"logg.exe"
    subprocess.run(["g++","-std=c++17","-w","-O3","-ffunction-sections","-fdata-sections",
                    "-DNDEBUG","-I",lib,adapter,work/"game.cpp",work/"tank.cpp",
                    lib/"fastSolve.cpp",lib/"hash.cpp",lib/"rand.cpp",
                    "-Wl,--gc-sections","-Wl,--stack,33554432","-Wl,--no-insert-timestamp","-o",exe],check=True)
    return exe


def run(args):
    folder = args.out/"logg"
    exe = build(args.checkout.resolve(),folder/"build")
    signature = dict(head=COMMIT, cpp=sha(Path(__file__).with_suffix(".cpp")),
                     driver=sha(Path(__file__)), preset="v1.2g default, 1000 solutions, KnownProb index guard")
    for i,mode in enumerate(HOLDOUT):
        first = 7_030_000 + 10000*i
        seeds = range(first,first+args.pilot) if args.pilot else test_range(mode,"logg")
        for k in range(0,len(seeds),5000):
            block = seeds[k:k+5000]
            prefix = folder/f"{mode}-{block.start}-{block.stop}"
            meta = prefix.with_suffix(".json")
            output = prefix.with_suffix(".csv")
            if meta.exists():
                saved = json.loads(meta.read_bytes())
                if saved["signature"]!=signature or saved["results"]!=sha(output):
                    raise ValueError("changed comparison inputs")
                continue
            deals = prefix.with_suffix(".boards")
            with deals.open("w",encoding="ascii") as f:
                generate(block,mode,f)
            trace = prefix.with_suffix(".trace")
            start = time.perf_counter()
            with deals.open("rb") as inp, trace.open("wb") as out:
                subprocess.run([exe.resolve()],stdin=inp,stdout=out,cwd=exe.parent,check=True)
            elapsed = time.perf_counter()-start
            with trace.open(encoding="ascii") as stream,output.open("w",encoding="ascii") as f:
                n = verify(block,mode,stream,f)
            meta.write_text(json.dumps(dict(signature=signature,binary=sha(exe),verified=n,
                                            results=sha(output),trace=sha(trace),deals=sha(deals),
                                            seconds=elapsed),indent=2),encoding="utf8")
            print(mode,block.stop,"verified",n,round(elapsed,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pilot",type=int)
    run(p.parse_args())
