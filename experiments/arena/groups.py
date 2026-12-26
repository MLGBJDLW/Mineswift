"""Run gamescomputersplay with deduplicated enumeration and full trace replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

from ms.board import COVERED,FLAG
from .boards import deal,verify
from .protocol import HOLDOUT,test_range

HEAD="41c99aefb17ea20a3d483de47e9cd718f7cc77a7"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mine_subsets(size,count):
    """Enumerate each set of selected cells once, in first-appearance order.

    The original recursion visits all k! permutations of every k-subset
    before inserting a tuple into a set. The first path to any subset
    visits its indices in increasing order. No solver decision is changed.
    """
    if count<0:
        return set()
    result=set()
    for selected in combinations(range(size),count):
        mask=[False]*size
        for i in selected:
            mask[i]=True
        result.add(tuple(mask))
    return result


def setup(folder):
    global mg,solver,helper
    sys.path.insert(0,str(folder.resolve()))
    import minesweeper_game as mg
    import minesweeper_solver as solver
    import minesweeper_classes as groups
    for n in range(9):
        for k in range(n+1):
            if list(groups.all_mines_positions(n,k))!=list(mine_subsets(n,k)):
                raise AssertionError("subset enumeration order changed")
    groups.all_mines_positions=mine_subsets
    helper=mg.MinesweeperHelper(mg.GAME_EXPERT.shape,wrap_around=False)
    if mg.GAME_EXPERT.shape!=(30,16) or mg.GAME_EXPERT.mines!=99:
        raise ValueError("wrong opponent settings")


def play(task):
    mode,seed = task
    # Use the package's normal random tie breaker, with a deterministic
    # independent stream. Its solver sees only a freshly copied visible array.
    random.seed(0x507F21A39B ^ seed)
    field,start=deal(seed,mode)
    player=solver.MinesweeperSolver(mg.GAME_EXPERT,helper)
    clicks=[start]
    guesses=0
    while not field.won and not field.exploded:
        before = field.observation()
        view = np.where(before==COVERED,mg.CELL_COVERED,
                        np.where(before==FLAG,mg.CELL_MINE,before)).T.astype(np.int64)
        safe,flags=player.solve(view,deterministic=False,optimize_for_speed=False)
        gambling=player.last_move_info[0] in ("Probability","Last Resort")
        for x,y in safe or ():
            if not (0<=x<30 and 0<=y<16):
                raise ValueError("invalid coordinate")
            i=int(y*30+x)
            if field.visible[i] >= 0:
                continue
            if field.visible[i] != COVERED:
                raise ValueError("opponent selected a flag")
            guesses+=int(gambling)
            clicks.append(i)
            field.click(i)
            if field.exploded or field.won:
                break
        if field.exploded or field.won:
            break
        for x,y in flags or ():
            i=int(y*30+x)
            if not (0<=x<30 and 0<=y<16 and field.visible[i]==COVERED):
                raise ValueError("invalid flag")
            field.flag(i)
        if np.array_equal(before,field.observation()):
            raise ValueError(f"opponent stalled on {mode} {seed}")
    status = "win" if field.won else "guess" if gambling else "logic"
    return seed,status,guesses," ".join(map(str,clicks))


def run(args):
    def git(*cmd):
        return subprocess.check_output(["git","-C",str(args.source),*cmd],text=True).strip()
    if git("rev-parse","HEAD")!=HEAD or git("status","--porcelain","--untracked-files=no"):
        raise ValueError("a clean checkout of the pinned solver is required")
    signature=dict(head=HEAD,adapter=digest(Path(__file__)),python=sys.version.split()[0],
                   numpy=np.__version__,optimize_for_speed=False,deterministic=False,
                   enumeration="unique subsets in first-insertion order")
    dest=args.out/"groups"
    dest.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs,initializer=setup,initargs=(args.source,)) as pool:
        for i,mode in enumerate(HOLDOUT):
            first=7_650_000+1000*i
            seeds=range(first,first+128) if args.pilot else test_range(mode,"groups")
            for offset in range(0,len(seeds),512):
                batch=seeds[offset:offset+512]
                file=dest/f"{mode}-{batch.start}-{batch.stop}.csv"
                stamp=file.with_suffix(".json")
                if stamp.exists():
                    info=json.loads(stamp.read_bytes())
                    if info["signature"]!=signature or info["results"]!=digest(file):
                        raise ValueError("incompatible or modified results")
                    continue
                t=time.perf_counter()
                trace=file.with_suffix(".trace")
                with trace.open("w",encoding="ascii") as out:
                    jobs=((mode,seed) for seed in batch)
                    for line in pool.map(play,jobs,chunksize=4):
                        print(*line,file=out,sep=",")
                with trace.open(encoding="ascii") as f, file.open("w",encoding="ascii") as out:
                    n=verify(batch,mode,f,out)
                elapsed=time.perf_counter()-t
                stamp.write_text(json.dumps(dict(signature=signature,verified=n,elapsed=elapsed,
                    trace=digest(trace),results=digest(file)),indent=2),encoding="ascii")
                print(mode,batch.stop,"verified",n,round(elapsed,2),"s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--pilot",action="store_true")
    run(p.parse_args())
