"""Rebuild the strength checkpoints from generated boards or from trained heads.

All paths are caller-provided. No benchmark or desktop-capture data are needed.
"""

import json
import subprocess
import sys
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from .bundle import bundle

SETTINGS = dict(worlds=16384, work=32_000_000, orientation_draws=256, match_draws=128)


def steps(folder: Path, jobs: int, device: str):
    def train(source, name, seed, epochs, networks=5, search=False):
        return [
            "train",
            folder / source,
            "--model",
            folder / (name + ".json"),
            "--report",
            folder / (name + "-report.json"),
            "--device",
            device,
            "--seed",
            seed,
            "--members",
            networks,
            "--epochs",
            epochs,
            *(["--search"] if search else []),
        ]

    def slate(source, name, ref, seed, epochs, networks):
        return [
            "slate_model",
            folder / source,
            folder / (name + ".json"),
            folder / (name + "-report.json"),
            "--seed",
            seed,
            "--members",
            networks,
            "--epochs",
            epochs,
            "--device",
            device,
            "--reference",
            folder / (ref + ".json"),
        ]

    yield ["collect", folder / "training", "--chunk", 500, "--jobs", jobs]
    yield train("training", "prior1", 8250001, 45, 4)
    yield [
        "collect",
        folder / "advanced",
        "--start",
        8500000,
        "--games",
        120000,
        "--strength",
        5,
        "--draws",
        96,
        "--arms",
        5,
        "--chunk",
        250,
        "--prior",
        folder / "prior1.json",
        "--jobs",
        jobs,
    ]
    yield train("advanced", "prior2", 8650000, 60)
    yield ["refresh_search", folder / "advanced", folder / "refined", "--jobs", jobs]
    yield train("refined", "search3", 8650401, 64, search=True)
    yield slate("refined", "slate", "search3", 8699507, 56, 3)
    yield ["extend_search", folder / "refined", folder / "refined256", "--jobs", jobs]
    yield train("refined256", "search4", 8650801, 64, search=True)
    yield slate("refined256", "slate4", "search4", 8699577, 60, 5)
    yield ["variants", folder / "multi", "--jobs", jobs]
    yield train("multi", "priorshape", 9245000, 55, 4)
    yield [
        "variants",
        folder / "multi2",
        "--first",
        9300000,
        "--draws",
        96,
        "--prior",
        folder / "priorshape.json",
        "--jobs",
        jobs,
    ]
    yield train("multi2", "priorshape2", 9500201, 55)
    yield train("multi2", "searchshape2", 9500401, 55, search=True)
    yield slate("multi2", "slshape", "searchshape2", 9510953, 58, 5)


def serialize(data):
    # Release archive uses Windows CRLF independently of the build machine.
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode("ascii") + b"\r\n"


def baseline(checkpoint, destination):
    data = json.loads(checkpoint.read_bytes())
    old = data["settings"].pop("refinement")
    if old != SETTINGS or data["schema"] != "mineswift-frontier-v1":
        raise ValueError("not the evaluated checkpoint layout")
    destination.write_bytes(serialize(data))


def assemble(folder, destination):
    destination.mkdir(exist_ok=True, parents=True)
    common = dict(worlds=4096, work=1_100_000, arms=5, width=0.04, pockets=True)
    stage = destination / "first_stage.json"
    full = destination / "frontier.json"
    shapes = destination / "frontier_shapes.json"
    control = destination / "frontier_control.json"
    bundle(
        folder / "prior2.json",
        folder / "search3.json",
        stage,
        **common,
        strength=6,
        draws=256,
        direct=0.15,
        blend=1.0,
        context=folder / "slate.json",
    )
    bundle(
        folder / "prior2.json",
        folder / "search4.json",
        control,
        **common,
        strength=6,
        draws=512,
        block=128,
        retain=3,
        gap=0.01,
        direct=0.05,
        conditional=True,
        blend=1.0,
        context=folder / "slate4.json",
        first_stage=stage,
    )
    bundle(
        folder / "priorshape2.json",
        folder / "searchshape2.json",
        shapes,
        **common,
        strength=1,
        draws=64,
        blend=0.85,
        context=folder / "slshape.json",
        context_blend=0.8,
    )
    for p in (stage, control, shapes):
        p.write_bytes(serialize(json.loads(p.read_bytes())))
    data = json.loads(control.read_bytes())
    data["settings"]["refinement"] = SETTINGS
    full.write_bytes(serialize(data))
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in (stage, control, full, shapes)}


def run(args):
    if args.jobs < 1:
        raise ValueError("positive worker count required")
    if args.base_only:
        args.out.mkdir(parents=True, exist_ok=True)
        output = args.out / "frontier_control.json"
        baseline(args.base_only, output)
        print(sha256(output.read_bytes()).hexdigest())
        return
    commands = [
        [sys.executable, "-m", "experiments.arena." + step[0], *map(str, step[1:])]
        for step in steps(args.data, args.jobs, args.device)
    ]
    if args.plan:
        print(json.dumps(commands, indent=2))
        return
    if not args.assemble_only:
        args.data.mkdir(exist_ok=True, parents=True)
        for command in commands:
            print(command[2], command[3], flush=True)
            subprocess.run(command, check=True)
    print(json.dumps(assemble(args.data, args.out), indent=2))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--jobs", type=int, default=4)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--assemble-only", action="store_true")
    mode.add_argument("--base-only", type=Path, metavar="CHECKPOINT")
    run(p.parse_args())
