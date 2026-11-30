"""Build a portable app from one source snapshot and test both the staged and installed EXE."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def check_app(bundle,report):
    result=subprocess.run([bundle/"Mineswift.exe","--self-test",report],cwd=bundle,
                          creationflags=subprocess.CREATE_NO_WINDOW,timeout=120)
    if result.returncode or not report.is_file():
        detail=report.read_text(encoding="utf8") if report.is_file() else "no self-test report"
        raise RuntimeError(f"Packaged executable failed ({result.returncode}): {detail}")
    return json.loads(report.read_bytes())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="deep-upgrade")
    parser.add_argument("--zip",action="store_true")
    args=parser.parse_args()
    if Path(args.name).name!=args.name or args.name in ("",".",".."):
        parser.error("--name must be one directory name")
    root=Path(__file__).resolve().parents[1]
    cache=root/".nexa"
    cache.mkdir(exist_ok=True)
    stage=Path(mkdtemp(prefix="windows-snapshot-",dir=cache)).resolve()
    inputs=[root/"Mineswift.spec",root/"packaging/windows_entry.py",*sorted((root/"ms").glob("*.py")),
            root/"ms/web_grid.js",*[root/"models"/name for name in
                ("belief_rl.pt","belief_counterfactual.pt","tile_vision.pt","tile_chroma.pt")]]
    for path in inputs:
        destination=stage/path.relative_to(root)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,destination)
    manifest={str(p.relative_to(root)):digest(stage/p.relative_to(root)) for p in inputs}
    if any(digest(p)!=manifest[str(p.relative_to(root))] for p in inputs):
        raise RuntimeError("a build input changed while taking the snapshot")
    print("Source snapshot",stage,flush=True)
    env=os.environ.copy()
    env["PYINSTALLER_CONFIG_DIR"]=str(stage/"cache")
    env.pop("PYTHONPATH",None)
    with (stage/"build.log").open("w",encoding="utf8") as log:
        result=subprocess.run([sys.executable,"-m","PyInstaller","--clean","--noconfirm",
                               str(stage/"Mineswift.spec")],cwd=stage,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError((stage/"build.log").read_text(encoding="utf8",errors="replace")[-2500:])
    staged=(stage/"dist/Mineswift").resolve()
    check_app(staged,stage/"staged-check.json")
    parent=(root/"dist"/args.name).resolve()
    parent.mkdir(parents=True,exist_ok=True)
    target=(parent/"Mineswift").resolve()
    prior=(stage/"prior-distribution").resolve()
    if (not parent.is_relative_to((root/"dist").resolve()) or target.parent!=parent or
            not staged.is_relative_to(stage) or prior.parent!=stage):
        raise RuntimeError("unexpected generated bundle location")
    if target.exists():
        target.rename(prior)
    try:
        staged.rename(target)
        smoke=check_app(target,stage/"installed-check.json")
    except BaseException:
        if target.exists():
            target.rename(stage/"failed-installation")
        if prior.exists():
            prior.rename(target)
        raise
    smoke.update(executable_sha256=digest(target/"Mineswift.exe"),
                 snapshot_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest())
    (root/"reports/deep_packaged_smoke.json").write_text(json.dumps(smoke,indent=2),encoding="utf8")
    print("Installed and verified",target,flush=True)
    if args.zip:
        subprocess.run([sys.executable,str(root/"packaging/portable_zip.py"),"--bundle",str(target),
                        "--destination",str(root/"release"/args.name)],check=True,cwd=root)


if __name__=="__main__":
    main()
