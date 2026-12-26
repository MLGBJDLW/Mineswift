"""Build a portable app from one source snapshot and test both the staged and installed EXE."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import gettempdir, mkdtemp


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def check_app(bundle,report):
    result=subprocess.run([bundle/"Mineswift.exe","--self-test",report],cwd=bundle,
                          creationflags=subprocess.CREATE_NO_WINDOW,timeout=300)
    if result.returncode or not report.is_file():
        detail=report.read_text(encoding="utf8") if report.is_file() else "no self-test report"
        raise RuntimeError(f"Packaged executable failed ({result.returncode}): {detail}")
    return json.loads(report.read_bytes())


def build_native(stage, root, env):
    """Compile the extension from this snapshot with portable diagnostic paths."""
    paths = {
        Path.home(): "/build-user",
        Path(gettempdir()): "/tmp",
        Path(env.get("CARGO_HOME", Path.home() / ".cargo")): "/cargo",
        Path(env.get("RUSTUP_HOME", Path.home() / ".rustup")): "/rustup",
        root: "/mineswift",
        stage: "/mineswift",
    }
    encoded = env.get("CARGO_ENCODED_RUSTFLAGS")
    flags = encoded.split("\x1f") if encoded else env.get("RUSTFLAGS", "").split()
    for path, public in paths.items():
        for spelling in dict.fromkeys((str(path.resolve()), path.resolve().as_posix())):
            flags.append(f"--remap-path-prefix={spelling}={public}")
    native_env = dict(env, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags))
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps",
                    "--no-compile", "--target", str(stage), str(stage / "native")],
                   cwd=stage, env=native_env, check=True)
    module = stage / "_mineswift_core" / "_mineswift_core.pyd"
    binary = module.read_bytes().lower()
    for path in paths:
        for spelling in (str(path.resolve()), path.resolve().as_posix()):
            if any(spelling.lower().encode(codec) in binary for codec in ("utf-8", "utf-16le")):
                raise RuntimeError("native binary contains a local build path")
    return module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="frontier-v05")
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
                ("belief_rl.pt","belief_counterfactual.pt","tile_vision.pt","tile_chroma.pt","tile_question.pt",
                 "tile_printed.pt","belief_stage3.pt","tile_expert.pt","tile_polygon.pt",
                 "frontier.json","frontier_shapes.json")],
            *[root/"native"/name for name in ("Cargo.toml","Cargo.lock","pyproject.toml")],
            *sorted((root/"native/src").rglob("*.rs"))]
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
    native = build_native(stage, root, env)
    with (stage/"build.log").open("w",encoding="utf8") as log:
        result=subprocess.run([sys.executable,"-m","PyInstaller","--clean","--noconfirm",
                               str(stage/"Mineswift.spec")],cwd=stage,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError((stage/"build.log").read_text(encoding="utf8",errors="replace")[-2500:])
    staged=(stage/"dist/Mineswift").resolve()
    if digest(staged / "_internal" / native.relative_to(stage)) != digest(native):
        raise RuntimeError("the packaged native library differs from the snapshot build")
    staged_result=check_app(staged,stage/"staged-check.json")
    for field,name in (("frontier_sha256","frontier.json"),("shapes_sha256","frontier_shapes.json"),
                       ("polygon_sha256","tile_polygon.pt"),("glyph_sha256","tile_expert.pt")):
        if staged_result[field] != manifest[str(Path("models")/name)]:
            raise RuntimeError(f"packaged checkpoint differs from source snapshot: {name}")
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
        if staged_result!=smoke:
            raise RuntimeError("self-test differs after installing the app")
    except BaseException:
        if target.exists():
            target.rename(stage/"failed-installation")
        if prior.exists():
            prior.rename(target)
        raise
    smoke.update(executable_sha256=digest(target/"Mineswift.exe"),native_sha256=digest(native),
                 snapshot_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest())
    (parent / "self-test.json").write_text(json.dumps(smoke, indent=2), encoding="utf8")
    print("Installed and verified",target,flush=True)
    if args.zip:
        subprocess.run([sys.executable,str(root/"packaging/portable_zip.py"),"--bundle",str(target),
                        "--destination",str(root/"release"/args.name),
                        "--native-manifest",str(stage/"native/Cargo.toml")],check=True,cwd=root)


if __name__=="__main__":
    main()
