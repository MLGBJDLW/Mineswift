"""将已构建的 Windows 便携目录打包，并生成 SHA-256 校验文件。"""
from hashlib import file_digest
from importlib.metadata import distribution
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def add_native_licenses(archive, manifest):
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--manifest-path", str(manifest)]
    )
    for package in json.loads(metadata)["packages"]:
        if package["source"] is None:
            continue
        crate = Path(package["manifest_path"]).parent
        notices = sorted(f for f in crate.iterdir() if f.is_file()
                         and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT")))
        if not notices:
            raise RuntimeError(f"缺少 Rust 依赖的许可文件：{package['name']} {package['version']}")
        destination = f"Mineswift/_internal/licences/rust/{package['name']}-{package['version']}"
        for notice in notices:
            archive.write(notice, f"{destination}/{notice.name}")


def main():
    import argparse
    root = Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,default=root/"dist"/"frontier-v05"/"Mineswift")
    parser.add_argument("--destination",type=Path,default=root/"release"/"frontier-v05")
    parser.add_argument("--native-manifest",type=Path,default=root/"native"/"Cargo.toml")
    options=parser.parse_args()
    bundle=options.bundle
    for required in ("Mineswift.exe", "_internal/models/belief_rl.pt", "_internal/models/tile_vision.pt",
                     "_internal/models/belief_counterfactual.pt","_internal/models/tile_chroma.pt",
                     "_internal/models/tile_question.pt","_internal/models/tile_printed.pt",
                     "_internal/models/belief_stage3.pt","_internal/models/tile_expert.pt",
                     "_internal/models/tile_polygon.pt","_internal/models/frontier.json",
                     "_internal/models/frontier_shapes.json","_internal/ms/web_grid.js"):
        if not (bundle / required).is_file():
            raise SystemExit(f"缺少 {required}，请先运行 python packaging/build_windows.py --name frontier-v05 --zip")
    destination=options.destination
    destination.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination) as temporary:
        archive = Path(temporary) / "Mineswift-Windows-x64.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=6) as out:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    out.write(path, Path("Mineswift") / path.relative_to(bundle))
            out.write(root / "LICENSE", "Mineswift/LICENSE")
            guide = (root/"packaging"/"quick_start.txt").read_text(encoding="utf8")
            out.writestr("Mineswift/使用说明.txt",guide.replace("\n","\r\n").encode("utf-8-sig"))
            out.write(Path(sys.base_prefix) / "LICENSE.txt", "Mineswift/_internal/licences/python/LICENSE.txt")
            installer = distribution("pyinstaller")
            notice = next(f for f in installer.files if f.name == "COPYING.txt" and ".dist-info/" in str(f))
            out.write(installer.locate_file(notice), "Mineswift/_internal/licences/pyinstaller/COPYING.txt")
            add_native_licenses(out, options.native_manifest)
        with ZipFile(archive) as checked:
            damaged = checked.testzip()
            if damaged:
                raise RuntimeError(f"压缩包校验失败：{damaged}")
        with archive.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        checksum = archive.with_suffix(".zip.sha256")
        checksum.write_text(f"{digest}  {archive.name}\n", encoding="ascii")
        archive.replace(destination / archive.name)
        checksum.replace(destination / checksum.name)
    print(f"{digest}  {destination / archive.name}")


if __name__ == "__main__":
    main()
