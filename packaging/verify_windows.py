"""Check a local Windows build against its ZIP and start the extracted app's self-test.

Both arguments must be outputs of a trusted local build. A checksum file
beside a download is not an independent source of trust.
"""

import json
import subprocess
from argparse import ArgumentParser
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def checksum(path):
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def extra(name):
    return name in {"LICENSE", "使用说明.txt"} or name.startswith("_internal/licences/")


def check_contents(bundle, archive, dest):
    originals = {p.relative_to(bundle).as_posix(): p for p in bundle.rglob("*") if p.is_file()}
    rows = {}
    seen = set()
    if not originals or "Mineswift.exe" not in originals:
        raise RuntimeError("missing installed build")
    with ZipFile(archive) as source:
        for member in source.infolist():
            key = member.filename
            node = PurePosixPath(key)
            if (
                member.is_dir()
                or len(node.parts) < 2
                or node.parts[0] != "Mineswift"
                or key != node.as_posix()
                or "\\" in key
                or ":" in key
                or ".." in node.parts
                or key.casefold() in seen
                or member.external_attr >> 28 == 10
            ):
                raise ValueError(f"unexpected path in portable archive: {key}")
            seen.add(key.casefold())
            name = node.relative_to("Mineswift").as_posix()
            installed = originals.pop(name, None)
            if installed is None and not extra(name):
                raise ValueError(f"file not in build: {name}")
            target = dest.joinpath(*node.parts)
            if not target.resolve().is_relative_to(dest.resolve()):
                raise ValueError("bad extraction target")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as src, target.open("xb") as out:
                while data := src.read(1024 * 1024):
                    out.write(data)
            digest = checksum(target)
            if installed is not None and digest != checksum(installed):
                raise ValueError(f"build file differs after extraction: {name}")
            rows[name] = digest
    if originals:
        raise ValueError(f"archive missing {len(originals)} installed files")
    if not {"LICENSE", "使用说明.txt"}.issubset(rows) or not any(
        p.startswith("_internal/licences/rust/") for p in rows
    ):
        raise ValueError("missing guide or third-party notices")
    return rows


def run(args):
    expected = json.loads((args.bundle.parent / "self-test.json").read_bytes())
    digest = checksum(args.archive)
    supplied = args.archive.with_suffix(".zip.sha256").read_text(encoding="ascii").strip().split()
    if supplied != [digest, args.archive.name]:
        raise ValueError("archive checksum mismatch")
    scratch = ROOT / ".nexa"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch, prefix="verify-") as temp:
        dest = Path(temp)
        rows = check_contents(args.bundle, args.archive, dest)
        if rows["Mineswift.exe"] != expected["executable_sha256"]:
            raise ValueError("executable differs from tested build")
        root = dest / "Mineswift"
        fresh = dest / "smoke.json"
        subprocess.run(
            [root / "Mineswift.exe", "--self-test", fresh],
            cwd=root,
            check=True,
            timeout=360,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        result = json.loads(fresh.read_bytes())
        if any(expected.get(key) != value for key, value in result.items()) or set(expected) - set(
            result
        ) != {"native_sha256", "snapshot_sha256", "executable_sha256"}:
            raise ValueError("unpacked tests differ from installed tests")
        for src, field in (
            ("frontier.json", "frontier_sha256"),
            ("frontier_shapes.json", "shapes_sha256"),
            ("tile_polygon.pt", "polygon_sha256"),
            ("tile_expert.pt", "glyph_sha256"),
        ):
            if (
                rows.get("_internal/models/" + src) != result[field]
                or checksum(ROOT / "models" / src) != result[field]
            ):
                raise ValueError(f"changed model {src}")
        report = dict(
            build=expected,
            archive=args.archive.name,
            sha256=digest,
            files=len(rows),
            bytes=args.archive.stat().st_size,
            content_sha256=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
            independently_extracted=True,
            all_installed_files_matched=True,
            unpacked_test_passed=True,
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Verified", len(rows), "files after extraction.", result["version"], digest)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=ROOT / "dist/frontier-v05/Mineswift")
    p.add_argument(
        "--archive", type=Path, default=ROOT / "release/frontier-v05/Mineswift-Windows-x64.zip"
    )
    p.add_argument("--out", type=Path)
    run(p.parse_args())
