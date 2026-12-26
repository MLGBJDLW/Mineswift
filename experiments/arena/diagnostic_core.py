"""Prepare a separate development-only Rust build containing trace probes."""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def prepare(out, source=ROOT / "native"):
    if out.exists():
        raise ValueError("use an empty destination")
    if not (source / "src/frontier/refinement.rs").is_file():
        raise ValueError("the development adapter requires the 0.2.1 native sources")
    shutil.copytree(source / "src", out / "src")
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(source / name, out / name)
    path = out / "src/frontier/mod.rs"
    src = path.read_text(encoding="utf8")
    anchor = "    fn play(&self, py:"
    if src.count(anchor) != 1:
        raise ValueError("cannot locate the offline batch API")
    probe = Path(__file__).with_name("branch_probe.rs").read_text(encoding="utf8")

    def extra(k):
        return Path(__file__).with_name(k + ".rs").read_text(encoding="utf8")

    path.with_name("revision_policy.rs").write_text(extra("revision_policy"), encoding="utf8")
    src = src.replace("mod teacher;", "mod teacher;\nmod revision_policy;")
    insert = probe + "\n" + extra("revise_methods") + "\n"
    path.write_text(src.replace(anchor, insert + anchor) + "\n" + extra("revise"), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=ROOT / "native")
    args = p.parse_args()
    prepare(args.out, args.source)
