"""Archive verifier must inspect files after extraction, including the native runtime."""

import importlib.util
from pathlib import Path
from zipfile import ZipFile

import pytest


def verify_module():
    path = Path(__file__).resolve().parents[1] / "packaging" / "verify_windows.py"
    spec = importlib.util.spec_from_file_location("portable_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("change", ["ok", "extra", "missing", "different", "escape", "duplicate"])
def test_compare_all_extracted_files_to_the_installed_bundle(tmp_path, change):
    bundle = tmp_path / "installed"
    bundle.mkdir()
    (bundle / "Mineswift.exe").write_bytes(b"tiny test fixture")
    (bundle / "_internal").mkdir()
    (bundle / "_internal" / "runtime.pyd").write_bytes(b"compiled fixture")
    zip_path = tmp_path / "bundle.zip"
    with ZipFile(zip_path, "w") as f:
        f.write(bundle / "Mineswift.exe", "Mineswift/Mineswift.exe")
        if change != "missing":
            f.writestr(
                "Mineswift/_internal/runtime.pyd",
                b"different" if change == "different" else b"compiled fixture",
            )
        f.writestr("Mineswift/LICENSE", "License")
        f.writestr("Mineswift/使用说明.txt", "Guide")
        f.writestr("Mineswift/_internal/licences/rust/a/LICENSE", "A")
        if change == "escape":
            f.writestr("Mineswift/../../unsafe", "x")
        if change == "duplicate":
            f.writestr("Mineswift/mineswift.exe", "x")
        if change == "extra":
            f.writestr("Mineswift/something-else", "x")
    verify = verify_module().check_contents
    if change == "ok":
        assert len(verify(bundle, zip_path, tmp_path / "unpacked")) == 5
    else:
        with pytest.raises(ValueError):
            verify(bundle, zip_path, tmp_path / "unpacked")
    assert not (tmp_path / "unsafe").exists()
