"""The GitHub launch path must not replace an existing kit or accept a partial download."""
import hashlib
import importlib.util
from pathlib import Path
import zipfile

import pytest


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    entry = Path(__file__).resolve().parents[3] / "train_ft48_v8.py"
    spec = importlib.util.spec_from_file_location("ft48_entry", entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "ARCHIVE", tmp_path / "input.zip")
    return module


def test_pointer_and_bad_checksum_leave_no_data(launcher):
    target = launcher.ROOT / "ft48-v8-inputs"
    launcher.ARCHIVE.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(SystemExit, match="LFS pointer"):
        launcher.unpack_inputs(target)
    launcher.ARCHIVE.write_bytes(b"x"*2048)
    with pytest.raises(SystemExit, match="checksum mismatch"):
        launcher.unpack_inputs(target)
    assert not target.exists()


def test_extract_once_and_preserve_existing_inputs(launcher):
    target = launcher.ROOT / "ft48-v8-inputs"
    with zipfile.ZipFile(launcher.ARCHIVE, "w") as z:
        z.writestr("bank/manifest.json", "{}")
        z.writestr("teachers/E10--train_verified.npz", b"x"*2048)
    launcher.ARCHIVE_SHA256 = hashlib.sha256(launcher.ARCHIVE.read_bytes()).hexdigest()
    launcher.unpack_inputs(target)
    assert (target/"bank/manifest.json").read_text() == "{}"
    assert (target/"teachers/E10--train_verified.npz").stat().st_size == 2048
    (target/"bank/manifest.json").write_text("custom")
    launcher.unpack_inputs(target)
    assert (target/"bank/manifest.json").read_text() == "custom"
