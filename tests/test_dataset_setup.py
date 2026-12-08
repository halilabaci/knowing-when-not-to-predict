"""Offline tests: synthetic arrays and tar archives, no dataset downloads."""
from pathlib import Path
import io
import tarfile

import numpy as np
import pytest

from scripts import dataset_setup as ds


@pytest.fixture
def small_data(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "CIFAR_TEST_COUNT", 3)
    clean = np.array([0, 2, 9], dtype=np.int64)
    folder = tmp_path / "arrays"
    folder.mkdir()
    for name in ds.CORRUPTIONS:
        np.save(folder / f"{name}.npy", np.zeros((15, 32, 32, 3), dtype=np.uint8))
    np.save(folder / "labels.npy", np.tile(clean, 5))
    return folder, clean


def make_archive(folder: Path, archive: Path, *, extra=False):
    with tarfile.open(archive, "w") as tar:
        for name in ds.REQUIRED_FILES:
            tar.add(folder / name, arcname=f"CIFAR-10-C/{name}")
        if extra:
            member = tarfile.TarInfo("../../unexpected.txt")
            member.size = 4
            tar.addfile(member, io.BytesIO(b"test"))


def test_verify_repeated_labels(small_data):
    folder, clean = small_data
    ds.verify_corruptions(folder, clean)


def test_verify_shared_labels(small_data):
    folder, clean = small_data
    np.save(folder / "labels.npy", clean)
    ds.verify_corruptions(folder, clean)


def test_reject_misaligned_severity(small_data):
    folder, clean = small_data
    labels = np.tile(clean, 5)
    labels[-1] = 1
    np.save(folder / "labels.npy", labels)
    with pytest.raises(ValueError, match="alignment mismatch"):
        ds.verify_corruptions(folder, clean)


def test_reject_bad_array_shape(small_data):
    folder, clean = small_data
    np.save(folder / "fog.npy", np.zeros((14, 32, 32, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="fog: expected"):
        ds.verify_corruptions(folder, clean)


def test_reject_missing_array(small_data):
    folder, clean = small_data
    (folder / "fog.npy").unlink()
    with pytest.raises(FileNotFoundError, match="fog.npy"):
        ds.verify_corruptions(folder, clean)


def test_extract_only_allowlisted_files(small_data, tmp_path, monkeypatch):
    folder, clean = small_data
    archive = tmp_path / "fixture.tar"
    make_archive(folder, archive, extra=True)
    monkeypatch.setattr(ds, "CIFAR10C_MD5", ds.file_digest(archive, "md5"))
    output = tmp_path / "output"
    ds.extract_required(archive, output, clean)
    assert {p.name for p in output.iterdir()} == {*ds.REQUIRED_FILES, ds.MANIFEST_NAME}
    assert not (tmp_path / "unexpected.txt").exists()
    ds.verify_corruptions(output, clean)
    with (output / "fog.npy").open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"\x01")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ds.verify_corruptions(output, clean)


def test_reject_wrong_archive_digest(small_data, tmp_path):
    folder, clean = small_data
    archive = tmp_path / "fixture.tar"
    make_archive(folder, archive)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="checksum mismatch"):
        ds.extract_required(archive, output, clean)
    assert not output.exists()


def test_existing_arrays_skip_download(small_data, tmp_path, monkeypatch):
    folder, clean = small_data
    folder.rename(tmp_path / "CIFAR-10-C")
    def fail(*args, **kwargs):
        pytest.fail("Existing valid arrays should not trigger a download")
    monkeypatch.setattr(ds, "download_archive", fail)
    ds.prepare_cifar10c(tmp_path, clean, archive=None, keep_archive=False)


def test_cifar10c_verify_uses_clean_test_only(tmp_path, monkeypatch):
    calls = []
    def fake_cifar(root, *, download, train):
        calls.append((download, train))
        return np.array([0, 1, 2])
    monkeypatch.setattr(ds, "cifar10", fake_cifar)
    monkeypatch.setattr(ds, "verify_corruptions", lambda folder, clean_labels: None)
    ds.run_setup("cifar10c", tmp_path, download=False)
    assert calls == [(False, False)]


def test_stream_download_promotes_only_verified_archive(tmp_path, monkeypatch):
    content = b"synthetic archive bytes"
    import hashlib
    monkeypatch.setattr(ds, "CIFAR10C_MD5", hashlib.md5(content, usedforsecurity=False).hexdigest())
    monkeypatch.setattr(ds, "urlopen", lambda *args, **kwargs: io.BytesIO(content))
    path = tmp_path / "archive.tar"
    ds.download_archive(path)
    assert path.read_bytes() == content
    assert not (tmp_path / "archive.tar.part").exists()


def test_stream_download_rejects_bad_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "urlopen", lambda *args, **kwargs: io.BytesIO(b"invalid archive"))
    path = tmp_path / "archive.tar"
    with pytest.raises(ValueError, match="Zenodo MD5"):
        ds.download_archive(path)
    assert not path.exists()
    assert not (tmp_path / "archive.tar.part").exists()
