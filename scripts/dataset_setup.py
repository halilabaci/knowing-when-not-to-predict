"""Download and verify the project's official datasets without tracking data in Git."""
from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data"
CIFAR10C_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
CIFAR10C_MD5 = "56bf5dcef84df0e2308c6dcbcbbd8499"
CIFAR10C_RECORD = "https://zenodo.org/records/2535967"
CORRUPTIONS = ("gaussian_noise", "motion_blur", "fog")
REQUIRED_FILES = tuple(f"{name}.npy" for name in CORRUPTIONS) + ("labels.npy",)
CIFAR_TRAIN_COUNT = 50_000
CIFAR_TEST_COUNT = 10_000
SVHN_TEST_COUNT = 26_032
SEVERITIES = 5
IMAGE_SHAPE = (32, 32, 3)
MANIFEST_NAME = "source_manifest.json"
CHUNK = 1024 * 1024


def file_digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm, usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def check_labels(labels: np.ndarray, count: int, name: str) -> None:
    if labels.shape != (count,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name}: expected {count} integer labels; got {labels.shape}, {labels.dtype}")
    if np.any((labels < 0) | (labels > 9)):
        raise ValueError(f"{name}: labels must be in 0..9")


def cifar10(root: Path, *, download: bool, train: bool) -> np.ndarray:
    # Import only when needed, so archive helpers and tests can run independently.
    from torchvision.datasets import CIFAR10

    ds = CIFAR10(root=str(root), train=train, download=download)
    count = CIFAR_TRAIN_COUNT if train else CIFAR_TEST_COUNT
    name = f"CIFAR-10 {'train' if train else 'test'}"
    if len(ds) != count or ds.data.shape != (count, *IMAGE_SHAPE) or ds.data.dtype != np.uint8:
        raise ValueError(f"{name}: unexpected image count, shape or dtype")
    labels = np.asarray(ds.targets)
    check_labels(labels, count, name)
    print(f"[OK] {name}: {count:,} images")
    return labels


def svhn(root: Path, *, download: bool) -> None:
    from torchvision.datasets import SVHN

    ds = SVHN(root=str(root), split="test", download=download)
    if len(ds) != SVHN_TEST_COUNT or ds.data.shape != (SVHN_TEST_COUNT, 3, 32, 32) or ds.data.dtype != np.uint8:
        raise ValueError("SVHN test: unexpected image count, shape or dtype")
    check_labels(np.asarray(ds.labels), SVHN_TEST_COUNT, "SVHN test")
    print(f"[OK] SVHN test: {SVHN_TEST_COUNT:,} images (digit labels)")


def verify_corruptions(folder: Path, clean_labels: np.ndarray) -> None:
    """Verify required files and all severity labels against clean CIFAR-10 test."""
    check_labels(clean_labels, CIFAR_TEST_COUNT, "CIFAR-10 test")
    for name in REQUIRED_FILES:
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing {folder / name}")
    labels = np.load(folder / "labels.npy", mmap_mode="r", allow_pickle=False)
    if labels.shape == (CIFAR_TEST_COUNT,):
        check_labels(labels, CIFAR_TEST_COUNT, "CIFAR-10-C")
        if not np.array_equal(labels, clean_labels):
            raise ValueError("CIFAR-10-C labels do not match clean test order")
    elif labels.shape == (SEVERITIES * CIFAR_TEST_COUNT,):
        check_labels(labels, SEVERITIES * CIFAR_TEST_COUNT, "CIFAR-10-C")
        for s in range(SEVERITIES):
            block = labels[s * CIFAR_TEST_COUNT:(s + 1) * CIFAR_TEST_COUNT]
            if not np.array_equal(block, clean_labels):
                raise ValueError(f"CIFAR-10-C severity {s + 1}: label alignment mismatch")
    else:
        raise ValueError(f"CIFAR-10-C labels: unexpected shape {labels.shape}")
    del labels
    for corruption in CORRUPTIONS:
        data = np.load(folder / f"{corruption}.npy", mmap_mode="r", allow_pickle=False)
        expected = (SEVERITIES * CIFAR_TEST_COUNT, *IMAGE_SHAPE)
        if data.shape != expected or data.dtype != np.uint8:
            raise ValueError(f"{corruption}: expected uint8 {expected}; got {data.dtype} {data.shape}")
        del data
        print(f"[OK] {corruption}: {SEVERITIES} x {CIFAR_TEST_COUNT:,} images; labels aligned")
    manifest_path = folder / MANIFEST_NAME
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("archive_md5") != CIFAR10C_MD5:
            raise ValueError("CIFAR-10-C manifest has unexpected source archive checksum")
        for name in REQUIRED_FILES:
            if file_digest(folder / name, "sha256") != manifest["files_sha256"].get(name):
                raise ValueError(f"CIFAR-10-C SHA-256 mismatch: {name}")
        print("[OK] Extracted file hashes match the local source manifest")
    else:
        print("[NOTE] No source manifest: structure and labels verified, archive provenance not verified.")


def download_archive(path: Path) -> None:
    """Stream download; never promote an incomplete or checksum-invalid archive."""
    part = path.with_suffix(path.suffix + ".part")
    print(f"Downloading official CIFAR-10-C archive (~2.9 GB) to {path}", flush=True)
    try:
        request = Request(CIFAR10C_URL, headers={"User-Agent": "ceng418-dataset-setup/1.0"})
        h = hashlib.md5(usedforsecurity=False)
        received = 0
        next_update = 128 * CHUNK
        with urlopen(request, timeout=120) as response, part.open("wb") as out:
            for chunk in iter(lambda: response.read(CHUNK), b""):
                out.write(chunk)
                h.update(chunk)
                received += len(chunk)
                if received >= next_update:
                    print(f"  {received / CHUNK:,.0f} MiB downloaded", flush=True)
                    next_update += 128 * CHUNK
        if h.hexdigest() != CIFAR10C_MD5:
            raise ValueError("Downloaded CIFAR-10-C archive does not match Zenodo MD5")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def extract_required(archive: Path, folder: Path, clean_labels: np.ndarray) -> None:
    """Check source archive, extract only exact allowlisted regular files into staging."""
    if file_digest(archive, "md5") != CIFAR10C_MD5:
        raise ValueError(f"Archive checksum mismatch: {archive}. Obtain the official CIFAR-10-C.tar.")
    wanted = {f"CIFAR-10-C/{name}": name for name in REQUIRED_FILES}
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cifar10c-", dir=folder.parent) as tmp:
        stage = Path(tmp)
        seen: set[str] = set()
        with tarfile.open(archive, "r:*") as tar:
            for member in tar:
                normalized = member.name.removeprefix("./")
                if normalized not in wanted:
                    continue  # Never use extractall or archive-controlled output paths.
                name = wanted[normalized]
                if not member.isfile() or name in seen:
                    raise ValueError(f"Unexpected or duplicate archive member: {member.name}")
                stream = tar.extractfile(member)
                if stream is None:
                    raise ValueError(f"Cannot read archive member: {member.name}")
                with stream, (stage / name).open("wb") as out:
                    shutil.copyfileobj(stream, out, length=CHUNK)
                seen.add(name)
        if seen != set(REQUIRED_FILES):
            raise ValueError(f"Archive is missing required files: {sorted(set(REQUIRED_FILES) - seen)}")
        manifest = {
            "source": CIFAR10C_RECORD,
            "archive_md5": CIFAR10C_MD5,
            "files_sha256": {name: file_digest(stage / name, "sha256") for name in REQUIRED_FILES},
        }
        (stage / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verify_corruptions(stage, clean_labels)
        folder.mkdir(parents=True, exist_ok=True)
        for name in (*REQUIRED_FILES, MANIFEST_NAME):
            (stage / name).replace(folder / name)


def prepare_cifar10c(root: Path, clean_labels: np.ndarray, *, archive: Path | None, keep_archive: bool) -> None:
    folder = root / "CIFAR-10-C"
    if archive is None and all((folder / name).is_file() for name in REQUIRED_FILES):
        print("CIFAR-10-C required arrays already exist; verifying without re-downloading.")
        verify_corruptions(folder, clean_labels)
        return
    path = archive if archive is not None else root / "CIFAR-10-C.tar"
    downloaded_here = False
    if not path.is_file():
        if archive is not None:
            raise FileNotFoundError(f"Provided archive not found: {path}")
        if shutil.disk_usage(root).free < 4 * 1024**3:
            raise OSError("Need at least 4 GiB free for the archive and required extracted arrays.")
        download_archive(path)
        downloaded_here = True
    extract_required(path, folder, clean_labels)
    if downloaded_here and not keep_archive:
        path.unlink()
    print(f"[OK] CIFAR-10-C ready at {folder}")


def run_setup(dataset: str, root: Path, *, download: bool, archive: Path | None = None, keep_archive: bool = False) -> None:
    if download:
        root.mkdir(parents=True, exist_ok=True)
    print(f"Data root: {root}")
    clean_labels = None
    if dataset in ("cifar10", "all"):
        cifar10(root, download=download, train=True)
        clean_labels = cifar10(root, download=download, train=False)
    if dataset in ("svhn", "all"):
        svhn(root, download=download)
    if dataset in ("cifar10c", "all"):
        if clean_labels is None:
            # Clean CIFAR-10 test labels are required for alignment verification.
            clean_labels = cifar10(root, download=download, train=False)
        if download:
            prepare_cifar10c(root, clean_labels, archive=archive, keep_archive=keep_archive)
        else:
            verify_corruptions(root / "CIFAR-10-C", clean_labels)
    print(f"[OK] Dataset setup/verification complete: {dataset}")
