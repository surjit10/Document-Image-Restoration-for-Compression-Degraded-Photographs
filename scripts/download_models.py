#!/usr/bin/env python3
"""Download and verify official pretrained model checkpoints for FBCNN and DE-GAN."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request
import zipfile

from src.models.checkpoints import verify_sha256

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FBCNN_URL = "https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth"
FBCNN_TARGET = PROJECT_ROOT / "models/checkpoints/fbcnn/fbcnn_color.pth"
FBCNN_SHA256 = "8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8"

DEGAN_GDRIVE_ID = "1J_t-TzR2rxp94SzfPoeuJniSFLfY3HM-"
DEGAN_ZIP_TARGET = PROJECT_ROOT / "models/checkpoints/degan/degan_official_weights.zip"
DEGAN_ZIP_SHA256 = "91f33d11c87d042a00de2912e3828fe291be5247ab76a5ffb09551d47a3cc70b"
DEGAN_H5_TARGET = PROJECT_ROOT / "models/checkpoints/degan/binarization_generator_weights.h5"
DEGAN_H5_SHA256 = "e3068c8ac7034f52411d47f08e9bb32e1de1b51d4d54e052951cce0d8bf66342"


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest} ...")
    urllib.request.urlretrieve(url, dest)


def ensure_fbcnn() -> None:
    if FBCNN_TARGET.is_file():
        try:
            verify_sha256(FBCNN_TARGET, FBCNN_SHA256)
            print(f"[OK] FBCNN checkpoint exists and verified: {FBCNN_TARGET}")
            return
        except Exception as exc:
            print(f"Existing FBCNN checkpoint failed verification: {exc}. Re-downloading...")
    download_file(FBCNN_URL, FBCNN_TARGET)
    verify_sha256(FBCNN_TARGET, FBCNN_SHA256)
    print(f"[OK] FBCNN downloaded and verified: {FBCNN_TARGET}")


def ensure_degan() -> None:
    if DEGAN_H5_TARGET.is_file():
        try:
            verify_sha256(DEGAN_H5_TARGET, DEGAN_H5_SHA256)
            print(f"[OK] DE-GAN checkpoint exists and verified: {DEGAN_H5_TARGET}")
            return
        except Exception as exc:
            print(f"Existing DE-GAN checkpoint failed verification: {exc}. Extracting...")

    if not DEGAN_ZIP_TARGET.is_file():
        try:
            import gdown  # type: ignore
        except ImportError:
            print("ERROR: gdown package required to download DE-GAN weights from Google Drive.")
            print("Run: pip install gdown")
            sys.exit(1)
        print(f"Downloading DE-GAN weights from Google Drive (ID: {DEGAN_GDRIVE_ID})...")
        DEGAN_ZIP_TARGET.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=DEGAN_GDRIVE_ID, output=str(DEGAN_ZIP_TARGET), quiet=False)

    verify_sha256(DEGAN_ZIP_TARGET, DEGAN_ZIP_SHA256)
    print(f"Extracting {DEGAN_ZIP_TARGET} ...")
    with zipfile.ZipFile(DEGAN_ZIP_TARGET, "r") as zf:
        # The official archive stores the weights under weights/; extract only that file, flattened.
        member = next(n for n in zf.namelist() if n.endswith("/" + DEGAN_H5_TARGET.name))
        DEGAN_H5_TARGET.write_bytes(zf.read(member))
    verify_sha256(DEGAN_H5_TARGET, DEGAN_H5_SHA256)
    print(f"[OK] DE-GAN weights extracted and verified: {DEGAN_H5_TARGET}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print("Checking pretrained model checkpoints...")
    ensure_fbcnn()
    ensure_degan()
    print("\nAll model checkpoints are present and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
