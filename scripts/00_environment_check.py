#!/usr/bin/env python3
"""Report local dependencies without changing the environment."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import platform
import shutil
import sys


MODULES = {
    "numpy": ("foundation", "core"),
    "PIL": ("foundation", "core"),
    "yaml": ("foundation", "core"),
    "pytest": ("foundation", "tests"),
    "cv2": ("classical", "classical stages"),
    "skimage": ("classical", "reference verification"),
    "pytesseract": ("ocr", "OCR wrapper"),
    "torch": ("learned", "learned models"),
    "torchvision": ("learned", "learned models"),
    "tensorflow": ("learned", "DE-GAN compatibility runtime"),
    "streamlit": ("app", "demo application"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="also audit dependencies for phases that have not started",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected_phases = (
        {"foundation", "classical", "ocr", "learned", "app"}
        if args.all
        else {"foundation"}
    )
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    missing: list[str] = []
    for module_name, (phase, purpose) in MODULES.items():
        if phase not in selected_phases:
            continue
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "version not exposed")
            print(f"[available] {module_name}: {version} ({purpose})")
        except Exception as exc:  # diagnostics must report binary import errors too
            missing.append(module_name)
            print(f"[missing]   {module_name}: {type(exc).__name__}: {exc} ({purpose})")

    if "ocr" in selected_phases:
        project_root = Path(__file__).resolve().parents[1]
        local_tesseract = (
            project_root / ".local-tools" / "tesseract" / "usr" / "bin" / "tesseract"
        )
        local_eng = (
            project_root
            / ".local-tools"
            / "tesseract"
            / "usr"
            / "share"
            / "tesseract-ocr"
            / "5"
            / "tessdata"
            / "eng.traineddata"
        )
        tesseract = shutil.which("tesseract")
        if tesseract is None and local_tesseract.is_file() and local_eng.is_file():
            tesseract = str(local_tesseract)
        if tesseract:
            print(f"[available] tesseract executable: {tesseract}")
        else:
            missing.append("tesseract executable")
            print("[missing]   tesseract executable")

    if missing:
        print("Missing components: " + ", ".join(missing))
        return 1
    label = "all declared runtime components" if args.all else "foundation components"
    print(f"All {label} are available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

