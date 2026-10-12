"""Explicitly configured Tesseract OCR adapter."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from time import perf_counter
from typing import Any, Callable

import numpy as np
from PIL import Image

from src.core.validation import validate_image_array


class OcrError(RuntimeError):
    """Raised when OCR configuration or execution fails."""


@dataclass(frozen=True, slots=True)
class TesseractConfig:
    executable: str
    language: str
    page_segmentation_mode: int
    engine_mode: int | None = None
    tessdata_directory: str | None = None

    def __post_init__(self) -> None:
        if not self.executable.strip():
            raise ValueError("Tesseract executable must be explicitly configured")
        if not self.language.strip():
            raise ValueError("Tesseract language must be explicitly configured")
        if not 0 <= self.page_segmentation_mode <= 13:
            raise ValueError("Tesseract page segmentation mode must be between 0 and 13")
        if self.engine_mode is not None and not 0 <= self.engine_mode <= 3:
            raise ValueError("Tesseract engine mode must be between 0 and 3")
        if self.tessdata_directory is not None and not self.tessdata_directory.strip():
            raise ValueError("Tesseract data directory must not be empty")


@dataclass(frozen=True, slots=True)
class OcrResult:
    text: str
    runtime_ms: float
    command: tuple[str, ...]


CommandRunner = Callable[..., Any]


def resolve_tesseract_executable(configured_value: str) -> Path:
    """Resolve a configured executable name or path without choosing one."""

    if not configured_value.strip():
        raise OcrError("Tesseract executable is unresolved")
    configured_path = Path(configured_value)
    if configured_path.parent != Path("."):
        if configured_path.is_file():
            return configured_path
        raise OcrError(f"configured Tesseract executable does not exist: {configured_path}")
    resolved = shutil.which(configured_value)
    if resolved is None:
        raise OcrError(f"Tesseract executable is unavailable: {configured_value}")
    return Path(resolved)


def resolve_tessdata_directory(configured_value: str | None) -> Path | None:
    """Resolve an explicitly configured tessdata directory when supplied."""

    if configured_value is None:
        return None
    configured_path = Path(configured_value)
    if not configured_path.is_dir():
        raise OcrError(
            f"configured Tesseract data directory does not exist: {configured_path}"
        )
    return configured_path


def _encode_png(image: np.ndarray) -> bytes:
    validate_image_array(image)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def run_tesseract(
    image: np.ndarray,
    config: TesseractConfig,
    *,
    runner: CommandRunner = subprocess.run,
) -> OcrResult:
    """Recognize an image through Tesseract's stdin/stdout interface."""

    # A controlled runner is used by unit tests and callers that provide their
    # own execution environment. Real subprocess execution validates paths.
    executable = (
        resolve_tesseract_executable(config.executable)
        if runner is subprocess.run
        else Path(config.executable)
    )
    tessdata_directory = (
        resolve_tessdata_directory(config.tessdata_directory)
        if runner is subprocess.run
        else (
            Path(config.tessdata_directory)
            if config.tessdata_directory is not None
            else None
        )
    )
    command_parts = [
        str(executable),
        "stdin",
        "stdout",
        "-l",
        config.language,
    ]
    if config.engine_mode is not None:
        command_parts.extend(("--oem", str(config.engine_mode)))
    command_parts.extend(("--psm", str(config.page_segmentation_mode)))
    if tessdata_directory is not None:
        command_parts.extend(("--tessdata-dir", str(tessdata_directory)))
    command = tuple(command_parts)
    started = perf_counter()
    completed = runner(
        list(command),
        input=_encode_png(image),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    runtime_ms = (perf_counter() - started) * 1000.0
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        raise OcrError(f"Tesseract failed with exit code {completed.returncode}: {stderr}")
    text = completed.stdout.decode("utf-8", errors="replace")
    return OcrResult(text=text, runtime_ms=runtime_ms, command=command)

