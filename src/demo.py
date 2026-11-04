"""Testable logic behind the Streamlit demo; it calls the experiment runner's functions."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import numpy as np
from PIL import Image

from src.core.config import ConfigError
from src.core.image_io import ImageIOError, load_rgb_image
from src.dataset.jpeg_parser import ImageMetadata, MetadataError, extract_image_metadata
from src.evaluation.document_evaluation import evaluate_text
from src.evaluation.ocr import OcrError, resolve_tesseract_executable, run_tesseract
from src.evaluation.ocr_config import OcrSettings, load_ocr_settings
from src.pipeline.c0_configuration import load_c0_config
from src.pipeline.classical import STAGE_FILENAMES
from src.pipeline.runner import (
    ClassicalPipelineConfig,
    LearnedStages,
    RunResult,
    Variant,
    run_variant,
)


SUPPORTED_FORMATS = {"JPEG", "PNG"}


class UploadError(ValueError):
    """Raised when an uploaded file is not a usable document image."""


@dataclass(frozen=True, slots=True)
class UploadedDocument:
    name: str
    image: np.ndarray
    metadata: ImageMetadata

    @property
    def has_jpeg_evidence(self) -> bool:
        return self.metadata.format.upper() == "JPEG" and bool(
            self.metadata.jpeg_quantization_tables
        )


def read_upload(name: str, data: bytes) -> UploadedDocument:
    """Validate format, decoded content, and dimensions of uploaded bytes."""

    if not data:
        raise UploadError("the uploaded file is empty")
    suffix = Path(name).suffix.lower() or ".img"
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            metadata = extract_image_metadata(path)
            image = load_rgb_image(path)
        except (MetadataError, ImageIOError) as exc:
            raise UploadError(f"the file could not be decoded as an image: {exc}") from exc
    if metadata.format.upper() not in SUPPORTED_FORMATS:
        raise UploadError(f"unsupported format {metadata.format}; upload a JPEG or PNG")
    if min(image.shape[:2]) < 16:
        raise UploadError(f"image is too small to process: {image.shape[1]}x{image.shape[0]}")
    return UploadedDocument(name, image, metadata)


def available_pipeline_configs(config_dir: str | Path) -> dict[str, ClassicalPipelineConfig]:
    """Every configuration file in the directory that loads as a complete pipeline."""

    configs: dict[str, ClassicalPipelineConfig] = {}
    for path in sorted(Path(config_dir).glob("*.yaml")):
        try:
            configs[path.name] = load_c0_config(path)
        except (ConfigError, ValueError):
            continue
    return configs


def ocr_status(path: str | Path) -> tuple[OcrSettings | None, str]:
    """Return usable OCR settings, or ``None`` with the reason OCR is unavailable."""

    try:
        settings = load_ocr_settings(path)
        resolve_tesseract_executable(settings.tesseract.executable)
    except (ConfigError, OcrError) as exc:
        return None, str(exc)
    return settings, "available"


def run_demo(
    document: UploadedDocument,
    config: ClassicalPipelineConfig,
    variant: Variant,
    *,
    learned: LearnedStages | None = None,
) -> RunResult:
    return run_variant("UPLOAD", document.image, document.metadata, config, variant, learned=learned)


def recognize(
    image: np.ndarray, settings: OcrSettings, ground_truth: str | None
) -> dict[str, Any]:
    """OCR one image; CER/WER only when verified ground truth is supplied."""

    ocr = run_tesseract(image, settings.tesseract)
    record: dict[str, Any] = {"text": ocr.text, "runtime_ms": ocr.runtime_ms}
    if ground_truth and ground_truth.strip():
        evaluation = evaluate_text("UPLOAD", "demo", ground_truth, ocr.text, settings.normalization)
        record["cer"] = evaluation.cer.value
        record["wer"] = evaluation.wer.value
    return record


def png_bytes(image: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def outputs_zip(result: RunResult, ocr_texts: dict[str, str]) -> bytes:
    """Bundle lossless stage outputs and any OCR text for download."""

    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("00_input.png", png_bytes(result.input_image))
        for stage_name, stage in result.stages.items():
            if stage.image is not None:
                archive.writestr(STAGE_FILENAMES[stage_name], png_bytes(stage.image))
            smooth = stage.diagnostic_images.get("smooth_rendering")
            if smooth is not None:
                archive.writestr("04b_smooth_rendering.png", png_bytes(smooth))
        for label, text in ocr_texts.items():
            archive.writestr(f"ocr_{label}.txt", text)
    return buffer.getvalue()
