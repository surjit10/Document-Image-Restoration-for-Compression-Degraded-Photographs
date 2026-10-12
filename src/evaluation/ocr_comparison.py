"""Reusable OCR comparison for original, transmitted, and restored images."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

import numpy as np

from src.core.config import ConfigError, load_yaml_config, require_config_value
from src.evaluation.metrics import ErrorRateResult, character_error_rate, word_error_rate
from src.evaluation.ocr import CommandRunner, OcrError, TesseractConfig, run_tesseract
from src.evaluation.recovery import RecoveryResult, recovery_fraction
from src.evaluation.text_normalization import TextNormalizationPolicy, normalize_text


ORIGINAL_REFERENCE = "original_reference"
TRANSMISSION_BASELINE = "transmission_baseline"


@dataclass(frozen=True, slots=True)
class OcrEvaluationConfig:
    purpose: str
    engine: str
    tesseract: TesseractConfig
    normalization: TextNormalizationPolicy


@dataclass(frozen=True, slots=True)
class OcrImageEvaluation:
    label: str
    status: str
    predicted_text: str | None
    normalized_predicted_text: str | None
    runtime_ms: float | None
    command: tuple[str, ...] | None
    cer: ErrorRateResult | None
    wer: ErrorRateResult | None
    error: str | None


@dataclass(frozen=True, slots=True)
class OcrComparisonResult:
    document_id: str
    purpose: str
    normalized_reference_text: str
    evaluations: dict[str, OcrImageEvaluation]
    recovery_by_restoration: dict[str, RecoveryResult]

    @property
    def succeeded(self) -> bool:
        return all(item.status == "success" for item in self.evaluations.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "purpose": self.purpose,
            "succeeded": self.succeeded,
            "normalized_reference_text": self.normalized_reference_text,
            "evaluations": {
                label: asdict(item) for label, item in self.evaluations.items()
            },
            "recovery_by_restoration": {
                label: asdict(item)
                for label, item in self.recovery_by_restoration.items()
            },
        }


def save_ocr_comparison(
    result: OcrComparisonResult,
    config: OcrEvaluationConfig,
    output_directory: str | Path,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Save the auditable report, OCR texts, and exact configuration snapshot."""

    output = Path(output_directory)
    report_path = output / "ocr_report.json"
    config_path = output / "ocr_configuration.json"
    if not overwrite and (report_path.exists() or config_path.exists()):
        raise ValueError(
            f"OCR output already exists in {output}; pass overwrite=True explicitly"
        )
    output.mkdir(parents=True, exist_ok=True)
    for label, evaluation in result.evaluations.items():
        if evaluation.predicted_text is not None:
            (output / f"{label}.txt").write_text(
                evaluation.predicted_text, encoding="utf-8"
            )
    report_path.write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    config_path.write_text(
        json.dumps(asdict(config), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report_path, config_path


def _nonempty_string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"required configuration value must be non-empty: {path}")
    return value


def _integer(value: Any, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"required configuration value must be an integer: {path}")
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"required configuration value must be boolean: {path}")
    return value


def _resolve_config_path(value: str | None, config_path: Path) -> str | None:
    if value is None:
        return None
    candidate = Path(value)
    if not candidate.is_absolute() and candidate.parent != Path("."):
        candidate = config_path.parent / candidate
    return str(candidate.resolve()) if candidate.parent != Path(".") else value


def load_ocr_evaluation_config(path: str | Path) -> OcrEvaluationConfig:
    """Load every OCR and normalization choice without supplying defaults."""

    config_path = Path(path)
    root = load_yaml_config(config_path)
    purpose = _nonempty_string(require_config_value(root, "purpose"), "purpose")
    engine = _nonempty_string(require_config_value(root, "engine"), "engine")
    if engine != "tesseract":
        raise ConfigError(f"unsupported OCR engine: {engine!r}")

    executable = _nonempty_string(
        require_config_value(root, "executable"), "executable"
    )
    language = _nonempty_string(require_config_value(root, "language"), "language")
    psm = _integer(
        require_config_value(root, "page_segmentation_mode"),
        "page_segmentation_mode",
    )
    oem = _integer(require_config_value(root, "engine_mode"), "engine_mode")
    tessdata_value = root.get("tessdata_directory")
    if tessdata_value is not None and not isinstance(tessdata_value, str):
        raise ConfigError("tessdata_directory must be a string or null")

    normalization = require_config_value(root, "text_normalization")
    if not isinstance(normalization, dict):
        raise ConfigError("text_normalization must be a mapping")
    punctuation = _boolean(
        require_config_value(normalization, "preserve_meaningful_punctuation"),
        "text_normalization.preserve_meaningful_punctuation",
    )
    if punctuation is not True:
        raise ConfigError(
            "only preservation of meaningful punctuation is currently supported"
        )

    try:
        tesseract = TesseractConfig(
            executable=_resolve_config_path(executable, config_path) or executable,
            language=language,
            page_segmentation_mode=psm,
            engine_mode=oem,
            tessdata_directory=_resolve_config_path(tessdata_value, config_path),
        )
        policy = TextNormalizationPolicy(
            unicode_form=require_config_value(normalization, "unicode_form"),
            preserve_case=_boolean(
                require_config_value(normalization, "preserve_case"),
                "text_normalization.preserve_case",
            ),
            collapse_whitespace=_boolean(
                require_config_value(normalization, "collapse_whitespace"),
                "text_normalization.collapse_whitespace",
            ),
            strip_outer_whitespace=_boolean(
                require_config_value(normalization, "strip_outer_whitespace"),
                "text_normalization.strip_outer_whitespace",
            ),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid OCR configuration: {exc}") from exc
    return OcrEvaluationConfig(
        purpose=purpose,
        engine=engine,
        tesseract=tesseract,
        normalization=policy,
    )


def run_ocr_comparison(
    document_id: str,
    images: Mapping[str, np.ndarray],
    reference_text: str,
    config: OcrEvaluationConfig,
    *,
    runner: CommandRunner = subprocess.run,
) -> OcrComparisonResult:
    """Evaluate all images with one fixed OCR and normalization configuration."""

    if not document_id.strip():
        raise ValueError("document_id must not be empty")
    if ORIGINAL_REFERENCE not in images or TRANSMISSION_BASELINE not in images:
        raise ValueError(
            "images must include original_reference and transmission_baseline"
        )
    if len(images) < 3:
        raise ValueError("at least one restored image is required")

    normalized_reference = normalize_text(reference_text, config.normalization)
    if not normalized_reference:
        raise ValueError("normalized reference text must not be empty")
    evaluations: dict[str, OcrImageEvaluation] = {}
    for label, image in images.items():
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label) is None:
            raise ValueError(f"invalid image label: {label!r}")
        try:
            ocr = run_tesseract(image, config.tesseract, runner=runner)
        except OcrError as exc:
            evaluations[label] = OcrImageEvaluation(
                label=label,
                status="failed",
                predicted_text=None,
                normalized_predicted_text=None,
                runtime_ms=None,
                command=None,
                cer=None,
                wer=None,
                error=str(exc),
            )
            continue
        normalized_prediction = normalize_text(ocr.text, config.normalization)
        evaluations[label] = OcrImageEvaluation(
            label=label,
            status="success",
            predicted_text=ocr.text,
            normalized_predicted_text=normalized_prediction,
            runtime_ms=ocr.runtime_ms,
            command=ocr.command,
            cer=character_error_rate(normalized_reference, normalized_prediction),
            wer=word_error_rate(normalized_reference, normalized_prediction),
            error=None,
        )

    original = evaluations[ORIGINAL_REFERENCE]
    baseline = evaluations[TRANSMISSION_BASELINE]
    recovery: dict[str, RecoveryResult] = {}
    if (
        original.cer is not None
        and original.cer.value is not None
        and baseline.cer is not None
        and baseline.cer.value is not None
    ):
        for label, evaluation in evaluations.items():
            if label in {ORIGINAL_REFERENCE, TRANSMISSION_BASELINE}:
                continue
            if evaluation.cer is None or evaluation.cer.value is None:
                continue
            recovery[label] = recovery_fraction(
                ceiling_error=original.cer.value,
                baseline_error=baseline.cer.value,
                result_error=evaluation.cer.value,
            )

    return OcrComparisonResult(
        document_id=document_id,
        purpose=config.purpose,
        normalized_reference_text=normalized_reference,
        evaluations=evaluations,
        recovery_by_restoration=recovery,
    )
