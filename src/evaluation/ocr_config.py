"""Strict loading of the frozen OCR and text-normalization settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.config import ConfigError, load_yaml_config, require_config_value
from src.evaluation.ocr import TesseractConfig
from src.evaluation.text_normalization import TextNormalizationPolicy


@dataclass(frozen=True, slots=True)
class OcrSettings:
    tesseract: TesseractConfig
    normalization: TextNormalizationPolicy


def _require_bool(config: dict, *keys: str) -> bool:
    value = require_config_value(config, *keys)
    if not isinstance(value, bool):
        raise ConfigError(f"configuration value must be true or false: {'.'.join(keys)}")
    return value


def load_ocr_settings(path: str | Path) -> OcrSettings:
    """Load OCR settings, failing while any value remains unresolved."""

    config = load_yaml_config(path)
    engine = require_config_value(config, "engine")
    if engine != "tesseract":
        raise ConfigError(f"unsupported OCR engine: {engine!r}")

    page_segmentation_mode = require_config_value(config, "page_segmentation_mode")
    if isinstance(page_segmentation_mode, bool) or not isinstance(page_segmentation_mode, int):
        raise ConfigError("page_segmentation_mode must be an integer")

    # Punctuation removal is not implemented, so only the preserving policy is valid.
    if not _require_bool(config, "text_normalization", "preserve_meaningful_punctuation"):
        raise ConfigError("removing punctuation is not supported by the normalization policy")

    try:
        tesseract = TesseractConfig(
            executable=str(require_config_value(config, "executable")),
            language=str(require_config_value(config, "language")),
            page_segmentation_mode=page_segmentation_mode,
        )
        normalization = TextNormalizationPolicy(
            unicode_form=str(
                require_config_value(config, "text_normalization", "unicode_form")
            ),
            preserve_case=_require_bool(config, "text_normalization", "preserve_case"),
            collapse_whitespace=_require_bool(
                config, "text_normalization", "collapse_whitespace"
            ),
            strip_outer_whitespace=_require_bool(
                config, "text_normalization", "strip_outer_whitespace"
            ),
        )
    except ValueError as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"invalid OCR configuration: {exc}") from exc
    return OcrSettings(tesseract, normalization)
