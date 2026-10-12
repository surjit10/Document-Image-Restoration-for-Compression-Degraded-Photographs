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


def _resolve_config_path(value: str | None, config_path: Path) -> str | None:
    """Resolve explicit paths relative to the YAML file that declares them."""

    if value is None:
        return None
    candidate = Path(value)
    if not candidate.is_absolute() and candidate.parent != Path("."):
        candidate = config_path.parent / candidate
    return str(candidate.resolve()) if candidate.parent != Path(".") else value


def load_ocr_settings(path: str | Path) -> OcrSettings:
    """Load OCR settings, failing while any value remains unresolved."""

    config_path = Path(path)
    config = load_yaml_config(config_path)
    engine = require_config_value(config, "engine")
    if engine != "tesseract":
        raise ConfigError(f"unsupported OCR engine: {engine!r}")

    page_segmentation_mode = require_config_value(config, "page_segmentation_mode")
    if isinstance(page_segmentation_mode, bool) or not isinstance(page_segmentation_mode, int):
        raise ConfigError("page_segmentation_mode must be an integer")

    engine_mode = config.get("engine_mode")
    if engine_mode is not None and (
        isinstance(engine_mode, bool) or not isinstance(engine_mode, int)
    ):
        raise ConfigError("engine_mode must be an integer or null")
    tessdata_directory = config.get("tessdata_directory")
    if tessdata_directory is not None and not isinstance(tessdata_directory, str):
        raise ConfigError("tessdata_directory must be a string or null")

    # Punctuation removal is not implemented, so only the preserving policy is valid.
    if not _require_bool(config, "text_normalization", "preserve_meaningful_punctuation"):
        raise ConfigError("removing punctuation is not supported by the normalization policy")

    try:
        tesseract = TesseractConfig(
            executable=(
                _resolve_config_path(
                    str(require_config_value(config, "executable")), config_path
                )
                or str(require_config_value(config, "executable"))
            ),
            language=str(require_config_value(config, "language")),
            page_segmentation_mode=page_segmentation_mode,
            engine_mode=engine_mode,
            tessdata_directory=_resolve_config_path(
                tessdata_directory, config_path
            ),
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
