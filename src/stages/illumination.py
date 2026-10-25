"""Classical illumination-field estimation and normalization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.validation import validate_image_array


class IlluminationError(ValueError):
    """Raised when illumination configuration or processing is invalid."""


class PolarityMode(StrEnum):
    AUTO = "auto"
    DARK_ON_LIGHT = "dark_on_light"
    LIGHT_ON_DARK = "light_on_dark"


class BackgroundMethod(StrEnum):
    MORPHOLOGICAL_CLOSING = "morphological_closing"
    MEDIAN = "median"


class TargetMode(StrEnum):
    FIXED = "fixed"
    FIELD_MEDIAN = "field_median"


class KernelSelectionMode(StrEnum):
    FIXED = "fixed"
    TEXT_SCALE = "text_scale"


@dataclass(frozen=True, slots=True)
class IlluminationConfig:
    polarity_mode: PolarityMode
    background_method: BackgroundMethod
    kernel_selection_mode: KernelSelectionMode
    fixed_background_kernel_size: int | None
    text_scale_multiplier: float | None
    minimum_background_kernel_size: int | None
    maximum_background_kernel_size: int | None
    smoothing_kernel_size: int
    minimum_background_value: float
    target_mode: TargetMode
    fixed_target_background: float | None
    maximum_clipping_fraction: float
    clahe_enabled: bool
    clahe_clip_limit: float | None
    clahe_tile_grid_size: tuple[int, int] | None

    def __post_init__(self) -> None:
        if self.smoothing_kernel_size <= 1 or self.smoothing_kernel_size % 2 == 0:
            raise IlluminationError(
                "smoothing_kernel_size must be an odd integer greater than one"
            )
        if self.kernel_selection_mode == KernelSelectionMode.FIXED:
            if (
                self.fixed_background_kernel_size is None
                or self.fixed_background_kernel_size <= 1
                or self.fixed_background_kernel_size % 2 == 0
            ):
                raise IlluminationError(
                    "fixed_background_kernel_size must be an odd integer greater than one"
                )
            if any(
                value is not None
                for value in (
                    self.text_scale_multiplier,
                    self.minimum_background_kernel_size,
                    self.maximum_background_kernel_size,
                )
            ):
                raise IlluminationError(
                    "text-scale parameters must be null in fixed kernel mode"
                )
        else:
            if self.fixed_background_kernel_size is not None:
                raise IlluminationError(
                    "fixed_background_kernel_size must be null in text-scale mode"
                )
            if self.text_scale_multiplier is None or self.text_scale_multiplier <= 1:
                raise IlluminationError(
                    "text_scale_multiplier must be greater than one in text-scale mode"
                )
            bounds = (
                self.minimum_background_kernel_size,
                self.maximum_background_kernel_size,
            )
            if any(value is None or value <= 1 or value % 2 == 0 for value in bounds):
                raise IlluminationError(
                    "text-scale kernel bounds must be odd integers greater than one"
                )
            assert self.minimum_background_kernel_size is not None
            assert self.maximum_background_kernel_size is not None
            if self.minimum_background_kernel_size > self.maximum_background_kernel_size:
                raise IlluminationError("minimum kernel bound must not exceed maximum")
        if not 0 < self.minimum_background_value <= 255:
            raise IlluminationError("minimum_background_value must be in (0, 255]")
        if not 0 <= self.maximum_clipping_fraction <= 1:
            raise IlluminationError("maximum_clipping_fraction must be between 0 and 1")
        if self.target_mode == TargetMode.FIXED:
            if self.fixed_target_background is None:
                raise IlluminationError("fixed_target_background is required in fixed mode")
            if not 0 < self.fixed_target_background <= 255:
                raise IlluminationError("fixed_target_background must be in (0, 255]")
        elif self.fixed_target_background is not None:
            raise IlluminationError(
                "fixed_target_background must be null when target mode is field_median"
            )
        if self.clahe_enabled:
            if self.clahe_clip_limit is None or self.clahe_clip_limit <= 0:
                raise IlluminationError("positive clahe_clip_limit is required when CLAHE is enabled")
            if (
                self.clahe_tile_grid_size is None
                or len(self.clahe_tile_grid_size) != 2
                or min(self.clahe_tile_grid_size) <= 0
            ):
                raise IlluminationError(
                    "positive two-dimensional clahe_tile_grid_size is required when CLAHE is enabled"
                )
        elif self.clahe_clip_limit is not None or self.clahe_tile_grid_size is not None:
            raise IlluminationError("CLAHE parameters must be null when CLAHE is disabled")


@dataclass(frozen=True, slots=True)
class PolarityDetection:
    polarity: PolarityMode
    otsu_threshold: float
    dark_pixel_count: int
    light_pixel_count: int


@dataclass(frozen=True, slots=True)
class IlluminationCorrection:
    image: np.ndarray
    background_field: np.ndarray
    polarity: PolarityMode
    target_background: float
    clipping_fraction: float
    diagnostics: dict[str, Any]


def _grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image


def _mask_pixels(gray: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return gray.reshape(-1)
    if mask.shape != gray.shape:
        raise IlluminationError(
            f"page mask shape {mask.shape} does not match grayscale image {gray.shape}"
        )
    selected = gray[mask > 0]
    if selected.size == 0:
        raise IlluminationError("page mask contains no pixels")
    return selected


def detect_polarity(gray: np.ndarray, mask: np.ndarray | None = None) -> PolarityDetection:
    """Treat the larger Otsu class inside an optional page mask as background."""

    validate_image_array(gray)
    if gray.ndim != 2:
        raise IlluminationError("polarity detection requires a grayscale image")
    pixels = _mask_pixels(gray, mask)
    threshold, _ = cv2.threshold(
        pixels.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    dark_count = int(np.count_nonzero(pixels <= threshold))
    light_count = int(pixels.size - dark_count)
    polarity = (
        PolarityMode.DARK_ON_LIGHT
        if light_count >= dark_count
        else PolarityMode.LIGHT_ON_DARK
    )
    return PolarityDetection(polarity, float(threshold), dark_count, light_count)


def estimate_background_field(
    working_gray: np.ndarray, config: IlluminationConfig
) -> tuple[np.ndarray, dict[str, float | int | None]]:
    """Estimate a bright background in the polarity-adjusted working domain."""

    validate_image_array(working_gray)
    if working_gray.ndim != 2:
        raise IlluminationError("background estimation requires a grayscale image")
    kernel_size, estimated_stroke_width = select_background_kernel_size(
        working_gray, config
    )
    if config.background_method == BackgroundMethod.MORPHOLOGICAL_CLOSING:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        background = cv2.morphologyEx(working_gray, cv2.MORPH_CLOSE, kernel)
    elif config.background_method == BackgroundMethod.MEDIAN:
        background = cv2.medianBlur(working_gray, kernel_size)
    else:  # defensive guard for non-enum values constructed outside type checking
        raise IlluminationError(f"unsupported background method: {config.background_method}")

    background = cv2.GaussianBlur(
        background,
        (config.smoothing_kernel_size, config.smoothing_kernel_size),
        sigmaX=0,
    ).astype(np.float64)
    return np.maximum(background, config.minimum_background_value), {
        "background_kernel_size": kernel_size,
        "estimated_stroke_width": estimated_stroke_width,
    }


def estimate_stroke_width(working_gray: np.ndarray) -> float:
    """Estimate stroke width from the foreground distance transform."""

    validate_image_array(working_gray)
    if working_gray.ndim != 2:
        raise IlluminationError("stroke estimation requires a grayscale image")
    _, foreground = cv2.threshold(
        working_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    distances = cv2.distanceTransform(foreground, cv2.DIST_L2, 5)
    positive = distances[distances > 0]
    if positive.size == 0:
        raise IlluminationError("text scale could not be estimated")
    stroke_width = float(2.0 * np.median(positive))
    if not np.isfinite(stroke_width) or stroke_width <= 0:
        raise IlluminationError("estimated text scale is invalid")
    return stroke_width


def select_background_kernel_size(
    working_gray: np.ndarray, config: IlluminationConfig
) -> tuple[int, float | None]:
    """Select either the explicit fixed kernel or a bounded text-scale kernel."""

    if config.kernel_selection_mode == KernelSelectionMode.FIXED:
        assert config.fixed_background_kernel_size is not None
        return config.fixed_background_kernel_size, None

    assert config.text_scale_multiplier is not None
    assert config.minimum_background_kernel_size is not None
    assert config.maximum_background_kernel_size is not None
    stroke_width = estimate_stroke_width(working_gray)
    selected = int(round(stroke_width * config.text_scale_multiplier))
    selected = max(
        config.minimum_background_kernel_size,
        min(config.maximum_background_kernel_size, selected),
    )
    if selected % 2 == 0:
        selected = (
            selected + 1
            if selected < config.maximum_background_kernel_size
            else selected - 1
        )
    return selected, stroke_width


def _apply_clahe(image: np.ndarray, config: IlluminationConfig) -> np.ndarray:
    if not config.clahe_enabled:
        return image
    assert config.clahe_clip_limit is not None
    assert config.clahe_tile_grid_size is not None
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=config.clahe_tile_grid_size,
    )
    if image.ndim == 2:
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def correct_illumination(
    image: np.ndarray,
    config: IlluminationConfig,
    mask: np.ndarray | None = None,
) -> IlluminationCorrection:
    """Estimate illumination, optionally using and modifying only a page mask."""

    validate_image_array(image)
    gray = _grayscale(image)
    valid = np.ones(gray.shape, dtype=bool) if mask is None else mask > 0
    if mask is not None:
        _mask_pixels(gray, mask)
    detected = detect_polarity(gray, mask)
    polarity = (
        detected.polarity
        if config.polarity_mode == PolarityMode.AUTO
        else config.polarity_mode
    )

    working_gray = gray if polarity == PolarityMode.DARK_ON_LIGHT else 255 - gray
    background_input = working_gray.copy()
    if mask is not None:
        page_background = int(round(float(np.percentile(working_gray[valid], 90))))
        background_input[~valid] = page_background
    background, kernel_diagnostics = estimate_background_field(background_input, config)
    if not np.isfinite(background).all():
        raise IlluminationError("background field contains non-finite values")

    target = (
        float(config.fixed_target_background)
        if config.target_mode == TargetMode.FIXED
        else float(np.median(background[valid]))
    )
    if not np.isfinite(target) or target <= 0:
        raise IlluminationError("target background is invalid")
    factor = target / background

    working_image = image.astype(np.float64)
    if polarity == PolarityMode.LIGHT_ON_DARK:
        working_image = 255.0 - working_image
    if image.ndim == 3:
        unbounded = working_image * factor[:, :, None]
    else:
        unbounded = working_image * factor

    clipping_mask = (unbounded < 0.0) | (unbounded > 255.0)
    if image.ndim == 3:
        valid_clipping = clipping_mask[valid, :]
    else:
        valid_clipping = clipping_mask[valid]
    clipping_fraction = float(np.count_nonzero(valid_clipping) / valid_clipping.size)
    if clipping_fraction > config.maximum_clipping_fraction:
        raise IlluminationError(
            "illumination correction exceeded the configured clipping fraction"
        )

    corrected = np.clip(np.rint(unbounded), 0, 255).astype(np.uint8)
    if polarity == PolarityMode.LIGHT_ON_DARK:
        corrected = 255 - corrected
    corrected = _apply_clahe(corrected, config)
    if mask is not None:
        corrected[~valid] = image[~valid]
    validate_image_array(corrected)

    return IlluminationCorrection(
        image=corrected,
        background_field=np.clip(np.rint(background), 0, 255).astype(np.uint8),
        polarity=polarity,
        target_background=target,
        clipping_fraction=clipping_fraction,
        diagnostics={
            "configured_polarity": config.polarity_mode.value,
            "selected_polarity": polarity.value,
            "otsu_threshold": detected.otsu_threshold,
            "dark_pixel_count": detected.dark_pixel_count,
            "light_pixel_count": detected.light_pixel_count,
            "background_min": float(background[valid].min()),
            "background_max": float(background[valid].max()),
            "background_median": float(np.median(background[valid])),
            "target_background": target,
            "clipping_fraction": clipping_fraction,
            "page_mask_used": mask is not None,
            "page_mask_pixel_count": int(np.count_nonzero(valid)),
            "clahe_enabled": config.clahe_enabled,
            **kernel_diagnostics,
        },
    )


def process_illumination(
    image: np.ndarray,
    config: IlluminationConfig,
    mask: np.ndarray | None = None,
) -> StageResult:
    """Run Stage 2 and declare an unchanged-image fallback on safety failure."""

    started = perf_counter()
    try:
        correction = correct_illumination(image, config, mask)
    except (IlluminationError, cv2.error, FloatingPointError) as exc:
        return StageResult(
            image=image.copy(),
            status=StageStatus.FALLBACK,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[str(exc)],
            diagnostics={"fallback": "unchanged_input"},
        )
    return StageResult(
        image=correction.image,
        status=StageStatus.SUCCESS,
        method=StageMethod.CLASSICAL,
        runtime_ms=(perf_counter() - started) * 1000.0,
        diagnostics=correction.diagnostics,
        diagnostic_images={"illumination_field": correction.background_field},
    )

