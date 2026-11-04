"""Classical Otsu and integral-image Sauvola document binarization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.validation import validate_image_array


class BinarizationError(ValueError):
    """Raised when binarization input or configuration is invalid."""


class BinarizationMethod(StrEnum):
    OTSU = "otsu"
    SAUVOLA = "sauvola"


class PaddingMode(StrEnum):
    REFLECT = "reflect"
    EDGE = "edge"


@dataclass(frozen=True, slots=True)
class SauvolaConfig:
    window_size: int
    k: float
    dynamic_range: float
    padding_mode: PaddingMode

    def __post_init__(self) -> None:
        if self.window_size <= 1 or self.window_size % 2 == 0:
            raise BinarizationError("window_size must be an odd integer greater than one")
        if not np.isfinite(self.k) or not 0 < self.k < 1:
            raise BinarizationError("Sauvola k must be finite and between 0 and 1")
        if not np.isfinite(self.dynamic_range) or self.dynamic_range <= 0:
            raise BinarizationError("dynamic_range must be positive and finite")


@dataclass(frozen=True, slots=True)
class CleanupConfig:
    enabled: bool
    maximum_noise_area: int | None
    maximum_noise_width: int | None
    maximum_noise_height: int | None
    context_radius: int | None
    minimum_context_area: int | None

    def __post_init__(self) -> None:
        parameters = (
            self.maximum_noise_area,
            self.maximum_noise_width,
            self.maximum_noise_height,
            self.context_radius,
            self.minimum_context_area,
        )
        if self.enabled:
            if any(value is None for value in parameters):
                raise BinarizationError(
                    "all cleanup parameters are required when cleanup is enabled"
                )
            assert self.maximum_noise_area is not None
            assert self.maximum_noise_width is not None
            assert self.maximum_noise_height is not None
            assert self.context_radius is not None
            assert self.minimum_context_area is not None
            if min(
                self.maximum_noise_area,
                self.maximum_noise_width,
                self.maximum_noise_height,
                self.minimum_context_area,
            ) <= 0:
                raise BinarizationError("cleanup size and area parameters must be positive")
            if self.context_radius < 0:
                raise BinarizationError("context_radius must be non-negative")
        elif any(value is not None for value in parameters):
            raise BinarizationError(
                "cleanup parameters must be null when cleanup is disabled"
            )


@dataclass(frozen=True, slots=True)
class SmoothRenderingConfig:
    """Optional anti-aliased display rendering; never replaces the binary output."""

    enabled: bool
    upscale_factor: int | None
    edge_contrast: float | None
    background_margin: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise BinarizationError("smooth_rendering.enabled must be true or false")
        parameters = (self.upscale_factor, self.edge_contrast, self.background_margin)
        if self.enabled:
            if any(value is None for value in parameters):
                raise BinarizationError(
                    "all smooth_rendering parameters are required when it is enabled"
                )
            assert self.upscale_factor is not None
            assert self.edge_contrast is not None
            assert self.background_margin is not None
            if isinstance(self.upscale_factor, bool) or not isinstance(self.upscale_factor, int):
                raise BinarizationError("upscale_factor must be an integer")
            if not 1 <= self.upscale_factor <= 4:
                raise BinarizationError("upscale_factor must be between 1 and 4")
            if not np.isfinite(self.edge_contrast) or self.edge_contrast <= 0:
                raise BinarizationError("edge_contrast must be positive and finite")
            if not np.isfinite(self.background_margin) or self.background_margin < 0:
                raise BinarizationError("background_margin must be non-negative and finite")
        elif any(value is not None for value in parameters):
            raise BinarizationError(
                "smooth_rendering parameters must be null when it is disabled"
            )


SMOOTH_RENDERING_DISABLED = SmoothRenderingConfig(False, None, None, None)


@dataclass(frozen=True, slots=True)
class BinarizationConfig:
    method: BinarizationMethod
    sauvola: SauvolaConfig | None
    cleanup: CleanupConfig
    smooth_rendering: SmoothRenderingConfig = SMOOTH_RENDERING_DISABLED

    def __post_init__(self) -> None:
        if self.method == BinarizationMethod.SAUVOLA and self.sauvola is None:
            raise BinarizationError("Sauvola configuration is required for Sauvola")
        if self.method == BinarizationMethod.OTSU and self.sauvola is not None:
            raise BinarizationError("Sauvola configuration must be null for Otsu")
        if self.smooth_rendering.enabled and self.method != BinarizationMethod.SAUVOLA:
            raise BinarizationError("smooth_rendering requires the Sauvola method")


@dataclass(frozen=True, slots=True)
class OtsuResult:
    binary: np.ndarray
    threshold: int
    between_class_variance: float


@dataclass(frozen=True, slots=True)
class SauvolaResult:
    binary: np.ndarray
    threshold_map: np.ndarray
    local_mean: np.ndarray
    local_standard_deviation: np.ndarray


@dataclass(frozen=True, slots=True)
class CleanupResult:
    binary: np.ndarray
    component_count: int
    removed_component_count: int
    removed_pixel_count: int
    preserved_small_component_count: int


@dataclass(frozen=True, slots=True)
class BinarizationResult:
    binary: np.ndarray
    threshold_map: np.ndarray | None
    diagnostics: dict[str, Any]
    smooth_rendering: np.ndarray | None = None


def _grayscale(image: np.ndarray) -> np.ndarray:
    validate_image_array(image)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image


def otsu_binarize(image: np.ndarray) -> OtsuResult:
    """Compute a deterministic 256-bin Otsu threshold from scratch."""

    gray = _grayscale(image)
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probabilities = histogram / float(gray.size)
    levels = np.arange(256, dtype=np.float64)
    class_zero_weight = np.cumsum(probabilities)
    class_zero_moment = np.cumsum(probabilities * levels)
    total_moment = float(class_zero_moment[-1])
    class_one_weight = 1.0 - class_zero_weight

    variance = np.zeros(256, dtype=np.float64)
    valid = (class_zero_weight > 0.0) & (class_one_weight > 0.0)
    difference = np.zeros(256, dtype=np.float64)
    difference[valid] = (
        total_moment * class_zero_weight[valid] - class_zero_moment[valid]
    )
    variance[valid] = (difference[valid] ** 2) / (
        class_zero_weight[valid] * class_one_weight[valid]
    )

    threshold = int(np.argmax(variance))
    binary = np.where(gray > threshold, 255, 0).astype(np.uint8)
    return OtsuResult(
        binary=binary,
        threshold=threshold,
        between_class_variance=float(variance[threshold]),
    )


def _window_statistics(
    gray: np.ndarray, window_size: int, padding_mode: PaddingMode
) -> tuple[np.ndarray, np.ndarray]:
    radius = window_size // 2
    padded = np.pad(
        gray.astype(np.float64),
        ((radius, radius), (radius, radius)),
        mode=padding_mode.value,
    )
    padded_square = padded * padded
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    integral_square = (
        np.pad(padded_square, ((1, 0), (1, 0)), mode="constant")
        .cumsum(0)
        .cumsum(1)
    )

    window_sum = (
        integral[window_size:, window_size:]
        - integral[:-window_size, window_size:]
        - integral[window_size:, :-window_size]
        + integral[:-window_size, :-window_size]
    )
    window_square_sum = (
        integral_square[window_size:, window_size:]
        - integral_square[:-window_size, window_size:]
        - integral_square[window_size:, :-window_size]
        + integral_square[:-window_size, :-window_size]
    )
    count = float(window_size * window_size)
    mean = window_sum / count
    variance = np.maximum(window_square_sum / count - mean * mean, 0.0)
    return mean, np.sqrt(variance)


def sauvola_binarize(image: np.ndarray, config: SauvolaConfig) -> SauvolaResult:
    """Calculate a Sauvola threshold map using custom integral images."""

    gray = _grayscale(image)
    local_mean, local_standard_deviation = _window_statistics(
        gray, config.window_size, config.padding_mode
    )
    threshold_map = local_mean * (
        1.0
        + config.k
        * (local_standard_deviation / config.dynamic_range - 1.0)
    )
    if threshold_map.shape != gray.shape or not np.isfinite(threshold_map).all():
        raise BinarizationError("Sauvola threshold map is invalid")
    binary = np.where(gray > threshold_map, 255, 0).astype(np.uint8)
    return SauvolaResult(
        binary=binary,
        threshold_map=threshold_map,
        local_mean=local_mean,
        local_standard_deviation=local_standard_deviation,
    )


def render_smooth(
    image: np.ndarray, sauvola: SauvolaConfig, config: SmoothRenderingConfig
) -> np.ndarray:
    """Anti-aliased rendering: Sauvola on a bicubic upscale with a grey edge ramp.

    Pixels clearly above the local threshold become white; pixels near it get a
    linear grey ramp instead of a hard 0/255 cut, so letter edges look smooth.
    """

    if not config.enabled:
        raise BinarizationError("smooth_rendering is disabled")
    assert config.upscale_factor is not None
    assert config.edge_contrast is not None
    assert config.background_margin is not None
    gray = _grayscale(image)
    factor = config.upscale_factor
    upscaled = cv2.resize(
        gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
    ).astype(np.float64)
    # Scale the window with the image so it covers the same text area.
    window_size = sauvola.window_size * factor
    window_size += 1 - window_size % 2
    local_mean, local_standard_deviation = _window_statistics(
        upscaled, window_size, sauvola.padding_mode
    )
    threshold_map = local_mean * (
        1.0 + sauvola.k * (local_standard_deviation / sauvola.dynamic_range - 1.0)
    )
    ramp = np.clip((upscaled - threshold_map) * config.edge_contrast + 128.0, 0.0, 255.0)
    ramp[upscaled > threshold_map + config.background_margin] = 255.0
    return np.rint(ramp).astype(np.uint8)


def _bounding_box_distance(first: np.ndarray, second: np.ndarray) -> int:
    first_left, first_top, first_width, first_height = (int(value) for value in first)
    second_left, second_top, second_width, second_height = (
        int(value) for value in second
    )
    first_right = first_left + first_width - 1
    first_bottom = first_top + first_height - 1
    second_right = second_left + second_width - 1
    second_bottom = second_top + second_height - 1
    horizontal = max(first_left - second_right - 1, second_left - first_right - 1, 0)
    vertical = max(first_top - second_bottom - 1, second_top - first_bottom - 1, 0)
    return max(horizontal, vertical)


def cleanup_binary(binary: np.ndarray, config: CleanupConfig) -> CleanupResult:
    """Remove only explicitly small, isolated black components."""

    validate_image_array(binary)
    if binary.ndim != 2:
        raise BinarizationError("cleanup requires a grayscale binary image")
    if not np.isin(binary, (0, 255)).all():
        raise BinarizationError("cleanup input must contain only 0 and 255")
    if not config.enabled:
        return CleanupResult(binary.copy(), 0, 0, 0, 0)

    foreground = np.where(binary == 0, 1, 0).astype(np.uint8)
    label_count, labels, statistics, _ = cv2.connectedComponentsWithStats(
        foreground, connectivity=8
    )
    component_count = label_count - 1
    output = binary.copy()
    removed_count = 0
    removed_pixels = 0
    preserved_small = 0
    assert config.maximum_noise_area is not None
    assert config.maximum_noise_width is not None
    assert config.maximum_noise_height is not None
    assert config.context_radius is not None
    assert config.minimum_context_area is not None

    for label in range(1, label_count):
        left, top, width, height, area = (
            int(value) for value in statistics[label]
        )
        is_small_candidate = (
            area <= config.maximum_noise_area
            and width <= config.maximum_noise_width
            and height <= config.maximum_noise_height
        )
        if not is_small_candidate:
            continue

        has_context = False
        box = statistics[label, :4]
        for other_label in range(1, label_count):
            if other_label == label:
                continue
            other_area = int(statistics[other_label, cv2.CC_STAT_AREA])
            if other_area < config.minimum_context_area:
                continue
            if (
                _bounding_box_distance(box, statistics[other_label, :4])
                <= config.context_radius
            ):
                has_context = True
                break
        if has_context:
            preserved_small += 1
            continue
        output[labels == label] = 255
        removed_count += 1
        removed_pixels += area

    return CleanupResult(
        binary=output,
        component_count=component_count,
        removed_component_count=removed_count,
        removed_pixel_count=removed_pixels,
        preserved_small_component_count=preserved_small,
    )


def binarize_classical(
    image: np.ndarray, config: BinarizationConfig
) -> BinarizationResult:
    """Run the configured threshold method and conservative cleanup."""

    validate_image_array(image)
    threshold_map: np.ndarray | None = None
    if config.method == BinarizationMethod.OTSU:
        otsu = otsu_binarize(image)
        initial_binary = otsu.binary
        diagnostics: dict[str, Any] = {
            "method": config.method.value,
            "otsu_threshold": otsu.threshold,
            "between_class_variance": otsu.between_class_variance,
        }
    elif config.method == BinarizationMethod.SAUVOLA:
        assert config.sauvola is not None
        sauvola = sauvola_binarize(image, config.sauvola)
        initial_binary = sauvola.binary
        threshold_map = sauvola.threshold_map
        diagnostics = {
            "method": config.method.value,
            "window_size": config.sauvola.window_size,
            "k": config.sauvola.k,
            "dynamic_range": config.sauvola.dynamic_range,
            "padding_mode": config.sauvola.padding_mode.value,
            "threshold_min": float(threshold_map.min()),
            "threshold_max": float(threshold_map.max()),
            "threshold_mean": float(threshold_map.mean()),
        }
    else:
        raise BinarizationError(f"unsupported binarization method: {config.method}")

    cleanup = cleanup_binary(initial_binary, config.cleanup)
    diagnostics.update(
        {
            "cleanup_enabled": config.cleanup.enabled,
            "component_count": cleanup.component_count,
            "removed_component_count": cleanup.removed_component_count,
            "removed_pixel_count": cleanup.removed_pixel_count,
            "preserved_small_component_count": cleanup.preserved_small_component_count,
            "foreground_pixel_count": int(np.count_nonzero(cleanup.binary == 0)),
            "background_pixel_count": int(np.count_nonzero(cleanup.binary == 255)),
        }
    )
    if cleanup.binary.shape != image.shape[:2]:
        raise BinarizationError("binarization changed the image dimensions")
    smooth: np.ndarray | None = None
    diagnostics["smooth_rendering_enabled"] = config.smooth_rendering.enabled
    if config.smooth_rendering.enabled:
        assert config.sauvola is not None
        smooth = render_smooth(image, config.sauvola, config.smooth_rendering)
        diagnostics["smooth_rendering_upscale_factor"] = config.smooth_rendering.upscale_factor
    return BinarizationResult(cleanup.binary, threshold_map, diagnostics, smooth)


def process_binarization(image: np.ndarray, config: BinarizationConfig) -> StageResult:
    """Run classical binarization with contract-valid diagnostic outputs."""

    started = perf_counter()
    try:
        result = binarize_classical(image, config)
    except (BinarizationError, cv2.error, FloatingPointError) as exc:
        return StageResult(
            image=None,
            status=StageStatus.FAILED,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[str(exc)],
        )

    diagnostic_images: dict[str, np.ndarray] = {}
    if result.threshold_map is not None:
        diagnostic_images["binarization_threshold_map"] = np.clip(
            np.rint(result.threshold_map), 0, 255
        ).astype(np.uint8)
    if result.smooth_rendering is not None:
        diagnostic_images["smooth_rendering"] = result.smooth_rendering
    return StageResult(
        image=result.binary,
        status=StageStatus.SUCCESS,
        method=StageMethod.CLASSICAL,
        runtime_ms=(perf_counter() - started) * 1000.0,
        diagnostics=result.diagnostics,
        diagnostic_images=diagnostic_images,
    )
