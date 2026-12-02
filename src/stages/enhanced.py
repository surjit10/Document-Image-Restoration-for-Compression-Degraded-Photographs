"""Opt-in V2 safeguards for document geometry and restoration stages.

The legacy stage functions remain unchanged.  This module is used only by a
schema-version-2 configuration and deliberately falls back to unchanged input
when an enhancement is uncertain or destructive.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import log
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.validation import validate_image_array
from src.stages.binarization import (
    BinarizationConfig,
    BinarizationMethod,
    process_binarization,
)
from src.stages.geometry import (
    GeometryConfig,
    detect_page_quadrilateral,
    order_quadrilateral,
    page_output_shape,
    process_geometry,
    rectify_page,
)
from src.stages.illumination import estimate_stroke_width


class EnhancementError(ValueError):
    """Raised when an opt-in enhancement configuration is invalid."""


@dataclass(frozen=True, slots=True)
class OrientationConfig:
    enabled: bool
    candidate_degrees: tuple[int, ...]
    maximum_scoring_dimension: int
    minimum_confidence_margin: float
    top_bias_weight: float

    def __post_init__(self) -> None:
        if not self.candidate_degrees:
            raise EnhancementError("orientation candidate_degrees must not be empty")
        if any(value not in {0, 90, 180, 270} for value in self.candidate_degrees):
            raise EnhancementError("orientation candidates must be 0, 90, 180, or 270")
        if len(set(self.candidate_degrees)) != len(self.candidate_degrees):
            raise EnhancementError("orientation candidates must be unique")
        if self.maximum_scoring_dimension < 128:
            raise EnhancementError("maximum_scoring_dimension must be at least 128")
        if self.minimum_confidence_margin < 0:
            raise EnhancementError("minimum_confidence_margin must be non-negative")
        if self.top_bias_weight < 0:
            raise EnhancementError("top_bias_weight must be non-negative")


@dataclass(frozen=True, slots=True)
class PageMaskConfig:
    enabled: bool
    blur_kernel_size: int
    closing_kernel_ratio: float
    opening_kernel_ratio: float
    minimum_page_area_ratio: float
    maximum_page_area_ratio: float
    minimum_solidity: float
    minimum_brightness_delta: float
    use_min_area_rectangle_fallback: bool

    def __post_init__(self) -> None:
        if self.blur_kernel_size <= 0 or self.blur_kernel_size % 2 == 0:
            raise EnhancementError("page-mask blur_kernel_size must be positive and odd")
        if not 0 < self.closing_kernel_ratio < 0.25:
            raise EnhancementError("closing_kernel_ratio must be between 0 and 0.25")
        if not 0 <= self.opening_kernel_ratio < 0.10:
            raise EnhancementError("opening_kernel_ratio must be in [0, 0.10)")
        if not 0 < self.minimum_page_area_ratio < self.maximum_page_area_ratio <= 1:
            raise EnhancementError("page-mask area ratios must satisfy 0 < min < max <= 1")
        if not 0 < self.minimum_solidity <= 1:
            raise EnhancementError("minimum_solidity must be in (0, 1]")
        if not 0 <= self.minimum_brightness_delta <= 255:
            raise EnhancementError("minimum_brightness_delta must be in [0, 255]")


@dataclass(frozen=True, slots=True)
class QualityGateConfig:
    enabled: bool
    minimum_edge_retention: float
    maximum_edge_amplification: float
    minimum_contrast_retention: float
    minimum_foreground_fraction: float
    maximum_foreground_fraction: float
    maximum_foreground_fraction_delta: float

    def __post_init__(self) -> None:
        if not 0 <= self.minimum_edge_retention <= 1:
            raise EnhancementError("minimum_edge_retention must be in [0, 1]")
        if self.maximum_edge_amplification < 1:
            raise EnhancementError("maximum_edge_amplification must be at least 1")
        if not 0 <= self.minimum_contrast_retention <= 1:
            raise EnhancementError("minimum_contrast_retention must be in [0, 1]")
        if not 0 <= self.minimum_foreground_fraction < self.maximum_foreground_fraction <= 1:
            raise EnhancementError("foreground bounds must satisfy 0 <= min < max <= 1")
        if not 0 <= self.maximum_foreground_fraction_delta <= 1:
            raise EnhancementError("maximum_foreground_fraction_delta must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class AdaptiveBinarizationConfig:
    enabled: bool
    window_to_stroke_multiplier: float
    minimum_window_size: int
    maximum_window_size: int
    fallback_to_otsu: bool
    minimum_foreground_fraction: float
    maximum_foreground_fraction: float

    def __post_init__(self) -> None:
        if self.window_to_stroke_multiplier <= 1:
            raise EnhancementError("window_to_stroke_multiplier must be greater than one")
        for name, value in (
            ("minimum_window_size", self.minimum_window_size),
            ("maximum_window_size", self.maximum_window_size),
        ):
            if value <= 1 or value % 2 == 0:
                raise EnhancementError(f"{name} must be an odd integer greater than one")
        if self.minimum_window_size > self.maximum_window_size:
            raise EnhancementError("adaptive window minimum must not exceed maximum")
        if not 0 <= self.minimum_foreground_fraction < self.maximum_foreground_fraction <= 1:
            raise EnhancementError("adaptive foreground bounds must satisfy 0 <= min < max <= 1")


@dataclass(frozen=True, slots=True)
class TextEnhancementConfig:
    """Conservative, non-generative enhancement of a rectified document page."""

    enabled: bool
    upscale_factor: float
    maximum_output_megapixels: float
    interpolation: str
    sharpen_sigma: float
    sharpen_amount: float
    detail_threshold: float
    minimum_roundtrip_psnr_db: float
    maximum_clipped_fraction: float
    minimum_edge_retention: float
    maximum_edge_amplification: float
    minimum_contrast_retention: float
    maximum_foreground_fraction_delta: float

    def __post_init__(self) -> None:
        if self.upscale_factor < 1:
            raise EnhancementError("text-enhancement upscale_factor must be at least one")
        if self.maximum_output_megapixels <= 0:
            raise EnhancementError("maximum_output_megapixels must be positive")
        if self.interpolation != "lanczos4":
            raise EnhancementError("text-enhancement interpolation must be 'lanczos4'")
        if self.sharpen_sigma <= 0:
            raise EnhancementError("sharpen_sigma must be positive")
        if not 0 <= self.sharpen_amount <= 2:
            raise EnhancementError("sharpen_amount must be in [0, 2]")
        if not 0 <= self.detail_threshold <= 255:
            raise EnhancementError("detail_threshold must be in [0, 255]")
        if self.minimum_roundtrip_psnr_db <= 0:
            raise EnhancementError("minimum_roundtrip_psnr_db must be positive")
        if not 0 <= self.maximum_clipped_fraction <= 1:
            raise EnhancementError("maximum_clipped_fraction must be in [0, 1]")
        if not 0 <= self.minimum_edge_retention <= 1:
            raise EnhancementError("text minimum_edge_retention must be in [0, 1]")
        if self.maximum_edge_amplification < 1:
            raise EnhancementError("text maximum_edge_amplification must be at least one")
        if not 0 <= self.minimum_contrast_retention <= 1:
            raise EnhancementError("text minimum_contrast_retention must be in [0, 1]")
        if not 0 <= self.maximum_foreground_fraction_delta <= 1:
            raise EnhancementError("text maximum_foreground_fraction_delta must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class EnhancementConfig:
    orientation: OrientationConfig
    page_mask: PageMaskConfig
    use_page_mask_for_illumination: bool
    require_page_mask_for_illumination: bool
    quality_gate: QualityGateConfig
    adaptive_binarization: AdaptiveBinarizationConfig
    text_enhancement: TextEnhancementConfig | None = None

    def __post_init__(self) -> None:
        if self.require_page_mask_for_illumination and not self.use_page_mask_for_illumination:
            raise EnhancementError(
                "require_page_mask_for_illumination requires use_page_mask_for_illumination"
            )


@dataclass(frozen=True, slots=True)
class PageMaskDetection:
    mask: np.ndarray | None
    corners: np.ndarray | None
    reason: str
    diagnostics: dict[str, Any]


def _odd_kernel(dimension: int, ratio: float, *, minimum: int) -> int:
    value = max(minimum, int(round(dimension * ratio)))
    return value if value % 2 == 1 else value + 1


def rotate_right_angle(image: np.ndarray, degrees: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotate clockwise by a right angle and return the source-to-output transform."""

    validate_image_array(image)
    if degrees not in {0, 90, 180, 270}:
        raise EnhancementError("rotation must be 0, 90, 180, or 270 degrees")
    height, width = image.shape[:2]
    if degrees == 0:
        return image.copy(), np.eye(3, dtype=np.float64)
    if degrees == 90:
        transform = np.array(
            [[0.0, -1.0, height - 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        return np.rot90(image, k=-1).copy(), transform
    if degrees == 180:
        transform = np.array(
            [[-1.0, 0.0, width - 1.0], [0.0, -1.0, height - 1.0], [0.0, 0.0, 1.0]]
        )
        return np.rot90(image, k=2).copy(), transform
    transform = np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, width - 1.0], [0.0, 0.0, 1.0]]
    )
    return np.rot90(image, k=1).copy(), transform


def _orientation_score(image: np.ndarray, config: OrientationConfig) -> dict[str, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    scale = min(1.0, config.maximum_scoring_dimension / float(max(gray.shape)))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Suppress surrounding floors/desks before scoring text layout.  This is a
    # deliberately rough mask; the stricter page detector runs after orientation.
    _, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rough_size = _odd_kernel(min(gray.shape), 0.02, minimum=3)
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rough_size, rough_size)),
    )
    rough_count, rough_labels, rough_stats, _ = cv2.connectedComponentsWithStats(
        bright, connectivity=8
    )
    rough_candidates = [
        label
        for label in range(1, rough_count)
        if 0.10 <= rough_stats[label, cv2.CC_STAT_AREA] / float(gray.size) <= 0.95
    ]
    if rough_candidates:
        page_label = max(
            rough_candidates, key=lambda label: rough_stats[label, cv2.CC_STAT_AREA]
        )
        ink[rough_labels != page_label] = 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    filtered = np.zeros_like(ink)
    total = float(ink.size)
    for label in range(1, count):
        left, top, width, height, area = (int(value) for value in stats[label])
        if (
            max(2, int(total * 0.000002)) <= area <= int(total * 0.01)
            and width <= int(ink.shape[1] * 0.25)
            and height <= int(ink.shape[0] * 0.15)
        ):
            filtered[labels == label] = 255
    if np.count_nonzero(filtered) < 16:
        filtered = ink

    binary = filtered > 0
    row_projection = binary.sum(axis=1).astype(np.float64)
    column_projection = binary.sum(axis=0).astype(np.float64)
    row_cv = float(np.var(row_projection) / (np.mean(row_projection) ** 2 + 1e-9))
    column_cv = float(np.var(column_projection) / (np.mean(column_projection) ** 2 + 1e-9))
    anisotropy = log((row_cv + 1e-9) / (column_cv + 1e-9))

    ys, _ = np.nonzero(binary)
    normalized_centroid = float(np.mean(ys) / max(1, binary.shape[0] - 1)) if ys.size else 0.5
    top_bias = 0.5 - normalized_centroid
    score = anisotropy + config.top_bias_weight * top_bias
    return {
        "score": score,
        "projection_anisotropy": anisotropy,
        "ink_top_bias": top_bias,
        "filtered_ink_fraction": float(np.count_nonzero(binary) / binary.size),
    }


def orient_document(
    image: np.ndarray, config: OrientationConfig
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Choose a conservative right-angle orientation using text layout evidence."""

    validate_image_array(image)
    if not config.enabled:
        return image.copy(), np.eye(3), {
            "orientation_enabled": False,
            "selected_orientation_degrees": 0,
            "orientation_applied": False,
        }

    candidates: dict[int, dict[str, float]] = {}
    rotated_images: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for degrees in config.candidate_degrees:
        rotated, transform = rotate_right_angle(image, degrees)
        rotated_images[degrees] = (rotated, transform)
        candidates[degrees] = _orientation_score(rotated, config)
    ranking = sorted(candidates, key=lambda value: candidates[value]["score"], reverse=True)
    best = ranking[0]
    second_score = candidates[ranking[1]]["score"] if len(ranking) > 1 else float("-inf")
    margin = float(candidates[best]["score"] - second_score)
    selected = best if margin >= config.minimum_confidence_margin else 0
    if selected not in rotated_images:
        selected = best
    rotated, transform = rotated_images[selected]
    return rotated, transform, {
        "orientation_enabled": True,
        "orientation_scores": {str(key): value for key, value in candidates.items()},
        "orientation_confidence_margin": margin,
        "orientation_minimum_confidence_margin": config.minimum_confidence_margin,
        "selected_orientation_degrees": selected,
        "orientation_applied": selected != 0,
        "orientation_low_confidence": margin < config.minimum_confidence_margin,
    }


def detect_page_mask(image: np.ndarray, config: PageMaskConfig) -> PageMaskDetection:
    """Detect a bright document component and derive conservative outer corners."""

    validate_image_array(image)
    if not config.enabled:
        return PageMaskDetection(None, None, "page_mask_disabled", {})
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (config.blur_kernel_size,) * 2, 0)
    threshold, bright = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    scale = min(gray.shape)
    close_size = _odd_kernel(scale, config.closing_kernel_ratio, minimum=3)
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size)),
    )
    if config.opening_kernel_ratio > 0:
        open_size = _odd_kernel(scale, config.opening_kernel_ratio, minimum=3)
        bright = cv2.morphologyEx(
            bright,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size)),
        )
    else:
        open_size = 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    image_area = float(gray.size)
    global_median = float(np.median(gray))
    candidates: list[tuple[float, int, dict[str, float]]] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        area_ratio = area / image_area
        if not config.minimum_page_area_ratio <= area_ratio <= config.maximum_page_area_ratio:
            continue
        component = np.where(labels == label, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / hull_area if hull_area > 0 else 0.0
        mean_brightness = float(np.mean(gray[labels == label]))
        brightness_delta = mean_brightness - global_median
        if solidity < config.minimum_solidity or brightness_delta < config.minimum_brightness_delta:
            continue
        score = area_ratio * solidity * (mean_brightness / 255.0)
        candidates.append(
            (score, label, {
                "page_area_ratio": area_ratio,
                "page_solidity": solidity,
                "page_mean_brightness": mean_brightness,
                "page_brightness_delta": brightness_delta,
            })
        )

    diagnostics: dict[str, Any] = {
        "page_mask_otsu_threshold": float(threshold),
        "page_mask_component_count": count - 1,
        "page_mask_candidate_count": len(candidates),
        "page_mask_closing_kernel_size": close_size,
        "page_mask_opening_kernel_size": open_size,
    }
    if not candidates:
        return PageMaskDetection(None, None, "no_valid_bright_page_component", diagnostics)

    _, selected_label, selected_diagnostics = max(candidates, key=lambda item: item[0])
    mask = np.where(labels == selected_label, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    approximation = cv2.approxPolyDP(hull, 0.02 * perimeter, True)
    corner_method = "convex_hull_quadrilateral"
    corners: np.ndarray | None = None
    if len(approximation) == 4:
        try:
            corners = order_quadrilateral(approximation.reshape(4, 2))
        except ValueError:
            corners = None
    if corners is None and config.use_min_area_rectangle_fallback:
        rectangle = cv2.minAreaRect(hull)
        try:
            corners = order_quadrilateral(cv2.boxPoints(rectangle))
            corner_method = "minimum_area_rectangle"
        except ValueError:
            corners = None
    diagnostics.update(selected_diagnostics)
    diagnostics["page_corner_method"] = corner_method if corners is not None else None
    if corners is None:
        return PageMaskDetection(mask, None, "page_mask_found_without_corners", diagnostics)
    diagnostics["page_mask_corners"] = corners.tolist()
    return PageMaskDetection(mask, corners, "page_mask_and_corners_detected", diagnostics)


def _warp_mask(mask: np.ndarray, transform: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    return cv2.warpPerspective(
        mask,
        transform,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def process_geometry_enhanced(
    image: np.ndarray,
    legacy_config: GeometryConfig,
    orientation_config: OrientationConfig,
    page_mask_config: PageMaskConfig,
) -> StageResult:
    """Orient, detect/rectify a page, and retain a canonical page mask."""

    started = perf_counter()
    oriented, orientation_transform, orientation_diagnostics = orient_document(
        image, orientation_config
    )
    legacy_detection = detect_page_quadrilateral(oriented, legacy_config.page)
    page_detection = detect_page_mask(oriented, page_mask_config)

    if legacy_detection.succeeded:
        assert legacy_detection.corners is not None
        output, local_transform = rectify_page(
            oriented, legacy_detection.corners, border_value=legacy_config.border_value
        )
        mask = np.full(oriented.shape[:2], 255, dtype=np.uint8)
        canonical_mask = _warp_mask(mask, local_transform, output.shape[:2])
        return StageResult(
            image=output,
            status=StageStatus.SUCCESS,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[],
            diagnostics={
                **orientation_diagnostics,
                **legacy_detection.diagnostics,
                "enhanced_geometry": True,
                "page_detection_method": "legacy_quadrilateral",
                "source_to_canonical": (local_transform @ orientation_transform).tolist(),
                "corners": legacy_detection.corners.tolist(),
                "page_mask_available": True,
            },
            diagnostic_images={"page_mask": canonical_mask},
        )

    if page_detection.corners is not None:
        output, local_transform = rectify_page(
            oriented, page_detection.corners, border_value=legacy_config.border_value
        )
        assert page_detection.mask is not None
        # Rectification has already mapped the detected outer page rectangle to
        # the complete canonical canvas.  Re-warping the rough segmentation mask
        # would carry its jagged/eroded boundary into illumination correction and
        # create visible halos, so downstream page operations use the full canvas.
        canonical_mask = np.full(output.shape[:2], 255, dtype=np.uint8)
        return StageResult(
            image=output,
            status=StageStatus.FALLBACK,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[legacy_detection.reason, page_detection.reason],
            diagnostics={
                **orientation_diagnostics,
                **legacy_detection.diagnostics,
                **page_detection.diagnostics,
                "enhanced_geometry": True,
                "page_detection_method": page_detection.diagnostics["page_corner_method"],
                "source_to_canonical": (local_transform @ orientation_transform).tolist(),
                "corners": page_detection.corners.tolist(),
                "page_mask_available": True,
            },
            diagnostic_images={
                "page_mask": canonical_mask,
                "source_page_mask": page_detection.mask,
            },
        )

    legacy = process_geometry(oriented, legacy_config)
    if legacy.image is None:
        return StageResult(
            image=None,
            status=legacy.status,
            method=legacy.method,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[*legacy.warnings, page_detection.reason],
            diagnostics={
                **orientation_diagnostics,
                **legacy.diagnostics,
                **page_detection.diagnostics,
                "enhanced_geometry": True,
                "page_mask_available": False,
            },
        )
    local_transform = np.asarray(legacy.diagnostics["source_to_canonical"], dtype=np.float64)
    diagnostic_images = dict(legacy.diagnostic_images)
    if page_detection.mask is not None:
        diagnostic_images["page_mask"] = _warp_mask(
            page_detection.mask, local_transform, legacy.image.shape[:2]
        )
    diagnostics = {
        **orientation_diagnostics,
        **legacy.diagnostics,
        **page_detection.diagnostics,
        "enhanced_geometry": True,
        "source_to_canonical": (local_transform @ orientation_transform).tolist(),
        "page_mask_available": "page_mask" in diagnostic_images,
    }
    return StageResult(
        image=legacy.image,
        status=legacy.status,
        method=legacy.method,
        runtime_ms=(perf_counter() - started) * 1000.0,
        warnings=[*legacy.warnings, page_detection.reason],
        diagnostics=diagnostics,
        diagnostic_images=diagnostic_images,
    )


def _valid_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.ones(shape, dtype=bool)
    if mask.shape != shape:
        raise EnhancementError(f"page mask shape {mask.shape} does not match image shape {shape}")
    return mask > 0


def quality_metrics(image: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    """Compute no-reference text-preservation indicators inside an optional page mask."""

    validate_image_array(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    valid = _valid_mask(mask, gray.shape)
    values = gray[valid]
    if values.size == 0:
        raise EnhancementError("quality mask contains no pixels")
    median = float(np.median(values))
    low = int(max(0, round(0.66 * median)))
    high = int(min(255, max(low + 1, round(1.33 * median))))
    edges = cv2.Canny(gray, low, high) > 0
    threshold, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    foreground_fraction = float(np.count_nonzero(values <= threshold) / values.size)
    return {
        "edge_density": float(np.count_nonzero(edges & valid) / values.size),
        "contrast_standard_deviation": float(np.std(values)),
        "foreground_fraction": foreground_fraction,
        "mean_intensity": float(np.mean(values)),
    }


def _psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    difference = reference.astype(np.float64) - candidate.astype(np.float64)
    mean_squared_error = float(np.mean(difference * difference))
    if mean_squared_error == 0:
        return float("inf")
    return float(10.0 * np.log10((255.0 * 255.0) / mean_squared_error))


def _resize_page_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


def process_text_enhancement(
    geometry: StageResult,
    config: TextEnhancementConfig,
) -> StageResult:
    """Upscale and mildly sharpen a rectified page, rejecting unsafe changes.

    The gate compares a downsampled round trip with the exact geometry input.
    This makes the operation baseline-preserving: a candidate that clips tones,
    changes page structure, or drifts too far from the source is not promoted.
    """

    if geometry.image is None or not config.enabled:
        return geometry
    started = perf_counter()
    previous = geometry.image
    height, width = previous.shape[:2]
    requested_scale = float(config.upscale_factor)
    maximum_pixels = config.maximum_output_megapixels * 1_000_000.0
    limited_scale = min(requested_scale, (maximum_pixels / float(height * width)) ** 0.5)
    effective_scale = max(1.0, limited_scale)
    output_height = max(height, int(round(height * effective_scale)))
    output_width = max(width, int(round(width * effective_scale)))
    scale_y = output_height / float(height)
    scale_x = output_width / float(width)

    if output_height == height and output_width == width and config.sharpen_amount == 0:
        return StageResult(
            image=previous.copy(),
            status=geometry.status,
            method=geometry.method,
            parameters=dict(geometry.parameters),
            runtime_ms=geometry.runtime_ms + (perf_counter() - started) * 1000.0,
            warnings=list(geometry.warnings),
            diagnostics={
                **geometry.diagnostics,
                "text_enhancement_enabled": True,
                "text_enhancement_applied": False,
                "text_enhancement_reason": "no_effective_change",
                "text_enhancement_requested_scale": requested_scale,
                "text_enhancement_effective_scale": 1.0,
            },
            diagnostic_images=dict(geometry.diagnostic_images),
        )

    upscaled = cv2.resize(
        previous,
        (output_width, output_height),
        interpolation=cv2.INTER_LANCZOS4,
    )
    if upscaled.ndim == 3:
        lab = cv2.cvtColor(upscaled, cv2.COLOR_RGB2LAB)
        luminance = lab[:, :, 0]
    else:
        lab = None
        luminance = upscaled
    blurred = cv2.GaussianBlur(luminance, (0, 0), config.sharpen_sigma)
    detail = luminance.astype(np.float32) - blurred.astype(np.float32)
    detail_mask = np.abs(detail) >= config.detail_threshold
    sharpened_float = luminance.astype(np.float32) + config.sharpen_amount * detail
    clipped = detail_mask & ((sharpened_float < 0) | (sharpened_float > 255))
    clipped_fraction = float(np.count_nonzero(clipped) / clipped.size)
    sharpened = np.where(detail_mask, sharpened_float, luminance).clip(0, 255).astype(np.uint8)
    if lab is None:
        candidate = sharpened
    else:
        lab[:, :, 0] = sharpened
        candidate = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    roundtrip = cv2.resize(
        candidate,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )
    page_mask = geometry.diagnostic_images.get("page_mask")
    before = quality_metrics(previous, page_mask)
    after = quality_metrics(roundtrip, page_mask)
    roundtrip_psnr = _psnr(previous, roundtrip)
    edge_ratio = after["edge_density"] / max(before["edge_density"], 1e-9)
    contrast_ratio = after["contrast_standard_deviation"] / max(
        before["contrast_standard_deviation"], 1e-9
    )
    foreground_delta = abs(after["foreground_fraction"] - before["foreground_fraction"])
    reasons: list[str] = []
    if roundtrip_psnr < config.minimum_roundtrip_psnr_db:
        reasons.append("roundtrip_psnr_below_minimum")
    if clipped_fraction > config.maximum_clipped_fraction:
        reasons.append("clipped_fraction_above_maximum")
    if edge_ratio < config.minimum_edge_retention:
        reasons.append("edge_retention_below_minimum")
    if edge_ratio > config.maximum_edge_amplification:
        reasons.append("edge_amplification_above_maximum")
    if contrast_ratio < config.minimum_contrast_retention:
        reasons.append("contrast_retention_below_minimum")
    if foreground_delta > config.maximum_foreground_fraction_delta:
        reasons.append("foreground_fraction_changed_too_much")

    accepted = not reasons
    diagnostics = {
        **geometry.diagnostics,
        "text_enhancement_enabled": True,
        "text_enhancement_applied": accepted,
        "text_enhancement_accepted": accepted,
        "text_enhancement_reasons": reasons,
        "text_enhancement_requested_scale": requested_scale,
        "text_enhancement_effective_scale": min(scale_x, scale_y),
        "text_enhancement_output_shape": [output_height, output_width],
        "text_enhancement_roundtrip_psnr_db": roundtrip_psnr,
        "text_enhancement_clipped_fraction": clipped_fraction,
        "text_enhancement_edge_ratio": edge_ratio,
        "text_enhancement_contrast_ratio": contrast_ratio,
        "text_enhancement_foreground_fraction_delta": foreground_delta,
    }
    diagnostic_images = dict(geometry.diagnostic_images)
    diagnostic_images["pre_text_enhancement"] = previous
    if not accepted:
        diagnostic_images["text_enhancement_rejected_candidate"] = candidate
        return StageResult(
            image=previous.copy(),
            status=StageStatus.FALLBACK,
            method=geometry.method,
            parameters=dict(geometry.parameters),
            runtime_ms=geometry.runtime_ms + (perf_counter() - started) * 1000.0,
            warnings=[
                *geometry.warnings,
                f"text enhancement rejected by fidelity gate: {', '.join(reasons)}",
            ],
            diagnostics=diagnostics,
            diagnostic_images=diagnostic_images,
        )

    transform = np.asarray(
        geometry.diagnostics.get("source_to_canonical"), dtype=np.float64
    )
    if transform.shape != (3, 3):
        raise EnhancementError("geometry source_to_canonical must be a 3x3 transform")
    coordinate_scale_x = (output_width - 1) / max(1, width - 1)
    coordinate_scale_y = (output_height - 1) / max(1, height - 1)
    scale_transform = np.diag([coordinate_scale_x, coordinate_scale_y, 1.0])
    diagnostics["source_to_canonical"] = (scale_transform @ transform).tolist()
    if page_mask is not None:
        diagnostic_images["page_mask"] = _resize_page_mask(
            page_mask, (output_height, output_width)
        )
    return StageResult(
        image=candidate,
        status=geometry.status,
        method=geometry.method,
        parameters={
            **geometry.parameters,
            "text_enhancement": {
                "interpolation": config.interpolation,
                "sharpen_sigma": config.sharpen_sigma,
                "sharpen_amount": config.sharpen_amount,
                "detail_threshold": config.detail_threshold,
            },
        },
        runtime_ms=geometry.runtime_ms + (perf_counter() - started) * 1000.0,
        warnings=list(geometry.warnings),
        diagnostics=diagnostics,
        diagnostic_images=diagnostic_images,
    )


def apply_quality_gate(
    stage_name: str,
    previous: np.ndarray,
    candidate: StageResult,
    mask: np.ndarray | None,
    config: QualityGateConfig,
) -> StageResult:
    """Accept a candidate or safely fall back to the prior image."""

    if not config.enabled or candidate.image is None:
        return candidate
    if candidate.image.shape[:2] != previous.shape[:2]:
        # Preserve the candidate so the runner's shared dimensional contract
        # can report the standard explicit stage failure.
        return candidate
    before = quality_metrics(previous, mask)
    after = quality_metrics(candidate.image, mask)
    edge_ratio = after["edge_density"] / max(before["edge_density"], 1e-9)
    contrast_ratio = after["contrast_standard_deviation"] / max(
        before["contrast_standard_deviation"], 1e-9
    )
    foreground_delta = abs(after["foreground_fraction"] - before["foreground_fraction"])
    reasons: list[str] = []
    if edge_ratio < config.minimum_edge_retention:
        reasons.append("edge_retention_below_minimum")
    if edge_ratio > config.maximum_edge_amplification:
        reasons.append("edge_amplification_above_maximum")
    if contrast_ratio < config.minimum_contrast_retention:
        reasons.append("contrast_retention_below_minimum")
    before_foreground_in_bounds = (
        config.minimum_foreground_fraction
        <= before["foreground_fraction"]
        <= config.maximum_foreground_fraction
    )
    after_foreground_in_bounds = (
        config.minimum_foreground_fraction
        <= after["foreground_fraction"]
        <= config.maximum_foreground_fraction
    )
    if not after_foreground_in_bounds:
        reasons.append("foreground_fraction_out_of_bounds")
    if (
        before_foreground_in_bounds
        and after_foreground_in_bounds
        and foreground_delta > config.maximum_foreground_fraction_delta
    ):
        reasons.append("foreground_fraction_changed_too_much")
    gate_diagnostics = {
        "quality_gate_enabled": True,
        "quality_gate_stage": stage_name,
        "quality_gate_accepted": not reasons,
        "quality_gate_reasons": reasons,
        "quality_before": before,
        "quality_after": after,
        "quality_edge_ratio": edge_ratio,
        "quality_contrast_ratio": contrast_ratio,
        "quality_foreground_fraction_delta": foreground_delta,
    }
    if not reasons:
        return StageResult(
            image=candidate.image,
            status=candidate.status,
            method=candidate.method,
            parameters=dict(candidate.parameters),
            runtime_ms=candidate.runtime_ms,
            warnings=list(candidate.warnings),
            diagnostics={**candidate.diagnostics, **gate_diagnostics},
            diagnostic_images=dict(candidate.diagnostic_images),
        )
    diagnostics = dict(candidate.diagnostic_images)
    diagnostics["quality_gate_rejected_candidate"] = candidate.image
    return StageResult(
        image=previous.copy(),
        status=StageStatus.FALLBACK,
        method=candidate.method,
        parameters=dict(candidate.parameters),
        runtime_ms=candidate.runtime_ms,
        warnings=[*candidate.warnings, f"{stage_name} rejected by quality gate: {', '.join(reasons)}"],
        diagnostics={**candidate.diagnostics, **gate_diagnostics},
        diagnostic_images=diagnostics,
    )


def _foreground_fraction(binary: np.ndarray, mask: np.ndarray | None) -> float:
    valid = _valid_mask(mask, binary.shape)
    return float(np.count_nonzero((binary == 0) & valid) / np.count_nonzero(valid))


def process_binarization_adaptive(
    image: np.ndarray,
    base_config: BinarizationConfig,
    adaptive: AdaptiveBinarizationConfig,
    mask: np.ndarray | None,
) -> StageResult:
    """Choose a Sauvola window from observed text scale, with an Otsu safety fallback."""

    if not adaptive.enabled or base_config.method != BinarizationMethod.SAUVOLA:
        return process_binarization(image, base_config)
    assert base_config.sauvola is not None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    working = gray.copy()
    valid = _valid_mask(mask, gray.shape)
    if mask is not None:
        fill = int(round(float(np.median(gray[valid]))))
        working[~valid] = fill
    try:
        stroke_width = estimate_stroke_width(working)
    except (ValueError, cv2.error):
        stroke_width = base_config.sauvola.window_size / adaptive.window_to_stroke_multiplier
    selected = int(round(stroke_width * adaptive.window_to_stroke_multiplier))
    selected = max(adaptive.minimum_window_size, min(adaptive.maximum_window_size, selected))
    if selected % 2 == 0:
        selected = selected + 1 if selected < adaptive.maximum_window_size else selected - 1
    selected_sauvola = replace(base_config.sauvola, window_size=selected)
    selected_config = replace(base_config, sauvola=selected_sauvola)
    result = process_binarization(image, selected_config)
    assert result.image is not None
    binary = result.image.copy()
    if mask is not None:
        binary[~valid] = 255
    fraction = _foreground_fraction(binary, mask)

    fallback_used = False
    if (
        adaptive.fallback_to_otsu
        and not adaptive.minimum_foreground_fraction <= fraction <= adaptive.maximum_foreground_fraction
    ):
        otsu_config = replace(base_config, method=BinarizationMethod.OTSU, sauvola=None)
        otsu = process_binarization(image, otsu_config)
        assert otsu.image is not None
        otsu_binary = otsu.image.copy()
        if mask is not None:
            otsu_binary[~valid] = 255
        otsu_fraction = _foreground_fraction(otsu_binary, mask)
        if adaptive.minimum_foreground_fraction <= otsu_fraction <= adaptive.maximum_foreground_fraction:
            result = otsu
            binary = otsu_binary
            fraction = otsu_fraction
            fallback_used = True

    return StageResult(
        image=binary,
        status=StageStatus.FALLBACK if fallback_used else result.status,
        method=result.method,
        parameters=dict(result.parameters),
        runtime_ms=result.runtime_ms,
        warnings=[*result.warnings, *( ["adaptive Sauvola rejected; Otsu fallback used"] if fallback_used else [])],
        diagnostics={
            **result.diagnostics,
            "adaptive_binarization_enabled": True,
            "estimated_stroke_width": stroke_width,
            "selected_window_size": selected,
            "binary_foreground_fraction": fraction,
            "otsu_fallback_used": fallback_used,
        },
        diagnostic_images=dict(result.diagnostic_images),
    )
