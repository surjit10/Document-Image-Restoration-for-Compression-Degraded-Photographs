"""Configurable classical page detection, rectification, and skew fallback."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.validation import validate_image_array
from src.stages.homography import estimate_homography, inverse_warp_bilinear


class GeometryError(ValueError):
    """Raised when geometry configuration or explicit inputs are invalid."""


@dataclass(frozen=True, slots=True)
class PageDetectionConfig:
    blur_kernel_size: int
    canny_low: int
    canny_high: int
    polygon_epsilon_ratio: float
    min_page_area_ratio: float
    max_page_area_ratio: float

    def __post_init__(self) -> None:
        if self.blur_kernel_size <= 0 or self.blur_kernel_size % 2 == 0:
            raise GeometryError("blur_kernel_size must be a positive odd integer")
        if not 0 <= self.canny_low < self.canny_high <= 255:
            raise GeometryError("Canny thresholds must satisfy 0 <= low < high <= 255")
        if not 0 < self.polygon_epsilon_ratio < 1:
            raise GeometryError("polygon_epsilon_ratio must be between 0 and 1")
        if not 0 < self.min_page_area_ratio < self.max_page_area_ratio <= 1:
            raise GeometryError("page area ratios must satisfy 0 < min < max <= 1")


@dataclass(frozen=True, slots=True)
class SkewFallbackConfig:
    hough_threshold: int
    min_line_length_ratio: float
    max_line_gap_ratio: float
    max_abs_angle_degrees: float

    def __post_init__(self) -> None:
        if self.hough_threshold <= 0:
            raise GeometryError("hough_threshold must be positive")
        if not 0 < self.min_line_length_ratio <= 1:
            raise GeometryError("min_line_length_ratio must be between 0 and 1")
        if not 0 <= self.max_line_gap_ratio <= 1:
            raise GeometryError("max_line_gap_ratio must be between 0 and 1")
        if not 0 < self.max_abs_angle_degrees < 45:
            raise GeometryError("max_abs_angle_degrees must be between 0 and 45")


@dataclass(frozen=True, slots=True)
class GeometryConfig:
    page: PageDetectionConfig
    skew: SkewFallbackConfig
    border_value: int
    # Optional resolution normalisation (None = the frozen behaviour, bit-identical). When set and the
    # input's long edge exceeds it, the stage works at this long edge: the page is detected on the
    # downscaled copy first and on the full-resolution image as a second attempt, and the output
    # (and ``source_to_canonical``, which maps full-resolution source pixels) is at the working scale.
    working_long_edge: int | None = None
    # Optional graceful degradation (False = the frozen behaviour: report a failure). When True and neither
    # a page outline nor a skew angle is found, the image passes on unrotated with status FALLBACK and
    # ``diagnostics["identity_fallback"] = True`` so that such images can be counted as failures afterwards.
    identity_fallback: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.border_value <= 255:
            raise GeometryError("border_value must be between 0 and 255")
        if self.working_long_edge is not None and self.working_long_edge < 200:
            raise GeometryError("working_long_edge must be at least 200 pixels or null")


@dataclass(frozen=True, slots=True)
class PageDetectionResult:
    corners: np.ndarray | None
    reason: str
    diagnostics: dict[str, Any]

    @property
    def succeeded(self) -> bool:
        return self.corners is not None


def _grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image


def order_quadrilateral(corners: np.ndarray) -> np.ndarray:
    """Return distinct corners in top-left, top-right, bottom-right, bottom-left order."""

    points = np.asarray(corners, dtype=np.float64)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise GeometryError("corners must be a finite array with shape (4, 2)")
    if len(np.unique(points, axis=0)) != 4:
        raise GeometryError("quadrilateral corners must be distinct")

    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -start, axis=0)
    signed_twice_area = float(
        np.sum(ordered[:, 0] * np.roll(ordered[:, 1], -1))
        - np.sum(ordered[:, 1] * np.roll(ordered[:, 0], -1))
    )
    if signed_twice_area < 0:
        ordered = ordered[[0, 3, 2, 1]]
    if not cv2.isContourConvex(ordered.astype(np.float32).reshape(-1, 1, 2)):
        raise GeometryError("corners do not form a convex quadrilateral")
    return ordered


def detect_page_quadrilateral(
    image: np.ndarray, config: PageDetectionConfig
) -> PageDetectionResult:
    """Find the largest valid four-sided contour within configured area bounds."""

    validate_image_array(image)
    gray = _grayscale(image)
    blurred = cv2.GaussianBlur(
        gray, (config.blur_kernel_size, config.blur_kernel_size), sigmaX=0
    )
    edges = cv2.Canny(blurred, config.canny_low, config.canny_high)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(image.shape[0] * image.shape[1])
    rejected = {"area": 0, "vertices": 0, "convexity": 0}

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area_ratio = float(cv2.contourArea(contour)) / image_area
        if not config.min_page_area_ratio <= area_ratio <= config.max_page_area_ratio:
            rejected["area"] += 1
            continue
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(
            contour, config.polygon_epsilon_ratio * perimeter, True
        )
        if len(approximation) != 4:
            rejected["vertices"] += 1
            continue
        if not cv2.isContourConvex(approximation):
            rejected["convexity"] += 1
            continue
        try:
            corners = order_quadrilateral(approximation.reshape(4, 2))
        except GeometryError:
            rejected["convexity"] += 1
            continue
        return PageDetectionResult(
            corners=corners,
            reason="page_quadrilateral_detected",
            diagnostics={
                "contour_count": len(contours),
                "page_area_ratio": area_ratio,
                "rejected": rejected,
            },
        )

    return PageDetectionResult(
        corners=None,
        reason="no_valid_page_quadrilateral",
        diagnostics={"contour_count": len(contours), "rejected": rejected},
    )


def page_output_shape(ordered_corners: np.ndarray) -> tuple[int, int]:
    """Derive output height and width from an explicitly ordered quadrilateral."""

    corners = order_quadrilateral(ordered_corners)
    top = np.linalg.norm(corners[1] - corners[0])
    bottom = np.linalg.norm(corners[2] - corners[3])
    right = np.linalg.norm(corners[2] - corners[1])
    left = np.linalg.norm(corners[3] - corners[0])
    width = int(round(max(top, bottom))) + 1
    height = int(round(max(left, right))) + 1
    if width < 2 or height < 2:
        raise GeometryError("detected page dimensions are too small")
    return height, width


def rectify_page(
    image: np.ndarray, corners: np.ndarray, *, border_value: int
) -> tuple[np.ndarray, np.ndarray]:
    """Rectify a page with the project's custom DLT and inverse warp."""

    ordered = order_quadrilateral(corners)
    height, width = page_output_shape(ordered)
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float64,
    )
    homography = estimate_homography(ordered, destination)
    output = inverse_warp_bilinear(
        image, homography, (height, width), border_value=border_value
    )
    return output, homography


def estimate_skew_angle(
    image: np.ndarray,
    page_config: PageDetectionConfig,
    skew_config: SkewFallbackConfig,
) -> tuple[float | None, dict[str, Any]]:
    """Estimate text-line skew from filtered probabilistic Hough lines."""

    validate_image_array(image)
    gray = _grayscale(image)
    edges = cv2.Canny(gray, page_config.canny_low, page_config.canny_high)
    scale = float(max(image.shape[:2]))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=skew_config.hough_threshold,
        minLineLength=max(1, int(round(scale * skew_config.min_line_length_ratio))),
        maxLineGap=max(0, int(round(scale * skew_config.max_line_gap_ratio))),
    )
    if lines is None:
        return None, {"detected_line_count": 0, "accepted_angle_count": 0}

    angles: list[float] = []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = float(np.degrees(np.arctan2(float(y2 - y1), float(x2 - x1))))
        while angle >= 90:
            angle -= 180
        while angle < -90:
            angle += 180
        if abs(angle) <= skew_config.max_abs_angle_degrees:
            angles.append(angle)
    diagnostics = {
        "detected_line_count": len(lines),
        "accepted_angle_count": len(angles),
    }
    if not angles:
        return None, diagnostics
    angle = float(np.median(np.asarray(angles, dtype=np.float64)))
    diagnostics["median_angle_degrees"] = angle
    return angle, diagnostics


def deskew_image(image: np.ndarray, angle_degrees: float, *, border_value: int) -> np.ndarray:
    """Rotate an image to compensate for an image-coordinate line angle."""

    validate_image_array(image)
    transform = deskew_transform(image.shape[:2], angle_degrees)
    height, width = image.shape[:2]
    border = (border_value,) * 3 if image.ndim == 3 else border_value
    return cv2.warpAffine(
        image,
        transform[:2],
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def deskew_transform(
    image_shape: tuple[int, int], angle_degrees: float
) -> np.ndarray:
    """Return the source-to-output homogeneous transform used for deskewing."""

    if len(image_shape) != 2 or image_shape[0] <= 0 or image_shape[1] <= 0:
        raise GeometryError("image_shape must contain positive height and width")
    if not np.isfinite(angle_degrees):
        raise GeometryError("angle_degrees must be finite")
    height, width = image_shape
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    affine = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    return np.vstack((affine, np.array([0.0, 0.0, 1.0], dtype=np.float64)))


def process_geometry(image: np.ndarray, config: GeometryConfig) -> StageResult:
    """Rectify a detected page or return a declared skew fallback."""

    if config.working_long_edge is not None and max(image.shape[:2]) > config.working_long_edge:
        return _process_geometry_multiscale(image, config)

    started = perf_counter()
    detection = detect_page_quadrilateral(image, config.page)
    if detection.succeeded:
        assert detection.corners is not None
        output, homography = rectify_page(
            image, detection.corners, border_value=config.border_value
        )
        return StageResult(
            image=output,
            status=StageStatus.SUCCESS,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            diagnostics={
                **detection.diagnostics,
                "homography": homography.tolist(),
                "source_to_canonical": homography.tolist(),
                "corners": detection.corners.tolist(),
            },
        )

    angle, skew_diagnostics = estimate_skew_angle(image, config.page, config.skew)
    if angle is None and config.identity_fallback:
        return StageResult(
            image=image.copy(),
            status=StageStatus.FALLBACK,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[detection.reason, "skew_fallback_unavailable", "identity_fallback"],
            diagnostics={**detection.diagnostics, **skew_diagnostics, "identity_fallback": True,
                         "source_to_canonical": np.eye(3).tolist()},
        )
    if angle is None:
        return StageResult(
            image=None,
            status=StageStatus.FAILED,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[detection.reason, "skew_fallback_unavailable"],
            diagnostics={**detection.diagnostics, **skew_diagnostics},
        )

    source_to_canonical = deskew_transform(image.shape[:2], angle)
    output = deskew_image(image, angle, border_value=config.border_value)
    return StageResult(
        image=output,
        status=StageStatus.FALLBACK,
        method=StageMethod.CLASSICAL,
        runtime_ms=(perf_counter() - started) * 1000.0,
        warnings=[detection.reason],
        diagnostics={
            **detection.diagnostics,
            **skew_diagnostics,
            "source_to_canonical": source_to_canonical.tolist(),
        },
    )



def _process_geometry_multiscale(image: np.ndarray, config: GeometryConfig) -> StageResult:
    """Scale-normalised geometry: output at ``working_long_edge``, detection at both scales.

    Order of attempts (the first that succeeds wins): page quadrilateral on the working-scale copy,
    page quadrilateral on the full-resolution image, Hough skew on the full-resolution image, Hough
    skew on the working-scale copy. The frozen detection parameters are unchanged.
    """

    started = perf_counter()
    validate_image_array(image)
    height, width = image.shape[:2]
    scale = config.working_long_edge / float(max(height, width))
    small_width = max(2, int(round(width * scale)))
    small_height = max(2, int(round(height * scale)))
    small = cv2.resize(image, (small_width, small_height), interpolation=cv2.INTER_AREA)
    sx, sy = small_width / width, small_height / height
    to_small = np.diag([sx, sy, 1.0])
    base = {"working_long_edge": config.working_long_edge, "working_scale": scale,
            "working_shape": [small_height, small_width]}

    corners = None
    reasons: list[str] = []
    diag: dict[str, Any] = {}
    for where, source in (("working", small), ("native", image)):
        detection = detect_page_quadrilateral(source, config.page)
        reasons.append(f"{where}:{detection.reason}")
        if detection.succeeded:
            assert detection.corners is not None
            corners = detection.corners * (np.array([1.0, 1.0]) if where == "working" else np.array([sx, sy]))
            diag = {**detection.diagnostics, "detected_at": where}
            break

    if corners is not None:
        output, homography = rectify_page(small, corners, border_value=config.border_value)
        source_to_canonical = homography @ to_small
        return StageResult(
            image=output,
            status=StageStatus.SUCCESS,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            diagnostics={**diag, **base, "homography": homography.tolist(),
                         "source_to_canonical": source_to_canonical.tolist(),
                         "corners": corners.tolist()},
        )

    skew_diag: dict[str, Any] = {}
    angle = None
    for where, source in (("native", image), ("working", small)):
        angle, skew_diag = estimate_skew_angle(source, config.page, config.skew)
        if angle is not None:
            skew_diag = {**skew_diag, "skew_estimated_at": where}
            break
    if angle is None and config.identity_fallback:
        return StageResult(
            image=small.copy(),
            status=StageStatus.FALLBACK,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[*reasons, "skew_fallback_unavailable", "identity_fallback"],
            diagnostics={**base, **skew_diag, "identity_fallback": True,
                         "source_to_canonical": to_small.tolist()},
        )
    if angle is None:
        return StageResult(
            image=None,
            status=StageStatus.FAILED,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[*reasons, "skew_fallback_unavailable"],
            diagnostics={**base, **skew_diag},
        )
    source_to_canonical = deskew_transform(small.shape[:2], angle) @ to_small
    return StageResult(
        image=deskew_image(small, angle, border_value=config.border_value),
        status=StageStatus.FALLBACK,
        method=StageMethod.CLASSICAL,
        runtime_ms=(perf_counter() - started) * 1000.0,
        warnings=reasons,
        diagnostics={**skew_diag, **base, "source_to_canonical": source_to_canonical.tolist()},
    )
