import cv2
import numpy as np
import pytest

from src.core.contracts import StageStatus
from src.stages.geometry import (
    GeometryConfig,
    GeometryError,
    PageDetectionConfig,
    SkewFallbackConfig,
    detect_page_quadrilateral,
    estimate_skew_angle,
    order_quadrilateral,
    process_geometry,
    rectify_page,
)


def _page_config() -> PageDetectionConfig:
    return PageDetectionConfig(
        blur_kernel_size=3,
        canny_low=40,
        canny_high=120,
        polygon_epsilon_ratio=0.02,
        min_page_area_ratio=0.20,
        max_page_area_ratio=0.95,
    )


def _skew_config() -> SkewFallbackConfig:
    return SkewFallbackConfig(
        hough_threshold=25,
        min_line_length_ratio=0.20,
        max_line_gap_ratio=0.03,
        max_abs_angle_degrees=15.0,
    )


def test_order_quadrilateral_is_stable_for_shuffled_points() -> None:
    shuffled = np.array([[90, 80], [10, 10], [15, 85], [95, 15]], dtype=np.float64)
    ordered = order_quadrilateral(shuffled)
    expected = np.array([[10, 10], [95, 15], [90, 80], [15, 85]], dtype=np.float64)
    np.testing.assert_array_equal(ordered, expected)


def test_invalid_detection_configuration_is_rejected() -> None:
    with pytest.raises(GeometryError, match="positive odd"):
        PageDetectionConfig(2, 40, 120, 0.02, 0.2, 0.9)


def test_detects_and_rectifies_synthetic_page() -> None:
    image = np.full((220, 320, 3), 20, dtype=np.uint8)
    page = np.array([[45, 25], [285, 40], [270, 195], [30, 180]], dtype=np.int32)
    cv2.fillConvexPoly(image, page, (240, 240, 240))
    detection = detect_page_quadrilateral(image, _page_config())
    assert detection.succeeded
    assert detection.corners is not None
    assert detection.diagnostics["page_area_ratio"] > 0.20

    corrected, homography = rectify_page(image, detection.corners, border_value=255)
    assert corrected.dtype == np.uint8
    assert corrected.ndim == 3
    assert corrected.shape[0] > 140
    assert corrected.shape[1] > 220
    assert homography.shape == (3, 3)


def test_hough_fallback_estimates_synthetic_line_angle() -> None:
    image = np.full((180, 300), 255, dtype=np.uint8)
    expected_angle = 6.0
    slope = np.tan(np.radians(expected_angle))
    for base_y in (45, 80, 115):
        x1, x2 = 25, 275
        y1 = base_y
        y2 = int(round(base_y + slope * (x2 - x1)))
        cv2.line(image, (x1, y1), (x2, y2), 0, 2)
    angle, diagnostics = estimate_skew_angle(image, _page_config(), _skew_config())
    assert angle is not None
    assert angle == pytest.approx(expected_angle, abs=1.0)
    assert diagnostics["accepted_angle_count"] > 0


def test_geometry_stage_reports_fallback_and_failure_explicitly() -> None:
    config = GeometryConfig(page=_page_config(), skew=_skew_config(), border_value=255)
    lined = np.full((180, 300), 255, dtype=np.uint8)
    cv2.line(lined, (20, 60), (280, 80), 0, 2)
    fallback = process_geometry(lined, config)
    assert fallback.status == StageStatus.FALLBACK
    assert fallback.image is not None
    transform = np.asarray(fallback.diagnostics["source_to_canonical"])
    assert transform.shape == (3, 3)
    assert np.isfinite(transform).all()

    blank = np.full((180, 300), 255, dtype=np.uint8)
    failed = process_geometry(blank, config)
    assert failed.status == StageStatus.FAILED
    assert failed.image is None
    assert "skew_fallback_unavailable" in failed.warnings

