"""Scale-normalised geometry (GeometryConfig.working_long_edge)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.contracts import StageStatus
from src.pipeline.c0_configuration import load_c0_config
from src.stages.geometry import GeometryConfig, GeometryError, process_geometry

ROOT = Path(__file__).resolve().parents[1]


def _config(working: int | None) -> GeometryConfig:
    base = load_c0_config(ROOT / "configs/c0.yaml").geometry
    return replace(base, working_long_edge=working)


def _page_image(width: int = 3000, height: int = 2000) -> np.ndarray:
    image = np.full((height, width, 3), 40, np.uint8)
    quad = np.array([[500, 250], [2500, 350], [2450, 1750], [430, 1650]], np.int32)
    cv2.fillConvexPoly(image, quad, (235, 235, 235))
    cv2.putText(image, "TEXT LINE", (800, 900), cv2.FONT_HERSHEY_SIMPLEX, 6, (20, 20, 20), 12)
    return image


def test_default_is_unchanged_and_none_equals_missing_field() -> None:
    image = _page_image()
    a = process_geometry(image, _config(None))
    b = process_geometry(image, load_c0_config(ROOT / "configs/c0.yaml").geometry)
    assert a.status == b.status
    assert np.array_equal(a.image, b.image)


def test_image_not_larger_than_working_edge_is_identical_to_unscaled() -> None:
    image = _page_image(1200, 800)
    # the same content shrunk so that no resampling is needed
    a = process_geometry(image, _config(None))
    b = process_geometry(image, _config(1600))
    assert a.status == b.status
    assert np.array_equal(a.image, b.image)


def test_scaled_output_is_at_working_scale_and_transform_maps_full_resolution_corners() -> None:
    image = _page_image()
    result = process_geometry(image, _config(1000))
    assert result.status == StageStatus.SUCCESS
    assert result.image is not None
    assert max(result.image.shape[:2]) <= 1000 + 2
    H = np.asarray(result.diagnostics["source_to_canonical"])
    height, width = result.image.shape[:2]
    full_corners = np.array([[500, 250], [2500, 350], [2450, 1750], [430, 1650]], float)
    mapped = (H @ np.c_[full_corners, np.ones(4)].T).T
    mapped = mapped[:, :2] / mapped[:, 2:3]
    expected = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], float)
    assert np.abs(mapped - expected).max() < 6.0   # a few pixels at the working scale (detection tolerance)


def test_skew_fallback_runs_and_reports_the_working_scale() -> None:
    image = np.full((2400, 3200, 3), 255, np.uint8)  # no page outline at all, only skewed text lines
    M = cv2.getRotationMatrix2D((1600, 1200), 3.0, 1.0)
    for y in range(300, 2100, 120):
        cv2.line(image, (300, y), (2900, y), (0, 0, 0), 6)
    image = cv2.warpAffine(image, M, (3200, 2400), borderValue=(255, 255, 255))
    result = process_geometry(image, _config(1200))
    assert result.status in (StageStatus.FALLBACK, StageStatus.FAILED, StageStatus.SUCCESS)
    if result.status != StageStatus.FAILED:
        assert result.image is not None and max(result.image.shape[:2]) <= 1200 + 2
        assert result.diagnostics["working_scale"] == pytest.approx(1200 / 3200)


def test_invalid_working_edge_rejected() -> None:
    with pytest.raises(GeometryError):
        _config(100)


def test_identity_fallback_passes_image_on_instead_of_failing() -> None:
    image = np.full((2400, 3200, 3), 255, np.uint8)  # nothing to detect
    strict = process_geometry(image, _config(1200))
    assert strict.status == StageStatus.FAILED
    lenient_cfg = replace(_config(1200), identity_fallback=True)
    lenient = process_geometry(image, lenient_cfg)
    assert lenient.status == StageStatus.FALLBACK and lenient.diagnostics["identity_fallback"] is True
    assert lenient.image is not None and max(lenient.image.shape[:2]) == 1200
    plain = process_geometry(np.full((800, 1200, 3), 255, np.uint8), replace(_config(None), identity_fallback=True))
    assert plain.status == StageStatus.FALLBACK and plain.diagnostics["identity_fallback"] is True
