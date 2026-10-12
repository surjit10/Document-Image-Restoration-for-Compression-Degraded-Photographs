"""Feature-verified registration of a transmitted image onto its original.

Every threshold is supplied explicitly. A scale-only model derived from the
image dimensions is preferred for a simple resized copy; features then verify
it rather than replace it. More flexible models must be selected explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.config import ConfigError, load_yaml_config, require_config_value
from src.core.validation import validate_image_array


class RegistrationError(ValueError):
    """Raised for invalid registration configuration or inputs."""


class FeatureDetector(StrEnum):
    ORB = "orb"
    SIFT = "sift"


class RegistrationModel(StrEnum):
    SCALE_ONLY = "scale_only"
    SIMILARITY = "similarity"
    HOMOGRAPHY = "homography"


class RegistrationStatus(StrEnum):
    ACCEPTED = "accepted"
    FLAGGED_FOR_INSPECTION = "flagged_for_inspection"
    FAILED = "failed"


MINIMUM_POINTS = {
    RegistrationModel.SCALE_ONLY: 1,
    RegistrationModel.SIMILARITY: 2,
    RegistrationModel.HOMOGRAPHY: 4,
}


@dataclass(frozen=True, slots=True)
class RegistrationConfig:
    detector: FeatureDetector
    max_features: int
    ratio_test: float
    model: RegistrationModel
    ransac_reprojection_threshold: float
    minimum_inliers: int
    minimum_inlier_ratio: float

    def __post_init__(self) -> None:
        if self.max_features <= 0:
            raise RegistrationError("max_features must be positive")
        if not 0 < self.ratio_test < 1:
            raise RegistrationError("ratio_test must be between 0 and 1")
        if (
            not np.isfinite(self.ransac_reprojection_threshold)
            or self.ransac_reprojection_threshold <= 0
        ):
            raise RegistrationError("ransac_reprojection_threshold must be positive")
        if self.minimum_inliers < MINIMUM_POINTS[self.model]:
            raise RegistrationError(
                f"minimum_inliers must be at least {MINIMUM_POINTS[self.model]} "
                f"for the {self.model.value} model"
            )
        if not 0 < self.minimum_inlier_ratio <= 1:
            raise RegistrationError("minimum_inlier_ratio must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class RegistrationResult:
    status: RegistrationStatus
    model: RegistrationModel
    transmitted_to_original: np.ndarray | None
    overlap_mask: np.ndarray | None
    match_count: int
    inlier_count: int
    inlier_ratio: float | None
    inlier_rmse: float | None
    warnings: tuple[str, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible record without the overlap-mask pixels."""

        return {
            "status": self.status.value,
            "model": self.model.value,
            "transmitted_to_original": (
                self.transmitted_to_original.tolist()
                if self.transmitted_to_original is not None
                else None
            ),
            "match_count": self.match_count,
            "inlier_count": self.inlier_count,
            "inlier_ratio": self.inlier_ratio,
            "inlier_rmse": self.inlier_rmse,
            "warnings": list(self.warnings),
            "diagnostics": self.diagnostics,
        }


def _grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image


def dimension_scale_transform(
    transmitted_shape: tuple[int, int], original_shape: tuple[int, int]
) -> np.ndarray:
    """Map transmitted pixel centers to original pixel centers by size alone."""

    transmitted_height, transmitted_width = transmitted_shape
    original_height, original_width = original_shape
    if min(transmitted_height, transmitted_width, original_height, original_width) <= 0:
        raise RegistrationError("image dimensions must be positive")
    scale_x = original_width / transmitted_width
    scale_y = original_height / transmitted_height
    return np.array(
        [
            [scale_x, 0.0, 0.5 * scale_x - 0.5],
            [0.0, scale_y, 0.5 * scale_y - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _project(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    projected = (transform @ homogeneous.T).T
    return projected[:, :2] / projected[:, 2:3]


def _create_detector(config: RegistrationConfig) -> tuple[Any, int]:
    if config.detector == FeatureDetector.ORB:
        return cv2.ORB_create(nfeatures=config.max_features), cv2.NORM_HAMMING
    if config.detector == FeatureDetector.SIFT:
        return cv2.SIFT_create(nfeatures=config.max_features), cv2.NORM_L2
    raise RegistrationError(f"unsupported detector: {config.detector}")


def match_features(
    original_gray: np.ndarray,
    transmitted_gray: np.ndarray,
    config: RegistrationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ratio-test matches as (transmitted points, original points).

    The original is first resized to the transmitted dimensions so both feature
    sets share one scale; matched original points are mapped back afterwards.
    """

    transmitted_height, transmitted_width = transmitted_gray.shape
    resized_original = cv2.resize(
        original_gray, (transmitted_width, transmitted_height), interpolation=cv2.INTER_AREA
    )
    detector, norm = _create_detector(config)
    transmitted_keypoints, transmitted_descriptors = detector.detectAndCompute(
        transmitted_gray, None
    )
    original_keypoints, original_descriptors = detector.detectAndCompute(
        resized_original, None
    )
    empty = np.empty((0, 2), dtype=np.float64)
    if (
        transmitted_descriptors is None
        or original_descriptors is None
        or len(transmitted_keypoints) < 2
        or len(original_keypoints) < 2
    ):
        return empty, empty

    matcher = cv2.BFMatcher(norm)
    candidates = matcher.knnMatch(transmitted_descriptors, original_descriptors, k=2)
    transmitted_points: list[tuple[float, float]] = []
    resized_points: list[tuple[float, float]] = []
    for pair in candidates:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance < config.ratio_test * second.distance:
            transmitted_points.append(transmitted_keypoints[best.queryIdx].pt)
            resized_points.append(original_keypoints[best.trainIdx].pt)
    if not transmitted_points:
        return empty, empty

    resized_to_original = dimension_scale_transform(
        (transmitted_height, transmitted_width), original_gray.shape
    )
    return (
        np.asarray(transmitted_points, dtype=np.float64),
        _project(np.asarray(resized_points, dtype=np.float64), resized_to_original),
    )


def _estimate_transform(
    transmitted_points: np.ndarray,
    original_points: np.ndarray,
    initial: np.ndarray,
    config: RegistrationConfig,
) -> np.ndarray | None:
    if config.model == RegistrationModel.SCALE_ONLY:
        return initial
    if config.model == RegistrationModel.SIMILARITY:
        affine, _ = cv2.estimateAffinePartial2D(
            transmitted_points,
            original_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=config.ransac_reprojection_threshold,
        )
        if affine is None:
            return None
        return np.vstack((affine, np.array([0.0, 0.0, 1.0])))
    homography, _ = cv2.findHomography(
        transmitted_points,
        original_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=config.ransac_reprojection_threshold,
    )
    return homography


def overlap_mask(
    transmitted_shape: tuple[int, int],
    original_shape: tuple[int, int],
    transmitted_to_original: np.ndarray,
) -> np.ndarray:
    """Mark original-coordinate pixels covered by the transmitted image."""

    transmitted_height, transmitted_width = transmitted_shape
    original_height, original_width = original_shape
    coverage = np.full((transmitted_height, transmitted_width), 255, dtype=np.uint8)
    return cv2.warpPerspective(
        coverage,
        transmitted_to_original,
        (original_width, original_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def align_transmitted(
    transmitted: np.ndarray,
    transmitted_to_original: np.ndarray,
    original_shape: tuple[int, int],
    *,
    border_value: int,
) -> np.ndarray:
    """Resample the transmitted image into the original coordinate system."""

    validate_image_array(transmitted)
    if not 0 <= border_value <= 255:
        raise RegistrationError("border_value must be between 0 and 255")
    original_height, original_width = original_shape
    border = (border_value,) * 3 if transmitted.ndim == 3 else border_value
    return cv2.warpPerspective(
        transmitted,
        np.asarray(transmitted_to_original, dtype=np.float64),
        (original_width, original_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def register_pair(
    original: np.ndarray, transmitted: np.ndarray, config: RegistrationConfig
) -> RegistrationResult:
    """Estimate and score the transmitted-to-original transform."""

    validate_image_array(original)
    validate_image_array(transmitted)
    original_gray = _grayscale(original)
    transmitted_gray = _grayscale(transmitted)
    initial = dimension_scale_transform(transmitted_gray.shape, original_gray.shape)
    diagnostics: dict[str, Any] = {
        "detector": config.detector.value,
        "initial_scale_x": float(initial[0, 0]),
        "initial_scale_y": float(initial[1, 1]),
        "ransac_reprojection_threshold": config.ransac_reprojection_threshold,
        "minimum_inliers": config.minimum_inliers,
        "minimum_inlier_ratio": config.minimum_inlier_ratio,
    }

    transmitted_points, original_points = match_features(
        original_gray, transmitted_gray, config
    )
    match_count = len(transmitted_points)
    warnings: list[str] = []

    transform: np.ndarray | None
    if match_count < MINIMUM_POINTS[config.model]:
        transform = initial if config.model == RegistrationModel.SCALE_ONLY else None
        warnings.append(f"only {match_count} feature matches survived the ratio test")
    else:
        transform = _estimate_transform(
            transmitted_points, original_points, initial, config
        )
        if transform is None:
            warnings.append("robust transform estimation failed")

    if transform is None or not np.isfinite(transform).all() or abs(
        float(np.linalg.det(transform))
    ) <= 1e-12:
        if transform is not None:
            warnings.append("estimated transform is singular or non-finite")
        return RegistrationResult(
            status=RegistrationStatus.FAILED,
            model=config.model,
            transmitted_to_original=None,
            overlap_mask=None,
            match_count=match_count,
            inlier_count=0,
            inlier_ratio=None,
            inlier_rmse=None,
            warnings=tuple(warnings),
            diagnostics=diagnostics,
        )

    transform = transform / transform[2, 2]
    inlier_count = 0
    inlier_ratio: float | None = None
    inlier_rmse: float | None = None
    if match_count:
        residuals = np.linalg.norm(
            _project(transmitted_points, transform) - original_points, axis=1
        )
        inliers = residuals <= config.ransac_reprojection_threshold
        inlier_count = int(np.count_nonzero(inliers))
        inlier_ratio = inlier_count / match_count
        if inlier_count:
            inlier_rmse = float(np.sqrt(np.mean(residuals[inliers] ** 2)))

    accepted = (
        inlier_count >= config.minimum_inliers
        and inlier_ratio is not None
        and inlier_ratio >= config.minimum_inlier_ratio
    )
    if not accepted:
        warnings.append(
            f"registration quality below configured minimum: {inlier_count} inliers, "
            f"ratio {inlier_ratio if inlier_ratio is not None else 'undefined'}"
        )

    mask = overlap_mask(transmitted_gray.shape, original_gray.shape, transform)
    diagnostics["overlap_fraction"] = float(np.count_nonzero(mask) / mask.size)
    return RegistrationResult(
        status=(
            RegistrationStatus.ACCEPTED
            if accepted
            else RegistrationStatus.FLAGGED_FOR_INSPECTION
        ),
        model=config.model,
        transmitted_to_original=transform,
        overlap_mask=mask,
        match_count=match_count,
        inlier_count=inlier_count,
        inlier_ratio=inlier_ratio,
        inlier_rmse=inlier_rmse,
        warnings=tuple(warnings),
        diagnostics=diagnostics,
    )


def load_registration_config(path: str | Path) -> tuple[RegistrationConfig, int]:
    """Load registration thresholds and the aligned-image border value strictly."""

    config = load_yaml_config(path)
    try:
        registration = RegistrationConfig(
            detector=FeatureDetector(require_config_value(config, "detector")),
            max_features=int(require_config_value(config, "max_features")),
            ratio_test=float(require_config_value(config, "ratio_test")),
            model=RegistrationModel(require_config_value(config, "model")),
            ransac_reprojection_threshold=float(
                require_config_value(config, "ransac_reprojection_threshold")
            ),
            minimum_inliers=int(require_config_value(config, "minimum_inliers")),
            minimum_inlier_ratio=float(
                require_config_value(config, "minimum_inlier_ratio")
            ),
        )
        border_value = int(require_config_value(config, "aligned_border_value"))
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid registration configuration: {exc}") from exc
    if not 0 <= border_value <= 255:
        raise ConfigError("aligned_border_value must be between 0 and 255")
    return registration, border_value
