from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.config import ConfigError
from src.core.image_io import load_rgb_image
from src.dataset.pair_registration import (
    FeatureDetector,
    RegistrationConfig,
    RegistrationError,
    RegistrationModel,
    RegistrationStatus,
    align_transmitted,
    dimension_scale_transform,
    load_registration_config,
    register_pair,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT_ROOT / "data" / "fixtures" / "sample_01"


def _config(model: RegistrationModel, detector: FeatureDetector = FeatureDetector.ORB):
    return RegistrationConfig(
        detector=detector,
        max_features=2000,
        ratio_test=0.75,
        model=model,
        ransac_reprojection_threshold=3.0,
        minimum_inliers=20,
        minimum_inlier_ratio=0.5,
    )


@pytest.fixture(scope="module")
def pair() -> tuple[np.ndarray, np.ndarray]:
    return load_rgb_image(FIXTURE / "original.jpg"), load_rgb_image(FIXTURE / "transmitted.jpg")


def test_dimension_scale_maps_pixel_centers() -> None:
    transform = dimension_scale_transform((540, 720), (900, 1200))
    corners = np.array([[-0.5, -0.5, 1.0], [719.5, 539.5, 1.0]]).T
    mapped = (transform @ corners).T[:, :2]
    np.testing.assert_allclose(mapped, [[-0.5, -0.5], [1199.5, 899.5]])


@pytest.mark.parametrize("model", list(RegistrationModel))
@pytest.mark.parametrize("detector", list(FeatureDetector))
def test_resized_fixture_registers_to_scale(pair, model, detector) -> None:
    original, transmitted = pair
    result = register_pair(original, transmitted, _config(model, detector))
    assert result.status == RegistrationStatus.ACCEPTED
    assert result.inlier_rmse is not None and result.inlier_rmse < 1.5
    expected = dimension_scale_transform(transmitted.shape[:2], original.shape[:2])
    probe = np.array([[100.0, 80.0, 1.0], [600.0, 450.0, 1.0]]).T
    estimated = result.transmitted_to_original @ probe
    np.testing.assert_allclose(
        (estimated[:2] / estimated[2]).T, (expected @ probe)[:2].T, atol=1.5
    )
    assert result.overlap_mask is not None
    assert result.overlap_mask.shape == original.shape[:2]
    assert result.diagnostics["overlap_fraction"] > 0.99


def test_shifted_crop_is_flagged_by_scale_only_but_found_by_similarity(pair) -> None:
    original, _ = pair
    shifted = original[60:, 80:]
    transmitted = cv2.resize(shifted, (shifted.shape[1] * 3 // 5, shifted.shape[0] * 3 // 5))

    scale_only = register_pair(original, transmitted, _config(RegistrationModel.SCALE_ONLY))
    assert scale_only.status == RegistrationStatus.FLAGGED_FOR_INSPECTION

    similarity = register_pair(original, transmitted, _config(RegistrationModel.SIMILARITY))
    assert similarity.status == RegistrationStatus.ACCEPTED
    origin = similarity.transmitted_to_original @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(origin[:2] / origin[2], [80.0, 60.0], atol=2.0)
    assert similarity.diagnostics["overlap_fraction"] < 0.9


def test_featureless_pair_fails_or_is_flagged() -> None:
    blank_original = np.full((300, 400, 3), 230, dtype=np.uint8)
    blank_transmitted = np.full((150, 200, 3), 230, dtype=np.uint8)
    homography = register_pair(
        blank_original, blank_transmitted, _config(RegistrationModel.HOMOGRAPHY)
    )
    assert homography.status == RegistrationStatus.FAILED
    assert homography.transmitted_to_original is None
    scale_only = register_pair(
        blank_original, blank_transmitted, _config(RegistrationModel.SCALE_ONLY)
    )
    assert scale_only.status == RegistrationStatus.FLAGGED_FOR_INSPECTION


def test_alignment_produces_original_shape(pair) -> None:
    original, transmitted = pair
    transform = dimension_scale_transform(transmitted.shape[:2], original.shape[:2])
    aligned = align_transmitted(transmitted, transform, original.shape[:2], border_value=255)
    assert aligned.shape == original.shape
    difference = np.abs(aligned.astype(np.int16) - original.astype(np.int16))
    assert float(difference.mean()) < 10.0


def test_configuration_is_validated() -> None:
    with pytest.raises(RegistrationError, match="minimum_inliers"):
        RegistrationConfig(FeatureDetector.ORB, 100, 0.75, RegistrationModel.HOMOGRAPHY, 3.0, 3, 0.5)
    with pytest.raises(RegistrationError, match="ratio_test"):
        RegistrationConfig(FeatureDetector.ORB, 100, 1.0, RegistrationModel.SCALE_ONLY, 3.0, 3, 0.5)


def test_unresolved_configuration_fails_clearly(tmp_path: Path) -> None:
    unresolved = tmp_path / "registration.yaml"
    unresolved.write_text(
        (PROJECT_ROOT / "configs" / "registration.yaml").read_text().replace("max_features: 2000", "max_features: null")
    )
    with pytest.raises(ConfigError, match="unresolved"):
        load_registration_config(unresolved)
    decided, _ = load_registration_config(PROJECT_ROOT / "configs" / "registration.yaml")
    assert decided.model == RegistrationModel.SCALE_ONLY
    config, border = load_registration_config(
        PROJECT_ROOT / "configs" / "smoke_test_registration.yaml"
    )
    assert config.model == RegistrationModel.SCALE_ONLY
    assert border == 255
