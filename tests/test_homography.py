import numpy as np
import pytest
import cv2

from src.stages.homography import (
    HomographyError,
    estimate_homography,
    inverse_warp_bilinear,
    project_points,
)


def test_identity_homography_and_warp() -> None:
    corners = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], dtype=np.float64)
    homography = estimate_homography(corners, corners)
    np.testing.assert_allclose(homography, np.eye(3), atol=1e-12)

    image = np.arange(20, dtype=np.uint8).reshape(4, 5)
    warped = inverse_warp_bilinear(image, homography, (4, 5), border_value=255)
    np.testing.assert_array_equal(warped, image)


def test_projective_mapping_recovers_known_correspondences() -> None:
    source = np.array([[0, 0], [10, 0], [10, 8], [0, 8], [4, 3]], dtype=np.float64)
    expected = np.array(
        [[2, 1], [13, 2], [11, 11], [1, 9], [6.1, 4.8]], dtype=np.float64
    )
    homography = estimate_homography(source[:4], expected[:4])
    projected = project_points(source[:4], homography)
    np.testing.assert_allclose(projected, expected[:4], atol=1e-10)


def test_translation_uses_explicit_border_value_for_rgb() -> None:
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    image[:, 0] = [10, 20, 30]
    translation = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    warped = inverse_warp_bilinear(image, translation, (2, 3), border_value=255)
    np.testing.assert_array_equal(warped[:, 0], np.full((2, 3), 255, dtype=np.uint8))
    np.testing.assert_array_equal(warped[:, 1], image[:, 0])


def test_half_pixel_translation_uses_bilinear_interpolation() -> None:
    image = np.array([[0, 100], [100, 200]], dtype=np.uint8)
    translation = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]], dtype=np.float64)
    warped = inverse_warp_bilinear(image, translation, (1, 1), border_value=255)
    assert warped[0, 0] == 100


def test_degenerate_points_are_rejected() -> None:
    collinear = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float64)
    with pytest.raises(HomographyError, match="degenerate"):
        estimate_homography(collinear, collinear)


def test_invalid_output_shape_and_singular_matrix_are_rejected() -> None:
    image = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(HomographyError, match="positive"):
        inverse_warp_bilinear(image, np.eye(3), (0, 2), border_value=0)
    with pytest.raises(HomographyError, match="invertible"):
        inverse_warp_bilinear(image, np.zeros((3, 3)), (2, 2), border_value=0)


def test_custom_homography_matches_opencv() -> None:
    source = np.array([[3, 2], [50, 4], [47, 40], [1, 38]], dtype=np.float64)
    destination = np.array([[0, 0], [60, 0], [60, 45], [0, 45]], dtype=np.float64)
    custom = estimate_homography(source, destination)
    reference = cv2.getPerspectiveTransform(
        source.astype(np.float32), destination.astype(np.float32)
    )
    custom /= custom[2, 2]
    reference /= reference[2, 2]
    np.testing.assert_allclose(custom, reference, atol=1e-5)


def test_custom_inverse_warp_matches_opencv_within_interpolation_tolerance() -> None:
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    homography = np.array(
        [[1.0, 0.02, 0.35], [-0.01, 1.0, 0.40], [0.0002, 0.0001, 1.0]],
        dtype=np.float64,
    )
    custom = inverse_warp_bilinear(image, homography, (8, 8), border_value=255)
    reference = cv2.warpPerspective(
        image,
        homography,
        (8, 8),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    difference = np.abs(custom.astype(np.int16) - reference.astype(np.int16))
    assert np.mean(difference) < 1.0
    assert np.max(difference) <= 4


