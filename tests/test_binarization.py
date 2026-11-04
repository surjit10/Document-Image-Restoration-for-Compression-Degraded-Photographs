import cv2
import numpy as np
import pytest
from skimage.filters import threshold_sauvola

from src.core.contracts import StageStatus
from src.stages.binarization import (
    BinarizationConfig,
    BinarizationError,
    BinarizationMethod,
    CleanupConfig,
    PaddingMode,
    SauvolaConfig,
    SmoothRenderingConfig,
    cleanup_binary,
    otsu_binarize,
    process_binarization,
    sauvola_binarize,
)


def _disabled_cleanup() -> CleanupConfig:
    return CleanupConfig(False, None, None, None, None, None)


def _cleanup() -> CleanupConfig:
    return CleanupConfig(
        enabled=True,
        maximum_noise_area=2,
        maximum_noise_width=2,
        maximum_noise_height=2,
        context_radius=4,
        minimum_context_area=8,
    )


def _sauvola() -> SauvolaConfig:
    return SauvolaConfig(
        window_size=15,
        k=0.2,
        dynamic_range=128.0,
        padding_mode=PaddingMode.REFLECT,
    )


def test_custom_otsu_matches_opencv_threshold_and_binary() -> None:
    rng = np.random.default_rng(4)
    dark = rng.normal(45, 8, size=(80, 60))
    light = rng.normal(205, 10, size=(80, 60))
    image = np.clip(np.hstack((dark, light)), 0, 255).astype(np.uint8)
    custom = otsu_binarize(image)
    reference_threshold, reference = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    assert custom.threshold == int(reference_threshold)
    np.testing.assert_array_equal(custom.binary, reference)


def test_otsu_uniform_and_tie_behavior_is_deterministic() -> None:
    dark = otsu_binarize(np.zeros((8, 9), dtype=np.uint8))
    white = otsu_binarize(np.full((8, 9), 255, dtype=np.uint8))
    assert dark.threshold == 0
    assert np.all(dark.binary == 0)
    assert white.threshold == 0
    assert np.all(white.binary == 255)

    tied = np.array([[0, 0, 100, 100, 200, 200]], dtype=np.uint8)
    first = otsu_binarize(tied)
    second = otsu_binarize(tied)
    assert first.threshold == second.threshold
    np.testing.assert_array_equal(first.binary, second.binary)


def test_otsu_rgb_contract_preserves_spatial_dimensions() -> None:
    gray = np.tile(np.arange(64, dtype=np.uint8), (40, 1))
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    result = otsu_binarize(rgb)
    assert result.binary.shape == gray.shape
    assert set(np.unique(result.binary)).issubset({0, 255})


def test_integral_sauvola_matches_scikit_image() -> None:
    height, width = 65, 91
    gradient = np.tile(np.linspace(80, 240, width), (height, 1))
    image = gradient.astype(np.uint8)
    image[15:18, 10:80] = 25
    image[35:38, 20:70] = 35
    config = _sauvola()
    custom = sauvola_binarize(image, config)
    reference_threshold = threshold_sauvola(
        image,
        window_size=config.window_size,
        k=config.k,
        r=config.dynamic_range,
    )
    np.testing.assert_allclose(custom.threshold_map, reference_threshold, atol=1e-10)
    reference_binary = np.where(image > reference_threshold, 255, 0).astype(np.uint8)
    np.testing.assert_array_equal(custom.binary, reference_binary)


def test_sauvola_handles_uniform_dark_and_white_images() -> None:
    dark = sauvola_binarize(np.zeros((21, 23), dtype=np.uint8), _sauvola())
    white = sauvola_binarize(
        np.full((21, 23), 255, dtype=np.uint8), _sauvola()
    )
    assert np.all(dark.binary == 0)
    assert np.all(white.binary == 255)
    assert dark.binary.shape == (21, 23)
    assert white.binary.shape == (21, 23)


def test_cleanup_removes_isolated_noise_but_preserves_nearby_punctuation() -> None:
    binary = np.full((35, 55), 255, dtype=np.uint8)
    binary[12:22, 12:17] = 0
    binary[9, 14] = 0
    binary[30, 50] = 0
    binary[26:28, 5:45] = 0

    result = cleanup_binary(binary, _cleanup())
    assert result.binary[9, 14] == 0
    assert result.binary[30, 50] == 255
    assert np.all(result.binary[26:28, 5:45] == 0)
    assert result.removed_component_count == 1
    assert result.removed_pixel_count == 1
    assert result.preserved_small_component_count == 1


def test_disabled_cleanup_is_an_exact_no_op() -> None:
    binary = np.full((10, 12), 255, dtype=np.uint8)
    binary[2, 3] = 0
    result = cleanup_binary(binary, _disabled_cleanup())
    np.testing.assert_array_equal(result.binary, binary)
    assert result.removed_component_count == 0


def test_process_sauvola_returns_binary_stage_contract_and_diagnostics() -> None:
    gray = np.tile(np.linspace(100, 240, 80), (50, 1)).astype(np.uint8)
    gray[20:23, 10:70] = 15
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    config = BinarizationConfig(
        method=BinarizationMethod.SAUVOLA,
        sauvola=_sauvola(),
        cleanup=_disabled_cleanup(),
    )
    result = process_binarization(rgb, config)
    assert result.status == StageStatus.SUCCESS
    assert result.image is not None
    assert result.image.shape == gray.shape
    assert set(np.unique(result.image)).issubset({0, 255})
    assert result.diagnostics["method"] == "sauvola"
    assert "binarization_threshold_map" in result.diagnostic_images


def test_configuration_and_cleanup_reject_invalid_implicit_values() -> None:
    with pytest.raises(BinarizationError, match="odd integer"):
        SauvolaConfig(10, 0.2, 128.0, PaddingMode.REFLECT)
    with pytest.raises(BinarizationError, match="required"):
        BinarizationConfig(
            BinarizationMethod.SAUVOLA, None, _disabled_cleanup()
        )
    with pytest.raises(BinarizationError, match="must be null"):
        CleanupConfig(False, 2, 2, 2, 4, 8)
    invalid_binary = np.full((8, 8), 127, dtype=np.uint8)
    with pytest.raises(BinarizationError, match="only 0 and 255"):
        cleanup_binary(invalid_binary, _cleanup())


def _text_like_image() -> np.ndarray:
    gray = np.tile(np.linspace(110, 235, 120), (60, 1)).astype(np.uint8)
    gray[20:24, 10:110] = 20
    gray[30:50, 40:44] = 25
    return np.repeat(gray[:, :, None], 3, axis=2)


def test_smooth_rendering_is_extra_output_and_leaves_binary_unchanged() -> None:
    rgb = _text_like_image()
    plain = BinarizationConfig(BinarizationMethod.SAUVOLA, _sauvola(), _disabled_cleanup())
    smooth = BinarizationConfig(
        BinarizationMethod.SAUVOLA,
        _sauvola(),
        _disabled_cleanup(),
        SmoothRenderingConfig(True, 2, 6.0, 25.0),
    )
    plain_result = process_binarization(rgb, plain)
    smooth_result = process_binarization(rgb, smooth)
    assert "smooth_rendering" not in plain_result.diagnostic_images
    assert np.array_equal(plain_result.image, smooth_result.image)
    rendering = smooth_result.diagnostic_images["smooth_rendering"]
    assert rendering.dtype == np.uint8
    assert rendering.shape == (rgb.shape[0] * 2, rgb.shape[1] * 2)
    # Dark text stays black, background stays white, and edges get grey levels.
    assert rendering[44, 100] == 0
    assert rendering[10, 200] == 255
    assert np.any((rendering > 0) & (rendering < 255))
    assert smooth_result.diagnostics["smooth_rendering_enabled"] is True


def test_smooth_rendering_configuration_is_validated() -> None:
    with pytest.raises(BinarizationError, match="required"):
        SmoothRenderingConfig(True, None, 6.0, 25.0)
    with pytest.raises(BinarizationError, match="must be null"):
        SmoothRenderingConfig(False, 2, None, None)
    with pytest.raises(BinarizationError, match="true or false"):
        SmoothRenderingConfig(None, None, None, None)  # type: ignore[arg-type]
    with pytest.raises(BinarizationError, match="between 1 and 4"):
        SmoothRenderingConfig(True, 8, 6.0, 25.0)
    with pytest.raises(BinarizationError, match="requires the Sauvola"):
        BinarizationConfig(
            BinarizationMethod.OTSU,
            None,
            _disabled_cleanup(),
            SmoothRenderingConfig(True, 2, 6.0, 25.0),
        )
