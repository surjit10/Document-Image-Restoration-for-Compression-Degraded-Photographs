import numpy as np
import pytest

from src.core.contracts import StageStatus
from src.stages.illumination import (
    BackgroundMethod,
    IlluminationConfig,
    IlluminationError,
    KernelSelectionMode,
    PolarityMode,
    TargetMode,
    correct_illumination,
    detect_polarity,
    process_illumination,
    select_background_kernel_size,
)


def _config(
    *,
    polarity: PolarityMode = PolarityMode.AUTO,
    clahe: bool = False,
    maximum_clipping_fraction: float = 0.10,
) -> IlluminationConfig:
    return IlluminationConfig(
        polarity_mode=polarity,
        background_method=BackgroundMethod.MORPHOLOGICAL_CLOSING,
        kernel_selection_mode=KernelSelectionMode.FIXED,
        fixed_background_kernel_size=21,
        text_scale_multiplier=None,
        minimum_background_kernel_size=None,
        maximum_background_kernel_size=None,
        smoothing_kernel_size=9,
        minimum_background_value=1.0,
        target_mode=TargetMode.FIELD_MEDIAN,
        fixed_target_background=None,
        maximum_clipping_fraction=maximum_clipping_fraction,
        clahe_enabled=clahe,
        clahe_clip_limit=2.0 if clahe else None,
        clahe_tile_grid_size=(4, 4) if clahe else None,
    )


def test_configuration_rejects_implicit_or_invalid_parameters() -> None:
    with pytest.raises(IlluminationError, match="odd integer"):
        IlluminationConfig(
            polarity_mode=PolarityMode.AUTO,
            background_method=BackgroundMethod.MEDIAN,
            kernel_selection_mode=KernelSelectionMode.FIXED,
            fixed_background_kernel_size=10,
            text_scale_multiplier=None,
            minimum_background_kernel_size=None,
            maximum_background_kernel_size=None,
            smoothing_kernel_size=9,
            minimum_background_value=1,
            target_mode=TargetMode.FIELD_MEDIAN,
            fixed_target_background=None,
            maximum_clipping_fraction=0.1,
            clahe_enabled=False,
            clahe_clip_limit=None,
            clahe_tile_grid_size=None,
        )
    with pytest.raises(IlluminationError, match="required when CLAHE"):
        IlluminationConfig(
            polarity_mode=PolarityMode.AUTO,
            background_method=BackgroundMethod.MEDIAN,
            kernel_selection_mode=KernelSelectionMode.FIXED,
            fixed_background_kernel_size=11,
            text_scale_multiplier=None,
            minimum_background_kernel_size=None,
            maximum_background_kernel_size=None,
            smoothing_kernel_size=9,
            minimum_background_value=1,
            target_mode=TargetMode.FIELD_MEDIAN,
            fixed_target_background=None,
            maximum_clipping_fraction=0.1,
            clahe_enabled=True,
            clahe_clip_limit=None,
            clahe_tile_grid_size=None,
        )


def test_auto_polarity_detects_both_dominant_backgrounds() -> None:
    bright = np.full((40, 60), 230, dtype=np.uint8)
    bright[15:20, 10:50] = 20
    dark = 255 - bright
    assert detect_polarity(bright).polarity == PolarityMode.DARK_ON_LIGHT
    assert detect_polarity(dark).polarity == PolarityMode.LIGHT_ON_DARK


def test_text_scale_kernel_selection_is_bounded_and_odd() -> None:
    image = np.full((80, 140), 230, dtype=np.uint8)
    image[20:23, 15:125] = 20
    image[45:49, 25:115] = 20
    config = IlluminationConfig(
        polarity_mode=PolarityMode.DARK_ON_LIGHT,
        background_method=BackgroundMethod.MORPHOLOGICAL_CLOSING,
        kernel_selection_mode=KernelSelectionMode.TEXT_SCALE,
        fixed_background_kernel_size=None,
        text_scale_multiplier=7.0,
        minimum_background_kernel_size=11,
        maximum_background_kernel_size=41,
        smoothing_kernel_size=9,
        minimum_background_value=1.0,
        target_mode=TargetMode.FIELD_MEDIAN,
        fixed_target_background=None,
        maximum_clipping_fraction=0.1,
        clahe_enabled=False,
        clahe_clip_limit=None,
        clahe_tile_grid_size=None,
    )
    kernel_size, stroke_width = select_background_kernel_size(image, config)
    assert 11 <= kernel_size <= 41
    assert kernel_size % 2 == 1
    assert stroke_width is not None and stroke_width > 0


def test_synthetic_gradient_is_flattened_without_erasing_text() -> None:
    height, width = 100, 180
    gradient = np.tile(np.linspace(110, 230, width), (height, 1))
    image = gradient.astype(np.uint8)
    image[35:38, 20:160] = 15
    image[60:63, 35:145] = 20
    correction = correct_illumination(image, _config())

    background_mask = np.ones_like(image, dtype=bool)
    background_mask[30:70] = False
    before_std = float(np.std(image[background_mask]))
    after_std = float(np.std(correction.image[background_mask]))
    assert after_std < before_std * 0.35
    assert float(np.mean(correction.image[35:38, 20:160])) < 80
    assert correction.background_field.shape == image.shape
    assert correction.image.dtype == np.uint8


def test_rgb_correction_and_clahe_preserve_contract() -> None:
    gray = np.tile(np.linspace(130, 220, 96), (64, 1)).astype(np.uint8)
    rgb = np.stack((gray, np.clip(gray + 5, 0, 255), gray), axis=2)
    result = process_illumination(rgb, _config(clahe=True))
    assert result.status == StageStatus.SUCCESS
    assert result.image is not None
    assert result.image.shape == rgb.shape
    assert result.image.dtype == np.uint8
    assert result.diagnostic_images["illumination_field"].shape == gray.shape
    assert result.diagnostics["clahe_enabled"] is True


def test_uniform_image_stays_uniform() -> None:
    image = np.full((50, 70), 190, dtype=np.uint8)
    correction = correct_illumination(image, _config())
    np.testing.assert_array_equal(correction.image, image)


def test_safety_failure_returns_declared_unchanged_fallback() -> None:
    image = np.full((60, 90), 40, dtype=np.uint8)
    image[30, 45] = 255
    config = IlluminationConfig(
        polarity_mode=PolarityMode.DARK_ON_LIGHT,
        background_method=BackgroundMethod.MEDIAN,
        kernel_selection_mode=KernelSelectionMode.FIXED,
        fixed_background_kernel_size=21,
        text_scale_multiplier=None,
        minimum_background_kernel_size=None,
        maximum_background_kernel_size=None,
        smoothing_kernel_size=9,
        minimum_background_value=1.0,
        target_mode=TargetMode.FIXED,
        fixed_target_background=255.0,
        maximum_clipping_fraction=0.0,
        clahe_enabled=False,
        clahe_clip_limit=None,
        clahe_tile_grid_size=None,
    )
    result = process_illumination(image, config)
    assert result.status == StageStatus.FALLBACK
    np.testing.assert_array_equal(result.image, image)
    assert result.diagnostics["fallback"] == "unchanged_input"

