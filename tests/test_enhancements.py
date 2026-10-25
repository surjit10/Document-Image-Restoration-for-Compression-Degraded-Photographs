from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.image_io import load_rgb_image
from src.dataset.jpeg_parser import extract_image_metadata
from src.pipeline.c0_configuration import load_c0_config
from src.pipeline.classical import run_c0, run_report
from src.pipeline.runner import LearnedStages, STANDARD_VARIANTS, run_variants
from src.stages.enhanced import (
    PageMaskConfig,
    QualityGateConfig,
    apply_quality_gate,
    detect_page_mask,
    process_text_enhancement,
    rotate_right_angle,
)
from src.stages.illumination import PolarityMode, detect_polarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
V1_CONFIG = PROJECT_ROOT / "configs" / "smoke_test_c0.yaml"
V2_CONFIG = PROJECT_ROOT / "configs" / "smoke_test_c0_v2.yaml"
V3_CONFIG = PROJECT_ROOT / "configs" / "smoke_test_c0_v3.yaml"
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "fixtures" / "sample_01" / "transmitted.jpg"


def page_mask_config() -> PageMaskConfig:
    return PageMaskConfig(
        enabled=True,
        blur_kernel_size=5,
        closing_kernel_ratio=0.03,
        opening_kernel_ratio=0.005,
        minimum_page_area_ratio=0.10,
        maximum_page_area_ratio=0.95,
        minimum_solidity=0.60,
        minimum_brightness_delta=5.0,
        use_min_area_rectangle_fallback=True,
    )


def test_right_angle_rotation_records_exact_coordinate_transform() -> None:
    image = np.arange(2 * 3, dtype=np.uint8).reshape(2, 3)
    rotated, transform = rotate_right_angle(image, 90)
    np.testing.assert_array_equal(rotated, np.rot90(image, k=-1))
    source = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(transform @ source, np.array([1.0, 0.0, 1.0]))


def test_bright_folded_page_mask_is_detected_without_touching_background() -> None:
    image = np.full((260, 360, 3), 65, dtype=np.uint8)
    polygon = np.array([[70, 25], [290, 40], [315, 225], [45, 235]], dtype=np.int32)
    cv2.fillConvexPoly(image, polygon, (225, 225, 225))
    for y in range(70, 190, 18):
        cv2.line(image, (90, y), (275, y + 5), (25, 25, 25), 2)
    detection = detect_page_mask(image, page_mask_config())
    assert detection.mask is not None
    assert detection.corners is not None
    assert detection.diagnostics["page_area_ratio"] > 0.3
    assert detection.mask[120, 180] == 255
    assert detection.mask[5, 5] == 0


def test_masked_polarity_ignores_a_dominant_dark_surround() -> None:
    gray = np.full((200, 300), 40, dtype=np.uint8)
    mask = np.zeros_like(gray)
    mask[40:170, 80:240] = 255
    gray[mask > 0] = 225
    gray[70:74, 100:220] = 20
    assert detect_polarity(gray).polarity == PolarityMode.LIGHT_ON_DARK
    assert detect_polarity(gray, mask).polarity == PolarityMode.DARK_ON_LIGHT


def test_quality_gate_falls_back_when_text_edges_are_destroyed() -> None:
    previous = np.full((120, 180), 235, dtype=np.uint8)
    cv2.putText(previous, "TEXT", (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 20, 3)
    candidate = StageResult(
        image=np.full_like(previous, 235),
        status=StageStatus.SUCCESS,
        method=StageMethod.CLASSICAL,
    )
    config = QualityGateConfig(
        enabled=True,
        minimum_edge_retention=0.65,
        maximum_edge_amplification=3.0,
        minimum_contrast_retention=0.55,
        minimum_foreground_fraction=0.003,
        maximum_foreground_fraction=0.40,
        maximum_foreground_fraction_delta=0.20,
    )
    gated = apply_quality_gate("test", previous, candidate, None, config)
    assert gated.status == StageStatus.FALLBACK
    np.testing.assert_array_equal(gated.image, previous)
    assert not gated.diagnostics["quality_gate_accepted"]


def test_v1_has_no_enhancements_and_keeps_legacy_report_schema() -> None:
    config = load_c0_config(V1_CONFIG)
    assert config.enhancements is None
    image = load_rgb_image(SAMPLE_IMAGE)
    result = run_c0("LEGACY", image, extract_image_metadata(SAMPLE_IMAGE), config)
    assert result.succeeded
    assert "enhancements" not in run_report(result, config)["configuration_snapshot"]


def test_v2_loads_explicit_enhancements_and_completes_fixture() -> None:
    config = load_c0_config(V2_CONFIG)
    assert config.enhancements is not None
    assert config.enhancements.text_enhancement is None
    image = load_rgb_image(SAMPLE_IMAGE)
    result = run_c0("V2", image, extract_image_metadata(SAMPLE_IMAGE), config)
    assert result.succeeded
    assert result.stages["geometry"].diagnostics["enhanced_geometry"] is True
    assert "page_mask" in result.stages["geometry"].diagnostic_images
    assert result.stages["illumination"].diagnostics["quality_gate_enabled"] is True
    assert result.stages["binarization"].diagnostics["adaptive_binarization_enabled"] is True


def test_v3_text_enhancement_is_fidelity_gated_and_updates_geometry() -> None:
    config = load_c0_config(V3_CONFIG)
    assert config.enhancements is not None
    text_config = config.enhancements.text_enhancement
    assert text_config is not None
    image = np.full((160, 120, 3), 230, dtype=np.uint8)
    cv2.putText(image, "TEXT", (8, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (25, 25, 25), 2)
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    geometry = StageResult(
        image=image,
        status=StageStatus.SUCCESS,
        method=StageMethod.CLASSICAL,
        diagnostics={"source_to_canonical": np.eye(3).tolist()},
        diagnostic_images={"page_mask": mask},
    )
    result = process_text_enhancement(
        geometry,
        replace(
            text_config,
            minimum_roundtrip_psnr_db=35.0,
            maximum_clipped_fraction=0.02,
        ),
    )
    assert result.image is not None
    assert result.image.shape[:2] == (480, 360)
    assert result.diagnostics["text_enhancement_accepted"] is True
    assert result.diagnostic_images["page_mask"].shape == result.image.shape[:2]
    assert result.diagnostic_images["pre_text_enhancement"].shape == image.shape
    transform = np.asarray(result.diagnostics["source_to_canonical"])
    assert transform[0, 0] > 3.0
    assert transform[1, 1] > 3.0


def test_v3_text_enhancement_returns_exact_baseline_when_gate_rejects() -> None:
    config = load_c0_config(V3_CONFIG)
    assert config.enhancements is not None
    text_config = config.enhancements.text_enhancement
    assert text_config is not None
    image = np.full((80, 100, 3), 220, dtype=np.uint8)
    cv2.putText(image, "A", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 2)
    geometry = StageResult(
        image=image,
        status=StageStatus.SUCCESS,
        method=StageMethod.CLASSICAL,
        diagnostics={"source_to_canonical": np.eye(3).tolist()},
        diagnostic_images={"page_mask": np.full(image.shape[:2], 255, dtype=np.uint8)},
    )
    rejected = process_text_enhancement(
        geometry,
        replace(text_config, minimum_roundtrip_psnr_db=1000.0),
    )
    assert rejected.status == StageStatus.FALLBACK
    assert rejected.diagnostics["text_enhancement_accepted"] is False
    np.testing.assert_array_equal(rejected.image, image)


class IdentityLearnedRepair:
    identity = "enhancement-test-repair"

    def __call__(self, image: np.ndarray) -> StageResult:
        return StageResult(
            image=image.copy(),
            status=StageStatus.SUCCESS,
            method=StageMethod.LEARNED,
        )


class ThresholdLearnedBinarization:
    identity = "enhancement-test-binarization"

    def __call__(self, image: np.ndarray) -> StageResult:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        binary = np.where(gray > 128, 255, 0).astype(np.uint8)
        return StageResult(
            image=binary,
            status=StageStatus.SUCCESS,
            method=StageMethod.LEARNED,
        )


def test_v2_shared_enhancements_support_all_main_variants() -> None:
    config = load_c0_config(V2_CONFIG)
    image = load_rgb_image(SAMPLE_IMAGE)
    results = run_variants(
        "V2_VARIANTS",
        image,
        extract_image_metadata(SAMPLE_IMAGE),
        config,
        [STANDARD_VARIANTS[name] for name in ("C0", "C3", "C4", "C34")],
        learned=LearnedStages(
            artifact_repair=IdentityLearnedRepair(),
            binarization=ThresholdLearnedBinarization(),
        ),
    )
    assert all(result.succeeded for result in results.values())
    assert results["C3"].stages["artifact_repair"].method == StageMethod.LEARNED
    assert results["C4"].stages["binarization"].method == StageMethod.LEARNED
